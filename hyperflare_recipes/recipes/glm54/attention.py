# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared GlmLoop 656-byte Interleaved-RoPE Sparse MLA + Cycle-1 Dual-Bank SWA Attention."""

from __future__ import annotations

import torch
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.fp8_indexer import PreparedGlmDsaFP8Indexer
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    GLM_NSA_HEADS,
    GLM_NSA_NOPE_DIM,
    GLM_NSA_PAGE_TOKENS,
    GLM_NSA_RECORD_BYTES,
    GLM_NSA_ROPE_DIM,
    Sm103GlmNsaDualBankMLA,
    Sm103GlmNsaPrefillSparseMLA,
    Sm103GlmNsaSparseMLA,
    Sm103GlmNsaSwaMLA,
    apply_interleaved_rope_qk,
    build_glm_mrope_axes_tensor,
    commit_swa_latent_triton,
    compute_glm_dsa_inv_freq,
    merge_banks_lse_triton,
    write_glm_nsa_mla_cache,
)
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, prepare_projection
from hyperflare_recipes.components.sparse_mla_sm103 import TRITON_ROWS
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .config import Glm54Config
from .pool import ContinuationPool


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply weighted RMSNorm (round_before_weight=True) on CUDA via FlashInfer or exact PyTorch on CPU."""
    if x.device.type == "cuda":
        rms_norm(x, weight, out, eps, round_before_weight=True)
        return out
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    normed = (xf * inv).to(torch.bfloat16)
    out.copy_((normed.to(torch.float32) * weight.to(torch.float32)).to(torch.bfloat16))
    return out


def token_slots_from_pages(positions: torch.Tensor, token_page_table: torch.Tensor) -> torch.Tensor:
    """Compute physical 64-token record indices ``page * 64 + (pos % 64)`` (-1 for inactive or OOB rows)."""
    max_tokens = token_page_table.shape[1] * GLM_NSA_PAGE_TOKENS
    safe_pos = positions.clamp_min(0)
    in_bounds = (positions >= 0) & (safe_pos < max_tokens)
    max_col = max(0, token_page_table.shape[1] - 1)
    page_col = (safe_pos // GLM_NSA_PAGE_TOKENS).clamp(0, max_col)
    row_ids = torch.arange(positions.shape[0], device=positions.device)
    pages = token_page_table[row_ids, page_col].to(torch.int64)
    valid = in_bounds & (pages >= 0)
    return torch.where(valid, pages * GLM_NSA_PAGE_TOKENS + (safe_pos % GLM_NSA_PAGE_TOKENS), -1).to(torch.int32)


def build_rotary_inv_freq(config: Glm54Config, device: torch.device) -> torch.Tensor:
    """Persistent 32-element FP32 inverse-frequency vector derived strictly from ``qk_rope_head_dim=64``."""
    inv = compute_glm_dsa_inv_freq(
        qk_rope_head_dim=config.qk_rope_head_dim,
        rope_theta=config.rope_theta,
        device=device,
    )
    persisted = persistent_copy(inv)
    record_numeric_tensor(persisted)
    return persisted


def build_mrope_axes(config: Glm54Config, device: torch.device) -> torch.Tensor:
    """Persistent 32-element int32 interleaved 3D mRoPE axis map for GLM-5.4 ``[8, 12, 12]``."""
    return build_glm_mrope_axes_tensor(config.mrope_section, device=device, persistent=True)


class PreparedGlm54Attention:
    """Single-rank 64-head GlmLoop Sparse MLA layer on SM103 supporting both Bank A and Cycle-1 Dual-Bank.

    * ``is_later_cycle=False`` (Prelude 0..25, Loop Cycle 0 26..53, Coda 82..105):
      writes compressed 656B KV into paged Bank A (``pool.latent_cache(physical_layer_idx)``),
      optionally runs the FP8 DSA indexer (21 full physical layers), and runs Bank A sparse MLA.
    * ``is_later_cycle=True`` (Loop Cycle 1 54..81, ``physical_layer_idx = slot - 28``):
      shares physical weights with Cycle 0, runs ZERO indexer (reusing the retained Cycle-0 anchor),
      encodes Cycle-1 KV into a private 656B candidate buffer (never touching Bank A!), runs
      fused Dual-Bank MLA (decode/verify ``rows <= TRITON_ROWS``) or Cake(``return_lse=True``) +
      SWA + FP32 base-2 LSE merge (prefill / large-batch), and in ``mode="verify"`` returns
      ``(loop_idx, cand_records)`` deferred for ``PreparedGlm54Decoder.commit(counts, records, metadata)``
      so rejected speculative tokens NEVER overwrite ``pool.swa_latent``.
    """

    mrope_axes: torch.Tensor | None = None

    def __init__(
        self,
        virtual_slot_idx: int,
        physical_layer_idx: int,
        weights: dict[str, object],
        source: torch.Tensor,
        pool: ContinuationPool,
        page_table: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        config: Glm54Config,
        mode: str,
        is_full_indexer: bool,
        is_later_cycle: bool = False,
        loop_idx: int | None = None,
        metadata=None,
        mrope_axes: torch.Tensor | None = None,
        compute_sms: int | None = None,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        rows, hidden = source.shape
        device = source.device
        self.virtual_slot_idx = int(virtual_slot_idx)
        self.physical_layer_idx = int(physical_layer_idx)
        self.layer_idx = self.physical_layer_idx
        self.mode = mode
        self.is_later_cycle = bool(is_later_cycle)
        self.loop_idx = None if loop_idx is None else int(loop_idx)
        self.is_full_indexer = bool(is_full_indexer)
        if self.is_later_cycle:
            if self.is_full_indexer:
                raise ValueError(f"virtual slot {virtual_slot_idx}: Cycle-1 attention must NOT run a full indexer")
            if self.loop_idx is None or not 0 <= self.loop_idx < config.layout.num_swa_layers:
                raise ValueError(f"virtual slot {virtual_slot_idx}: Cycle-1 attention requires loop_idx in [0, {config.layout.num_swa_layers})")
        elif self.loop_idx is not None:
            raise ValueError(f"virtual slot {virtual_slot_idx}: non-loop-cycle attention must have loop_idx=None")

        self.eps = float(config.rms_norm_eps)
        self.attention_scaling = float(config.attention_scaling)
        self.softmax_scale = float(config.softmax_scale)
        self.topk = int(config.index_topk)
        self.swa_window = int(config.layout.loop_swa_window)
        self.inv_freq = inv_freq
        self.mrope_axes = (
            mrope_axes
            if mrope_axes is not None
            else build_glm_mrope_axes_tensor(config.mrope_section, device=device, persistent=False)
        )

        self.q_a_norm_w = weights["q_a_layernorm.weight"]
        self.kv_a_norm_w = weights["kv_a_layernorm.weight"]
        self.latent_cache = pool.latent_cache(self.physical_layer_idx)
        self.index_cache = pool.index_cache(self.physical_layer_idx) if self.is_full_indexer else None
        self.swa_layer = pool.swa_latent_layer(self.loop_idx) if self.is_later_cycle else None

        proj_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}

        self.kv_a_buf = declaration_tensor(examples, "glm54.attn.kv_a", (rows, GLM_NSA_NOPE_DIM + GLM_NSA_ROPE_DIM), torch.bfloat16, device)
        self.kv_a_proj = prepare_projection(
            source,
            weights["kv_a_proj_with_mqa"],
            self.kv_a_buf,
            session=session,
            name=f"{name}.kv_a_proj",
            workspace=workspace,
            activation_mode="auto",
            **proj_kw,
        ).functional(session=session)

        self.q_a_buf = declaration_tensor(examples, "glm54.attn.q_a", (rows, config.q_lora_rank), torch.bfloat16, device)
        self.q_a_proj = prepare_projection(
            source,
            weights["q_a_proj"],
            self.q_a_buf,
            session=session,
            name=f"{name}.q_a_proj",
            workspace=workspace,
            activation_mode="auto",
            **proj_kw,
        ).functional(session=session)

        self.indexer = None
        if self.is_full_indexer:
            if self.index_cache is None:
                raise ValueError(
                    f"slot {virtual_slot_idx} (phys {physical_layer_idx}): full DSA indexer requires allocated index cache"
                )
            lengths_ex = declaration_tensor(examples, "glm54.attn.idx_len", (rows,), torch.int32, device)
            self.indexer = PreparedGlmDsaFP8Indexer(
                weights,
                source,
                self.q_a_buf,
                self.index_cache,
                page_table,
                lengths_ex,
                inv_freq,
                mode="prefill" if mode == "prefill" else "decode",
                eps=config.index_norm_eps,
                topk=config.index_topk,
                attention_scaling=config.attention_scaling,
                keys_only=False,
                mrope_axes=self.mrope_axes,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                examples=examples,
                **proj_kw,
            )

        qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim  # 256
        self.q_b_buf = declaration_tensor(examples, "glm54.attn.q_b", (rows, GLM_NSA_HEADS * qk_head_dim), torch.bfloat16, device)
        self.q_b_proj = prepare_projection(
            self.q_a_buf,
            weights["q_b_proj"],
            self.q_b_buf,
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode="auto",
            **proj_kw,
        ).functional(session=session)

        q_view = self.q_b_buf.view(rows, GLM_NSA_HEADS, qk_head_dim)
        self.q_nope_ex = q_view[:, :, : config.qk_nope_head_dim]  # [rows, 64, 192]
        self.q_absorbed_ex = declaration_tensor(examples, "glm54.attn.q_abs", (rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), torch.bfloat16, device)
        self.q_rope_ex = declaration_tensor(examples, "glm54.attn.q_rope", (rows, GLM_NSA_HEADS, GLM_NSA_ROPE_DIM), torch.bfloat16, device)
        self.attended_ex = declaration_tensor(examples, "glm54.attn.attended", (rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), torch.bfloat16, device)
        self.expanded_ex = declaration_tensor(examples, "glm54.attn.expanded", (rows, GLM_NSA_HEADS, config.v_head_dim), torch.bfloat16, device)
        self.out_ex = declaration_tensor(examples, "glm54.attn.out", (rows, hidden), torch.bfloat16, device)

        self.query_absorption = BatchedUnquantizedProjection(
            self.q_nope_ex.transpose(0, 1),
            weights["kv_b_absorb"],
            self.q_absorbed_ex.transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)

        self.value_expansion = BatchedUnquantizedProjection(
            self.attended_ex.transpose(0, 1),
            weights["kv_b_expand"],
            self.expanded_ex.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)

        self.o_proj = prepare_projection(
            self.expanded_ex.view(rows, -1),
            weights["o_proj"],
            self.out_ex,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode="auto",
            **proj_kw,
        ).functional(session=session)

        sel_ex = declaration_tensor(examples, "glm54.attn.sel", (rows, self.topk), torch.int32, device)
        len_ex = declaration_tensor(examples, "glm54.attn.len", (rows,), torch.int32, device)

        self.mla = None
        self.dual_bank_mla = None
        self.swa_mla = None
        self.use_fused_dual_bank = bool(self.is_later_cycle and mode != "prefill" and rows <= TRITON_ROWS)

        if self.is_later_cycle:
            assert self.swa_layer is not None
            cand_ex = declaration_tensor(examples, "glm54.attn.cand", (rows, GLM_NSA_RECORD_BYTES), torch.uint8, device)
            if metadata is not None:
                pos_ex = metadata.positions
                req_ex = metadata.requests
                starts_ex = metadata.starts
                qsl_ex = metadata.query_start_loc
                st_ex = metadata.state_rows
            else:
                pos_ex = declaration_tensor(examples, "glm54.attn.pos", (rows,), torch.int64, device)
                req_ex = declaration_tensor(examples, "glm54.attn.req", (rows,), torch.int64, device)
                starts_ex = declaration_tensor(examples, "glm54.attn.starts", (rows,), torch.int64, device)
                qsl_ex = declaration_tensor(examples, "glm54.attn.qsl", (rows + 1,), torch.int32, device)
                st_ex = declaration_tensor(examples, "glm54.attn.st", (rows,), torch.int64, device)

            if self.use_fused_dual_bank:
                self.dual_bank_mla = Sm103GlmNsaDualBankMLA(
                    self.q_absorbed_ex,
                    self.q_rope_ex,
                    self.latent_cache,
                    sel_ex,
                    len_ex,
                    self.swa_layer,
                    cand_ex,
                    pos_ex,
                    req_ex,
                    starts_ex,
                    qsl_ex,
                    st_ex,
                    self.attended_ex,
                    softmax_scale=self.softmax_scale,
                    page_table=page_table,
                    window=self.swa_window,
                    session=session,
                    name=f"{name}.dual_mla",
                    workspace=workspace,
                    examples=examples,
                    **proj_kw,
                ).functional(session=session)
            else:
                if mode == "prefill":
                    end_ex = declaration_tensor(examples, "glm54.attn.end", (1,), torch.int64, device)
                    self.mla = Sm103GlmNsaPrefillSparseMLA(
                        self.q_absorbed_ex,
                        self.q_rope_ex,
                        self.latent_cache,
                        sel_ex,
                        len_ex,
                        page_table[0],
                        end_ex,
                        self.attended_ex,
                        softmax_scale=self.softmax_scale,
                        return_lse=True,
                        session=session,
                        name=f"{name}.mla_a",
                        workspace=workspace,
                        **proj_kw,
                    ).functional(session=session)
                else:
                    self.mla = Sm103GlmNsaSparseMLA(
                        self.q_absorbed_ex,
                        self.q_rope_ex,
                        self.latent_cache,
                        sel_ex,
                        len_ex,
                        len_ex,
                        self.attended_ex,
                        softmax_scale=self.softmax_scale,
                        page_table=page_table,
                        return_lse=True,
                        session=session,
                        name=f"{name}.mla_a",
                        workspace=workspace,
                        examples=examples,
                        **proj_kw,
                    ).functional(session=session)
                self.swa_mla = Sm103GlmNsaSwaMLA(
                    self.q_absorbed_ex,
                    self.q_rope_ex,
                    self.swa_layer,
                    cand_ex,
                    pos_ex,
                    req_ex,
                    starts_ex,
                    qsl_ex,
                    st_ex,
                    self.attended_ex,
                    softmax_scale=self.softmax_scale,
                    window=self.swa_window,
                    session=session,
                    name=f"{name}.mla_b",
                    workspace=workspace,
                ).functional(session=session)
        else:
            if mode == "prefill":
                end_ex = declaration_tensor(examples, "glm54.attn.end", (1,), torch.int64, device)
                self.mla = Sm103GlmNsaPrefillSparseMLA(
                    self.q_absorbed_ex,
                    self.q_rope_ex,
                    self.latent_cache,
                    sel_ex,
                    len_ex,
                    page_table[0],
                    end_ex,
                    self.attended_ex,
                    softmax_scale=self.softmax_scale,
                    return_lse=False,
                    session=session,
                    name=f"{name}.mla",
                    workspace=workspace,
                    **proj_kw,
                ).functional(session=session)
            else:
                self.mla = Sm103GlmNsaSparseMLA(
                    self.q_absorbed_ex,
                    self.q_rope_ex,
                    self.latent_cache,
                    sel_ex,
                    len_ex,
                    len_ex,
                    self.attended_ex,
                    softmax_scale=self.softmax_scale,
                    page_table=page_table,
                    return_lse=False,
                    session=session,
                    name=f"{name}.mla",
                    workspace=workspace,
                    examples=examples,
                    **proj_kw,
                ).functional(session=session)

        register_finalizer(session, self._release_examples)

    def _release_examples(self):
        self.kv_a_buf = self.q_a_buf = None
        self.q_b_buf = self.q_nope_ex = self.q_absorbed_ex = None
        self.q_rope_ex = self.attended_ex = self.expanded_ex = self.out_ex = None

    def __call__(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        token_slots: torch.Tensor,
        page_table: torch.Tensor,
        visible_lengths: torch.Tensor,
        *,
        metadata=None,
        rope_positions: torch.Tensor | None = None,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None = None,
        prefill_end: torch.Tensor | None = None,
        cand_slots: torch.Tensor | None = None,
        cand_records: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[int, torch.Tensor] | None]:
        rows = hidden_states.shape[0]
        device = hidden_states.device

        q_a = self.q_a_proj(hidden_states)
        q_resid = torch.empty_like(q_a)
        _rms_norm_bf16(q_a, self.q_a_norm_w, q_resid, self.eps)

        kv_a = self.kv_a_proj(hidden_states)
        kv_nope = torch.empty((rows, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
        _rms_norm_bf16(kv_a[:, :GLM_NSA_NOPE_DIM], self.kv_a_norm_w, kv_nope, self.eps)

        q_full = self.q_b_proj(q_resid).view(rows, GLM_NSA_HEADS, 256)
        q_nope = q_full[:, :, :192]
        q_pe_raw = q_full[:, :, 192:]
        if rope_positions is not None:
            rope_pos = rope_positions
        elif metadata is not None:
            rp = getattr(metadata, "rotary_positions", None)
            rope_pos = positions if rp is None else rp
        else:
            rope_pos = positions

        q_rope, k_rope = apply_interleaved_rope_qk(
            q_pe_raw,
            kv_a[:, GLM_NSA_NOPE_DIM:],
            rope_pos,
            self.inv_freq,
            attention_scaling=self.attention_scaling,
            mrope_axes=self.mrope_axes,
        )

        if not self.is_later_cycle:
            write_glm_nsa_mla_cache(kv_nope, k_rope, token_slots, self.latent_cache)
            if self.indexer is not None:
                selection = self.indexer(
                    hidden_states,
                    q_resid,
                    rope_pos,
                    token_slots,
                    page_table,
                    visible_lengths,
                    mrope_axes=self.mrope_axes,
                )
            else:
                if shared_selection is None:
                    raise ValueError(
                        f"slot {self.virtual_slot_idx}: shared DSA layer requires preceding full-layer selection"
                    )
                selection = shared_selection
            selected_indices, selected_lengths = selection
            q_absorbed = self.query_absorption(q_nope.transpose(0, 1)).transpose(0, 1)
            if self.mode == "prefill":
                if prefill_end is None:
                    prefill_end = (positions.max() + 1).clamp_min(0).reshape(1).to(torch.int64)
                attended = self.mla(
                    q_absorbed,
                    q_rope,
                    selected_indices,
                    selected_lengths,
                    page_table[0],
                    prefill_end,
                    cache=self.latent_cache,
                )
            else:
                attended = self.mla(
                    q_absorbed,
                    q_rope,
                    selected_indices,
                    visible_lengths,
                    selected_lengths,
                    page_table=page_table,
                    cache=self.latent_cache,
                )
            expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1).contiguous()
            out = self.o_proj(expanded.view(rows, -1))
            return out, selection, None

        # Cycle-1 Dual-Bank SWA + Full-Context MLA (Bank A union Bank B, NO dedup, ZERO indexer)
        if shared_selection is None:
            raise ValueError(
                f"slot {self.virtual_slot_idx}: Cycle-1 attention requires retained Cycle-0 anchor selection"
            )
        if metadata is None:
            raise ValueError(f"slot {self.virtual_slot_idx}: Cycle-1 attention requires batch Metadata for Bank B SWA")
        assert self.swa_layer is not None and self.loop_idx is not None
        selected_indices, selected_lengths = shared_selection

        if cand_records is None:
            cand_records = torch.zeros((rows, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
        if cand_slots is None:
            cand_slots = torch.where(
                positions >= 0,
                torch.arange(rows, device=device, dtype=torch.int32),
                -1,
            )
        write_glm_nsa_mla_cache(kv_nope, k_rope, cand_slots, cand_records)

        q_absorbed = self.query_absorption(q_nope.transpose(0, 1)).transpose(0, 1)
        if self.use_fused_dual_bank:
            assert self.dual_bank_mla is not None
            attended = self.dual_bank_mla(
                q_absorbed,
                q_rope,
                selected_indices,
                selected_lengths,
                cand_records,
                positions,
                metadata.requests,
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                page_table=page_table,
                cache_a=self.latent_cache,
                swa_layer=self.swa_layer,
            )
        else:
            assert self.mla is not None and self.swa_mla is not None
            if self.mode == "prefill":
                if prefill_end is None:
                    prefill_end = (positions.max() + 1).clamp_min(0).reshape(1).to(torch.int64)
                out_a, lse_a = self.mla(
                    q_absorbed,
                    q_rope,
                    selected_indices,
                    selected_lengths,
                    page_table[0],
                    prefill_end,
                    cache=self.latent_cache,
                )
            else:
                out_a, lse_a = self.mla(
                    q_absorbed,
                    q_rope,
                    selected_indices,
                    visible_lengths,
                    selected_lengths,
                    page_table=page_table,
                    cache=self.latent_cache,
                )
            out_b, lse_b = self.swa_mla(
                q_absorbed,
                q_rope,
                cand_records,
                positions,
                metadata.requests,
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                swa_layer=self.swa_layer,
            )
            attended = merge_banks_lse_triton(out_a, lse_a, out_b, lse_b)

        expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1).contiguous()
        out = self.o_proj(expanded.view(rows, -1))

        if self.mode == "verify":
            # Speculative rollback safety: NEVER mutate pool.swa_latent during verify forward!
            return out, shared_selection, (self.loop_idx, cand_records)

        # Prefill / plain single-token decode: all live tokens are accepted, commit immediately.
        commit_swa_latent_triton(
            cand_records,
            self.swa_layer,
            metadata.starts,
            metadata.query_start_loc,
            metadata.state_rows,
            metadata.lengths,
            window=self.swa_window,
            max_query_tokens=metadata.max_query_tokens,
        )
        return out, shared_selection, None
