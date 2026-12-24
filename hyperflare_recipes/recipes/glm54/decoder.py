# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared GlmLoop 106-virtual-slot (78 physical layer) SM103 Parallax decoder for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from flashinfer.triton.norm import rms_norm, rms_norm_add_residual

from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    GLM_NSA_RECORD_BYTES,
    commit_swa_latent_batched_triton,
    commit_swa_latent_triton,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe_sm103 import TrtllmNvfp4Experts
from hyperflare_recipes.components.three_tier_moe import (
    DECODE_DIRECT_C2C_MAX_TOKENS,
    ParallaxPrefillStager,
    PreparedThreeTierMoE,
    PreparedTrtllmTierRunner,
    get_or_create_trtllm_runner,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import PreparedGlm54Attention, _rms_norm_bf16, token_slots_from_pages
from .config import DAMP_GATE_RMS_NORM_EPS, Glm54Config
from .pool import ContinuationPool
from .weights import Glm54LayerWeights, Rank0ModelWeights, ThreeTierMoEWeights


def _rms_norm_add_residual_bf16(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    x_out: torch.Tensor,
) -> torch.Tensor:
    """In-place ``residual += x`` followed by RMSNorm(round_before_weight=True) on CUDA or CPU."""
    if x.device.type == "cuda":
        rms_norm_add_residual(x, residual, weight, eps, x_out=x_out)
        return x_out
    residual.copy_((residual.to(torch.float32) + x.to(torch.float32)).to(residual.dtype))
    return _rms_norm_bf16(residual, weight, x_out, eps)


# ---------------------------------------------------------------------------
# GlmLoop Damp Gate (_enter_region / enter_region_fused, eps=1e-6, BF16-before-RMSNorm)
# ---------------------------------------------------------------------------


def enter_region_reference(
    hidden: torch.Tensor,
    prev_c: torch.Tensor | None,
    prev_beta: torch.Tensor | None,
    gate_weight: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    *,
    eps: float = DAMP_GATE_RMS_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact PyTorch reference for ``GlmLoop._enter_region`` / ``enter_region_fused``.

    Matches ``Deep-Spark/vllm-iluvatar`` ``model.py:421-445`` & ``kernels.py:561-662``:
      1. Residual/damp update in FP32, then round to BF16 BEFORE RMSNorm:
         * region 0 (``prev_c is None``): ``h_out = bf16(hidden)``; ``c_0 = h_out.clone()``
         * region 1 / 2: ``h_out = bf16(fp32(prev_c) + fp32(prev_beta) * (fp32(hidden) - fp32(prev_c)))``
      2. If ``gate_weight is not None`` (regions 0, 1):
         * ``inv_rms = rsqrt(mean(fp32(h_out)**2, dim=-1, keepdim=True) + 1e-6)`` (unweighted!)
         * ``h_tilde = bf16(fp32(h_out) * inv_rms)`` (BF16 rounded before projection!)
         * ``beta_r = sigmoid(fp32(h_tilde) @ fp32(W_r)^T + fp32(b_r))`` rounded to ``BF16[T, 1]``.

    Returns ``(h_out, saved_c, beta_out)`` where ``saved_c`` is always distinct storage from
    ``h_out`` so downstream in-place ``rms_norm_add_residual`` never mutates ``c_0`` or ``c_1``.
    """
    if prev_c is None:
        h_out = hidden.to(torch.bfloat16).contiguous()
    else:
        if prev_beta is None:
            raise ValueError("enter_region requires prev_beta when prev_c is provided")
        blended = prev_c.to(torch.float32) + prev_beta.to(torch.float32) * (
            hidden.to(torch.float32) - prev_c.to(torch.float32)
        )
        h_out = blended.to(torch.bfloat16).contiguous()

    saved_c = h_out.clone()
    if gate_weight is None:
        return h_out, saved_c, None

    h_f32 = h_out.to(torch.float32)
    inv_rms = torch.rsqrt(h_f32.square().mean(dim=-1, keepdim=True) + float(eps))
    h_tilde = (h_f32 * inv_rms).to(torch.bfloat16)
    w_bf16 = gate_weight.to(device=h_out.device, dtype=torch.bfloat16)
    logits = torch.matmul(h_tilde.to(torch.float32), w_bf16.to(torch.float32).t())
    if gate_bias is not None:
        logits = logits + gate_bias.to(device=h_out.device, dtype=torch.bfloat16).to(torch.float32)
    beta = torch.sigmoid(logits).to(torch.bfloat16)
    return h_out, saved_c, beta


@triton.jit
def _enter_region_fused_kernel(
    HPtr,
    PrevCPtr,
    PrevBetaPtr,
    GateWPtr,
    GateBPtr,
    OutPtr,
    SaveCPtr,
    BetaOutPtr,
    h_row_stride,
    prev_c_row_stride,
    prev_beta_row_stride,
    out_row_stride,
    save_c_row_stride,
    beta_out_row_stride,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    HAS_BLEND: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_BLEND:
        beta_prev = tl.load(PrevBetaPtr + row * prev_beta_row_stride).to(tl.float32)
    else:
        beta_prev = 0.0

    sum_sq = tl.full((), 0.0, tl.float32)
    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        h_val = tl.load(HPtr + row * h_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BLEND:
            c_val = tl.load(PrevCPtr + row * prev_c_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
            blended = c_val + beta_prev * (h_val - c_val)
        else:
            blended = h_val
        # CRITICAL: round to BF16 BEFORE unweighted RMSNorm!
        h_bf16 = blended.to(tl.bfloat16)
        tl.store(OutPtr + row * out_row_stride + cols, h_bf16, mask=mask)
        if HAS_GATE:
            tl.store(SaveCPtr + row * save_c_row_stride + cols, h_bf16, mask=mask)
            h_f32 = h_bf16.to(tl.float32)
            sum_sq += tl.sum(tl.where(mask, h_f32 * h_f32, 0.0), axis=0)

    if HAS_GATE:
        inv_rms = tl.math.rsqrt(sum_sq / float(HIDDEN) + EPS)
        dot = tl.full((), 0.0, tl.float32)
        for start in range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            h_bf16 = tl.load(OutPtr + row * out_row_stride + cols, mask=mask, other=0.0).to(tl.bfloat16)
            h_tilde = (h_bf16.to(tl.float32) * inv_rms).to(tl.bfloat16)
            w_bf16 = tl.load(GateWPtr + cols, mask=mask, other=0.0).to(tl.bfloat16)
            dot += tl.sum(tl.where(mask, h_tilde.to(tl.float32) * w_bf16.to(tl.float32), 0.0), axis=0)
        if HAS_BIAS:
            dot += tl.load(GateBPtr).to(tl.bfloat16).to(tl.float32)
        beta_out = tl.sigmoid(dot).to(tl.bfloat16)
        tl.store(BetaOutPtr + row * beta_out_row_stride, beta_out)


def enter_region_fused(
    hidden: torch.Tensor,
    prev_c: torch.Tensor | None,
    prev_beta: torch.Tensor | None,
    gate_weight: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    *,
    eps: float = DAMP_GATE_RMS_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused Triton damp-gate transition on CUDA with exact CPU PyTorch fallback."""
    if hidden.ndim != 2:
        raise ValueError(f"enter_region_fused expects 2D [T, H] hidden, got {tuple(hidden.shape)}")
    if hidden.device.type != "cuda":
        return enter_region_reference(hidden, prev_c, prev_beta, gate_weight, gate_bias, eps=eps)

    tokens, hidden_dim = hidden.shape
    has_blend = prev_c is not None
    has_gate = gate_weight is not None
    has_bias = has_gate and gate_bias is not None
    if has_blend and prev_beta is None:
        raise ValueError("enter_region_fused requires prev_beta when prev_c is provided")

    h_out = torch.empty((tokens, hidden_dim), dtype=torch.bfloat16, device=hidden.device)
    saved_c = torch.empty((tokens, hidden_dim), dtype=torch.bfloat16, device=hidden.device) if has_gate else h_out
    beta_out = torch.empty((tokens, 1), dtype=torch.bfloat16, device=hidden.device) if has_gate else None

    dummy_c = hidden if prev_c is None else prev_c
    dummy_pb = hidden if prev_beta is None else prev_beta
    dummy_gw = hidden if gate_weight is None else gate_weight.reshape(-1)
    dummy_gb = hidden if gate_bias is None else gate_bias.reshape(-1)
    dummy_bo = hidden if beta_out is None else beta_out

    block_d = min(1024, triton.next_power_of_2(hidden_dim))
    num_warps = 8 if block_d >= 1024 else 4
    torch.library.wrap_triton(_enter_region_fused_kernel)[(tokens,)](
        hidden,
        dummy_c,
        dummy_pb,
        dummy_gw,
        dummy_gb,
        h_out,
        saved_c,
        dummy_bo,
        hidden.stride(0),
        dummy_c.stride(0),
        dummy_pb.stride(0),
        h_out.stride(0),
        saved_c.stride(0),
        dummy_bo.stride(0),
        HIDDEN=hidden_dim,
        BLOCK_D=block_d,
        EPS=float(eps),
        HAS_BLEND=has_blend,
        HAS_GATE=has_gate,
        HAS_BIAS=has_bias,
        num_warps=num_warps,
    )
    return h_out, saved_c, beta_out


class _DeferredSwaRecords(tuple):
    """Tuple of ``(loop_idx, cand_records)`` carrying an optional contiguous ``[L, T, 656]`` slab."""

    stacked: torch.Tensor | None

    def __new__(cls, items, *, stacked: torch.Tensor | None = None):
        obj = super().__new__(cls, items)
        obj.stacked = stacked
        return obj


@dataclass(frozen=True)
class Glm54Scratch:
    """Rank-0 decoder output logits container consumed by ``PreparedGeneration``."""

    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        sample_rows: int,
        vocab_size: int,
        device: torch.device,
        *,
        logits_dtype: torch.dtype = torch.float32,
    ) -> Glm54Scratch:
        return cls(logits=torch.zeros((sample_rows, vocab_size), dtype=logits_dtype, device=device))

    def rows(self, tokens: int, samples: int) -> Glm54Scratch:
        del tokens
        return Glm54Scratch(logits=self.logits[:samples])


class PreparedGlm54Layer:
    """One virtual slot (``0..105``) of ``GlmLoop`` indexing physical layer ``0..77``.

    * Passes ``physical_layer_idx`` (``3..77``) and ``moe_step_idx`` (``0..74``) to
      ``PreparedThreeTierMoE`` so Cycle 0 and Cycle 1 share identical physical HBM/Grace
      expert residency, stager registrations, and dynamic mover predictors.
    """

    def __init__(
        self,
        virtual_slot_idx: int,
        physical_layer_idx: int,
        weights: Glm54LayerWeights,
        source: torch.Tensor,
        pool: ContinuationPool,
        page_table: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        config: Glm54Config,
        mode: str,
        is_full_indexer: bool,
        is_later_cycle: bool,
        loop_idx: int | None,
        moe_step_idx: int | None,
        metadata=None,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        trtllm_hbm_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_cold_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_grace_direct_runner: PreparedTrtllmTierRunner | None = None,
        mrope_axes: torch.Tensor | None = None,
        compute_sms: int | None = None,
        shared_mlp_overlap: bool | None = None,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        tokens, hidden = source.shape
        device = source.device
        self.virtual_slot_idx = int(virtual_slot_idx)
        self.physical_layer_idx = int(physical_layer_idx)
        self.layer_idx = self.virtual_slot_idx
        self.is_later_cycle = bool(is_later_cycle)
        self.loop_idx = None if loop_idx is None else int(loop_idx)
        self.eps = float(config.rms_norm_eps)
        self.input_norm_w = weights.residual["input_layernorm.weight"]
        self.post_norm_w = weights.residual["post_attention_layernorm.weight"]

        compute_sms_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        moe_extra_kw = {
            **compute_sms_kw,
            **({"shared_mlp_overlap": shared_mlp_overlap} if shared_mlp_overlap is not None else {}),
        }

        self.norm_ex = declaration_tensor(examples, "glm54.layer.norm_ex", (tokens, hidden), torch.bfloat16, device)
        self.attention = PreparedGlm54Attention(
            self.virtual_slot_idx,
            self.physical_layer_idx,
            weights.attention,
            self.norm_ex,
            pool,
            page_table,
            inv_freq,
            config=config,
            mode=mode,
            is_full_indexer=is_full_indexer,
            is_later_cycle=self.is_later_cycle,
            loop_idx=self.loop_idx,
            metadata=metadata,
            mrope_axes=mrope_axes,
            session=session,
            name=f"{name}.attn",
            workspace=workspace,
            examples=examples,
            **compute_sms_kw,
        )

        if isinstance(weights.mlp, MLPWeights):
            self.is_moe = False
            if examples is not None:
                mlp_scratch = MLPScratch(
                    gate_up=declaration_tensor(examples, "glm54.dense.gu", (tokens, 2 * config.intermediate_size), torch.bfloat16, device),
                    intermediate=declaration_tensor(examples, "glm54.dense.int", (tokens, config.intermediate_size), torch.bfloat16, device),
                    output=declaration_tensor(examples, "glm54.dense.out", (tokens, hidden), torch.bfloat16, device),
                )
            else:
                mlp_scratch = MLPScratch.allocate(tokens, hidden, config.intermediate_size, device)
            self.mlp = PreparedMLP(
                self.norm_ex,
                weights.mlp,
                mlp_scratch.gate_up,
                mlp_scratch.intermediate,
                mlp_scratch.output,
                session=session,
                name=f"{name}.mlp",
                workspace=workspace,
                swiglu_limit=float("inf"),
                round_silu=False,
                activation_mode="auto",
                **compute_sms_kw,
            ).functional(session=session)
        elif isinstance(weights.mlp, ThreeTierMoEWeights):
            if moe_step_idx is None:
                raise ValueError(
                    f"slot {virtual_slot_idx} (phys {physical_layer_idx}): sparse MoE layer requires moe_step_idx"
                )
            self.is_moe = True
            self.mlp = PreparedThreeTierMoE(
                layer_idx=self.physical_layer_idx,
                moe_step_idx=moe_step_idx,
                source=self.norm_ex,
                weights=weights.mlp,
                parallax_stager=parallax_stager,
                mega_runtime=mega_runtime,
                mega_lane_clusters=mega_lane_clusters,
                mega_steal=mega_steal,
                trtllm_hbm_runner=trtllm_hbm_runner,
                trtllm_cold_runner=trtllm_cold_runner,
                trtllm_grace_direct_runner=trtllm_grace_direct_runner,
                routed_scaling_factor=config.routed_scaling_factor,
                top_k=config.num_experts_per_tok,
                num_experts=config.n_routed_experts,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
                examples=examples,
                **moe_extra_kw,
            )
        else:
            raise TypeError(f"slot {virtual_slot_idx}: unexpected MLP weights {type(weights.mlp)!r}")

        register_finalizer(session, self._release_examples)

    def _release_examples(self):
        self.norm_ex = None

    def __call__(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        token_slots: torch.Tensor,
        page_table: torch.Tensor,
        visible_lengths: torch.Tensor,
        *,
        metadata=None,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None,
        prefill_end: torch.Tensor | None,
        valid_mask: torch.Tensor,
        cand_slots: torch.Tensor | None = None,
        cand_records: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[int, torch.Tensor] | None]:
        norm_in = torch.empty_like(residual)
        _rms_norm_bf16(residual, self.input_norm_w, norm_in, self.eps)

        if self.is_moe:
            self.mlp.prefetch_pre_attn(residual, self.post_norm_w, self.eps)

        attn_extra: dict[str, torch.Tensor] = {}
        if cand_slots is not None:
            attn_extra["cand_slots"] = cand_slots
        if cand_records is not None:
            attn_extra["cand_records"] = cand_records
        attn_out, selection, swa_rec = self.attention(
            norm_in,
            positions,
            token_slots,
            page_table,
            visible_lengths,
            metadata=metadata,
            shared_selection=shared_selection,
            prefill_end=prefill_end,
            **attn_extra,
        )

        ffn_in = torch.empty_like(residual)
        _rms_norm_add_residual_bf16(attn_out, residual, self.post_norm_w, self.eps, x_out=ffn_in)

        if self.is_moe:
            mlp_out = self.mlp(ffn_in, valid_mask=valid_mask)
        else:
            mlp_out = self.mlp(ffn_in)
        out = residual + mlp_out
        return out, selection, swa_rec


class PreparedGlm54Decoder:
    """Rank-0 106-virtual-slot GlmLoop decoder indexing 78 physical layers with deferred SWA verify commit."""

    vision: object | None = None

    def __init__(
        self,
        weights: Rank0ModelWeights,
        scratch: Glm54Scratch,
        pool: ContinuationPool,
        metadata,
        inv_freq: torch.Tensor,
        *,
        mode: str,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        body_arena: torch.Tensor | None = None,
        trtllm_runner_cache: dict[tuple, PreparedTrtllmTierRunner] | None = None,
        scoring=None,
        feedback: torch.Tensor | None = None,
        moe_step_offset: int = 0,
        sample: bool = True,
        tap_82_post_damp: bool = False,
        mrope_axes: torch.Tensor | None = None,
        vision=None,
        compute_sms: int | None = None,
        shared_mlp_overlap: bool | None = None,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        config = weights.config
        layout = config.layout
        tokens = metadata.token_ids.numel()
        sample_rows = metadata.sample_indices.numel()
        device = metadata.token_ids.device

        if len(weights.layers) != layout.num_physical_layers:
            raise ValueError(
                f"GlmLoop decoder expects {layout.num_physical_layers} physical layer weights, "
                f"got {len(weights.layers)}"
            )
        if len(weights.loop_damp_gates) != layout.num_damp_gates:
            raise ValueError(
                f"GlmLoop decoder expects {layout.num_damp_gates} loop_damp_gates, "
                f"got {len(weights.loop_damp_gates)}"
            )

        self.weights = weights
        self.layout = layout
        self.loop_damp_gates = weights.loop_damp_gates
        self.damp_eps = float(config.damp_norm_eps)
        self.tap_82_post_damp = bool(tap_82_post_damp)
        self.cycle0_anchor_set = frozenset(layout.cycle0_anchor_slots)

        self.scratch = scratch
        self.pool = pool
        self.mode = mode
        self.vision = vision if mode == "prefill" else None
        self.sample = bool(sample)
        self.eps = float(config.rms_norm_eps)
        self.norm_w = weights.norm
        self.feedback = feedback
        self.scoring_fn = None

        self.context_capture = (
            PreparedContextCapture(
                metadata,
                config.hidden_size * len(config.draft.target_layers),
                config.draft.attention.window,
                compact_prefill=(mode == "prefill"),
            ).functional()
            if weights.draft is not None
            else None
        )
        self.auxiliary = (
            torch.empty(self.context_capture.shape, dtype=torch.bfloat16, device=device)
            if self.context_capture is not None
            else feedback
        )

        embed_ex = declaration_tensor(examples, "glm54.dec.embed_ex", (tokens, config.hidden_size), torch.bfloat16, device)
        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            embed_ex,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=f"{name}.embed",
        ).functional(session=session, dynamic_inputs=True)

        sparse_indices = list(config.target_moe_layers)
        sparse_pos = {idx: pos for pos, idx in enumerate(sparse_indices)}

        runner_cache = {} if trtllm_runner_cache is None else trtllm_runner_cache
        self.trtllm_runner_cache = runner_cache

        compute_sms_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        layer_extra_kw = {
            **compute_sms_kw,
            **({"shared_mlp_overlap": shared_mlp_overlap} if shared_mlp_overlap is not None else {}),
        }

        layers: list[PreparedGlm54Layer] = []
        for slot in range(layout.effective_layers):
            phys_idx = layout.slot_to_physical(slot)
            is_later = layout.is_later_cycle(slot)
            loop_idx = layout.slot_loop_idx(slot)
            is_full_idx = layout.slot_runs_full_indexer(slot)
            is_sparse = phys_idx in sparse_pos
            step_idx = (moe_step_offset + sparse_pos[phys_idx]) if is_sparse else None

            hbm_runner = None
            cold_runner = None
            grace_direct_runner = None
            lw_mlp = weights.layers[phys_idx].mlp
            if isinstance(lw_mlp, ThreeTierMoEWeights):
                is_preformatted = bool(
                    lw_mlp.tier3_grace is not None
                    and getattr(lw_mlp.tier3_grace, "grace_preformatted_trtllm", False)
                )
                uses_mega_decode = bool(
                    mega_runtime is not None
                    and lw_mlp.dynamic_tier is not None
                    and is_preformatted
                    and tokens <= DECODE_DIRECT_C2C_MAX_TOKENS
                )
                if is_preformatted and not uses_mega_decode and isinstance(lw_mlp.tier1_hbm, TrtllmNvfp4Experts):
                    hbm_w = lw_mlp.tier1_hbm
                    hbm_runner = get_or_create_trtllm_runner(
                        runner_cache,
                        role="hbm",
                        num_tokens=tokens,
                        num_local_experts=hbm_w.num_experts,
                        hidden_size=config.hidden_size,
                        intermediate_size=config.moe_intermediate_size,
                        top_k=config.num_experts_per_tok,
                        device=device,
                        template_weights=(hbm_w.w13, hbm_w.w13_scale, hbm_w.w2, hbm_w.w2_scale, hbm_w.output1_scale),
                        body_arena=body_arena,
                    )
                    if tokens > DECODE_DIRECT_C2C_MAX_TOKENS and parallax_stager is not None:
                        cold_runner = get_or_create_trtllm_runner(
                            runner_cache,
                            role="cold_staged",
                            num_tokens=tokens,
                            num_local_experts=parallax_stager.max_staged_rows,
                            hidden_size=config.hidden_size,
                            intermediate_size=config.moe_intermediate_size,
                            top_k=config.num_experts_per_tok,
                            device=device,
                            template_weights=parallax_stager.template_weights(),
                            body_arena=body_arena,
                        )
                    elif lw_mlp.tier3_grace is not None and lw_mlp.tier3_grace.trtllm is not None:
                        t3_w = lw_mlp.tier3_grace.trtllm
                        grace_direct_runner = get_or_create_trtllm_runner(
                            runner_cache,
                            role="cold_direct",
                            num_tokens=tokens,
                            num_local_experts=t3_w.num_experts,
                            hidden_size=config.hidden_size,
                            intermediate_size=config.moe_intermediate_size,
                            top_k=config.num_experts_per_tok,
                            device=device,
                            template_weights=(t3_w.w13, t3_w.w13_scale, t3_w.w2, t3_w.w2_scale, t3_w.output1_scale),
                            body_arena=body_arena,
                        )
            layers.append(
                PreparedGlm54Layer(
                    slot,
                    phys_idx,
                    weights.layers[phys_idx],
                    embed_ex,
                    pool,
                    metadata.token_page_table,
                    inv_freq,
                    config=config,
                    mode=mode,
                    is_full_indexer=is_full_idx,
                    is_later_cycle=is_later,
                    loop_idx=loop_idx,
                    moe_step_idx=step_idx,
                    metadata=metadata,
                    parallax_stager=parallax_stager,
                    mega_runtime=mega_runtime,
                    mega_lane_clusters=mega_lane_clusters,
                    mega_steal=mega_steal,
                    trtllm_hbm_runner=hbm_runner,
                    trtllm_cold_runner=cold_runner,
                    trtllm_grace_direct_runner=grace_direct_runner,
                    mrope_axes=mrope_axes,
                    session=session,
                    name=f"{name}.slot{slot}_phys{phys_idx}",
                    workspace=workspace,
                    examples=examples,
                    **layer_extra_kw,
                )
            )
        self.layers = tuple(layers)

        head_activation_mode = "a16" if isinstance(weights.head, torch.Tensor) else "auto"
        if self.sample:
            sampled_ex = declaration_tensor(examples, "glm54.dec.sampled_ex", (sample_rows, config.hidden_size), torch.bfloat16, device)
            local_logits_ex = declaration_tensor(examples, "glm54.dec.local_logits_ex", (sample_rows, config.vocab_size), scratch.logits.dtype, device)
            self.head = PreparedVocabularyProjection(
                sampled_ex,
                weights.head,
                local_logits_ex,
                scratch.logits,
                runtime=None,
                coordinator=None,
                session=session,
                name=f"{name}.lm_head",
                activation_mode=head_activation_mode,
                workspace=workspace,
                **compute_sms_kw,
            )
        else:
            self.head = None
        self._session = session
        if scoring is not None:
            norm_full_ex = declaration_tensor(examples, "glm54.dec.norm_full_ex", (tokens, config.hidden_size), torch.bfloat16, device)
            self.scoring_fn = scoring.prepare(
                norm_full_ex,
                weights.head,
                vocabulary=config.vocab_size,
                session=session,
                coordinator=None,
                name=f"{name}.prompt_scoring",
                logits_dtype=scratch.logits.dtype,
            )

    def release_outputs(self):
        if self.head is not None:
            self.head.functional(session=self._session)
        if self.context_capture is not None:
            self.auxiliary = None
        return self

    def functional(self, *, session):
        if self.head is not None:
            self.head.functional(session=session)
        return self

    def commit(self, counts, records, metadata=None):
        """Commit ONLY ``counts[b]`` accepted speculative tokens per row into Cycle-1 SWA rings."""
        if records is None or metadata is None:
            return counts
        if isinstance(records, _DeferredSwaRecords) and records.stacked is not None:
            commit_swa_latent_batched_triton(
                records.stacked,
                self.pool.swa_latent,
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                counts,
                window=self.layout.loop_swa_window,
                max_query_tokens=metadata.max_query_tokens,
            )
            return counts
        if isinstance(records, torch.Tensor):
            commit_swa_latent_batched_triton(
                records,
                self.pool.swa_latent,
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                counts,
                window=self.layout.loop_swa_window,
                max_query_tokens=metadata.max_query_tokens,
            )
            return counts
        if isinstance(records, (tuple, list)):
            num_swa = int(getattr(self.layout, "num_swa_layers", 0))
            if (
                num_swa > 0
                and len(records) == num_swa
                and all(int(idx) == i for i, (idx, _) in enumerate(records))
            ):
                stacked = torch.stack([cand_records for _, cand_records in records], dim=0).contiguous()
                commit_swa_latent_batched_triton(
                    stacked,
                    self.pool.swa_latent,
                    metadata.starts,
                    metadata.query_start_loc,
                    metadata.state_rows,
                    counts,
                    window=self.layout.loop_swa_window,
                    max_query_tokens=metadata.max_query_tokens,
                )
                return counts
            for loop_idx, cand_records in records:
                commit_swa_latent_triton(
                    cand_records,
                    self.pool.swa_latent_layer(loop_idx),
                    metadata.starts,
                    metadata.query_start_loc,
                    metadata.state_rows,
                    counts,
                    window=self.layout.loop_swa_window,
                    max_query_tokens=metadata.max_query_tokens,
                )
        return counts

    def __call__(self, metadata):
        positions = metadata.positions
        valid_mask = positions >= 0
        safe_tokens = torch.where(valid_mask, metadata.token_ids, 0).clamp(0, self.weights.config.vocab_size - 1)
        hidden = self.embedding(token_ids=safe_tokens, num_rows=metadata.live_counts[:1].clamp(0, metadata.token_ids.numel()))
        if self.vision is not None and self.mode == "prefill":
            self.vision.inject(metadata, hidden)
        token_slots = token_slots_from_pages(positions, metadata.token_page_table)
        visible_lengths = torch.where(valid_mask, positions + 1, 0).to(torch.int32)
        prefill_end = (
            (metadata.starts[:1] + metadata.lengths[:1].to(torch.int64)).clamp_min(0)
            if self.mode == "prefill"
            else None
        )

        capture = self.context_capture.begin(metadata) if self.context_capture is not None else None
        taps = () if self.context_capture is None else self.weights.config.draft.target_layers


        num_swa_layers = int(getattr(self.layout, "num_swa_layers", 0))
        cand_slots: torch.Tensor | None = None
        cand_slab: torch.Tensor | None = None
        if num_swa_layers > 0:
            cand_slots = torch.where(
                valid_mask,
                torch.arange(positions.shape[0], device=positions.device, dtype=torch.int32),
                -1,
            )
            if self.mode == "verify":
                cand_slab = torch.zeros(
                    (num_swa_layers, positions.shape[0], GLM_NSA_RECORD_BYTES),
                    dtype=torch.uint8,
                    device=positions.device,
                )

        cycle0_anchors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        deferred_swa: list[tuple[int, torch.Tensor]] = []
        slab_matches = 0
        c_prev: torch.Tensor | None = None
        beta_prev: torch.Tensor | None = None
        selection: tuple[torch.Tensor, torch.Tensor] | None = None

        final_region_idx = len(self.layout.region_boundaries) - 1  # region 2 (before slot 82)
        tap_82_slot = self.layout.region_boundaries[final_region_idx] - 1  # virtual slot 81 (1-based 82)

        for slot, layer in enumerate(self.layers):
            region = self.layout.region_index_before_slot(slot)
            if region is not None:
                if region < len(self.loop_damp_gates):
                    gw, gb = self.loop_damp_gates[region]
                else:
                    gw, gb = None, None
                hidden, c_prev, beta_prev = enter_region_fused(
                    hidden,
                    c_prev,
                    beta_prev,
                    gw,
                    gb,
                    eps=self.damp_eps,
                )
                if (
                    self.tap_82_post_damp
                    and capture is not None
                    and region == final_region_idx
                    and tap_82_slot in taps
                ):
                    column = taps.index(tap_82_slot) * hidden.shape[-1]
                    self.context_capture(capture, hidden, column)

            if layer.is_later_cycle:
                anchor_slot = self.layout.slot_anchor_slot(slot)
                layer_shared_sel = cycle0_anchors[anchor_slot]
            else:
                layer_shared_sel = selection

            layer_cand_slots = cand_slots if layer.is_later_cycle else None
            layer_cand_records = (
                cand_slab[layer.loop_idx]
                if (cand_slab is not None and layer.is_later_cycle and layer.loop_idx is not None)
                else None
            )
            layer_swa_kw: dict[str, torch.Tensor] = {}
            if layer_cand_slots is not None:
                layer_swa_kw["cand_slots"] = layer_cand_slots
            if layer_cand_records is not None:
                layer_swa_kw["cand_records"] = layer_cand_records

            hidden, out_selection, swa_rec = layer(
                hidden,
                positions,
                token_slots,
                metadata.token_page_table,
                visible_lengths,
                metadata=metadata,
                shared_selection=layer_shared_sel,
                prefill_end=prefill_end,
                valid_mask=valid_mask,
                **layer_swa_kw,
            )
            if not layer.is_later_cycle:
                selection = out_selection
                if slot in self.cycle0_anchor_set:
                    cycle0_anchors[slot] = out_selection
            if swa_rec is not None:
                deferred_swa.append(swa_rec)
                if (
                    layer_cand_records is not None
                    and swa_rec[0] == layer.loop_idx
                    and swa_rec[1] is layer_cand_records
                ):
                    slab_matches += 1

            if capture is not None and slot in taps:
                if not (self.tap_82_post_damp and slot == tap_82_slot):
                    column = taps.index(slot) * hidden.shape[-1]
                    self.context_capture(capture, hidden, column)

        if deferred_swa:
            if (
                cand_slab is not None
                and slab_matches == num_swa_layers
                and len(deferred_swa) == num_swa_layers
                and all(int(idx) == i for i, (idx, _) in enumerate(deferred_swa))
            ):
                records = _DeferredSwaRecords(deferred_swa, stacked=cand_slab)
            else:
                records = tuple(deferred_swa)
        else:
            records = None

        if not self.sample and self.scoring_fn is None:
            return None, None, (capture[0] if capture is not None else selection), records

        normed_all = torch.empty_like(hidden)
        _rms_norm_bf16(hidden, self.norm_w, normed_all, self.eps)

        if self.feedback is not None:
            self.feedback.copy_(normed_all)
        if self.scoring_fn is not None:
            self.scoring_fn(normed_all)
        if not self.sample:
            return None, None, (capture[0] if capture is not None else selection), records

        sampled_hidden = normed_all.index_select(0, metadata.sample_indices)
        logits = self.head(sampled_hidden)
        if capture is not None:
            return sampled_hidden, logits, capture[0], records
        return sampled_hidden, logits, selection, (records if records is not None else normed_all)
