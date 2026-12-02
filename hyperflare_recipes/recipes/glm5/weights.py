# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-MoE-DSA 3-tier Kuiper weight loader (GB300 SM103 + RTX SM120 + Grace LPDDR5X C2C)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.three_tier_moe import (
    KuiperDynamicTier,
    LayerTierPlacement,
    ModelTierPlacement,
    build_grace_cute_w4a16_experts,
    build_grace_trtllm_nvfp4_experts,
    build_grace_trtllm_nvfp4_experts_from_parts,
    build_sparse_host_row_mapping,
    dequantize_nvfp4_matrix_cpu,
    prepare_transient_trtllm_nvfp4_experts,
    quantize_bf16_expert_2d,
)
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import Glm5Config, resolve_glm5_quantization

if TYPE_CHECKING:
    from hyperflare_recipes.components.three_tier_moe import GraceTier3Experts


@weight_container((
    "router",
    "correction_bias",
    "shared",
    "tier1_hbm",
    "tier3_grace",
    "dynamic_tier",
))
@dataclass(frozen=True, eq=False)
class ThreeTierMoEWeights:
    """Rank-0 MoE layer weights spanning Tier 1 (GB300 HBM), Tier 2 (RTX peer), and Tier 3 (Grace C2C)."""

    router: torch.Tensor
    correction_bias: torch.Tensor
    shared: MLPWeights
    shared_intermediate_size: int
    tier1_hbm: object | None
    tier3_grace: GraceTier3Experts | None
    has_tier2_rtx: bool
    tier_maps: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    placement: LayerTierPlacement
    dynamic_tier: KuiperDynamicTier | None = None


@weight_container(("attention", "mlp", "residual"))
@dataclass(frozen=True, eq=False)
class Glm5LayerWeights:
    attention: dict[str, object]
    mlp: MLPWeights | ThreeTierMoEWeights
    residual: dict[str, torch.Tensor]


@weight_container(("attention", "mlp", "tensors"))
@dataclass(frozen=True, eq=False)
class Glm5MTPWeights:
    attention: dict[str, object]
    mlp: ThreeTierMoEWeights
    tensors: dict[str, torch.Tensor]
    has_indexer_weights: bool


@dataclass(frozen=True, eq=False)
class Rank0ModelWeights:
    """Complete primary-rank (SM103 GB300 + Grace C2C) model weights."""

    config: Glm5Config
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[Glm5LayerWeights, ...]
    mtp: Glm5MTPWeights | None
    placement: ModelTierPlacement
    allocated_bytes: int
    draft: object | None = None


@weight_container(("experts",))
@dataclass(frozen=True, eq=False)
class PeerLayerWeights:
    layer_idx: int
    experts: object


@dataclass(frozen=True, eq=False)
class Rank1PeerWeights:
    """Auxiliary peer-rank (SM120 RTX PRO 6000) Tier-2 cold MoE expert weights."""

    config: Glm5Config
    layers: tuple[PeerLayerWeights, ...]
    mtp: PeerLayerWeights | None
    placement: ModelTierPlacement
    allocated_bytes: int
    draft: None = None


def quantize_mtp_layer_experts_2d_cpu(
    raw_experts: dict[str, torch.Tensor],
    *,
    layer_idx: int = 78,
    num_experts: int = 256,
    hidden_size: int = 6144,
    intermediate_size: int = 2048,
) -> dict[str, torch.Tensor]:
    """Standalone CPU 2D BF16 -> NVFP4 converter for ``model.layers.{layer_idx}.mlp.experts.{0..E-1}``.

    Produces ModelOpt-compatible per-expert tensors where ``gate_proj.weight_scale_2 == up_proj.weight_scale_2``
    holds identically for every expert. Used directly by offline CPU unit tests and reference checks.
    """
    out: dict[str, torch.Tensor] = {}
    base = f"model.layers.{layer_idx}.mlp.experts"
    for e in range(num_experts):
        prefix = f"{base}.{e}"
        up_bf16 = raw_experts[f"{prefix}.up_proj.weight"]
        gate_bf16 = raw_experts[f"{prefix}.gate_proj.weight"]
        down_bf16 = raw_experts[f"{prefix}.down_proj.weight"]
        if (
            up_bf16.shape != (intermediate_size, hidden_size)
            or gate_bf16.shape != (intermediate_size, hidden_size)
            or down_bf16.shape != (hidden_size, intermediate_size)
        ):
            raise ValueError(f"{prefix}: unexpected 2D BF16 expert tensor geometry")
        w13, s13, w2, s2, g13, g2 = quantize_bf16_expert_2d(
            up_bf16.cpu(),
            gate_bf16.cpu(),
            down_bf16.cpu(),
        )
        g13_t = torch.tensor(g13, dtype=torch.float32)
        g2_t = torch.tensor(g2, dtype=torch.float32)
        out[f"{prefix}.up_proj.weight"] = w13[:intermediate_size].contiguous()
        out[f"{prefix}.up_proj.weight_scale"] = s13[:intermediate_size].contiguous()
        out[f"{prefix}.up_proj.weight_scale_2"] = g13_t.clone()
        out[f"{prefix}.gate_proj.weight"] = w13[intermediate_size:].contiguous()
        out[f"{prefix}.gate_proj.weight_scale"] = s13[intermediate_size:].contiguous()
        out[f"{prefix}.gate_proj.weight_scale_2"] = g13_t.clone()
        out[f"{prefix}.down_proj.weight"] = w2.contiguous()
        out[f"{prefix}.down_proj.weight_scale"] = s2.contiguous()
        out[f"{prefix}.down_proj.weight_scale_2"] = g2_t
    return out


def _dequantize_nvfp4_linear_gpu(
    packed_u8: torch.Tensor,
    scales_e4m3: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Dequantize a 2D packed NVFP4 matrix ``[R, C//2]`` + ``[R, C//16]`` on GPU to BF16 ``[R, C]``."""
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed_u8.device,
    )
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(rows, cols // 16, 16)
    w_s2 = weight_scale_2.to(device=packed_u8.device, dtype=torch.float32).reshape(())
    out = (vals * (scales_e4m3.to(torch.float32)[:, :, None] * w_s2)).reshape(rows, cols).to(torch.bfloat16)
    return out.contiguous()


class Glm5WeightLoader(DirectWeightLoader):
    """Checkpoint loader supporting single-format ModelOpt NVFP4 + 3-tier expert placement."""

    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device: torch.device | str,
        *,
        config: Glm5Config,
        placement: ModelTierPlacement,
        rank: int,
        mtp: bool,
        index_share_for_mtp_iteration: bool,
        online_mxfp8: bool = False,
        grace_preformatted_trtllm: bool = False,
        host_allocator=None,
        progress=None,
    ):
        self.model_config = config
        self.placement = placement
        self.rank = int(rank)
        self.mtp = bool(mtp)
        self.index_share_mtp = bool(index_share_for_mtp_iteration)
        self.online_mxfp8 = bool(online_mxfp8)
        self.grace_preformatted_trtllm = bool(grace_preformatted_trtllm)
        self.host_allocator = host_allocator
        super().__init__(
            manifest,
            device,
            progress=progress if rank == 0 else None,
            progress_label="Load primary weights" if rank == 0 else "Load peer Tier-2 weights",
        )

    def _load_target_linear(self, prefix: str, *, allow_mxfp8: bool = True):
        """Load a linear projection, optionally quantizing BF16 -> SM103 MXFP8 on load."""
        convert = bool(allow_mxfp8 and self.online_mxfp8 and self.linear_format(prefix) == "bfloat16")
        weight = self.load_linear(prefix, temporary=convert)
        if convert and isinstance(weight, torch.Tensor):
            self._session.flush()
            mx = quantize_bf16_linear_as_mxfp8(weight)
            del weight
            return mx
        return weight

    def _load_target_linear_group(self, prefixes: tuple[str, ...], *, allow_mxfp8: bool = True):
        """Load a fused linear group (e.g. gate_proj + up_proj), optionally quantizing BF16 -> MXFP8."""
        convert = bool(allow_mxfp8 and self.online_mxfp8 and self.linear_format(prefixes[0]) == "bfloat16")
        weight = self.load_linear_group(prefixes, temporary=convert)
        if convert and isinstance(weight, torch.Tensor):
            self._session.flush()
            mx = quantize_bf16_linear_as_mxfp8(weight)
            del weight
            return mx
        return weight

    def load_embedding(self, name: str = "model.embed_tokens.weight") -> torch.Tensor:
        """Load token embeddings into Grace MappedHost when available to reclaim ~1.77 GiB HBM."""
        if self.host_allocator is None:
            return self.load_tensor(name)
        temp = self.load_tensor(name, temporary=True)
        self._session.flush()
        region = self.host_allocator(name, tuple(temp.shape), temp.dtype, shared=False)
        emb = region.device_view
        emb.copy_(temp)
        torch.cuda.synchronize(self.device)
        del temp
        record_numeric_tensor(emb)
        return emb

    @cached_property
    def quantization(self):
        raw_cfg = json.loads((self.manifest.metadata_path / "config.json").read_text())
        return resolve_glm5_quantization(raw_cfg, tensor_names=self.manifest.tensors.keys())

    def _selected_names(self) -> set[str]:
        all_names = super()._selected_names()
        mtp_prefix = f"model.layers.{self.model_config.mtp_layer_index}."
        if self.rank == 1:
            # Rank 1 loads ONLY its assigned Tier-2 routed experts!
            wanted_prefixes: list[str] = []
            active_layers = list(self.model_config.target_moe_layers)
            if self.mtp:
                active_layers.append(self.model_config.mtp_layer_index)
            for layer_idx in active_layers:
                for exp_id in self.placement.for_layer(layer_idx).tier2_rtx:
                    wanted_prefixes.append(f"model.layers.{layer_idx}.mlp.experts.{exp_id}.")
            tup = tuple(wanted_prefixes)
            return {n for n in all_names if n.startswith(tup)} if tup else set()

        # Rank 0 loads everything except Rank 1's Tier-2 experts (and skips L=78 when mtp=False).
        excluded_prefixes: list[str] = []
        active_layers = list(self.model_config.target_moe_layers)
        if self.mtp:
            active_layers.append(self.model_config.mtp_layer_index)
        for layer_idx in active_layers:
            for exp_id in self.placement.for_layer(layer_idx).tier2_rtx:
                excluded_prefixes.append(f"model.layers.{layer_idx}.mlp.experts.{exp_id}.")
        excl_tup = tuple(excluded_prefixes)
        selected: set[str] = set()
        for name in all_names:
            if not self.mtp and name.startswith(mtp_prefix):
                continue
            if self.mtp and self.index_share_mtp and name.startswith(mtp_prefix + "self_attn.indexer."):
                continue
            if excl_tup and name.startswith(excl_tup):
                continue
            if name.startswith(("model.", "lm_head.")):
                selected.add(name)
        return selected

    def _load_kv_b_proj_bf16(self, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Load ``kv_b_proj`` into persistent BF16 ``(absorb [64, 192, 512], expand [64, 256, 512])``."""
        fmt = self.linear_format(prefix)
        heads = self.model_config.num_attention_heads
        nope = self.model_config.qk_nope_head_dim
        v_dim = self.model_config.v_head_dim
        lora = self.model_config.kv_lora_rank
        expected_rows = heads * (nope + v_dim)

        if fmt == "bfloat16":
            full = self.load_tensor(f"{prefix}.weight", temporary=True)
        elif fmt == "nvfp4":
            src_w = self._sources[f"{prefix}.weight"]
            src_s = self._sources[f"{prefix}.weight_scale"]
            src_g = self._sources[f"{prefix}.weight_scale_2"]
            w_gpu = torch.empty(src_w.shape, dtype=torch.uint8, device=self.device)
            s_gpu = torch.empty(src_s.shape, dtype=torch.float8_e4m3fn, device=self.device)
            g_gpu = torch.empty(src_g.shape, dtype=torch.float32, device=self.device)
            self._copy(w_gpu, src_w, numeric=False)
            self._copy(s_gpu, src_s, numeric=False)
            self._copy(g_gpu, src_g, numeric=False)
            self._session.flush()
            full = _dequantize_nvfp4_linear_gpu(w_gpu, s_gpu, g_gpu)
            del w_gpu, s_gpu, g_gpu
        elif fmt == "block_fp8":
            blk = self.load_linear(prefix, temporary=True)
            vals = blk.values.to(torch.float32).view(expected_rows // 128, 128, lora // 128, 128)
            sc = blk.scales.to(torch.float32)[:, None, :, None]
            full = (vals * sc).reshape(expected_rows, lora).to(torch.bfloat16)
        else:
            raise ValueError(f"{prefix}: unsupported kv_b_proj storage format {fmt!r}")

        if full.shape != (expected_rows, lora):
            raise ValueError(f"{prefix}: expected ({expected_rows}, {lora}), got {tuple(full.shape)}")
        reshaped = full.view(heads, nope + v_dim, lora)
        absorb = persistent_copy(reshaped[:, :nope, :].contiguous())
        expand = persistent_copy(reshaped[:, nope:, :].contiguous())
        record_numeric_tensor(absorb)
        record_numeric_tensor(expand)
        del full
        return absorb, expand

    def load_attention(self, layer_idx: int, *, is_mtp: bool = False) -> tuple[dict[str, object], bool]:
        prefix = f"model.layers.{layer_idx}.self_attn"
        use_mx = not is_mtp
        result: dict[str, object] = {
            "q_a_proj": self._load_target_linear(f"{prefix}.q_a_proj", allow_mxfp8=use_mx),
            "q_a_layernorm.weight": self.load_tensor(f"{prefix}.q_a_layernorm.weight"),
            "q_b_proj": self._load_target_linear(f"{prefix}.q_b_proj", allow_mxfp8=use_mx),
            "kv_a_proj_with_mqa": self._load_target_linear(f"{prefix}.kv_a_proj_with_mqa", allow_mxfp8=use_mx),
            "kv_a_layernorm.weight": self.load_tensor(f"{prefix}.kv_a_layernorm.weight"),
        }
        absorb, expand = self._load_kv_b_proj_bf16(f"{prefix}.kv_b_proj")
        result["kv_b_absorb"] = absorb
        result["kv_b_expand"] = expand
        result["o_proj"] = self._load_target_linear(f"{prefix}.o_proj", allow_mxfp8=use_mx)

        schedule = self.model_config.schedule_for(
            mtp=self.mtp,
            index_share_for_mtp_iteration=self.index_share_mtp,
        )
        need_indexer = (
            (schedule.mtp_type == "full")
            if is_mtp
            else (schedule.target_types[layer_idx] == "full")
        )
        has_indexer = f"{prefix}.indexer.wq_b.weight" in self._sources
        if need_indexer:
            if not has_indexer:
                raise ValueError(f"{prefix}.indexer: missing weights required for 'full' DSA indexer layer")
            result["indexer.wq_b"] = self.load_linear(f"{prefix}.indexer.wq_b")
            result["indexer.wk"] = self.load_linear(f"{prefix}.indexer.wk")
            result["indexer.weights_proj"] = self.load_linear(f"{prefix}.indexer.weights_proj")
            result["indexer.k_norm.weight"] = self.load_tensor(f"{prefix}.indexer.k_norm.weight")
            result["indexer.k_norm.bias"] = self.load_tensor(f"{prefix}.indexer.k_norm.bias")
        return result, (need_indexer and has_indexer)

    def _read_raw_nvfp4_subset(
        self,
        layer_idx: int,
        expert_ids: tuple[int, ...],
        *,
        persistent_weights: bool,
        pad_slots: int = 0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        bool,
    ]:
        """Load or on-the-fly quantize ``expert_ids`` into row-major NVFP4 tensors on ``self.device``.

        Returns ``(w13, s13, w2, s2, scale_vectors_or_none_if_bf16, from_bf16)`` where:
          * when checkpoint experts are NVFP4, ``gate_proj.weight_scale_2 == up_proj.weight_scale_2``
            is validated and ``scale_vectors`` uses ``shared_input_scale=True`` (single conservative
            layer-shared ``a1`` across the subset).
          * when checkpoint experts are 2D BF16 (e.g. ``model.layers.78.mlp.experts.*``), each expert
            is quantized on-the-fly with ``quantize_bf16_expert_2d`` and ``from_bf16=True``.
          * ``pad_slots > 0`` allocates ``pad_slots`` extra zero-initialized trailing HBM slots
            (for Stage 2 dynamic mover spare slots) without an extra copy.
        """
        count = len(expert_ids)
        total_slots = count + int(pad_slots)
        hidden = self.model_config.hidden_size
        inter = self.model_config.moe_intermediate_size
        prefixes = tuple(f"model.layers.{layer_idx}.mlp.experts.{i}" for i in expert_ids)
        first_w = self._sources[f"{prefixes[0]}.up_proj.weight"]

        alloc_w = persistent_empty if persistent_weights else torch.empty
        w13 = alloc_w((total_slots, 2 * inter, hidden // 2), dtype=torch.uint8, device=self.device)
        w2 = alloc_w((total_slots, hidden, inter // 2), dtype=torch.uint8, device=self.device)
        s13 = torch.empty((total_slots, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn, device=self.device)
        s2 = torch.empty((total_slots, hidden, inter // 16), dtype=torch.float8_e4m3fn, device=self.device)
        if pad_slots > 0:
            w13[count:].zero_()
            w2[count:].zero_()
            s13[count:].zero_()
            s2[count:].zero_()

        if first_w.dtype == torch.bfloat16:
            up_stage = torch.empty((inter, hidden), dtype=torch.bfloat16, device=self.device)
            gate_stage = torch.empty((inter, hidden), dtype=torch.bfloat16, device=self.device)
            down_stage = torch.empty((hidden, inter), dtype=torch.bfloat16, device=self.device)
            g13_list: list[float] = []
            g2_list: list[float] = []
            stream = torch.cuda.current_stream(self.device)
            stream.synchronize()
            for idx, prefix in enumerate(prefixes):
                self._copy(up_stage, self._sources[f"{prefix}.up_proj.weight"], numeric=False)
                self._copy(gate_stage, self._sources[f"{prefix}.gate_proj.weight"], numeric=False)
                self._copy(down_stage, self._sources[f"{prefix}.down_proj.weight"], numeric=False)
                self._session.flush()
                ew13, es13, ew2, es2, eg13, eg2 = quantize_bf16_expert_2d(up_stage, gate_stage, down_stage)
                w13[idx].copy_(ew13)
                s13[idx].copy_(es13)
                w2[idx].copy_(ew2)
                s2[idx].copy_(es2)
                g13_list.append(eg13)
                g2_list.append(eg2)
                stream.synchronize()
            del up_stage, gate_stage, down_stage
            if persistent_weights:
                record_numeric_tensor(w13)
                record_numeric_tensor(w2)
            ones = torch.ones((count,), dtype=torch.float32)
            vecs = (
                torch.tensor(g13_list, dtype=torch.float32),
                torch.tensor(g2_list, dtype=torch.float32),
                ones,
                ones.clone(),
            )
            return w13, s13, w2, s2, vecs, True

        has_csf = any(
            f"{prefixes[0]}.up_proj.weight_scale.{sfx}" in self._sources
            for sfx in ("nvfp4_csf_fixed", "csf32_bases")
        )
        w13_g: list[float] = []
        w2_g: list[float] = []
        in1_raw: list[float] = []
        in2_raw: list[float] = []

        for idx, prefix in enumerate(prefixes):
            for proj, dst_w, dst_s, expected_shape in (
                ("up_proj", w13[idx, :inter], s13[idx, :inter], (inter, hidden // 2)),
                ("gate_proj", w13[idx, inter:], s13[idx, inter:], (inter, hidden // 2)),
                ("down_proj", w2[idx], s2[idx], (hidden, inter // 2)),
            ):
                src_w = self._sources[f"{prefix}.{proj}.weight"]
                if src_w.dtype != torch.uint8 or src_w.shape != expected_shape:
                    raise ValueError(f"{prefix}.{proj}.weight: expected uint8 {expected_shape}, got {src_w.dtype} {tuple(src_w.shape)}")
                self._copy(dst_w, src_w, numeric=persistent_weights)
                if not has_csf:
                    src_s = self._sources[f"{prefix}.{proj}.weight_scale"]
                    expected_s = (expected_shape[0], expected_shape[1] // 8)
                    if src_s.dtype != torch.float8_e4m3fn or src_s.shape != expected_s:
                        raise ValueError(f"{prefix}.{proj}.weight_scale: expected E4M3 {expected_s}")
                    self._copy(dst_s, src_s, numeric=False)

            scalars: dict[tuple[str, str], float] = {}
            for proj in ("up_proj", "gate_proj", "down_proj"):
                for sfx in ("weight_scale_2", "input_scale"):
                    sname = f"{prefix}.{proj}.{sfx}"
                    if sname not in self._sources:
                        if sfx == "input_scale":
                            scalars[proj, sfx] = 1.0
                            continue
                        raise KeyError(sname)
                    val = self._sources[sname]
                    if val.dtype != torch.float32 or val.numel() != 1 or not bool((torch.isfinite(val) & (val > 0)).all()):
                        raise ValueError(f"{sname}: expected positive finite FP32 scalar")
                    scalars[proj, sfx] = float(val.item())
            if scalars["gate_proj", "weight_scale_2"] != scalars["up_proj", "weight_scale_2"]:
                raise ValueError(
                    f"{prefix}: gate_proj.weight_scale_2 ({scalars['gate_proj', 'weight_scale_2']}) "
                    f"!= up_proj.weight_scale_2 ({scalars['up_proj', 'weight_scale_2']})"
                )
            w13_g.append(scalars["up_proj", "weight_scale_2"])
            w2_g.append(scalars["down_proj", "weight_scale_2"])
            in1_raw.append(max(scalars["gate_proj", "input_scale"], scalars["up_proj", "input_scale"]))
            in2_raw.append(scalars["down_proj", "input_scale"])

        if has_csf:
            from b12x._lib.quant._csf_prepare import expand_source_scales, validate_source

            csf13 = self._queue_csf_sources(
                [f"{p}.{proj}.weight_scale" for p in prefixes for proj in ("up_proj", "gate_proj")],
                rows=inter,
                columns=hidden // 16,
                join=2,
                temporary=True,
            )
            csf2 = self._queue_csf_sources(
                [f"{p}.down_proj.weight_scale" for p in prefixes],
                rows=hidden,
                columns=inter // 16,
                temporary=True,
            )
            self._session.flush()
            for csf_src, dst in ((csf13, s13[:count].view(torch.uint8)), (csf2, s2[:count].view(torch.uint8))):
                validate_source(csf_src)
                expand_source_scales(csf_src, dst, swizzled=False)
        else:
            self._session.flush()

        # Enforce shared_input_scale=True across the subset via conservative max input_scale.
        shared_in1 = max(in1_raw)
        a1 = torch.full((count,), 1.0 / shared_in1, dtype=torch.float32)
        a2 = torch.tensor(in2_raw, dtype=torch.float32).reciprocal()
        vecs = (
            torch.tensor(w13_g, dtype=torch.float32),
            torch.tensor(w2_g, dtype=torch.float32),
            a1,
            a2,
        )
        return w13, s13, w2, s2, vecs, False

    def load_rank0_mlp(self, layer_idx: int, *, is_mtp: bool = False) -> MLPWeights | ThreeTierMoEWeights:
        prefix = f"model.layers.{layer_idx}.mlp"
        use_mx = not is_mtp
        if not is_mtp and self.model_config.mlp_layer_types[layer_idx] == "dense":
            gate_up = self._load_target_linear_group((f"{prefix}.gate_proj", f"{prefix}.up_proj"), allow_mxfp8=use_mx)
            down = self._load_target_linear(f"{prefix}.down_proj", allow_mxfp8=use_mx)
            return MLPWeights(gate_up, down)

        from hyperflare_recipes.components.moe_sm103 import (
            prepare_cute_w4a16_experts,
            prepare_trtllm_nvfp4_experts,
        )

        layer_place = self.placement.for_layer(layer_idx)
        shared_prefix = f"{prefix}.shared_experts"
        shared_inter = self.model_config.moe_intermediate_size * self.model_config.n_shared_experts
        shared = MLPWeights(
            self._load_target_linear_group((f"{shared_prefix}.gate_proj", f"{shared_prefix}.up_proj"), allow_mxfp8=use_mx),
            self._load_target_linear(f"{shared_prefix}.down_proj", allow_mxfp8=use_mx),
        )
        router = self.load_tensor(f"{prefix}.gate.weight", dtype=torch.bfloat16)
        bias = self.load_tensor(f"{prefix}.gate.e_score_correction_bias", dtype=torch.float32)

        tier1_hbm = None
        tier3_grace = None
        dynamic_tier = None
        dm = self.placement.dynamic_mover
        use_dynamic = (not is_mtp) and dm.enabled and bool(layer_place.tier1_hbm) and bool(layer_place.tier3_grace)

        if use_dynamic:
            t1_all = layer_place.tier1_hbm
            t3_cold = layer_place.tier3_grace
            num_t1 = len(t1_all)
            spare_slots = dm.spare_slots
            sparse = build_sparse_host_row_mapping(
                layer_place,
                movable_slots=dm.movable_slots,
                spare_slots=spare_slots,
            )
            num_pinned = sparse.pinned_count
            num_movable = sparse.movable_count
            num_host = sparse.num_host_experts
            num_r0 = sparse.num_r0_experts
            num_hbm_slots = sparse.num_hbm_slots

            w13_t1, s13_t1, w2_t1, s2_t1, vecs_t1, from_bf16_t1 = self._read_raw_nvfp4_subset(
                layer_idx,
                t1_all,
                persistent_weights=True,
                pad_slots=spare_slots,
            )
            w13_c, s13_c, w2_c, s2_c, vecs_c, from_bf16_c = self._read_raw_nvfp4_subset(
                layer_idx,
                t3_cold,
                persistent_weights=False,
            )
            if from_bf16_t1 or from_bf16_c:
                raise ValueError(f"layer {layer_idx}: dynamic_mover requires calibrated NVFP4 target MoE experts")

            # Single layer-wide conservative shared a1 across all Rank-0 experts (pinned + movable + cold)
            # so any promoted Grace expert matches HBM TrtllmNvfp4Experts.input_global_scale identically.
            a1_layer = min(float(vecs_t1[2].min().item()), float(vecs_c[2].min().item()))
            shared_a1_scalar = torch.tensor([a1_layer], dtype=torch.float32)

            spare_ones = torch.ones((spare_slots,), dtype=torch.float32)
            t1_vecs_padded = (
                torch.cat((vecs_t1[0], spare_ones), dim=0),
                torch.cat((vecs_t1[1], spare_ones), dim=0),
                torch.full((num_hbm_slots,), a1_layer, dtype=torch.float32),
                torch.cat((vecs_t1[3], spare_ones), dim=0),
            )

            if self.grace_preformatted_trtllm:
                # TP1 Parallax: store Grace backing directly in TrtllmNvfp4Experts (MajorK + F8_128x4)
                # ONLY for sparse [pinned_count:] movable + cold rows (never pinned rows!).
                tier1_hbm = prepare_trtllm_nvfp4_experts(
                    w13_t1,
                    s13_t1.view(torch.uint8),
                    w2_t1,
                    s2_t1.view(torch.uint8),
                    t1_vecs_padded,
                )
                del s13_t1, s2_t1
                cold_vecs = (
                    vecs_c[0],
                    vecs_c[1],
                    torch.full((len(t3_cold),), a1_layer, dtype=torch.float32),
                    vecs_c[3],
                )
                cold_trtllm = prepare_transient_trtllm_nvfp4_experts(
                    w13_c,
                    s13_c.view(torch.uint8),
                    w2_c,
                    s2_c.view(torch.uint8),
                    cold_vecs,
                )
                del w13_c, s13_c, w2_c, s2_c
                tier3_grace = build_grace_trtllm_nvfp4_experts_from_parts(
                    movable_trtllm=tier1_hbm,
                    movable_slice=slice(num_pinned, num_t1),
                    cold_trtllm=cold_trtllm,
                    host_allocator=self.host_allocator,
                    layer_name=f"layer{layer_idx}",
                    device=torch.device(self.device),
                )
                del cold_trtllm
            else:
                # Legacy TP2: build single-copy Grace CuteW4A16Experts BEFORE in-place Trtllm permute!
                w13_host = torch.cat((w13_t1[num_pinned:num_t1], w13_c), dim=0).contiguous()
                s13_host = torch.cat((s13_t1[num_pinned:num_t1], s13_c), dim=0).contiguous()
                w2_host = torch.cat((w2_t1[num_pinned:num_t1], w2_c), dim=0).contiguous()
                s2_host = torch.cat((s2_t1[num_pinned:num_t1], s2_c), dim=0).contiguous()
                del w13_c, s13_c, w2_c, s2_c
                host_vecs = (
                    torch.cat((vecs_t1[0][num_pinned:], vecs_c[0]), dim=0),
                    torch.cat((vecs_t1[1][num_pinned:], vecs_c[1]), dim=0),
                    torch.full((num_host,), a1_layer, dtype=torch.float32),
                    torch.cat((vecs_t1[3][num_pinned:], vecs_c[3]), dim=0),
                )
                tier3_grace = build_grace_cute_w4a16_experts(
                    w13_host,
                    s13_host.view(torch.uint8),
                    w2_host,
                    s2_host.view(torch.uint8),
                    host_vecs,
                    host_allocator=self.host_allocator,
                    layer_name=f"layer{layer_idx}",
                    device=torch.device(self.device),
                    shared_a1=shared_a1_scalar,
                )
                del w13_host, s13_host, w2_host, s2_host
                tier1_hbm = prepare_trtllm_nvfp4_experts(
                    w13_t1,
                    s13_t1.view(torch.uint8),
                    w2_t1,
                    s2_t1.view(torch.uint8),
                    t1_vecs_padded,
                )
                del s13_t1, s2_t1

            if tier1_hbm.input_global_scale.numel() != 1:
                raise RuntimeError(f"layer {layer_idx}: expected shared_input_scale=True (numel==1)")
            for t in (
                tier1_hbm.w13,
                tier1_hbm.w13_scale,
                tier1_hbm.w2,
                tier1_hbm.w2_scale,
                tier1_hbm.input_global_scale,
                tier1_hbm.output1_scale,
                tier1_hbm.output1_gate_scale,
                tier1_hbm.output2_scale,
                tier1_hbm.gate_alpha,
            ):
                record_numeric_tensor(t)

            g2r0_cpu = torch.tensor(sparse.global_to_r0, dtype=torch.int32)
            live_cpu = torch.tensor(sparse.live_slot_map, dtype=torch.int32)
            owner_cpu = torch.tensor(sparse.slot_owner, dtype=torch.int32)

            global_to_r0_map = persistent_copy(g2r0_cpu.to(self.device))
            live_slot_map = persistent_copy(live_cpu.to(self.device))
            slot_owner = persistent_copy(owner_cpu.to(self.device))
            layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=self.device)
            host_scalars = persistent_copy(
                torch.stack(
                    (
                        tier3_grace.trtllm_output1_scale,
                        tier3_grace.trtllm_output1_gate_scale,
                        tier3_grace.trtllm_output2_scale,
                        tier3_grace.trtllm_gate_alpha,
                    ),
                    dim=1,
                ).contiguous()
            )
            for t in (global_to_r0_map, live_slot_map, slot_owner, layer_epoch, host_scalars):
                record_numeric_tensor(t)

            if tier3_grace.grace_preformatted_trtllm and tier3_grace.trtllm is not None:
                host_planes = (
                    tier3_grace.trtllm.w13,
                    tier3_grace.trtllm.w13_scale,
                    tier3_grace.trtllm.w2,
                    tier3_grace.trtllm.w2_scale,
                )
            else:
                host_planes = (
                    tier3_grace.cute.w13,
                    tier3_grace.cute.scale_storage[0],
                    tier3_grace.cute.w2,
                    tier3_grace.cute.scale_storage[1],
                )
            plane_row_bytes = tuple(int(p.stride(0) * p.element_size()) for p in host_planes)
            dynamic_tier = KuiperDynamicTier(
                global_to_r0_map=global_to_r0_map,
                live_slot_map=live_slot_map,
                slot_owner=slot_owner,
                layer_epoch=layer_epoch,
                host_scalars=host_scalars,
                host_planes=host_planes,
                plane_row_bytes=plane_row_bytes,
                num_r0_experts=num_r0,
                num_hbm_slots=num_hbm_slots,
                num_host_experts=num_host,
                max_cold=sparse.max_cold,
                max_predict_rows=dm.max_predict_rows,
                grace_preformatted_trtllm=tier3_grace.grace_preformatted_trtllm,
                pinned_count=num_pinned,
                movable_count=num_movable,
                r0_to_host_row=sparse.r0_to_host_row,
                host_row_to_r0=sparse.host_row_to_r0,
            )
        else:
            if layer_place.tier1_hbm:
                w13, s13, w2, s2, vecs, from_bf16 = self._read_raw_nvfp4_subset(
                    layer_idx,
                    layer_place.tier1_hbm,
                    persistent_weights=True,
                )
                if from_bf16:
                    # L=78 MTP uncalibrated BF16 experts execute at M <= 64 (draft proposals) via W4A16.
                    tier1_hbm = prepare_cute_w4a16_experts(
                        w13, s13.view(torch.uint8), w2, s2.view(torch.uint8), vecs[0], vecs[1]
                    )
                    for t in (
                        tier1_hbm.w13,
                        tier1_hbm.w2,
                        *tier1_hbm.scale_storage,
                        tier1_hbm.w13_alpha,
                        tier1_hbm.w2_alpha,
                    ):
                        record_numeric_tensor(t)
                else:
                    tier1_hbm = prepare_trtllm_nvfp4_experts(w13, s13.view(torch.uint8), w2, s2.view(torch.uint8), vecs)
                    if tier1_hbm.input_global_scale.numel() != 1:
                        raise RuntimeError(f"layer {layer_idx}: expected shared_input_scale=True (numel==1)")
                    for t in (
                        tier1_hbm.w13,
                        tier1_hbm.w13_scale,
                        tier1_hbm.w2,
                        tier1_hbm.w2_scale,
                        tier1_hbm.input_global_scale,
                        tier1_hbm.output1_scale,
                        tier1_hbm.output1_gate_scale,
                        tier1_hbm.output2_scale,
                        tier1_hbm.gate_alpha,
                    ):
                        record_numeric_tensor(t)
                del s13, s2

            if layer_place.tier3_grace:
                w13, s13, w2, s2, vecs, from_bf16_t3 = self._read_raw_nvfp4_subset(
                    layer_idx,
                    layer_place.tier3_grace,
                    persistent_weights=False,
                )
                if self.grace_preformatted_trtllm and not from_bf16_t3:
                    shared_a1_t3 = (
                        tier1_hbm.input_global_scale.cpu()
                        if (tier1_hbm is not None and hasattr(tier1_hbm, "input_global_scale"))
                        else None
                    )
                    tier3_grace = build_grace_trtllm_nvfp4_experts(
                        w13,
                        s13.view(torch.uint8),
                        w2,
                        s2.view(torch.uint8),
                        vecs,
                        host_allocator=self.host_allocator,
                        layer_name=f"layer{layer_idx}",
                        device=torch.device(self.device),
                        shared_a1=shared_a1_t3,
                    )
                else:
                    tier3_grace = build_grace_cute_w4a16_experts(
                        w13,
                        s13.view(torch.uint8),
                        w2,
                        s2.view(torch.uint8),
                        vecs,
                        host_allocator=self.host_allocator,
                        layer_name=f"layer{layer_idx}",
                        device=torch.device(self.device),
                    )
                del w13, s13, w2, s2

        t1_map, t2_map, t3_map = layer_place.remap_tables(self.device)
        t1_map = persistent_copy(t1_map)
        t2_map = persistent_copy(t2_map)
        t3_map = persistent_copy(t3_map)
        return ThreeTierMoEWeights(
            router=router,
            correction_bias=bias,
            shared=shared,
            shared_intermediate_size=shared_inter,
            tier1_hbm=tier1_hbm,
            tier3_grace=tier3_grace,
            has_tier2_rtx=len(layer_place.tier2_rtx) > 0,
            tier_maps=(t1_map, t2_map, t3_map),
            placement=layer_place,
            dynamic_tier=dynamic_tier,
        )

    def load_rank0_residual(self, layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer_idx}"
        return {
            "input_layernorm.weight": self.load_tensor(f"{prefix}.input_layernorm.weight"),
            "post_attention_layernorm.weight": self.load_tensor(f"{prefix}.post_attention_layernorm.weight"),
        }

    def load_rank0_mtp(self) -> Glm5MTPWeights:
        idx = self.model_config.mtp_layer_index
        prefix = f"model.layers.{idx}"
        attn, has_idx = self.load_attention(idx, is_mtp=True)
        mlp = self.load_rank0_mlp(idx, is_mtp=True)
        if not isinstance(mlp, ThreeTierMoEWeights):
            raise TypeError("L=78 MTP layer must use ThreeTierMoEWeights")
        tensors = {
            name: self.load_tensor(f"{prefix}.{name}.weight")
            for name in ("enorm", "hnorm", "eh_proj", "input_layernorm", "post_attention_layernorm", "shared_head.norm")
        }
        return Glm5MTPWeights(attention=attn, mlp=mlp, tensors=tensors, has_indexer_weights=has_idx)

    def load_rank1_peer_layer(self, layer_idx: int) -> PeerLayerWeights:
        """Load Rank 1's Tier-2 cold experts into SM120 ``b12x`` NVFP4 format."""
        from b12x.quantization import swizzle_block_scale
        from b12x.moe import fused_moe as moe

        layer_place = self.placement.for_layer(layer_idx)
        if not layer_place.tier2_rtx:
            raise ValueError(f"layer {layer_idx}: Rank 1 requires non-empty tier2_rtx placement")

        w13, s13, w2, s2, vecs, from_bf16 = self._read_raw_nvfp4_subset(
            layer_idx,
            layer_place.tier2_rtx,
            persistent_weights=True,
        )
        count = len(layer_place.tier2_rtx)
        hidden = self.model_config.hidden_size
        inter = self.model_config.moe_intermediate_size
        # Calibrated target layers enable A16 decode + A4 prefill; uncalibrated BF16 MTP uses pure A16.
        enable_a4_prefill = not from_bf16
        plan = moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a16",
                nonlinearity="silu",
                io_dtype=torch.bfloat16,
                a4_prefill=enable_a4_prefill,
            ),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=inter),
        )
        scale_alloc = persistent_empty if plan.prepared_format.packing.value == "source_native" else None

        dev_scales = []
        for idx, vec in enumerate(vecs if enable_a4_prefill else vecs[:2]):
            keep = enable_a4_prefill and idx >= 2 or plan.prepared_format.packing.value == "source_native"
            dst = (persistent_empty if keep else torch.empty)(vec.shape, dtype=torch.float32, device=self.device)
            dst.copy_(vec)
            if keep:
                record_numeric_tensor(dst)
            dev_scales.append(dst)

        gains = {"w13_global_scales": dev_scales[0], "w2_global_scales": dev_scales[1]}
        if enable_a4_prefill:
            gains.update(
                input_scale=dev_scales[2],
                intermediate_scale=dev_scales[3],
                immutable_input_scales=True,
            )
        packed = moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=swizzle_block_scale(s13, allocate=scale_alloc),
            w2_block_scales=swizzle_block_scale(s2, allocate=scale_alloc),
            **gains,
        )
        del s13, s2
        prepared = moe.prepare_weights(plan=plan, weights=packed, allocate=persistent_empty)
        return PeerLayerWeights(layer_idx=layer_idx, experts=prepared)


def load_rank0_weights(
    manifest: IndexedCheckpoint,
    device: torch.device,
    *,
    config: Glm5Config,
    placement: ModelTierPlacement,
    shard,
    mtp: bool,
    index_share_for_mtp_iteration: bool,
    draft_snapshot: Path | None = None,
    online_mxfp8: bool = False,
    grace_preformatted_trtllm: bool = False,
    host_allocator=None,
    progress=None,
) -> Rank0ModelWeights:
    before = allocated_tensor_bytes(device)
    load_legacy_mtp = bool(mtp and draft_snapshot is None)
    with Glm5WeightLoader(
        manifest,
        device,
        config=config,
        placement=placement,
        rank=0,
        mtp=load_legacy_mtp,
        index_share_for_mtp_iteration=index_share_for_mtp_iteration,
        online_mxfp8=online_mxfp8,
        grace_preformatted_trtllm=grace_preformatted_trtllm,
        host_allocator=host_allocator,
        progress=progress,
    ) as loader:
        embedding = loader.load_embedding("model.embed_tokens.weight")
        norm = loader.load_tensor("model.norm.weight")
        head = loader._load_target_linear("lm_head", allow_mxfp8=True)
        layers = []
        for i in range(config.num_hidden_layers):
            attn, _ = loader.load_attention(i, is_mtp=False)
            mlp = loader.load_rank0_mlp(i, is_mtp=False)
            res = loader.load_rank0_residual(i)
            layers.append(Glm5LayerWeights(attention=attn, mlp=mlp, residual=res))
        mtp_weights = loader.load_rank0_mtp() if load_legacy_mtp else None

    draft_weights = None
    if draft_snapshot is not None:
        if config.draft is None:
            raise ValueError("draft_snapshot requires Glm5Config.draft to be attached before loading")
        from hyperflare_recipes.components.dflash2_weights import DraftWeights

        draft_weights = DraftWeights.load(
            draft_snapshot,
            config.draft,
            device,
            shard,
            progress=progress,
            online_mxfp8=online_mxfp8,
        )

    torch.cuda.synchronize(device)
    return Rank0ModelWeights(
        config=config,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=tuple(layers),
        mtp=mtp_weights,
        placement=placement,
        allocated_bytes=allocated_tensor_bytes(device) - before,
        draft=draft_weights,
    )


def load_rank1_peer_weights(
    manifest: IndexedCheckpoint,
    device: torch.device,
    *,
    config: Glm5Config,
    placement: ModelTierPlacement,
    mtp: bool,
    index_share_for_mtp_iteration: bool,
) -> Rank1PeerWeights:
    before = allocated_tensor_bytes(device)

    with Glm5WeightLoader(
        manifest,
        device,
        config=config,
        placement=placement,
        rank=1,
        mtp=mtp,
        index_share_for_mtp_iteration=index_share_for_mtp_iteration,
    ) as loader:
        layers = tuple(loader.load_rank1_peer_layer(i) for i in config.target_moe_layers)
        mtp_peer = loader.load_rank1_peer_layer(config.mtp_layer_index) if mtp else None
    torch.cuda.synchronize(device)
    return Rank1PeerWeights(
        config=config,
        layers=layers,
        mtp=mtp_peer,
        placement=placement,
        allocated_bytes=allocated_tensor_bytes(device) - before,
    )
