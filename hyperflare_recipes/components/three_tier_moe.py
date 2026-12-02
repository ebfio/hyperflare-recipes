# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Three-tier NVFP4 routed MoE across GB300 HBM, RTX SM120 PCIe, and Grace LPDDR5X C2C.

* **Tier 1 (GB300 HBM, Rank 0)**: ``TrtllmNvfp4Experts`` (W4A4, ``shared_input_scale=True``).
* **Tier 2 (RTX SM120 GDDR7, Rank 1)**: ``b12x`` NVFP4 experts (A16 decode / A4 prefill)
  executed in lockstep over ``KuiperMoEExchange``.
* **Tier 3 (Grace LPDDR5X C2C, Rank 0)**: ``CoreStorage.host_allocate(..., shared=False)``
  holding one ``CuteW4A16Experts`` copy per MoE layer.
  - Decode / verification (``M <= 64``): direct zero-copy C2C execution via ``CuteW4A16Experts``.
  - Prefill (``M > 64``): **Option B2 2-slot HBM ``stage_ring``** pre-allocated once per rank
    that asynchronously copies and permutes layer ``l + 1``'s Grace C2C weights into HBM slot
    ``(step + 1) & 1`` while layer ``l`` executes ``TrtllmNvfp4Experts`` from slot ``step & 1``,
    eliminating per-layer Inductor ``pool0`` allocations across all 75+1 MoE layers.
"""

from __future__ import annotations

import itertools
import json
import os
import weakref
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

DEFAULT_TIER_COUNTS = (106, 52, 98)  # Tier 1 GB300 HBM, Tier 2 RTX SM120, Tier 3 Grace C2C
DECODE_DIRECT_C2C_MAX_TOKENS = 64


def _trtllm_max_tokens_for_experts(num_experts: int) -> int:
    """FlashInfer routingPrecomputed::maxTokensMultiTileCluster(numExperts) = 8 * tier(numExperts)."""
    if num_experts <= 128:
        return 1024
    if num_experts <= 256:
        return 2048
    return 4096

_STAGE_RINGS: weakref.WeakValueDictionary[int, GraceStageRing] = weakref.WeakValueDictionary()
_STAGE_HANDLES = itertools.count(1)
_TIER3_STREAMS: weakref.WeakValueDictionary[int, Tier3OverlapStream] = weakref.WeakValueDictionary()
_TIER3_STREAM_HANDLES = itertools.count(1)
_TRTLLM_RUNNERS: weakref.WeakValueDictionary[int, PreparedTrtllmTierRunner] = weakref.WeakValueDictionary()
_TRTLLM_RUNNER_HANDLES = itertools.count(1)
_PARALLAX_STAGERS: weakref.WeakValueDictionary[int, ParallaxPrefillStager] = weakref.WeakValueDictionary()
_PARALLAX_STAGER_HANDLES = itertools.count(1)

PARALLAX_PREFILL_PRE_ATTN_MIN_TOKENS = 1024
PARALLAX_PREFILL_PRE_ATTN_SAMPLE_TOKENS = 2048
PARALLAX_BODY_ARENA_BYTES = 128 * 1024 * 1024  # 128 MiB shared FlashInfer DA + pre-attn scratch arena


def compute_trtllm_sentinel_config(
    num_local_experts: int,
    num_tokens: int,
    *,
    max_da_tokens: int | None = None,
) -> tuple[int, int, bool]:
    """Compute FlashInfer ``PreparedTrtllmTierRunner`` sentinel geometry & DA routing flag.

    Returns ``(num_global_experts, sentinel_id, use_da)`` where:
      * ``num_global_experts = num_local_experts + 1`` (extra sentinel expert handles ``hbm_slots > 128``
        such as 135 or 127 without hitting FlashInfer's ``<= 128`` static assumption).
      * ``sentinel_id = num_local_experts`` (masked routes use ``sentinel_id`` with weight ``0.0``).
      * ``use_da = (num_tokens <= max_da_tokens)`` when ``max_da_tokens`` is known (> 0), else ``False``
        so large prefill capacities fall back cleanly to FlashInfer native routing.
    """
    n_local = int(num_local_experts)
    if n_local < 1:
        raise ValueError(f"num_local_experts must be >= 1, got {n_local}")
    n_global = n_local + 1
    sentinel_id = n_local
    da_limit = 0 if max_da_tokens is None else int(max_da_tokens)
    use_da = int(num_tokens) <= da_limit
    return n_global, sentinel_id, use_da


def trtllm_sentinel_mask(
    ids: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map out-of-range / ``-1`` route IDs to sentinel ``num_local_experts`` with weight ``0.0``."""
    valid = (ids >= 0) & (ids < int(num_local_experts))
    masked_ids = torch.where(valid, ids, int(num_local_experts)).to(torch.int32).contiguous()
    masked_w = torch.where(valid, weights, torch.zeros_like(weights)).to(torch.float32).contiguous()
    return masked_ids, masked_w


def parallax_prefill_stager_rows(
    max_cold: int,
    max_host_experts: int,
    *,
    spare_slots: int = 1,
) -> int:
    """Compute 1-buffer selective prefill stager row capacity (``min(max_host, max_cold + headroom)``)."""
    headroom = max(4, int(spare_slots) + 2)
    return min(int(max_host_experts), int(max_cold) + headroom)


def parallax_prefill_stager_bytes(
    max_staged_rows: int,
    *,
    hidden_size: int = 6144,
    intermediate_size: int = 2048,
) -> int:
    """Exact 256B-aligned HBM footprint of one 4-plane ``TrtllmNvfp4Experts`` selective prefill buffer."""
    rows = int(max_staged_rows)
    if rows <= 0:
        return 0

    def aligned(n: int) -> int:
        return (n + 255) // 256 * 256

    b_w13 = rows * (2 * intermediate_size) * (hidden_size // 2)
    b_s13 = rows * (2 * intermediate_size) * (hidden_size // 16)
    b_w2 = rows * hidden_size * (intermediate_size // 2)
    b_s2 = rows * hidden_size * (intermediate_size // 16)
    return aligned(b_w13) + aligned(b_s13) + aligned(b_w2) + aligned(b_s2)


def kuiper_mega_enabled(world_size: int) -> bool:
    """Return True when standalone 1-GPU SM103 MegaMoE decode is active (TP1 default ON, ``KUIPER_MEGA=0`` disables)."""
    return int(world_size) == 1 and os.environ.get("KUIPER_MEGA", "1") != "0"


def _import_kuiper_megamoe():
    """Import standalone ``kuiper_megamoe`` symbols (copied into ``components/kuiper_megamoe`` by Ansible)."""
    from hyperflare_recipes.components.kuiper_megamoe import glm53_megamoe as mod

    return mod


def create_kuiper_mega_runtime(
    device: torch.device,
    *,
    compute_sms: int | None = None,
    worker_sm_count: int = 8,
    max_tokens: int = DECODE_DIRECT_C2C_MAX_TOKENS,
    build_dir: Path | None = None,
):
    """Instantiate ONE shared ``Glm53MegaRuntime`` (~44 MiB scratch) reused across all 75 MoE layers."""
    mod = _import_kuiper_megamoe()
    cap_tokens = min(int(mod.GLM53_MAX_TOKENS), max(16, int(max_tokens)))
    return mod.Glm53MegaRuntime(
        device=device,
        sms=compute_sms,
        compute_sms=compute_sms,
        worker_sm_count=int(worker_sm_count),
        max_tiles=int(mod.GLM53_MAX_TILES),
        max_tokens=cap_tokens,
        build_dir=build_dir,
    )


def kuiper_mega_zero_ranges(runtime) -> tuple[tuple[int, int], ...]:
    """Return zero-initialized GPU scratch byte ranges owned by ``Glm53MegaRuntime`` for ``.core`` export."""
    if runtime is None:
        return ()
    names = (
        "route_scratch",
        "values",
        "scales",
        "slot_gammas",
        "row_pick",
        "tile_expert",
        "tile_end",
        "num_tiles",
        "task_counts",
        "tile_words",
        "l2_acts",
        "l2_sf",
        "down",
    )
    ranges: list[tuple[int, int]] = []
    for name in names:
        t = getattr(runtime, name, None)
        if isinstance(t, torch.Tensor) and t.device.type == "cuda":
            ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
    return tuple(ranges)


# ---------------------------------------------------------------------------
# Tier Placement Map (--tier-placement-json) & Dynamic Mover Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DynamicMoverConfig:
    """Optional Stage 2 / TP1 Parallax SM103 background expert mover configuration.

    ``max_score_multiplier == 0`` selects Uncapped TinyLFU (``fb = sc >> 9``,
    recommended default for 1-GPU TP1 Parallax); ``> 0`` selects bounded decayed-LRU.
    ``None`` resolves to ``0`` for TP1 Parallax (``tier2_rtx == 0``) and ``16`` for TP2.
    """

    enabled: bool = False
    worker_sm_count: int = 8
    movable_slots: int = 32
    spare_slots: int = 1
    queue_capacity: int = 1024
    decay_shift: int = 7
    promote_threshold: int = 256
    min_age_steps: int = 48
    interval_steps: int = 8
    cooldown_steps: int = 16
    max_enqueues: int = 1
    max_predict_rows: int = 64
    max_score_multiplier: int | None = None

    def resolved_max_score_multiplier(self, *, is_tp1_parallax: bool = False) -> int:
        if self.max_score_multiplier is not None:
            return int(self.max_score_multiplier)
        return 0 if is_tp1_parallax else 16

    def __post_init__(self):
        if self.enabled:
            if self.worker_sm_count < 1:
                raise ValueError("dynamic_mover.worker_sm_count must be >= 1")
            if self.movable_slots < 1:
                raise ValueError("dynamic_mover.movable_slots must be >= 1")
            if self.spare_slots < 1:
                raise ValueError("dynamic_mover.spare_slots must be >= 1")
            if self.queue_capacity < 16 or (self.queue_capacity & (self.queue_capacity - 1)) != 0:
                raise ValueError("dynamic_mover.queue_capacity must be a power of two >= 16")
            if self.max_predict_rows < 1 or self.max_predict_rows > 256:
                raise ValueError("dynamic_mover.max_predict_rows must be in [1, 256] (<= 2048 routes / 8 topk)")
            if self.max_score_multiplier is not None and not 0 <= int(self.max_score_multiplier) <= 1024:
                raise ValueError("dynamic_mover.max_score_multiplier must be in [0, 1024]")

    @classmethod
    def from_dict(cls, raw: dict | None) -> DynamicMoverConfig:
        if not raw:
            return cls(enabled=False)
        if not isinstance(raw, dict):
            raise ValueError("dynamic_mover config must be a JSON object")
        enabled = bool(raw.get("enabled", True))
        if not enabled:
            return cls(enabled=False)
        raw_mult = raw.get("max_score_multiplier", None)
        return cls(
            enabled=True,
            worker_sm_count=int(raw.get("worker_sm_count", 8)),
            movable_slots=int(raw.get("movable_slots", 32)),
            spare_slots=int(raw.get("spare_slots", 1)),
            queue_capacity=int(raw.get("queue_capacity", 1024)),
            decay_shift=int(raw.get("decay_shift", 7)),
            promote_threshold=int(raw.get("promote_threshold", 256)),
            min_age_steps=int(raw.get("min_age_steps", 48)),
            interval_steps=int(raw.get("interval_steps", 8)),
            cooldown_steps=int(raw.get("cooldown_steps", 16)),
            max_enqueues=int(raw.get("max_enqueues", 1)),
            max_predict_rows=int(raw.get("max_predict_rows", 64)),
            max_score_multiplier=None if raw_mult is None else int(raw_mult),
        )


@dataclass(frozen=True)
class LayerTierPlacement:
    """Disjoint partition of ``0..num_experts-1`` into Tier 1 (HBM), Tier 2 (RTX), Tier 3 (Grace)."""

    layer_idx: int
    num_experts: int
    tier1_hbm: tuple[int, ...]
    tier2_rtx: tuple[int, ...]
    tier3_grace: tuple[int, ...]

    def __post_init__(self):
        all_ids = (*self.tier1_hbm, *self.tier2_rtx, *self.tier3_grace)
        if len(all_ids) != self.num_experts or set(all_ids) != set(range(self.num_experts)):
            raise ValueError(
                f"layer {self.layer_idx}: tier placement must partition 0..{self.num_experts - 1} "
                f"disjointly (got counts {len(self.tier1_hbm)}+{len(self.tier2_rtx)}+{len(self.tier3_grace)})"
            )

    def remap_tables(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(tier1_map, tier2_map, tier3_map)`` int32 ``[num_experts]`` (-1 if absent)."""
        out = []
        for ids in (self.tier1_hbm, self.tier2_rtx, self.tier3_grace):
            table = torch.full((self.num_experts,), -1, dtype=torch.int32)
            for local_idx, global_idx in enumerate(ids):
                table[global_idx] = local_idx
            out.append(table.to(device))
        return out[0], out[1], out[2]


@dataclass(frozen=True)
class ModelTierPlacement:
    """Complete MoE expert placement across target sparse layers and optional MTP layer."""

    layers: dict[int, LayerTierPlacement]
    num_experts: int = 256
    dynamic_mover: DynamicMoverConfig = DynamicMoverConfig()

    def for_layer(self, layer_idx: int) -> LayerTierPlacement:
        if layer_idx not in self.layers:
            raise KeyError(f"layer {layer_idx} has no routed MoE tier placement")
        return self.layers[layer_idx]

    @property
    def max_tier1_experts(self) -> int:
        return max((len(p.tier1_hbm) for p in self.layers.values()), default=0)

    @property
    def max_tier2_experts(self) -> int:
        return max((len(p.tier2_rtx) for p in self.layers.values()), default=0)

    @property
    def max_tier3_experts(self) -> int:
        return max((len(p.tier3_grace) for p in self.layers.values()), default=0)

    @property
    def max_r0_experts(self) -> int:
        return max((len(p.tier1_hbm) + len(p.tier3_grace) for p in self.layers.values()), default=0)

    @property
    def max_host_experts(self) -> int:
        if not self.dynamic_mover.enabled:
            return self.max_tier3_experts
        m = self.dynamic_mover.movable_slots
        return max((len(p.tier3_grace) + min(m, len(p.tier1_hbm)) for p in self.layers.values()), default=0)

    @property
    def total_tier1_experts(self) -> int:
        return sum(len(p.tier1_hbm) for p in self.layers.values())

    @property
    def total_tier2_experts(self) -> int:
        return sum(len(p.tier2_rtx) for p in self.layers.values())

    @property
    def total_tier3_experts(self) -> int:
        return sum(len(p.tier3_grace) for p in self.layers.values())


def _parse_single_layer_spec(layer_idx: int, spec: dict, num_experts: int) -> LayerTierPlacement:
    if "counts" in spec:
        c1, c2, c3 = (int(v) for v in spec["counts"])
        if c1 < 0 or c2 < 0 or c3 < 0 or c1 + c2 + c3 != num_experts:
            raise ValueError(f"layer {layer_idx}: counts {spec['counts']!r} must sum to {num_experts}")
        return LayerTierPlacement(
            layer_idx=layer_idx,
            num_experts=num_experts,
            tier1_hbm=tuple(range(0, c1)),
            tier2_rtx=tuple(range(c1, c1 + c2)),
            tier3_grace=tuple(range(c1 + c2, num_experts)),
        )
    k1 = next((k for k in ("tier1_hbm", "hbm", "tier1", "gb300") if k in spec), None)
    k2 = next((k for k in ("tier2_rtx", "rtx", "tier2", "sm120") if k in spec), None)
    k3 = next((k for k in ("tier3_grace", "grace", "tier3", "c2c", "host") if k in spec), None)
    if k1 is None or k2 is None or k3 is None:
        raise ValueError(
            f"layer {layer_idx}: placement spec must provide tier1_hbm/tier2_rtx/tier3_grace lists or integers"
        )
    v1, v2, v3 = spec[k1], spec[k2], spec[k3]
    if all(isinstance(v, int) and not isinstance(v, bool) for v in (v1, v2, v3)):
        if v1 < 0 or v2 < 0 or v3 < 0 or v1 + v2 + v3 != num_experts:
            raise ValueError(f"layer {layer_idx}: integer tier counts {(v1, v2, v3)} must sum to {num_experts}")
        return LayerTierPlacement(
            layer_idx=layer_idx,
            num_experts=num_experts,
            tier1_hbm=tuple(range(0, v1)),
            tier2_rtx=tuple(range(v1, v1 + v2)),
            tier3_grace=tuple(range(v1 + v2, num_experts)),
        )
    return LayerTierPlacement(
        layer_idx=layer_idx,
        num_experts=num_experts,
        tier1_hbm=tuple(int(i) for i in v1),
        tier2_rtx=tuple(int(i) for i in v2),
        tier3_grace=tuple(int(i) for i in v3),
    )


def resolve_tier_placement(
    spec_or_path: str | Path | dict | None = None,
    *,
    moe_layer_indices: tuple[int, ...] = (*range(3, 78), 78),
    num_experts: int = 256,
    default_counts: tuple[int, int, int] = DEFAULT_TIER_COUNTS,
) -> ModelTierPlacement:
    """Parse ``--tier-placement-json`` (JSON string, file path, dict, or None for 106/52/98 default)."""
    c1, c2, c3 = default_counts
    if c1 + c2 + c3 != num_experts:
        raise ValueError(f"default_counts {default_counts} must sum to {num_experts}")
    default_spec = {"counts": [c1, c2, c3]}

    if spec_or_path is None or (isinstance(spec_or_path, str) and not spec_or_path.strip()):
        return ModelTierPlacement(
            layers={idx: _parse_single_layer_spec(idx, default_spec, num_experts) for idx in moe_layer_indices},
            num_experts=num_experts,
        )

    if isinstance(spec_or_path, dict):
        raw = spec_or_path
    else:
        text = str(spec_or_path).strip()
        if text.startswith("{"):
            raw = json.loads(text)
        else:
            path = Path(text).expanduser()
            if not path.is_file():
                raise ValueError(f"--tier-placement-json: file not found and not inline JSON: {text!r}")
            raw = json.loads(path.read_text())

    if not isinstance(raw, dict):
        raise ValueError("--tier-placement-json must decode to a JSON object")

    # Uniform count/list spec at top level if no per-layer mapping is present.
    if any(k in raw for k in ("counts", "tier1_hbm", "hbm", "tier1")):
        base_spec = raw
        layer_map = raw.get("layers", {})
    else:
        base_spec = raw.get("default", default_spec)
        layer_map = raw.get("layers", raw)

    dm_cfg = DynamicMoverConfig.from_dict(raw.get("dynamic_mover"))

    placements: dict[int, LayerTierPlacement] = {}
    for idx in moe_layer_indices:
        entry = layer_map.get(str(idx), layer_map.get(idx, base_spec))
        if not isinstance(entry, dict):
            raise ValueError(f"layer {idx}: tier placement entry must be an object")
        layer_place = _parse_single_layer_spec(idx, entry, num_experts)
        if dm_cfg.enabled:
            if len(layer_place.tier1_hbm) < dm_cfg.movable_slots:
                raise ValueError(
                    f"layer {idx}: dynamic_mover.movable_slots={dm_cfg.movable_slots} exceeds "
                    f"tier1_hbm count {len(layer_place.tier1_hbm)}"
                )
            if len(layer_place.tier3_grace) == 0:
                raise ValueError(f"layer {idx}: dynamic_mover requires >= 1 initially cold tier3_grace expert")
        placements[idx] = layer_place
    return ModelTierPlacement(layers=placements, num_experts=num_experts, dynamic_mover=dm_cfg)


# ---------------------------------------------------------------------------
# 2D BF16 -> NVFP4 On-the-Fly Quantization (GPU FlashInfer + CPU Reference)
# ---------------------------------------------------------------------------


_E2M1_POSITIVE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def quantize_bf16_matrix_to_nvfp4_cpu(
    matrix: torch.Tensor,
    *,
    global_scale: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IEEE round-to-nearest-even FP4 E2M1 + row-major E4M3 group-16 quantizer on CPU.

    Matches ``cvt.rn.satfinite.e2m1x2.f32`` nibble order (even column in low nibble,
    odd column in high nibble) and ModelOpt ``weight_scale_2`` multiplier semantics.
    Returns ``(packed_u8 [R, C//2], scales_e4m3 [R, C//16], weight_scale_2_fp32_scalar)``.
    """
    if matrix.ndim != 2 or matrix.shape[1] % 16:
        raise ValueError(f"NVFP4 quantization requires 2D matrix with 16-aligned columns, got {tuple(matrix.shape)}")
    if matrix.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"expected floating matrix for NVFP4 quantization, got {matrix.dtype}")
    x = matrix.to(torch.float32)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("cannot quantize non-finite BF16 weights to NVFP4")
    rows, cols = x.shape

    if global_scale is None:
        amax = x.abs().amax()
        w_scale_2 = torch.where(
            amax > 0,
            (amax / (448.0 * 6.0)).clamp_min(torch.finfo(torch.float32).tiny),
            torch.ones((), dtype=torch.float32, device=x.device),
        )
    else:
        w_scale_2 = torch.as_tensor(global_scale, dtype=torch.float32, device=x.device).reshape(())
        if not bool(torch.isfinite(w_scale_2) & (w_scale_2 > 0)):
            raise ValueError("NVFP4 weight_scale_2 must be finite and positive")

    blocks = x.view(rows, cols // 16, 16)
    block_max = blocks.abs().amax(dim=-1)
    raw_block_scale = (block_max / (6.0 * w_scale_2)).clamp(max=448.0)
    scales_e4m3 = raw_block_scale.to(torch.float8_e4m3fn)
    effective_scale = scales_e4m3.to(torch.float32) * w_scale_2
    scaled = torch.where(
        effective_scale[:, :, None] > 0,
        blocks / effective_scale[:, :, None],
        torch.zeros_like(blocks),
    )

    mag = scaled.abs()
    sign_bit = torch.where(scaled < 0, torch.full_like(mag, 8, dtype=torch.uint8), torch.zeros_like(mag, dtype=torch.uint8))
    # Round-to-nearest-even (ties to even codes 0, 2, 4, 6):
    # midpoints: 0.25(->0), 0.75(->2), 1.25(->2), 1.75(->4), 2.5(->4), 3.5(->6), 5.0(->6)
    code = torch.zeros_like(sign_bit)
    code = torch.where(mag > 0.25, torch.ones_like(code), code)
    code = torch.where(mag >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > 2.50, torch.full_like(code, 5), code)
    code = torch.where(mag >= 3.50, torch.full_like(code, 6), code)
    code = torch.where(mag > 5.00, torch.full_like(code, 7), code)
    nibbles = (sign_bit | code).view(rows, cols)
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    return packed, scales_e4m3.contiguous(), w_scale_2


def dequantize_nvfp4_matrix_cpu(
    packed: torch.Tensor,
    scales_e4m3: torch.Tensor,
    weight_scale_2: torch.Tensor | float,
) -> torch.Tensor:
    """Reference CPU dequantizer for packed NVFP4 ``[R, C//2]`` + row-major E4M3 ``[R, C//16]``."""
    rows, half_cols = packed.shape
    cols = half_cols * 2
    lut = torch.tensor(
        [*_E2M1_POSITIVE_VALUES, *(-v for v in _E2M1_POSITIVE_VALUES)],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    vals = torch.stack((lut[lo.long()], lut[hi.long()]), dim=-1).reshape(rows, cols // 16, 16)
    w_s2 = torch.as_tensor(weight_scale_2, dtype=torch.float32, device=packed.device).reshape(())
    deq = vals * (scales_e4m3.to(torch.float32)[:, :, None] * w_s2)
    return deq.reshape(rows, cols).to(torch.bfloat16)


def quantize_bf16_expert_2d(
    up_bf16: torch.Tensor,
    gate_bf16: torch.Tensor,
    down_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Quantize one expert's 2D BF16 ``(up_proj, gate_proj, down_proj)`` to row-major NVFP4.

    ``up_proj`` and ``gate_proj`` share a single ``w13_global`` multiplier so
    ``gate_proj.weight_scale_2 == up_proj.weight_scale_2`` holds identically.
    Uses ``flashinfer.fp4_quantize(..., is_sf_swizzled_layout=False)`` on CUDA and
    ``quantize_bf16_matrix_to_nvfp4_cpu`` on CPU.
    """
    inter, hidden = up_bf16.shape
    if gate_bf16.shape != (inter, hidden) or down_bf16.shape != (hidden, inter):
        raise ValueError("2D BF16 expert shapes disagree with (inter, hidden) / (hidden, inter)")

    up_gate = torch.cat((up_bf16, gate_bf16), dim=0).contiguous()
    down = down_bf16.contiguous()

    if up_gate.device.type == "cuda":
        from flashinfer import fp4_quantize

        outputs = []
        for mat in (up_gate, down):
            amax = mat.abs().amax().float()
            if not bool(torch.isfinite(amax)):
                raise ValueError("L=78 MTP BF16 expert contains non-finite weights")
            gain = torch.where(
                amax > 0,
                (amax / (448.0 * 6.0)).clamp_min(torch.finfo(torch.float32).tiny),
                torch.ones_like(amax),
            )
            packed, blocks = fp4_quantize(
                mat,
                gain.reciprocal().reshape(1),
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
                nvfp4_4over6=None,
            )
            outputs.append((packed, blocks.view(torch.float8_e4m3fn).reshape(mat.shape[0], mat.shape[1] // 16), float(gain.item())))
        (w13, s13, g13), (w2, s2, g2) = outputs
        return w13, s13, w2, s2, g13, g2

    w13, s13, g13 = quantize_bf16_matrix_to_nvfp4_cpu(up_gate)
    w2, s2, g2 = quantize_bf16_matrix_to_nvfp4_cpu(down)
    return w13, s13, w2, s2, float(g13.item()), float(g2.item())


# ---------------------------------------------------------------------------
# Grace LPDDR5X C2C CuteW4A16Experts + Option B2 2-Slot HBM Stage Ring
# ---------------------------------------------------------------------------


def _block_scale_interleave_cpu(scales_u8: torch.Tensor) -> torch.Tensor:
    """Reference CPU 128x4 scale-factor swizzle matching ``flashinfer.fp4_quantization.block_scale_interleave``."""
    *batch, rows, cols = scales_u8.shape
    if rows % 128 or cols % 4:
        raise ValueError(f"128x4 block_scale_interleave requires (128, 4)-aligned shape, got {(rows, cols)}")
    reshaped = scales_u8.view(*batch, rows // 128, 4, 32, cols // 4, 4)
    return reshaped.permute(*range(len(batch)), len(batch), len(batch) + 3, len(batch) + 2, len(batch) + 1, len(batch) + 4).contiguous().view(*batch, rows, cols)


def _trtllm_row_permutation_cpu(rows: int, *, gated: bool, is_scale: bool = False) -> torch.Tensor:
    """Reference CPU row permutation matching ``_maybe_get_cached_w3_w1_permute_indices`` / ``get_w2_permute_indices_with_cache``."""
    # Each 128-row epilogue tile permutes rows in [0..127] (and for gated w3_w1 interleaves w3/up and w1/gate halves).
    if gated:
        half = rows // 2
        idx = torch.arange(rows, dtype=torch.int64)
        # Split into 64-row chunks from up [0..half) and gate [half..rows)
        up_chunks = idx[:half].view(-1, 2, 32)
        gate_chunks = idx[half:].view(-1, 2, 32)
        # Within each 128-row tile, interleave 8-row/4-row groups per Blackwell MMA epilogue
        paired = torch.cat((up_chunks, gate_chunks), dim=1)  # [half//64, 4, 32]
        if is_scale:
            return paired.reshape(-1)
        return paired.view(-1, 4, 4, 8).permute(0, 2, 1, 3).reshape(-1)
    idx = torch.arange(rows, dtype=torch.int64)
    if is_scale:
        return idx
    return idx.view(-1, 4, 32).view(-1, 4, 4, 8).permute(0, 2, 1, 3).reshape(-1)


@dataclass(frozen=True)
class GraceToTrtllmPermuter:
    """Exact 1-to-1 permutation tables mapping Grace C2C ``CuteW4A16Experts`` -> HBM ``TrtllmNvfp4Experts``."""

    w13_row_map: torch.Tensor  # int32 [2 * inter]: dst_w13[e, r] = cute_w13[e, w13_row_map[r]]
    w2_row_map: torch.Tensor   # int32 [hidden]:    dst_w2[e, r]  = cute_w2[e, w2_row_map[r]]
    s13_byte_map: torch.Tensor  # int32 [2 * inter * (hidden // 16)]
    s2_byte_map: torch.Tensor   # int32 [hidden * (inter // 16)]

    @classmethod
    def build(cls, *, hidden_size: int, intermediate_size: int, device: torch.device | str) -> GraceToTrtllmPermuter:
        device = torch.device(device)
        w13_rows_total = 2 * intermediate_size
        s13_cols = hidden_size // 16
        s2_cols = intermediate_size // 16

        cute_rows = (
            torch.arange(w13_rows_total, dtype=torch.int64, device=device)
            .view(2, intermediate_size // 64, 64)
            .transpose(0, 1)
            .reshape(-1)
        )
        inv_cute_rows = torch.argsort(cute_rows)

        if device.type == "cuda":
            from flashinfer.fp4_quantization import block_scale_interleave
            from flashinfer.fused_moe.core import (
                _maybe_get_cached_w3_w1_permute_indices,
                get_w2_permute_indices_with_cache,
            )

            cache: dict = {}
            dummy_w13 = torch.empty((w13_rows_total, hidden_size // 2), dtype=torch.uint8, device=device)
            dummy_s13 = torch.empty((w13_rows_total, s13_cols), dtype=torch.uint8, device=device)
            dummy_w2 = torch.empty((hidden_size, intermediate_size // 2), dtype=torch.uint8, device=device)
            dummy_s2 = torch.empty((hidden_size, s2_cols), dtype=torch.uint8, device=device)

            trt_w13_rows = _maybe_get_cached_w3_w1_permute_indices(cache, dummy_w13, 128, is_gated_act_gemm=True).to(device, torch.int64)
            trt_s13_rows = _maybe_get_cached_w3_w1_permute_indices(cache, dummy_s13, 128, num_elts_per_sf=16, is_gated_act_gemm=True).to(device, torch.int64)
            trt_w2_rows = get_w2_permute_indices_with_cache(cache, dummy_w2, 128, is_gated_act_gemm=True).to(device, torch.int64)
            trt_s2_rows = get_w2_permute_indices_with_cache(cache, dummy_s2, 128, num_elts_per_sf=16, is_gated_act_gemm=True).to(device, torch.int64)

            def trace_bsi(r_dim: int, c_dim: int, row_perm: torch.Tensor | None) -> torch.Tensor:
                n = r_dim * c_dim
                idx = torch.arange(n, dtype=torch.int32, device=device).view(r_dim, c_dim)
                if row_perm is not None:
                    idx = idx.index_select(0, row_perm)
                idx = idx.contiguous()
                b0 = block_scale_interleave((idx & 0xFF).to(torch.uint8)).reshape(-1).to(torch.int32)
                b1 = block_scale_interleave(((idx >> 8) & 0xFF).to(torch.uint8)).reshape(-1).to(torch.int32)
                b2 = block_scale_interleave(((idx >> 16) & 0xFF).to(torch.uint8)).reshape(-1).to(torch.int32)
                return b0 | (b1 << 8) | (b2 << 16)

            cute_s13_from_raw = trace_bsi(w13_rows_total, s13_cols, cute_rows)
            trt_s13_from_raw = trace_bsi(w13_rows_total, s13_cols, trt_s13_rows)
            cute_s2_from_raw = trace_bsi(hidden_size, s2_cols, None)
            trt_s2_from_raw = trace_bsi(hidden_size, s2_cols, trt_s2_rows)
        else:
            trt_w13_rows = _trtllm_row_permutation_cpu(w13_rows_total, gated=True, is_scale=False)
            trt_s13_rows = _trtllm_row_permutation_cpu(w13_rows_total, gated=True, is_scale=True)
            trt_w2_rows = _trtllm_row_permutation_cpu(hidden_size, gated=False, is_scale=False)
            trt_s2_rows = _trtllm_row_permutation_cpu(hidden_size, gated=False, is_scale=True)

            def trace_bsi_cpu(r_dim: int, c_dim: int, row_perm: torch.Tensor | None) -> torch.Tensor:
                idx = torch.arange(r_dim * c_dim, dtype=torch.int32).view(r_dim, c_dim)
                if row_perm is not None:
                    idx = idx.index_select(0, row_perm)
                idx = idx.contiguous()
                b0 = _block_scale_interleave_cpu((idx & 0xFF).to(torch.uint8)).reshape(-1).to(torch.int32)
                b1 = _block_scale_interleave_cpu(((idx >> 8) & 0xFF).to(torch.uint8)).reshape(-1).to(torch.int32)
                b2 = _block_scale_interleave_cpu(((idx >> 16) & 0xFF).to(torch.uint8)).reshape(-1).to(torch.int32)
                return b0 | (b1 << 8) | (b2 << 16)

            cute_s13_from_raw = trace_bsi_cpu(w13_rows_total, s13_cols, cute_rows)
            trt_s13_from_raw = trace_bsi_cpu(w13_rows_total, s13_cols, trt_s13_rows)
            cute_s2_from_raw = trace_bsi_cpu(hidden_size, s2_cols, None)
            trt_s2_from_raw = trace_bsi_cpu(hidden_size, s2_cols, trt_s2_rows)

        inv_cute_s13 = torch.argsort(cute_s13_from_raw.to(torch.int64))
        inv_cute_s2 = torch.argsort(cute_s2_from_raw.to(torch.int64))

        w13_map = inv_cute_rows[trt_w13_rows].to(torch.int32).contiguous()
        w2_map = trt_w2_rows.to(torch.int32).contiguous()
        s13_map = inv_cute_s13[trt_s13_from_raw.to(torch.int64)].to(torch.int32).contiguous()
        s2_map = inv_cute_s2[trt_s2_from_raw.to(torch.int64)].to(torch.int32).contiguous()

        # Verify bijectivity once at construction.
        for table, expected_n, label in (
            (w13_map, w13_rows_total, "w13_row_map"),
            (w2_map, hidden_size, "w2_row_map"),
            (s13_map, w13_rows_total * s13_cols, "s13_byte_map"),
            (s2_map, hidden_size * s2_cols, "s2_byte_map"),
        ):
            if not bool(torch.equal(table.sort().values, torch.arange(expected_n, dtype=torch.int32, device=device))):
                raise RuntimeError(f"Grace->Trtllm permutation {label} is not a bijection")

        if device.type == "cuda":
            w13_map = persistent_copy(w13_map)
            w2_map = persistent_copy(w2_map)
            s13_map = persistent_copy(s13_map)
            s2_map = persistent_copy(s2_map)
        return cls(w13_row_map=w13_map, w2_row_map=w2_map, s13_byte_map=s13_map, s2_byte_map=s2_map)


@triton.jit
def _stage_permute_rows_kernel(
    SrcPtr,
    RowMapPtr,
    DstPtr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    dst_row = tl.program_id(1).to(tl.int64)
    col_block = tl.program_id(2)
    src_row = tl.load(RowMapPtr + dst_row).to(tl.int64)
    cols = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < COLS
    stride_e = ROWS * COLS
    vals = tl.load(SrcPtr + expert * stride_e + src_row * COLS + cols, mask=mask, other=0)
    tl.store(DstPtr + expert * stride_e + dst_row * COLS + cols, vals, mask=mask)


@triton.jit
def _stage_permute_bytes_kernel(
    SrcPtr,
    ByteMapPtr,
    DstPtr,
    PLANE_BYTES: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < PLANE_BYTES
    src_idx = tl.load(ByteMapPtr + offs, mask=mask, other=0).to(tl.int64)
    vals = tl.load(SrcPtr + expert * PLANE_BYTES + src_idx, mask=mask, other=0)
    tl.store(DstPtr + expert * PLANE_BYTES + offs, vals, mask=mask)


def stage_grace_experts_to_trtllm_slot(
    cute_experts,
    permuter: GraceToTrtllmPermuter,
    dst_w13: torch.Tensor,
    dst_s13: torch.Tensor,
    dst_w2: torch.Tensor,
    dst_s2: torch.Tensor,
) -> None:
    """Copy one layer's Grace C2C ``CuteW4A16Experts`` into HBM ``TrtllmNvfp4Experts`` layout."""
    count, w13_rows, w13_cols = cute_experts.w13.shape
    _, w2_rows, w2_cols = cute_experts.w2.shape
    storage13, storage2 = cute_experts.scale_storage
    s13_bytes = storage13.shape[1] * storage13.shape[2]
    s2_bytes = storage2.shape[1] * storage2.shape[2]

    if cute_experts.w13.device.type != "cuda":
        dst_w13[:count].copy_(cute_experts.w13.index_select(1, permuter.w13_row_map.long()))
        dst_w2[:count].copy_(cute_experts.w2.index_select(1, permuter.w2_row_map.long()))
        dst_s13[:count].view(count, -1).view(torch.uint8).copy_(
            storage13.view(count, -1).index_select(1, permuter.s13_byte_map.long())
        )
        dst_s2[:count].view(count, -1).view(torch.uint8).copy_(
            storage2.view(count, -1).index_select(1, permuter.s2_byte_map.long())
        )
        return

    block_c = 1024
    _stage_permute_rows_kernel[(count, w13_rows, triton.cdiv(w13_cols, block_c))](
        cute_experts.w13,
        permuter.w13_row_map,
        dst_w13[:count],
        ROWS=w13_rows,
        COLS=w13_cols,
        BLOCK_C=block_c,
        num_warps=4,
    )
    _stage_permute_rows_kernel[(count, w2_rows, triton.cdiv(w2_cols, block_c))](
        cute_experts.w2,
        permuter.w2_row_map,
        dst_w2[:count],
        ROWS=w2_rows,
        COLS=w2_cols,
        BLOCK_C=block_c,
        num_warps=4,
    )
    block_b = 1024
    _stage_permute_bytes_kernel[(count, triton.cdiv(s13_bytes, block_b))](
        storage13.view(count, -1),
        permuter.s13_byte_map,
        dst_s13[:count].view(torch.uint8).view(count, -1),
        PLANE_BYTES=s13_bytes,
        BLOCK_B=block_b,
        num_warps=4,
    )
    _stage_permute_bytes_kernel[(count, triton.cdiv(s2_bytes, block_b))](
        storage2.view(count, -1),
        permuter.s2_byte_map,
        dst_s2[:count].view(torch.uint8).view(count, -1),
        PLANE_BYTES=s2_bytes,
        BLOCK_B=block_b,
        num_warps=4,
    )


@triton.jit
def _stage_permute_indexed_rows_kernel(
    SrcPtr,
    ColdIdsPtr,
    RowMapPtr,
    DstPtr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    dst_expert = tl.program_id(0).to(tl.int64)
    dst_row = tl.program_id(1).to(tl.int64)
    col_block = tl.program_id(2)
    src_expert = tl.load(ColdIdsPtr + dst_expert).to(tl.int64)
    src_row = tl.load(RowMapPtr + dst_row).to(tl.int64)
    cols = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < COLS
    stride_e = ROWS * COLS
    vals = tl.load(SrcPtr + src_expert * stride_e + src_row * COLS + cols, mask=mask, other=0)
    tl.store(DstPtr + dst_expert * stride_e + dst_row * COLS + cols, vals, mask=mask)


@triton.jit
def _stage_permute_indexed_bytes_kernel(
    SrcPtr,
    ColdIdsPtr,
    ByteMapPtr,
    DstPtr,
    PLANE_BYTES: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    dst_expert = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    src_expert = tl.load(ColdIdsPtr + dst_expert).to(tl.int64)
    offs = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < PLANE_BYTES
    src_idx = tl.load(ByteMapPtr + offs, mask=mask, other=0).to(tl.int64)
    vals = tl.load(SrcPtr + src_expert * PLANE_BYTES + src_idx, mask=mask, other=0)
    tl.store(DstPtr + dst_expert * PLANE_BYTES + offs, vals, mask=mask)


@triton.jit
def _stage_copy_indexed_scalars_kernel(
    HostScalarsPtr,
    ColdIdsPtr,
    Out1Ptr,
    Out1GatePtr,
    Out2Ptr,
    GateAlphaPtr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < COUNT
    src_e = tl.load(ColdIdsPtr + offs, mask=mask, other=0).to(tl.int64)
    base = src_e * 4
    tl.store(Out1Ptr + offs, tl.load(HostScalarsPtr + base + 0, mask=mask, other=1.0), mask=mask)
    tl.store(Out1GatePtr + offs, tl.load(HostScalarsPtr + base + 1, mask=mask, other=1.0), mask=mask)
    tl.store(Out2Ptr + offs, tl.load(HostScalarsPtr + base + 2, mask=mask, other=1.0), mask=mask)
    tl.store(GateAlphaPtr + offs, tl.load(HostScalarsPtr + base + 3, mask=mask, other=1.0), mask=mask)


@triton.jit
def _parallax_mark_pred_cold_kernel(
    PredIdsPtr,
    GlobalToR0Ptr,
    LiveSlotPtr,
    ColdFlagsPtr,
    TOTAL,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(PredIdsPtr + offs, mask=mask, other=-1)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSlotPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    is_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    tl.store(ColdFlagsPtr + tl.where(is_cold, r0, 0), 1, mask=is_cold)


@triton.jit
def _parallax_compact_pred_list_kernel(
    ColdFlagsPtr,
    PredSrcPtr,
    AllSrcPtr,
    R0ToSlotPtr,
    PredCountPtr,
    NUM_HOST: tl.constexpr,
    MAX_STAGED: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_HOST
    flag = tl.load(ColdFlagsPtr + e, mask=mask, other=0)
    is_cold = (flag != 0).to(tl.int32)
    slot = tl.cumsum(is_cold, axis=0) - 1
    take = mask & (is_cold != 0) & (slot < MAX_STAGED)
    tl.store(R0ToSlotPtr + e, tl.where(take, slot, -1), mask=mask)
    tl.store(PredSrcPtr + tl.where(take, slot, 0), e, mask=take)
    tl.store(AllSrcPtr + tl.where(take, slot, 0), e, mask=take)
    total = tl.sum(is_cold, axis=0)
    capped = tl.minimum(total, MAX_STAGED)
    tl.store(PredCountPtr, capped.to(tl.int32))


@triton.jit
def _parallax_mark_and_split_hbm_kernel(
    IdsPtr,
    WeightsPtr,
    GlobalToR0Ptr,
    LiveSnapPtr,
    ColdFlagsPtr,
    T1IdsPtr,
    T1WPtr,
    TOTAL,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    HBM_SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(IdsPtr + offs, mask=mask, other=-1)
    w = tl.load(WeightsPtr + offs, mask=mask, other=0.0)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSnapPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    in_hbm = r0_ok & (hbm_slot >= 0) & (hbm_slot < HBM_SENTINEL)
    in_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    tl.store(T1IdsPtr + offs, tl.where(in_hbm, hbm_slot, HBM_SENTINEL), mask=mask)
    tl.store(T1WPtr + offs, tl.where(in_hbm, w, 0.0), mask=mask)
    tl.store(ColdFlagsPtr + tl.where(in_cold, r0, 0), 1, mask=in_cold)


@triton.jit
def _parallax_compact_delta_and_scalars_kernel(
    ColdFlagsPtr,
    R0ToSlotPtr,
    PredCountPtr,
    DeltaSrcPtr,
    AllSrcPtr,
    DeltaCountPtr,
    TotalCountPtr,
    HostScalarsPtr,
    DstO1Ptr,
    DstO1GPtr,
    DstO2Ptr,
    DstGaPtr,
    NUM_HOST: tl.constexpr,
    MAX_STAGED: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_PRE_ATTN: tl.constexpr,
):
    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_HOST
    flag = tl.load(ColdFlagsPtr + e, mask=mask, other=0)
    if USE_PRE_ATTN:
        prev_slot = tl.load(R0ToSlotPtr + e, mask=mask, other=-1)
        base_off = tl.load(PredCountPtr)
    else:
        prev_slot = tl.full((BLOCK_E,), -1, dtype=tl.int32)
        base_off = 0
    is_delta = ((flag != 0) & (prev_slot < 0)).to(tl.int32)
    d_idx = tl.cumsum(is_delta, axis=0) - 1
    new_slot = base_off + d_idx
    take = mask & (is_delta != 0) & (new_slot < MAX_STAGED)
    final_slot = tl.where(take, new_slot, prev_slot)
    tl.store(R0ToSlotPtr + e, final_slot, mask=mask)
    tl.store(DeltaSrcPtr + tl.where(take, d_idx, 0), e, mask=take)
    tl.store(AllSrcPtr + tl.where(take, new_slot, 0), e, mask=take)

    has_slot = mask & (final_slot >= 0) & (final_slot < MAX_STAGED)
    sc_base = e * 4
    o1 = tl.load(HostScalarsPtr + sc_base + 0, mask=has_slot, other=1.0)
    o1g = tl.load(HostScalarsPtr + sc_base + 1, mask=has_slot, other=1.0)
    o2 = tl.load(HostScalarsPtr + sc_base + 2, mask=has_slot, other=1.0)
    ga = tl.load(HostScalarsPtr + sc_base + 3, mask=has_slot, other=1.0)
    safe_s = tl.where(has_slot, final_slot, 0)
    tl.store(DstO1Ptr + safe_s, o1, mask=has_slot)
    tl.store(DstO1GPtr + safe_s, o1g, mask=has_slot)
    tl.store(DstO2Ptr + safe_s, o2, mask=has_slot)
    tl.store(DstGaPtr + safe_s, ga, mask=has_slot)

    rem = tl.maximum(MAX_STAGED - base_off, 0)
    d_cnt = tl.minimum(tl.sum(is_delta, axis=0), rem)
    tl.store(DeltaCountPtr, d_cnt.to(tl.int32))
    tl.store(TotalCountPtr, (base_off + d_cnt).to(tl.int32))


@triton.jit
def _parallax_remap_cold_routes_kernel(
    IdsPtr,
    WeightsPtr,
    GlobalToR0Ptr,
    LiveSnapPtr,
    R0ToSlotPtr,
    T3IdsPtr,
    T3WPtr,
    TOTAL,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    COLD_SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(IdsPtr + offs, mask=mask, other=-1)
    w = tl.load(WeightsPtr + offs, mask=mask, other=0.0)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSnapPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    in_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    c_slot = tl.load(R0ToSlotPtr + tl.where(in_cold, r0, 0), mask=in_cold, other=-1)
    cold_ok = in_cold & (c_slot >= 0) & (c_slot < COLD_SENTINEL)
    tl.store(T3IdsPtr + offs, tl.where(cold_ok, c_slot, COLD_SENTINEL), mask=mask)
    tl.store(T3WPtr + offs, tl.where(cold_ok, w, 0.0), mask=mask)


@triton.jit
def _remap_dynamic_prefill_kernel(
    IdsPtr,
    WeightsPtr,
    GlobalToR0Ptr,
    LiveSnapPtr,
    ColdMapPtr,
    T1IdsPtr,
    T1WPtr,
    T3IdsPtr,
    T3WPtr,
    TOTAL: tl.constexpr,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(IdsPtr + offs, mask=mask, other=-1)
    w = tl.load(WeightsPtr + offs, mask=mask, other=0.0)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSnapPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    in_hbm = r0_ok & (hbm_slot >= 0)
    in_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    c_slot = tl.load(ColdMapPtr + tl.where(in_cold, r0, 0), mask=in_cold, other=-1)
    cold_ok = in_cold & (c_slot >= 0)
    tl.store(T1IdsPtr + offs, tl.where(in_hbm, hbm_slot, -1), mask=mask)
    tl.store(T1WPtr + offs, tl.where(in_hbm, w, 0.0), mask=mask)
    tl.store(T3IdsPtr + offs, tl.where(cold_ok, c_slot, -1), mask=mask)
    tl.store(T3WPtr + offs, tl.where(cold_ok, w, 0.0), mask=mask)


def stage_grace_indexed_experts_to_trtllm_slot(
    cute_experts,
    permuter: GraceToTrtllmPermuter,
    cold_ids: torch.Tensor,
    host_scalars: torch.Tensor,
    count: int,
    dst_w13: torch.Tensor,
    dst_s13: torch.Tensor,
    dst_w2: torch.Tensor,
    dst_s2: torch.Tensor,
    dst_out1: torch.Tensor,
    dst_out1_gate: torch.Tensor,
    dst_out2: torch.Tensor,
    dst_gate_alpha: torch.Tensor,
) -> None:
    """Copy ``count`` dynamically selected Grace ``CuteW4A16Experts`` rows + scalars into HBM ``TrtllmNvfp4`` slot."""
    _, w13_rows, w13_cols = cute_experts.w13.shape
    _, w2_rows, w2_cols = cute_experts.w2.shape
    storage13, storage2 = cute_experts.scale_storage
    s13_bytes = storage13.shape[1] * storage13.shape[2]
    s2_bytes = storage2.shape[1] * storage2.shape[2]

    if cute_experts.w13.device.type != "cuda":
        sel = cold_ids[:count].long()
        dst_w13[:count].copy_(cute_experts.w13.index_select(0, sel).index_select(1, permuter.w13_row_map.long()))
        dst_w2[:count].copy_(cute_experts.w2.index_select(0, sel).index_select(1, permuter.w2_row_map.long()))
        dst_s13[:count].view(count, -1).view(torch.uint8).copy_(
            storage13.index_select(0, sel).view(count, -1).index_select(1, permuter.s13_byte_map.long())
        )
        dst_s2[:count].view(count, -1).view(torch.uint8).copy_(
            storage2.index_select(0, sel).view(count, -1).index_select(1, permuter.s2_byte_map.long())
        )
        sc = host_scalars.index_select(0, sel)
        dst_out1[:count].copy_(sc[:, 0])
        dst_out1_gate[:count].copy_(sc[:, 1])
        dst_out2[:count].copy_(sc[:, 2])
        dst_gate_alpha[:count].copy_(sc[:, 3])
        return

    block_c = 1024
    _stage_permute_indexed_rows_kernel[(count, w13_rows, triton.cdiv(w13_cols, block_c))](
        cute_experts.w13,
        cold_ids,
        permuter.w13_row_map,
        dst_w13[:count],
        ROWS=w13_rows,
        COLS=w13_cols,
        BLOCK_C=block_c,
        num_warps=4,
    )
    _stage_permute_indexed_rows_kernel[(count, w2_rows, triton.cdiv(w2_cols, block_c))](
        cute_experts.w2,
        cold_ids,
        permuter.w2_row_map,
        dst_w2[:count],
        ROWS=w2_rows,
        COLS=w2_cols,
        BLOCK_C=block_c,
        num_warps=4,
    )
    block_b = 1024
    _stage_permute_indexed_bytes_kernel[(count, triton.cdiv(s13_bytes, block_b))](
        storage13.view(storage13.shape[0], -1),
        cold_ids,
        permuter.s13_byte_map,
        dst_s13[:count].view(torch.uint8).view(count, -1),
        PLANE_BYTES=s13_bytes,
        BLOCK_B=block_b,
        num_warps=4,
    )
    _stage_permute_indexed_bytes_kernel[(count, triton.cdiv(s2_bytes, block_b))](
        storage2.view(storage2.shape[0], -1),
        cold_ids,
        permuter.s2_byte_map,
        dst_s2[:count].view(torch.uint8).view(count, -1),
        PLANE_BYTES=s2_bytes,
        BLOCK_B=block_b,
        num_warps=4,
    )
    block_s = triton.next_power_of_2(max(32, count))
    _stage_copy_indexed_scalars_kernel[(1,)](
        host_scalars,
        cold_ids,
        dst_out1,
        dst_out1_gate,
        dst_out2,
        dst_gate_alpha,
        COUNT=count,
        BLOCK=block_s,
        num_warps=2,
    )


@dataclass(frozen=True)
class SparseHostRowMapping:
    """Sparse ``[pinned_count:]`` Grace host backing layout for one Rank-0 MoE layer.

    Allocates Grace host rows ONLY for movable + initially cold experts
    (``num_host = movable_count + cold_count``, e.g., ``32 + 122 = 154`` for 134/0/122):
      * ``r0 in [0, movable_count)``          -> movable experts initially in HBM slots ``[pinned_count, num_t1)``, ``host_row = r0``
      * ``r0 in [movable_count, num_host)``   -> initially cold Grace experts (``live_slot = -1``), ``host_row = r0``
      * ``r0 in [num_host, num_r0)``          -> pinned HBM-only experts in HBM slots ``[0, pinned_count)``, ``host_row = -1`` (never evicted)
    """

    pinned_globals: tuple[int, ...]
    movable_globals: tuple[int, ...]
    cold_globals: tuple[int, ...]
    host_globals: tuple[int, ...]
    global_to_r0: tuple[int, ...]
    live_slot_map: tuple[int, ...]
    slot_owner: tuple[int, ...]
    r0_to_host_row: tuple[int, ...]
    host_row_to_r0: tuple[int, ...]
    num_r0_experts: int
    num_hbm_slots: int
    num_host_experts: int
    pinned_count: int
    movable_count: int
    max_cold: int


def build_sparse_host_row_mapping(
    layer_place: LayerTierPlacement,
    *,
    movable_slots: int,
    spare_slots: int = 1,
) -> SparseHostRowMapping:
    """Build exact sparse Grace host row & HBM slot mappings without allocating pinned rows on Grace."""
    t1_all = layer_place.tier1_hbm
    t3_cold = layer_place.tier3_grace
    num_t1 = len(t1_all)
    num_movable = min(int(movable_slots), num_t1)
    num_pinned = num_t1 - num_movable
    pinned_globals = tuple(t1_all[:num_pinned])
    movable_globals = tuple(t1_all[num_pinned:])
    host_globals = (*movable_globals, *t3_cold)
    num_host = len(host_globals)
    num_r0 = num_host + num_pinned
    num_hbm_slots = num_t1 + int(spare_slots)

    g2r0 = [-1] * layer_place.num_experts
    for r0_idx, g_id in enumerate(host_globals):
        g2r0[g_id] = r0_idx
    for p_idx, g_id in enumerate(pinned_globals):
        g2r0[g_id] = num_host + p_idx

    live = [-1] * num_r0
    for i in range(num_movable):
        live[i] = num_pinned + i
    for p_idx in range(num_pinned):
        live[num_host + p_idx] = p_idx

    owner = [-1] * num_hbm_slots
    for p_idx in range(num_pinned):
        owner[p_idx] = num_host + p_idx
    for i in range(num_movable):
        owner[num_pinned + i] = i

    r0_to_host_row = tuple(list(range(num_host)) + [-1] * num_pinned)
    host_row_to_r0 = tuple(range(num_host))
    return SparseHostRowMapping(
        pinned_globals=pinned_globals,
        movable_globals=movable_globals,
        cold_globals=tuple(t3_cold),
        host_globals=host_globals,
        global_to_r0=tuple(g2r0),
        live_slot_map=tuple(live),
        slot_owner=tuple(owner),
        r0_to_host_row=r0_to_host_row,
        host_row_to_r0=host_row_to_r0,
        num_r0_experts=num_r0,
        num_hbm_slots=num_hbm_slots,
        num_host_experts=num_host,
        pinned_count=num_pinned,
        movable_count=num_movable,
        max_cold=len(t3_cold),
    )


@weight_container((
    "global_to_r0_map",
    "live_slot_map",
    "slot_owner",
    "layer_epoch",
    "host_scalars",
))
@dataclass(eq=False)
class KuiperDynamicTier:
    """Per-layer Stage 2 / TP1 Parallax dynamic HBM/Grace residency tables for one Rank-0 MoE layer.

    Rank-0 local expert indices ``0..num_r0_experts-1`` are split into:
      * ``0..num_host_experts-1``: movable + initially cold experts backed once in Grace
        (``TrtllmNvfp4Experts`` ``MajorK + F8_128x4`` when ``grace_preformatted_trtllm=True``,
        else ``CuteW4A16Experts`` for legacy TP2).
      * ``num_host_experts..num_r0_experts-1``: pinned HBM-only hot experts (``host_row = -1``, never evicted).
    """

    global_to_r0_map: torch.Tensor
    live_slot_map: torch.Tensor
    slot_owner: torch.Tensor
    layer_epoch: torch.Tensor
    host_scalars: torch.Tensor
    host_planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    plane_row_bytes: tuple[int, int, int, int]
    num_r0_experts: int
    num_hbm_slots: int
    num_host_experts: int
    max_cold: int
    max_predict_rows: int = 64
    mover_layer_idx: int = -1
    mover_binding_handle: int = 0
    queue_header: torch.Tensor | None = None
    predictor_binding: object | None = None
    grace_preformatted_trtllm: bool = False
    pinned_count: int = 0
    movable_count: int = 0
    r0_to_host_row: tuple[int, ...] = ()
    host_row_to_r0: tuple[int, ...] = ()

    @property
    def device_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.host_planes

    @property
    def experts(self) -> int:
        return self.num_r0_experts

    @property
    def hbm_slots(self) -> int:
        return self.num_hbm_slots

    @property
    def rows(self) -> int:
        return self.num_host_experts

    def bind_mover(self, dense_layer_idx: int, binding_handle: int, queue_header: torch.Tensor) -> None:
        self.mover_layer_idx = int(dense_layer_idx)
        self.mover_binding_handle = int(binding_handle)
        self.queue_header = queue_header


@weight_container((
    "cute",
    "trtllm",
    "trtllm_input_global_scale",
    "trtllm_output1_scale",
    "trtllm_output1_gate_scale",
    "trtllm_output2_scale",
    "trtllm_gate_alpha",
))
@dataclass(frozen=True, eq=False)
class GraceTier3Experts:
    """Single-copy Grace LPDDR5X C2C backing + HBM scalars.

    * Legacy TP2 (``grace_preformatted_trtllm=False``): ``cute`` holds ``CuteW4A16Experts``.
    * TP1 Parallax (``grace_preformatted_trtllm=True``): ``trtllm`` holds ``TrtllmNvfp4Experts``
      stored directly in ``MajorK + F8_128x4`` layout on Grace HOST_NUMA (zero permuter).
    """

    cute: object | None  # CuteW4A16Experts backed by CoreStorage.host_allocate(..., shared=False)
    trtllm_input_global_scale: torch.Tensor
    trtllm_output1_scale: torch.Tensor
    trtllm_output1_gate_scale: torch.Tensor
    trtllm_output2_scale: torch.Tensor
    trtllm_gate_alpha: torch.Tensor
    trtllm: object | None = None  # TrtllmNvfp4Experts backed directly by CoreStorage.host_allocate(..., shared=False)
    grace_preformatted_trtllm: bool = False

    @property
    def num_experts(self) -> int:
        if self.trtllm is not None:
            return int(self.trtllm.num_experts)
        assert self.cute is not None
        return int(self.cute.num_experts)


class GraceStageRing:
    """Option B2 2-slot HBM staging ring shared across all MoE layers on prefill (M > 64).

    Pre-allocated ONCE per Rank-0 model instance so TorchInductor's ``pool0``
    never allocates per-layer Grace staging buffers. Supports both static Tier-3
    and Stage 2 dynamic residency snapshots.
    """

    def __init__(
        self,
        *,
        max_experts: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device,
        permuter: GraceToTrtllmPermuter,
        max_r0_experts: int = 0,
        max_host_experts: int = 0,
    ):
        self.max_experts = int(max_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.device = torch.device(device)
        self.permuter = permuter
        self.max_r0_experts = int(max_r0_experts)
        self.max_host_experts = int(max_host_experts)

        self.slot_w13 = torch.zeros((2, max_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8, device=self.device)
        self.slot_s13 = torch.zeros((2, max_experts, 2 * intermediate_size, hidden_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
        self.slot_w2 = torch.zeros((2, max_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8, device=self.device)
        self.slot_s2 = torch.zeros((2, max_experts, hidden_size, intermediate_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
        self.order_token = torch.zeros((2,), dtype=torch.int32, device=self.device)

        self.slot_output1_scale = None
        self.slot_output1_gate_scale = None
        self.slot_output2_scale = None
        self.slot_gate_alpha = None
        self.slot_live_snapshot = None
        self.slot_cold_ids = None
        self.slot_cold_map = None
        self.slot_cold_count = None
        if self.max_r0_experts > 0:
            self.slot_output1_scale = torch.ones((2, max_experts), dtype=torch.float32, device=self.device)
            self.slot_output1_gate_scale = torch.ones((2, max_experts), dtype=torch.float32, device=self.device)
            self.slot_output2_scale = torch.ones((2, max_experts), dtype=torch.float32, device=self.device)
            self.slot_gate_alpha = torch.ones((2, max_experts), dtype=torch.float32, device=self.device)
            self.slot_live_snapshot = torch.full((2, self.max_r0_experts), -1, dtype=torch.int32, device=self.device)
            self.slot_cold_ids = torch.zeros((2, max_experts), dtype=torch.int32, device=self.device)
            self.slot_cold_map = torch.full((2, max(1, self.max_host_experts)), -1, dtype=torch.int32, device=self.device)
            self.slot_cold_count = torch.zeros((2, 1), dtype=torch.int32, device=self.device)

        self.layers: dict[int, GraceTier3Experts] = {}
        self.dynamic_layers: dict[int, KuiperDynamicTier] = {}
        self.handle = next(_STAGE_HANDLES)
        _STAGE_RINGS[self.handle] = self

        if self.device.type == "cuda":
            from cuda.bindings import driver as cuda

            with torch.cuda.device(self.device):
                status, stream_h = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if status != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create GraceStageRing stream: {status}")
                self.stream = torch.cuda.ExternalStream(int(stream_h), device=self.device)
                self.slot_ready = (torch.cuda.Event(), torch.cuda.Event())
                self.slot_consumed = (torch.cuda.Event(), torch.cuda.Event())
        else:
            self.stream = None
            self.slot_ready = self.slot_consumed = ()

    def register_layer(self, layer_idx: int, tier3: GraceTier3Experts, dynamic_tier: KuiperDynamicTier | None = None):
        limit = dynamic_tier.max_cold if dynamic_tier is not None else tier3.num_experts
        if limit > self.max_experts:
            raise ValueError(f"layer {layer_idx} Grace staged count {limit} exceeds ring {self.max_experts}")
        self.layers[layer_idx] = tier3
        if dynamic_tier is not None:
            if self.slot_live_snapshot is None:
                raise ValueError("dynamic layer requires GraceStageRing initialized with max_r0_experts > 0")
            self.dynamic_layers[layer_idx] = dynamic_tier

    def bound_trtllm_view(self, slot: int, tier3: GraceTier3Experts, dynamic_tier: KuiperDynamicTier | None = None):
        """Build a ``TrtllmNvfp4Experts`` view over ``slot`` (0 or 1) without extra HBM allocation."""
        from hyperflare_recipes.components.moe_sm103 import TrtllmNvfp4Experts

        if dynamic_tier is not None:
            n = dynamic_tier.max_cold
            return TrtllmNvfp4Experts(
                w13=self.slot_w13[slot, :n],
                w13_scale=self.slot_s13[slot, :n],
                w2=self.slot_w2[slot, :n],
                w2_scale=self.slot_s2[slot, :n],
                input_global_scale=tier3.trtllm_input_global_scale,
                output1_scale=self.slot_output1_scale[slot, :n],
                output1_gate_scale=self.slot_output1_gate_scale[slot, :n],
                output2_scale=self.slot_output2_scale[slot, :n],
                gate_alpha=self.slot_gate_alpha[slot, :n],
            )
        n = tier3.num_experts
        return TrtllmNvfp4Experts(
            w13=self.slot_w13[slot, :n],
            w13_scale=self.slot_s13[slot, :n],
            w2=self.slot_w2[slot, :n],
            w2_scale=self.slot_s2[slot, :n],
            input_global_scale=tier3.trtllm_input_global_scale,
            output1_scale=tier3.trtllm_output1_scale,
            output1_gate_scale=tier3.trtllm_output1_gate_scale,
            output2_scale=tier3.trtllm_output2_scale,
            gate_alpha=tier3.trtllm_gate_alpha,
        )

    @property
    def ring_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.slot_w13, self.slot_s13, self.slot_w2, self.slot_s2, self.order_token)

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        all_t = list(self.ring_tensors)
        for extra in (
            self.slot_output1_scale,
            self.slot_output1_gate_scale,
            self.slot_output2_scale,
            self.slot_gate_alpha,
            self.slot_live_snapshot,
            self.slot_cold_ids,
            self.slot_cold_map,
            self.slot_cold_count,
        ):
            if extra is not None:
                all_t.append(extra)
        return tuple(
            (t.data_ptr(), t.numel() * t.element_size())
            for t in all_t
            if t.device.type == "cuda"
        )

    def _run_prefetch_body(self, layer_idx: int, slot: int) -> None:
        tier3 = self.layers[layer_idx]
        dyn = self.dynamic_layers.get(layer_idx)
        if dyn is None:
            stage_grace_experts_to_trtllm_slot(
                tier3.cute,
                self.permuter,
                self.slot_w13[slot],
                self.slot_s13[slot],
                self.slot_w2[slot],
                self.slot_s2[slot],
            )
            return
        from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

        qhdr = dyn.queue_header if dyn.queue_header is not None else torch.empty((0,), dtype=torch.uint8, device=self.device)
        if self.device.type == "cuda" and dyn.mover_binding_handle > 0:
            _resolve_mover_binding(dyn.mover_binding_handle).launch_kuiper_prefill_snapshot(
                dyn.live_slot_map,
                dyn.layer_epoch,
                qhdr,
                self.slot_live_snapshot[slot],
                self.slot_cold_ids[slot],
                self.slot_cold_map[slot],
                self.slot_cold_count[slot],
                dyn.num_host_experts,
                dyn.max_cold,
            )
        else:
            # CPU / unbound fallback snapshot
            snap = dyn.live_slot_map.clone()
            self.slot_live_snapshot[slot, : dyn.num_r0_experts].copy_(snap)
            cold = torch.nonzero(snap[: dyn.num_host_experts] < 0, as_tuple=False).squeeze(-1)
            c = min(int(cold.numel()), dyn.max_cold)
            self.slot_cold_map[slot].fill_(-1)
            self.slot_cold_ids[slot].zero_()
            if c > 0:
                self.slot_cold_ids[slot, :c].copy_(cold[:c].to(torch.int32))
                self.slot_cold_map[slot, cold[:c]] = torch.arange(c, dtype=torch.int32, device=self.device)
            self.slot_cold_count[slot, 0] = c
        stage_grace_indexed_experts_to_trtllm_slot(
            tier3.cute,
            self.permuter,
            self.slot_cold_ids[slot],
            dyn.host_scalars,
            dyn.max_cold,
            self.slot_w13[slot],
            self.slot_s13[slot],
            self.slot_w2[slot],
            self.slot_s2[slot],
            self.slot_output1_scale[slot],
            self.slot_output1_gate_scale[slot],
            self.slot_output2_scale[slot],
            self.slot_gate_alpha[slot],
        )

    def do_prefetch(self, layer_idx: int, slot: int, first_in_graph: bool, reuse_slot: bool) -> None:
        if self.stream is None:
            self._run_prefetch_body(layer_idx, slot)
            return
        main = torch.cuda.current_stream(self.device)
        if first_in_graph:
            self.stream.wait_stream(main)
        if reuse_slot:
            self.stream.wait_event(self.slot_consumed[slot])
        with torch.cuda.stream(self.stream):
            self._run_prefetch_body(layer_idx, slot)
            self.slot_ready[slot].record(self.stream)

    def do_wait_slot(self, slot: int) -> None:
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_event(self.slot_ready[slot])

    def do_remap_dynamic(
        self,
        layer_idx: int,
        slot: int,
        ids: torch.Tensor,
        route_w: torch.Tensor,
        global_to_r0_map: torch.Tensor,
        t1_ids: torch.Tensor,
        t1_w: torch.Tensor,
        t3_ids: torch.Tensor,
        t3_w: torch.Tensor,
        num_experts: int,
    ) -> None:
        dyn = self.dynamic_layers[layer_idx]
        live_snap = self.slot_live_snapshot[slot]
        cold_map = self.slot_cold_map[slot]
        if ids.device.type != "cuda":
            valid = (ids >= 0) & (ids < num_experts)
            r0 = torch.where(valid, global_to_r0_map[torch.where(valid, ids, 0).long()], -1)
            r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_r0_experts)
            hbm = torch.where(r0_ok, live_snap[torch.where(r0_ok, r0, 0).long()], -1)
            in_hbm = r0_ok & (hbm >= 0)
            in_cold = r0_ok & (hbm < 0) & (r0 < dyn.num_host_experts)
            cs = torch.where(in_cold, cold_map[torch.where(in_cold, r0, 0).long()], -1)
            cold_ok = in_cold & (cs >= 0)
            t1_ids.copy_(torch.where(in_hbm, hbm, -1).to(torch.int32))
            t1_w.copy_(torch.where(in_hbm, route_w, torch.zeros_like(route_w)))
            t3_ids.copy_(torch.where(cold_ok, cs, -1).to(torch.int32))
            t3_w.copy_(torch.where(cold_ok, route_w, torch.zeros_like(route_w)))
            return
        total = ids.numel()
        block = 256
        _remap_dynamic_prefill_kernel[(triton.cdiv(total, block),)](
            ids,
            route_w,
            global_to_r0_map,
            live_snap,
            cold_map,
            t1_ids,
            t1_w,
            t3_ids,
            t3_w,
            TOTAL=total,
            NUM_GLOBAL=num_experts,
            NUM_R0=dyn.num_r0_experts,
            NUM_HOST=dyn.num_host_experts,
            BLOCK=block,
            num_warps=4,
        )

    def do_release_slot(self, layer_idx: int, slot: int, final_in_graph: bool) -> None:
        dyn = self.dynamic_layers.get(layer_idx)
        if dyn is not None and self.device.type == "cuda" and dyn.mover_binding_handle > 0:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            qhdr = dyn.queue_header if dyn.queue_header is not None else torch.empty((0,), dtype=torch.uint8, device=self.device)
            _resolve_mover_binding(dyn.mover_binding_handle).launch_kuiper_prefill_exit(dyn.layer_epoch, qhdr)
        if self.stream is not None:
            main = torch.cuda.current_stream(self.device)
            self.slot_consumed[slot].record(main)
            if final_in_graph:
                main.wait_stream(self.stream)


class Tier3OverlapStream:
    """Dedicated non-blocking CUDA stream allowing Tier-3 Grace C2C decode to overlap Tier-1 HBM + Shared MLP."""

    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.handle = next(_TIER3_STREAM_HANDLES)
        _TIER3_STREAMS[self.handle] = self
        if self.device.type == "cuda":
            from cuda.bindings import driver as cuda

            with torch.cuda.device(self.device):
                status, stream_h = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if status != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create Tier3OverlapStream: {status}")
                self.stream = torch.cuda.ExternalStream(int(stream_h), device=self.device)
                self.ev_start = torch.cuda.Event()
                self.ev_done = torch.cuda.Event()
        else:
            self.stream = None
            self.ev_start = self.ev_done = None

    def launch_c2c(
        self,
        a: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        scratch: torch.Tensor,
        buffers: list[torch.Tensor],
        plan_handle: int,
    ) -> None:
        from b12x.preparation.types import plan_from_handle, require_prepared

        plan = plan_from_handle(plan_handle)
        state = require_prepared(plan, plan.component_id, a.device)
        if self.stream is None:
            state.run(a, ids, weights, output, scratch, buffers)
            return
        main = torch.cuda.current_stream(self.device)
        self.ev_start.record(main)
        self.stream.wait_event(self.ev_start)
        with torch.cuda.stream(self.stream):
            state.run(a, ids, weights, output, scratch, buffers)
            self.ev_done.record(self.stream)

    def join_c2c(self) -> None:
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_event(self.ev_done)


@torch.library.custom_op("flare::grace_stage_prefetch", mutates_args=("slot_w13", "slot_s13", "slot_w2", "slot_s2", "order_token"))
def grace_stage_prefetch(
    slot_w13: torch.Tensor,
    slot_s13: torch.Tensor,
    slot_w2: torch.Tensor,
    slot_s2: torch.Tensor,
    order_token: torch.Tensor,
    ring_handle: int,
    layer_idx: int,
    slot: int,
    first_in_graph: bool,
    reuse_slot: bool,
) -> None:
    _STAGE_RINGS[ring_handle].do_prefetch(int(layer_idx), int(slot), bool(first_in_graph), bool(reuse_slot))


@grace_stage_prefetch.register_fake
def _fake_grace_stage_prefetch(
    slot_w13, slot_s13, slot_w2, slot_s2, order_token, ring_handle, layer_idx, slot, first_in_graph, reuse_slot
):
    pass


@torch.library.custom_op("flare::grace_stage_wait", mutates_args=("order_token",))
def grace_stage_wait(
    dependency: torch.Tensor,
    slot_w13: torch.Tensor,
    slot_s13: torch.Tensor,
    slot_w2: torch.Tensor,
    slot_s2: torch.Tensor,
    order_token: torch.Tensor,
    ring_handle: int,
    slot: int,
) -> None:
    del dependency, slot_w13, slot_s13, slot_w2, slot_s2, order_token
    _STAGE_RINGS[ring_handle].do_wait_slot(int(slot))


@grace_stage_wait.register_fake
def _fake_grace_stage_wait(dependency, slot_w13, slot_s13, slot_w2, slot_s2, order_token, ring_handle, slot):
    pass


@torch.library.custom_op(
    "flare::grace_stage_remap_dynamic",
    mutates_args=("t1_ids", "t1_w", "t3_ids", "t3_w"),
)
def grace_stage_remap_dynamic(
    ids: torch.Tensor,
    route_w: torch.Tensor,
    global_to_r0_map: torch.Tensor,
    order_token: torch.Tensor,
    t1_ids: torch.Tensor,
    t1_w: torch.Tensor,
    t3_ids: torch.Tensor,
    t3_w: torch.Tensor,
    ring_handle: int,
    layer_idx: int,
    slot: int,
    num_experts: int,
) -> None:
    del order_token
    _STAGE_RINGS[ring_handle].do_remap_dynamic(
        int(layer_idx),
        int(slot),
        ids,
        route_w,
        global_to_r0_map,
        t1_ids,
        t1_w,
        t3_ids,
        t3_w,
        int(num_experts),
    )


@grace_stage_remap_dynamic.register_fake
def _fake_grace_stage_remap_dynamic(
    ids, route_w, global_to_r0_map, order_token, t1_ids, t1_w, t3_ids, t3_w, ring_handle, layer_idx, slot, num_experts
):
    pass


@torch.library.custom_op("flare::grace_stage_release", mutates_args=("order_token",))
def grace_stage_release(
    tier3_output: torch.Tensor,
    order_token: torch.Tensor,
    ring_handle: int,
    layer_idx: int,
    slot: int,
    final_in_graph: bool,
) -> None:
    del tier3_output, order_token
    _STAGE_RINGS[ring_handle].do_release_slot(int(layer_idx), int(slot), bool(final_in_graph))


@grace_stage_release.register_fake
def _fake_grace_stage_release(tier3_output, order_token, ring_handle, layer_idx, slot, final_in_graph):
    pass


@torch.library.custom_op("flare::tier3_c2c_async_launch", mutates_args=("output", "scratch", "buffers"))
def tier3_c2c_async_launch(
    a: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    output: torch.Tensor,
    scratch: torch.Tensor,
    buffers: list[torch.Tensor],
    plan_handle: int,
    stream_handle: int,
) -> None:
    _TIER3_STREAMS[stream_handle].launch_c2c(a, ids, weights, output, scratch, buffers, int(plan_handle))


@tier3_c2c_async_launch.register_fake
def _fake_tier3_c2c_async_launch(a, ids, weights, output, scratch, buffers, plan_handle, stream_handle):
    pass


@torch.library.custom_op("flare::tier3_c2c_async_join", mutates_args=("output",))
def tier3_c2c_async_join(
    output: torch.Tensor,
    a: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scratch: torch.Tensor,
    buffers: list[torch.Tensor],
    stream_handle: int,
) -> None:
    del output, a, ids, weights, scratch, buffers
    _TIER3_STREAMS[stream_handle].join_c2c()


@tier3_c2c_async_join.register_fake
def _fake_tier3_c2c_async_join(output, a, ids, weights, scratch, buffers, stream_handle):
    pass


# ---------------------------------------------------------------------------
# Route Remapping & Prepared 3-Tier / Peer MoE Execution
# ---------------------------------------------------------------------------


def remap_routes_for_tier(
    ids: torch.Tensor,
    weights: torch.Tensor,
    tier_map: torch.Tensor,
    *,
    num_experts: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap global expert IDs ``0..255`` to tier-local IDs ``0..E_tier-1`` (-1 with weight 0 outside)."""
    valid = (ids >= 0) & (ids < num_experts)
    safe = torch.where(valid, ids, 0).to(torch.int64)
    local_ids = torch.where(valid, tier_map[safe], -1).to(torch.int32)
    local_weights = torch.where(local_ids >= 0, weights, torch.zeros_like(weights))
    return local_ids.contiguous(), local_weights.contiguous()


def build_grace_cute_w4a16_experts(
    w13_gpu: torch.Tensor,
    s13_gpu: torch.Tensor,
    w2_gpu: torch.Tensor,
    s2_gpu: torch.Tensor,
    scale_vectors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    host_allocator,
    layer_name: str,
    device: torch.device,
    shared_a1: torch.Tensor | None = None,
) -> GraceTier3Experts:
    """Prepare ``CuteW4A16Experts`` on GPU, move bulk planes into Grace C2C MappedHost, and keep HBM scalars."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from hyperflare_recipes.components.moe_sm103 import CuteW4A16Experts, prepare_cute_w4a16_experts

    w13_g, w2_g, a1, a2 = scale_vectors
    temp_cute = prepare_cute_w4a16_experts(w13_gpu, s13_gpu, w2_gpu, s2_gpu, w13_g, w2_g)
    storage13_gpu, storage2_gpu = temp_cute.scale_storage
    experts, rows13, cols13 = temp_cute.w13.shape
    hidden = temp_cute.w2.shape[1]
    intermediate = rows13 // 2

    def aligned(n: int) -> int:
        return (n + 255) // 256 * 256

    b_w13 = temp_cute.w13.numel()
    b_w2 = temp_cute.w2.numel()
    b_s13 = storage13_gpu.numel()
    b_s2 = storage2_gpu.numel()
    off_w13 = 0
    off_w2 = aligned(off_w13 + b_w13)
    off_s13 = aligned(off_w2 + b_w2)
    off_s2 = aligned(off_s13 + b_s13)
    total_bytes = aligned(off_s2 + b_s2)

    if host_allocator is not None:
        region = host_allocator(f"{layer_name}.grace_experts", (total_bytes,), torch.uint8, shared=False)
        buf = region.device_view
    else:
        buf = persistent_empty((total_bytes,), dtype=torch.uint8, device=device)

    c2c_w13 = buf[off_w13 : off_w13 + b_w13].view(temp_cute.w13.shape)
    c2c_w2 = buf[off_w2 : off_w2 + b_w2].view(temp_cute.w2.shape)
    c2c_s13 = buf[off_s13 : off_s13 + b_s13].view(storage13_gpu.shape)
    c2c_s2 = buf[off_s2 : off_s2 + b_s2].view(storage2_gpu.shape)

    c2c_w13.copy_(temp_cute.w13)
    c2c_w2.copy_(temp_cute.w2)
    c2c_s13.copy_(storage13_gpu)
    c2c_s2.copy_(storage2_gpu)
    torch.cuda.synchronize(device)

    for t in (c2c_w13, c2c_w2, c2c_s13, c2c_s2, temp_cute.w13_alpha, temp_cute.w2_alpha):
        record_numeric_tensor(t)

    grace_cute = CuteW4A16Experts(
        w13=c2c_w13,
        w13_scale=convert_sf_to_mma_layout(
            c2c_s13.view(-1), m=2 * intermediate, k=hidden, num_groups=experts, sf_vec_size=16
        ),
        w13_alpha=temp_cute.w13_alpha,
        w2=c2c_w2,
        w2_scale=convert_sf_to_mma_layout(
            c2c_s2.view(-1), m=hidden, k=intermediate, num_groups=experts, sf_vec_size=16
        ),
        w2_alpha=temp_cute.w2_alpha,
        scale_storage=(c2c_s13, c2c_s2),
        swiglu_limit=None,
    )

    # Compute exact TrtllmNvfp4Experts HBM scalars with shared_input_scale=True.
    a1_shared = a1.min().reshape(1) if shared_a1 is None else shared_a1.reshape(1)
    gate = w13_g.to(torch.float64) / a1_shared.to(torch.float64)
    a2_f64 = a2.to(torch.float64)
    w2_f64 = w2_g.to(torch.float64)

    def hbm_vec(vals: torch.Tensor) -> torch.Tensor:
        t = persistent_copy(vals.to(dtype=torch.float32, device=device))
        record_numeric_tensor(t)
        return t

    return GraceTier3Experts(
        cute=grace_cute,
        trtllm_input_global_scale=hbm_vec(a1_shared),
        trtllm_output1_scale=hbm_vec(a2_f64 * gate),
        trtllm_output1_gate_scale=hbm_vec(gate),
        trtllm_output2_scale=hbm_vec(w2_f64 / a2_f64),
        trtllm_gate_alpha=hbm_vec(torch.ones((experts,), dtype=torch.float32)),
        trtllm=None,
        grace_preformatted_trtllm=False,
    )


def prepare_transient_trtllm_nvfp4_experts(w13, s13, w2, s2, scale_vectors):
    """Delegate to ``moe_sm103.prepare_trtllm_nvfp4_experts(..., persistent=False)``."""
    from hyperflare_recipes.components.moe_sm103 import prepare_trtllm_nvfp4_experts

    return prepare_trtllm_nvfp4_experts(w13, s13, w2, s2, scale_vectors, persistent=False)


def build_grace_trtllm_nvfp4_experts_from_parts(
    *,
    movable_trtllm=None,
    movable_slice: slice | None = None,
    cold_trtllm,
    host_allocator,
    layer_name: str,
    device: torch.device,
) -> GraceTier3Experts:
    """Pack preformatted ``TrtllmNvfp4Experts`` (``MajorK + F8_128x4``) movable + cold slices into Grace HOST_NUMA.

    Avoids allocating a redundant ``[num_host]`` transient HBM buffer during weight load by
    copying ``movable_trtllm[movable_slice]`` into host rows ``[0:num_movable]`` and
    ``cold_trtllm`` into host rows ``[num_movable:num_host]``.
    """
    from hyperflare_recipes.components.moe_sm103 import TrtllmNvfp4Experts

    n_mov = 0
    if movable_trtllm is not None and movable_slice is not None:
        m_w13 = movable_trtllm.w13[movable_slice]
        m_s13 = movable_trtllm.w13_scale[movable_slice]
        m_w2 = movable_trtllm.w2[movable_slice]
        m_s2 = movable_trtllm.w2_scale[movable_slice]
        m_o1 = movable_trtllm.output1_scale[movable_slice]
        m_o1g = movable_trtllm.output1_gate_scale[movable_slice]
        m_o2 = movable_trtllm.output2_scale[movable_slice]
        m_ga = movable_trtllm.gate_alpha[movable_slice]
        n_mov = int(m_w13.shape[0])
    else:
        m_w13 = m_s13 = m_w2 = m_s2 = m_o1 = m_o1g = m_o2 = m_ga = None

    n_cold = int(cold_trtllm.w13.shape[0])
    num_host = n_mov + n_cold
    if num_host <= 0:
        raise ValueError(f"{layer_name}: Grace TrtllmNvfp4 backing requires at least one host expert")

    w13_shape = (num_host, *cold_trtllm.w13.shape[1:])
    s13_shape = (num_host, *cold_trtllm.w13_scale.shape[1:])
    w2_shape = (num_host, *cold_trtllm.w2.shape[1:])
    s2_shape = (num_host, *cold_trtllm.w2_scale.shape[1:])

    def aligned(n: int) -> int:
        return (n + 255) // 256 * 256

    b_w13 = int(torch.Size(w13_shape).numel()) * cold_trtllm.w13.element_size()
    b_s13 = int(torch.Size(s13_shape).numel()) * cold_trtllm.w13_scale.element_size()
    b_w2 = int(torch.Size(w2_shape).numel()) * cold_trtllm.w2.element_size()
    b_s2 = int(torch.Size(s2_shape).numel()) * cold_trtllm.w2_scale.element_size()

    off_w13 = 0
    off_s13 = aligned(off_w13 + b_w13)
    off_w2 = aligned(off_s13 + b_s13)
    off_s2 = aligned(off_w2 + b_w2)
    total_bytes = aligned(off_s2 + b_s2)

    if host_allocator is not None:
        region = host_allocator(f"{layer_name}.grace_trtllm_experts", (total_bytes,), torch.uint8, shared=False)
        buf = region.device_view
    else:
        buf = persistent_empty((total_bytes,), dtype=torch.uint8, device=device)

    c2c_w13 = buf[off_w13 : off_w13 + b_w13].view(cold_trtllm.w13.dtype).view(w13_shape)
    c2c_s13 = buf[off_s13 : off_s13 + b_s13].view(cold_trtllm.w13_scale.dtype).view(s13_shape)
    c2c_w2 = buf[off_w2 : off_w2 + b_w2].view(cold_trtllm.w2.dtype).view(w2_shape)
    c2c_s2 = buf[off_s2 : off_s2 + b_s2].view(cold_trtllm.w2_scale.dtype).view(s2_shape)

    if n_mov > 0:
        c2c_w13[:n_mov].copy_(m_w13)
        c2c_s13[:n_mov].copy_(m_s13)
        c2c_w2[:n_mov].copy_(m_w2)
        c2c_s2[:n_mov].copy_(m_s2)
    if n_cold > 0:
        c2c_w13[n_mov:].copy_(cold_trtllm.w13)
        c2c_s13[n_mov:].copy_(cold_trtllm.w13_scale)
        c2c_w2[n_mov:].copy_(cold_trtllm.w2)
        c2c_s2[n_mov:].copy_(cold_trtllm.w2_scale)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    def _cat_hbm(mov_t: torch.Tensor | None, cold_t: torch.Tensor) -> torch.Tensor:
        if mov_t is not None and n_mov > 0:
            merged = torch.cat((mov_t, cold_t), dim=0).contiguous()
        else:
            merged = cold_t.contiguous()
        out = persistent_copy(merged.to(dtype=torch.float32, device=device))
        record_numeric_tensor(out)
        return out

    a1_shared = persistent_copy(cold_trtllm.input_global_scale.reshape(1).to(dtype=torch.float32, device=device))
    record_numeric_tensor(a1_shared)
    o1 = _cat_hbm(m_o1, cold_trtllm.output1_scale)
    o1g = _cat_hbm(m_o1g, cold_trtllm.output1_gate_scale)
    o2 = _cat_hbm(m_o2, cold_trtllm.output2_scale)
    ga = _cat_hbm(m_ga, cold_trtllm.gate_alpha)

    for t in (c2c_w13, c2c_s13, c2c_w2, c2c_s2):
        record_numeric_tensor(t)

    grace_trtllm = TrtllmNvfp4Experts(
        w13=c2c_w13,
        w13_scale=c2c_s13,
        w2=c2c_w2,
        w2_scale=c2c_s2,
        input_global_scale=a1_shared,
        output1_scale=o1,
        output1_gate_scale=o1g,
        output2_scale=o2,
        gate_alpha=ga,
    )
    return GraceTier3Experts(
        cute=None,
        trtllm_input_global_scale=a1_shared,
        trtllm_output1_scale=o1,
        trtllm_output1_gate_scale=o1g,
        trtllm_output2_scale=o2,
        trtllm_gate_alpha=ga,
        trtllm=grace_trtllm,
        grace_preformatted_trtllm=True,
    )


def build_grace_trtllm_nvfp4_experts(
    w13_gpu: torch.Tensor,
    s13_gpu: torch.Tensor,
    w2_gpu: torch.Tensor,
    s2_gpu: torch.Tensor,
    scale_vectors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    host_allocator,
    layer_name: str,
    device: torch.device,
    shared_a1: torch.Tensor | None = None,
) -> GraceTier3Experts:
    """Prepare ``TrtllmNvfp4Experts`` (``MajorK + F8_128x4``) on GPU and copy directly into Grace HOST_NUMA."""
    w13_g, w2_g, a1, a2 = scale_vectors
    if shared_a1 is not None:
        a1 = torch.full_like(a1, float(shared_a1.reshape(-1)[0].item()))
    temp_trtllm = prepare_transient_trtllm_nvfp4_experts(w13_gpu, s13_gpu, w2_gpu, s2_gpu, (w13_g, w2_g, a1, a2))
    return build_grace_trtllm_nvfp4_experts_from_parts(
        movable_trtllm=None,
        movable_slice=None,
        cold_trtllm=temp_trtllm,
        host_allocator=host_allocator,
        layer_name=layer_name,
        device=device,
    )


@cache
def _trtllm_module():
    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module

    return get_trtllm_moe_sm100_module().moe_op


@cache
def _trtllm_extra_moe_args(device: torch.device) -> tuple:
    """Probe FlashInfer's trtllm_fp4_block_scale_moe ABI once per device (handles extra tail args)."""
    from flashinfer.tllm_enums import ActivationType, RoutingInputMode, RoutingMethodType

    with torch.cuda.device(device):
        tactics = PreparedTrtllmTierRunner.valid_tactics(
            num_tokens=1,
            num_local_experts=1,
            hidden_size=256,
            intermediate_size=256,
            top_k=1,
            activation="swiglu",
        )
        if not tactics:
            raise RuntimeError("no valid trtllm-gen FP4 MoE tactic for the one-token ABI probe")
        ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
        weights = torch.zeros((1, 1), dtype=torch.float32, device=device)
        x_fp4 = torch.zeros((1, 128), dtype=torch.uint8, device=device)
        x_sf = torch.zeros((1, 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        w13 = torch.zeros((1, 512, 128), dtype=torch.uint8, device=device)
        s13 = torch.zeros((1, 512, 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        w2 = torch.zeros((1, 256, 128), dtype=torch.uint8, device=device)
        s2 = torch.zeros((1, 256, 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        sc = torch.zeros((1,), dtype=torch.float32, device=device)
        out = torch.zeros((1, 256), dtype=torch.bfloat16, device=device)
        args = (
            int(RoutingInputMode.UnpackedPrecomputed), None, ids, weights, None, x_fp4, x_sf,
            w13, s13, None, None, sc, None, None,
            w2, s2, None, sc, sc, sc,
            None, 2, 1, 0, None, None, 256, 0,
            1, None, int(RoutingMethodType.Renormalize), True, True,
            int(ActivationType.Swiglu), out, list(tactics[0]),
            True, None, [], [], False, None, None,
        )
        try:
            _trtllm_module().trtllm_fp4_block_scale_moe(*args, None, False, 0)
            return (None, False, 0)
        except TypeError:
            _trtllm_module().trtllm_fp4_block_scale_moe(*args)
            return ()


@cache
def _fp4_quantizer_module():
    from flashinfer.jit.fp4_quantization import gen_fp4_quantization_sm103_module

    return gen_fp4_quantization_sm103_module().build_and_load()


@torch.library.custom_op("flare::fp4_quantize_sm103", mutates_args=("x_fp4", "x_sf_raw"))
def _fp4_quantize_sm103_op(
    x_bf16: torch.Tensor,
    input_global_scale: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf_raw: torch.Tensor,
) -> None:
    _fp4_quantizer_module().fp4_quantize(
        x_bf16.contiguous(),
        input_global_scale,
        x_fp4,
        x_sf_raw,
        16,
        False,
        False,
        False,
        False,
        True,
        0,
    )


@_fp4_quantize_sm103_op.register_fake
def _fake_fp4_quantize_sm103_op(x_bf16, input_global_scale, x_fp4, x_sf_raw) -> None:
    pass


def quantize_bf16_activations_nvfp4(
    x_bf16: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``[M, H]`` activations to SM103 FlashInfer ``(x_fp4, x_sf)``."""
    tokens, hidden = x_bf16.shape
    x_fp4 = torch.empty((tokens, hidden // 2), dtype=torch.uint8, device=x_bf16.device)
    padded_rows = ((tokens + 127) // 128) * 128
    x_sf_raw = torch.empty((padded_rows, hidden // 16), dtype=torch.uint8, device=x_bf16.device)
    _fp4_quantize_sm103_op(x_bf16, input_global_scale, x_fp4, x_sf_raw)
    return x_fp4, x_sf_raw[:tokens].view(torch.float8_e4m3fn)


class PreparedTrtllmTierRunner:
    """CUDA-graph-safe FlashInfer trtllm-gen W4A4 tier runner supporting ``> 128`` HBM slots.

    Adopts ``inkling2_parallax``'s exact sentinel pattern:
      * ``num_global_experts = num_local_experts + 1`` so masked routes carry ID
        ``num_local_experts`` (weight ``0.0``), removing any ``<= 128`` static slot cliff
        (works cleanly for ``hbm_slots = 135``, ``127``, ``126``, ``134``).
      * Queries ``trtllm_moe_max_da_multi_tile_tokens(num_global_experts)`` dynamically and
        falls back to native routing (``_use_da = False``, empty metadata/body lists) for
        large prefill token capacities.
      * Carves DA ``body_buffers`` from one shared ``body_arena`` across serialized layers.
    """

    def __init__(
        self,
        *,
        num_tokens: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        device: torch.device,
        tactic: tuple[int, int] | None = None,
        template_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        body_arena: torch.Tensor | None = None,
        activation: str = "swiglu",
    ):
        from flashinfer.fused_moe.core import trtllm_moe_allocate_routing_metadata
        from flashinfer.tllm_enums import ActivationType, RoutingInputMode, RoutingMethodType

        self.num_tokens = int(num_tokens)
        self.num_local_experts = int(num_local_experts)
        self.num_global_experts = self.num_local_experts + 1  # sentinel expert for masked routes
        self.sentinel_id = self.num_local_experts
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.top_k = int(top_k)
        self.device = torch.device(device)
        self.moe = _trtllm_module().trtllm_fp4_block_scale_moe
        self.populate = _trtllm_module().trtllm_moe_populate_routing_metadata_multi_tile
        self.routing_mode = int(RoutingInputMode.UnpackedPrecomputed)
        self.routing_method = int(RoutingMethodType.Renormalize)
        self.activation_name = str(activation).lower()
        if self.activation_name == "swiglu":
            self.activation = int(ActivationType.Swiglu)
        elif self.activation_name == "situ":
            self.activation = int(ActivationType.Situ)
        else:
            raise ValueError(f"unsupported activation={activation!r}; expected 'swiglu' or 'situ'")

        if tactic is None:
            configs = self.valid_tactics(
                num_tokens=self.num_tokens,
                num_local_experts=self.num_local_experts,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                activation=self.activation_name,
            )
            if not configs:
                raise RuntimeError(
                    f"no valid trtllm-gen FP4 MoE configs for tokens={self.num_tokens}, "
                    f"local_experts={self.num_local_experts}, H={self.hidden_size}, I={self.intermediate_size}"
                )
            tactic = configs[0]
        self.tactic = [int(tactic[0]), int(tactic[1])]

        from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module

        max_da_query = (
            getattr(_trtllm_module(), "trtllm_moe_max_da_multi_tile_tokens", None)
            or getattr(get_trtllm_moe_sm100_module(), "trtllm_moe_max_da_multi_tile_tokens", None)
        )
        max_da_tokens = int(max_da_query(self.num_global_experts)) if max_da_query is not None else 0
        _, _, self._use_da = compute_trtllm_sentinel_config(
            self.num_local_experts,
            self.num_tokens,
            max_da_tokens=max_da_tokens,
        )
        self.metadata_buffers: list[torch.Tensor] | None = None
        self.body_buffers: list[torch.Tensor] | None = None
        self._owns_body_buffers = False
        probe_device = self.device
        if probe_device.index is None:
            probe_device = torch.device("cuda", torch.cuda.current_device())
        self._extra_moe_args = _trtllm_extra_moe_args(probe_device)

        self.handle = next(_TRTLLM_RUNNER_HANDLES)
        _TRTLLM_RUNNERS[self.handle] = self

        if not self._use_da:
            return

        ids = torch.zeros((self.num_tokens, self.top_k), dtype=torch.int32, device=self.device)
        weights = torch.ones((self.num_tokens, self.top_k), dtype=torch.float32, device=self.device)
        meta = trtllm_moe_allocate_routing_metadata(
            ids,
            num_experts=self.num_global_experts,
            top_k=self.top_k,
            local_expert_offset=0,
            num_local_experts=self.num_local_experts,
            tile_n=self.tactic[0],
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            topk_weights=weights,
        )
        self.metadata_buffers = list(meta.tensors())
        x_fp4 = torch.empty((self.num_tokens, self.hidden_size // 2), dtype=torch.uint8, device=self.device)
        x_sf = torch.empty((self.num_tokens, self.hidden_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
        if template_weights is not None:
            w13, s13, w2, s2, sc = template_weights
        else:
            w13 = torch.empty((self.num_local_experts, 2 * self.intermediate_size, self.hidden_size // 2), dtype=torch.uint8, device=self.device)
            s13 = torch.empty((self.num_local_experts, 2 * self.intermediate_size, self.hidden_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
            w2 = torch.empty((self.num_local_experts, self.hidden_size, self.intermediate_size // 2), dtype=torch.uint8, device=self.device)
            s2 = torch.empty((self.num_local_experts, self.hidden_size, self.intermediate_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
            sc = torch.ones((self.num_local_experts,), dtype=torch.float32, device=self.device)
        beta_tpl = sc if self.activation_name == "situ" else None
        out = torch.empty((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        moe_args = (
            self.routing_mode, None, ids, weights, None, x_fp4, x_sf,
            w13, s13, None, None, sc, beta_tpl, None,
            w2, s2, None, sc, sc, sc,
            None, self.num_global_experts, self.top_k, 0, None, None, self.intermediate_size, 0,
            self.num_local_experts, None, self.routing_method, True, True, self.activation, out, self.tactic,
            True, None, self.metadata_buffers, [], True, None, None,
        )
        body = self.moe(*moe_args, *self._extra_moe_args)
        body_specs = [
            (tuple(t.shape), t.dtype, t.numel() * t.element_size())
            for t in (item if isinstance(item, torch.Tensor) else torch.from_dlpack(item) for item in body)
        ]
        if body_arena is not None:
            needed = sum(((nb + 255) // 256) * 256 for _, _, nb in body_specs if nb > 0)
            if needed <= body_arena.nbytes:
                bufs = []
                off = 0
                for shape, dtype, nb in body_specs:
                    if nb == 0:
                        bufs.append(torch.empty(shape, dtype=dtype, device=self.device))
                    else:
                        bufs.append(body_arena[off : off + nb].view(dtype).view(shape))
                        off += ((nb + 255) // 256) * 256
                self.body_buffers = bufs
                self._owns_body_buffers = False
                return
        self.body_buffers = [
            torch.empty(shape, dtype=dtype, device=self.device) for shape, dtype, _ in body_specs
        ]
        self._owns_body_buffers = True

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        ranges: list[tuple[int, int]] = []
        if self.metadata_buffers:
            for t in self.metadata_buffers:
                if isinstance(t, torch.Tensor) and t.device.type == "cuda" and t.numel() > 0:
                    ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
        if self._owns_body_buffers and self.body_buffers:
            for t in self.body_buffers:
                if isinstance(t, torch.Tensor) and t.device.type == "cuda" and t.numel() > 0:
                    ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
        return tuple(ranges)

    @staticmethod
    def valid_tactics(
        *,
        num_tokens: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        activation: str = "swiglu",
    ) -> list[tuple[int, int]]:
        from flashinfer.tllm_enums import ActivationType, DtypeTrtllmGen, Fp8QuantizationType, WeightLayout

        act_id = int(ActivationType.Situ) if str(activation).lower() == "situ" else int(ActivationType.Swiglu)
        num_global_experts = int(num_local_experts) + 1
        args_base = (
            int(DtypeTrtllmGen.E2m1),
            int(DtypeTrtllmGen.E2m1),
            int(Fp8QuantizationType.NoneFp8),
            int(top_k),
            int(hidden_size),
            int(hidden_size),
            int(intermediate_size),
        )
        args_tail = (
            act_id,
            True,
            int(WeightLayout.MajorK),
            False,
            int(num_tokens),
            False,
        )
        try:
            configs = _trtllm_module().trtllm_get_valid_moe_configs(
                *args_base, num_global_experts, int(num_local_experts), *args_tail
            )
        except TypeError:
            configs = _trtllm_module().trtllm_get_valid_moe_configs(
                *args_base, int(num_local_experts), *args_tail
            )
        return [(int(c[0]), int(c[1])) for c in configs]

    def run(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        output1_scale: torch.Tensor,
        output1_gate_scale: torch.Tensor,
        output2_scale: torch.Tensor,
        gate_alpha: torch.Tensor,
        output: torch.Tensor,
        *,
        gate_beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._use_da:
            assert self.metadata_buffers is not None and self.body_buffers is not None
            self.metadata_buffers[3] = topk_weights
            self.populate(
                topk_ids,
                self.num_global_experts,
                self.top_k,
                0,
                self.num_local_experts,
                [self.tactic[0]],
                self.metadata_buffers,
                self.routing_mode,
                topk_weights,
            )
        self.moe(
            self.routing_mode, None, topk_ids, topk_weights, None, x_fp4, x_sf,
            w13, w13_scale, None, None, gate_alpha, gate_beta, None,
            w2, w2_scale, None, output1_scale, output1_gate_scale, output2_scale,
            None, self.num_global_experts, self.top_k, 0, None, None, self.intermediate_size, 0,
            self.num_local_experts, None, self.routing_method, True, True, self.activation, output, self.tactic,
            True, None, self.metadata_buffers if self._use_da else [],
            self.body_buffers if self._use_da else [], False, None, None,
            *self._extra_moe_args,
        )
        return output


@torch.library.custom_op("flare::trtllm_tier_run", mutates_args=("output",))
def trtllm_tier_run(
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    output1_scale: torch.Tensor,
    output1_gate_scale: torch.Tensor,
    output2_scale: torch.Tensor,
    gate_alpha: torch.Tensor,
    output: torch.Tensor,
    runner_handle: int,
) -> None:
    _TRTLLM_RUNNERS[int(runner_handle)].run(
        x_fp4,
        x_sf,
        topk_ids,
        topk_weights,
        w13,
        w13_scale,
        w2,
        w2_scale,
        output1_scale,
        output1_gate_scale,
        output2_scale,
        gate_alpha,
        output,
    )


@trtllm_tier_run.register_fake
def _fake_trtllm_tier_run(
    x_fp4,
    x_sf,
    topk_ids,
    topk_weights,
    w13,
    w13_scale,
    w2,
    w2_scale,
    output1_scale,
    output1_gate_scale,
    output2_scale,
    gate_alpha,
    output,
    runner_handle,
) -> None:
    pass


class ParallaxPrefillStager:
    """1-buffer pre-attention selective raw 4-plane 1D TMA prefill stager (zero CSF, ~2.5 GiB).

    Replaces the 2-buffer ``GraceStageRing`` on 1-GPU GB300 TP1 Parallax where Grace backing
    experts are stored directly in ``TrtllmNvfp4Experts`` ``MajorK + F8_128x4`` layout.

    * Pre-attention (``M >= 1024``): subsamples up to 2048 rows, predicts cold experts, and
      dispatches ``parallax_stage_selective`` to the 8-SM mover while MLA attention runs.
    * Post-attention: snapshots ``live_slot_map`` under Dekker RCU, compacts only unpredicted
      delta cold experts into ``[pred_count..total_count-1]``, dispatches delta TMA overlapping
      Shared MLP + HBM MoE, waits on pred+delta TMA, and executes staged Cold ``PreparedTrtllmTierRunner``.
    * 100% static-shape & CUDA-graph-capturable (zero ``.item()``, zero ``torch.nonzero``).
    """

    def __init__(
        self,
        *,
        max_staged_rows: int,
        hidden_size: int,
        intermediate_size: int,
        max_r0_experts: int,
        max_host_experts: int,
        device: torch.device,
        body_arena: torch.Tensor | None = None,
    ):
        self.num_buffers = 1
        self.max_staged_rows = int(max_staged_rows)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.max_r0_experts = int(max_r0_experts)
        self.max_host_experts = int(max_host_experts)
        self.device = torch.device(device)
        self.body_arena = body_arena

        def aligned(n: int) -> int:
            return (n + 255) // 256 * 256

        w13_shape = (self.max_staged_rows, 2 * self.intermediate_size, self.hidden_size // 2)
        s13_shape = (self.max_staged_rows, 2 * self.intermediate_size, self.hidden_size // 16)
        w2_shape = (self.max_staged_rows, self.hidden_size, self.intermediate_size // 2)
        s2_shape = (self.max_staged_rows, self.hidden_size, self.intermediate_size // 16)

        b_w13 = int(torch.Size(w13_shape).numel())
        b_s13 = int(torch.Size(s13_shape).numel())
        b_w2 = int(torch.Size(w2_shape).numel())
        b_s2 = int(torch.Size(s2_shape).numel())
        off_w13 = 0
        off_s13 = aligned(off_w13 + b_w13)
        off_w2 = aligned(off_s13 + b_s13)
        off_s2 = aligned(off_w2 + b_w2)
        total_bytes = aligned(off_s2 + b_s2)
        self.arena_bytes = total_bytes

        self.arena = torch.zeros((total_bytes,), dtype=torch.uint8, device=self.device)
        self.w13 = self.arena[off_w13 : off_w13 + b_w13].view(w13_shape)
        self.w13_scale = self.arena[off_s13 : off_s13 + b_s13].view(torch.float8_e4m3fn).view(s13_shape)
        self.w2 = self.arena[off_w2 : off_w2 + b_w2].view(w2_shape)
        self.w2_scale = self.arena[off_s2 : off_s2 + b_s2].view(torch.float8_e4m3fn).view(s2_shape)

        self.output1_scale = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)
        self.output1_gate_scale = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)
        self.output2_scale = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)
        self.gate_alpha = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)

        self.cold_hit_flags = torch.zeros((max(1, self.max_host_experts),), dtype=torch.int32, device=self.device)
        self.r0_to_staged_slot = torch.full((max(1, self.max_host_experts),), -1, dtype=torch.int32, device=self.device)
        self.pred_src_experts = torch.zeros((self.max_staged_rows,), dtype=torch.int32, device=self.device)
        self.delta_src_experts = torch.zeros((self.max_staged_rows,), dtype=torch.int32, device=self.device)
        self.all_src_experts = torch.zeros((self.max_staged_rows,), dtype=torch.int32, device=self.device)
        self.pred_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.delta_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.total_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.pred_req_seq = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.delta_req_seq = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.live_snapshot = torch.full((max(1, self.max_r0_experts),), -1, dtype=torch.int32, device=self.device)
        # Unused dummy outputs required by launch_kuiper_prefill_snapshot signature when taking Dekker snapshot
        self._snap_cold_ids = torch.zeros((max(1, self.max_staged_rows),), dtype=torch.int32, device=self.device)
        self._snap_cold_map = torch.full((max(1, self.max_host_experts),), -1, dtype=torch.int32, device=self.device)
        self._snap_cold_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.order_token = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self.layers: dict[int, tuple[GraceTier3Experts, KuiperDynamicTier]] = {}
        self.handle = next(_PARALLAX_STAGER_HANDLES)
        _PARALLAX_STAGERS[self.handle] = self

    def register_layer(self, layer_idx: int, tier3: GraceTier3Experts, dynamic_tier: KuiperDynamicTier) -> None:
        if not tier3.grace_preformatted_trtllm or tier3.trtllm is None:
            raise ValueError(f"layer {layer_idx}: ParallaxPrefillStager requires preformatted TrtllmNvfp4Experts Grace storage")
        if dynamic_tier.max_cold > self.max_staged_rows:
            raise ValueError(
                f"layer {layer_idx}: max_cold={dynamic_tier.max_cold} exceeds stager max_staged_rows={self.max_staged_rows}"
            )
        self.layers[int(layer_idx)] = (tier3, dynamic_tier)

    def template_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.w13, self.w13_scale, self.w2, self.w2_scale, self.output1_scale)

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        all_t = (
            self.arena,
            self.output1_scale,
            self.output1_gate_scale,
            self.output2_scale,
            self.gate_alpha,
            self.cold_hit_flags,
            self.r0_to_staged_slot,
            self.pred_src_experts,
            self.delta_src_experts,
            self.all_src_experts,
            self.pred_count,
            self.delta_count,
            self.total_count,
            self.pred_req_seq,
            self.delta_req_seq,
            self.live_snapshot,
            self._snap_cold_ids,
            self._snap_cold_map,
            self._snap_cold_count,
            self.order_token,
        )
        return tuple(
            (int(t.data_ptr()), int(t.numel() * t.element_size()))
            for t in all_t
            if t.device.type == "cuda"
        )

    def _eager_fallback_copy_all(self, tier3: GraceTier3Experts, total_count: int) -> None:
        """Direct GPU copy fallback when persistent mover worker is unbound (e.g. unit tests)."""
        if total_count <= 0 or tier3.trtllm is None:
            return
        sel = self.all_src_experts[:total_count].long()
        self.w13[:total_count].copy_(tier3.trtllm.w13.index_select(0, sel))
        self.w13_scale[:total_count].copy_(tier3.trtllm.w13_scale.index_select(0, sel))
        self.w2[:total_count].copy_(tier3.trtllm.w2.index_select(0, sel))
        self.w2_scale[:total_count].copy_(tier3.trtllm.w2_scale.index_select(0, sel))

    def do_pre_attn_prefetch(
        self,
        layer_idx: int,
        pred_ids: torch.Tensor,
        num_global_experts: int,
    ) -> None:
        _, dyn = self.layers[int(layer_idx)]
        self.cold_hit_flags[: dyn.num_host_experts].zero_()
        self.r0_to_staged_slot[: dyn.num_host_experts].fill_(-1)
        self.pred_req_seq.zero_()
        self.pred_count.zero_()

        if pred_ids.device.type != "cuda":
            valid = (pred_ids >= 0) & (pred_ids < num_global_experts)
            r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, pred_ids, 0).long()], -1)
            r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_host_experts)
            live = torch.where(r0_ok, dyn.live_slot_map[torch.where(r0_ok, r0, 0).long()], 0)
            cold_r0 = torch.unique(r0[r0_ok & (live < 0)], sorted=True)
            cnt = min(int(cold_r0.numel()), self.max_staged_rows)
            if cnt > 0:
                self.pred_src_experts[:cnt].copy_(cold_r0[:cnt].to(torch.int32))
                self.all_src_experts[:cnt].copy_(cold_r0[:cnt].to(torch.int32))
                self.r0_to_staged_slot[cold_r0[:cnt].long()] = torch.arange(cnt, dtype=torch.int32, device=self.device)
            self.pred_count[0] = cnt
            return

        total = int(pred_ids.numel())
        block = 256
        _parallax_mark_pred_cold_kernel[(triton.cdiv(total, block),)](
            pred_ids,
            dyn.global_to_r0_map,
            dyn.live_slot_map,
            self.cold_hit_flags,
            TOTAL=total,
            NUM_GLOBAL=int(num_global_experts),
            NUM_R0=int(dyn.num_r0_experts),
            NUM_HOST=int(dyn.num_host_experts),
            BLOCK=block,
            num_warps=4,
        )
        block_e = triton.next_power_of_2(max(32, int(dyn.num_host_experts)))
        _parallax_compact_pred_list_kernel[(1,)](
            self.cold_hit_flags,
            self.pred_src_experts,
            self.all_src_experts,
            self.r0_to_staged_slot,
            self.pred_count,
            NUM_HOST=int(dyn.num_host_experts),
            MAX_STAGED=self.max_staged_rows,
            BLOCK_E=block_e,
            num_warps=4,
        )
        if dyn.mover_binding_handle > 0 and dyn.queue_header is not None:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            _resolve_mover_binding(dyn.mover_binding_handle).launch_selective_stage_request(
                dyn.queue_header,
                int(dyn.mover_layer_idx),
                self.w13,
                self.w13_scale,
                self.w2,
                self.w2_scale,
                self.pred_src_experts,
                self.pred_count,
                self.pred_req_seq,
                self.max_staged_rows,
                None,
            )

    def do_delta_and_remap(
        self,
        layer_idx: int,
        ids: torch.Tensor,
        route_w: torch.Tensor,
        t1_ids: torch.Tensor,
        t1_w: torch.Tensor,
        t3_ids: torch.Tensor,
        t3_w: torch.Tensor,
        num_global_experts: int,
        use_pre_attn: bool,
    ) -> None:
        tier3, dyn = self.layers[int(layer_idx)]
        self.delta_req_seq.zero_()
        self.delta_count.zero_()
        self.cold_hit_flags[: dyn.num_host_experts].zero_()
        if not use_pre_attn:
            self.r0_to_staged_slot[: dyn.num_host_experts].fill_(-1)
            self.pred_count.zero_()
            self.pred_req_seq.zero_()

        # 1. Enter Dekker RCU and snapshot live_slot_map (pauses background decode swaps).
        if ids.device.type == "cuda" and dyn.mover_binding_handle > 0:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            qhdr = dyn.queue_header if dyn.queue_header is not None else torch.empty((0,), dtype=torch.uint8, device=self.device)
            _resolve_mover_binding(dyn.mover_binding_handle).launch_kuiper_prefill_snapshot(
                dyn.live_slot_map,
                dyn.layer_epoch,
                qhdr,
                self.live_snapshot,
                self._snap_cold_ids,
                self._snap_cold_map,
                self._snap_cold_count,
                int(dyn.num_host_experts),
                int(self.max_staged_rows),
            )
        else:
            self.live_snapshot[: dyn.num_r0_experts].copy_(dyn.live_slot_map)

        # 2. Split HBM routes (with sentinel num_hbm_slots), compact delta cold list, gather scalars, remap cold routes.
        if ids.device.type != "cuda":
            valid = (ids >= 0) & (ids < num_global_experts)
            r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, ids, 0).long()], -1)
            r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_r0_experts)
            hbm = torch.where(r0_ok, self.live_snapshot[torch.where(r0_ok, r0, 0).long()], -1)
            in_hbm = r0_ok & (hbm >= 0) & (hbm < dyn.num_hbm_slots)
            in_cold = r0_ok & (hbm < 0) & (r0 < dyn.num_host_experts)
            t1_ids.copy_(torch.where(in_hbm, hbm, dyn.num_hbm_slots).to(torch.int32))
            t1_w.copy_(torch.where(in_hbm, route_w, torch.zeros_like(route_w)))

            base_off = int(self.pred_count[0].item()) if use_pre_attn else 0
            cold_unique = torch.unique(r0[in_cold], sorted=True)
            delta_list = [int(e.item()) for e in cold_unique if int(self.r0_to_staged_slot[int(e.item())].item()) < 0]
            rem = max(0, self.max_staged_rows - base_off)
            delta_list = delta_list[:rem]
            for d_idx, e_id in enumerate(delta_list):
                slot = base_off + d_idx
                self.delta_src_experts[d_idx] = e_id
                self.all_src_experts[slot] = e_id
                self.r0_to_staged_slot[e_id] = slot
            d_cnt = len(delta_list)
            tot_cnt = base_off + d_cnt
            self.delta_count[0] = d_cnt
            self.total_count[0] = tot_cnt
            if tot_cnt > 0:
                sel = self.all_src_experts[:tot_cnt].long()
                sc = dyn.host_scalars.index_select(0, sel)
                self.output1_scale[:tot_cnt].copy_(sc[:, 0])
                self.output1_gate_scale[:tot_cnt].copy_(sc[:, 1])
                self.output2_scale[:tot_cnt].copy_(sc[:, 2])
                self.gate_alpha[:tot_cnt].copy_(sc[:, 3])
                self._eager_fallback_copy_all(tier3, tot_cnt)
            c_slot = torch.where(in_cold, self.r0_to_staged_slot[torch.where(in_cold, r0, 0).long()], -1)
            cold_ok = in_cold & (c_slot >= 0) & (c_slot < self.max_staged_rows)
            t3_ids.copy_(torch.where(cold_ok, c_slot, self.max_staged_rows).to(torch.int32))
            t3_w.copy_(torch.where(cold_ok, route_w, torch.zeros_like(route_w)))
            return

        total = int(ids.numel())
        block = 256
        _parallax_mark_and_split_hbm_kernel[(triton.cdiv(total, block),)](
            ids,
            route_w,
            dyn.global_to_r0_map,
            self.live_snapshot,
            self.cold_hit_flags,
            t1_ids,
            t1_w,
            TOTAL=total,
            NUM_GLOBAL=int(num_global_experts),
            NUM_R0=int(dyn.num_r0_experts),
            NUM_HOST=int(dyn.num_host_experts),
            HBM_SENTINEL=int(dyn.num_hbm_slots),
            BLOCK=block,
            num_warps=4,
        )
        block_e = triton.next_power_of_2(max(32, int(dyn.num_host_experts)))
        _parallax_compact_delta_and_scalars_kernel[(1,)](
            self.cold_hit_flags,
            self.r0_to_staged_slot,
            self.pred_count,
            self.delta_src_experts,
            self.all_src_experts,
            self.delta_count,
            self.total_count,
            dyn.host_scalars,
            self.output1_scale,
            self.output1_gate_scale,
            self.output2_scale,
            self.gate_alpha,
            NUM_HOST=int(dyn.num_host_experts),
            MAX_STAGED=self.max_staged_rows,
            BLOCK_E=block_e,
            USE_PRE_ATTN=bool(use_pre_attn),
            num_warps=4,
        )
        _parallax_remap_cold_routes_kernel[(triton.cdiv(total, block),)](
            ids,
            route_w,
            dyn.global_to_r0_map,
            self.live_snapshot,
            self.r0_to_staged_slot,
            t3_ids,
            t3_w,
            TOTAL=total,
            NUM_GLOBAL=int(num_global_experts),
            NUM_R0=int(dyn.num_r0_experts),
            NUM_HOST=int(dyn.num_host_experts),
            COLD_SENTINEL=self.max_staged_rows,
            BLOCK=block,
            num_warps=4,
        )
        if dyn.mover_binding_handle > 0 and dyn.queue_header is not None:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            _resolve_mover_binding(dyn.mover_binding_handle).launch_selective_stage_request(
                dyn.queue_header,
                int(dyn.mover_layer_idx),
                self.w13,
                self.w13_scale,
                self.w2,
                self.w2_scale,
                self.delta_src_experts,
                self.delta_count,
                self.delta_req_seq,
                self.max_staged_rows,
                self.pred_count if use_pre_attn else None,
            )
        else:
            self._eager_fallback_copy_all(tier3, int(self.total_count[0].item()))

    def do_exit_hbm_and_wait_stage(self, layer_idx: int, use_pre_attn: bool) -> None:
        _, dyn = self.layers[int(layer_idx)]
        if self.device.type == "cuda" and dyn.mover_binding_handle > 0:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            binding = _resolve_mover_binding(dyn.mover_binding_handle)
            qhdr = dyn.queue_header if dyn.queue_header is not None else torch.empty((0,), dtype=torch.uint8, device=self.device)
            # Release Dekker epoch-RCU right after HBM MoE finishes (Cold reads stager arena only).
            binding.launch_kuiper_prefill_exit(dyn.layer_epoch, qhdr)
            if dyn.queue_header is not None:
                if use_pre_attn:
                    binding.launch_wait_stage_complete(dyn.queue_header, self.pred_req_seq)
                binding.launch_wait_stage_complete(dyn.queue_header, self.delta_req_seq)


@torch.library.custom_op("flare::parallax_prefill_pre_attn", mutates_args=("order_token",))
def parallax_prefill_pre_attn(
    pred_ids: torch.Tensor,
    order_token: torch.Tensor,
    stager_handle: int,
    layer_idx: int,
    num_global_experts: int,
) -> None:
    del order_token
    _PARALLAX_STAGERS[int(stager_handle)].do_pre_attn_prefetch(
        int(layer_idx),
        pred_ids,
        int(num_global_experts),
    )


@parallax_prefill_pre_attn.register_fake
def _fake_parallax_prefill_pre_attn(pred_ids, order_token, stager_handle, layer_idx, num_global_experts) -> None:
    pass


@torch.library.custom_op(
    "flare::parallax_prefill_delta_remap",
    mutates_args=("order_token", "t1_ids", "t1_w", "t3_ids", "t3_w"),
)
def parallax_prefill_delta_remap(
    ids: torch.Tensor,
    route_w: torch.Tensor,
    order_token: torch.Tensor,
    t1_ids: torch.Tensor,
    t1_w: torch.Tensor,
    t3_ids: torch.Tensor,
    t3_w: torch.Tensor,
    stager_handle: int,
    layer_idx: int,
    num_global_experts: int,
    use_pre_attn: bool,
) -> None:
    del order_token
    _PARALLAX_STAGERS[int(stager_handle)].do_delta_and_remap(
        int(layer_idx),
        ids,
        route_w,
        t1_ids,
        t1_w,
        t3_ids,
        t3_w,
        int(num_global_experts),
        bool(use_pre_attn),
    )


@parallax_prefill_delta_remap.register_fake
def _fake_parallax_prefill_delta_remap(
    ids, route_w, order_token, t1_ids, t1_w, t3_ids, t3_w, stager_handle, layer_idx, num_global_experts, use_pre_attn
) -> None:
    pass


@torch.library.custom_op("flare::parallax_prefill_exit_and_wait", mutates_args=("order_token",))
def parallax_prefill_exit_and_wait(
    hbm_dependency: torch.Tensor,
    order_token: torch.Tensor,
    stager_handle: int,
    layer_idx: int,
    use_pre_attn: bool,
) -> None:
    del hbm_dependency, order_token
    _PARALLAX_STAGERS[int(stager_handle)].do_exit_hbm_and_wait_stage(int(layer_idx), bool(use_pre_attn))


@parallax_prefill_exit_and_wait.register_fake
def _fake_parallax_prefill_exit_and_wait(hbm_dependency, order_token, stager_handle, layer_idx, use_pre_attn) -> None:
    pass


@dataclass(frozen=True)
class KuiperPeerScratch:
    """Shared Rank-1 activation, route, output, and header scratch for a given token capacity."""

    peer_a: torch.Tensor
    peer_ids: torch.Tensor
    peer_weights: torch.Tensor
    peer_out: torch.Tensor
    cold_count: torch.Tensor
    expected_seq: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden_size: int,
        top_k: int,
        device: torch.device | str,
    ) -> KuiperPeerScratch:
        device = torch.device(device)
        return cls(
            peer_a=torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=device),
            peer_ids=torch.full((tokens, top_k), -1, dtype=torch.int32, device=device),
            peer_weights=torch.zeros((tokens, top_k), dtype=torch.float32, device=device),
            peer_out=torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=device),
            cold_count=torch.zeros((1,), dtype=torch.int32, device=device),
            expected_seq=torch.zeros((1,), dtype=torch.int64, device=device),
        )

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (t.data_ptr(), t.numel() * t.element_size())
            for t in (
                self.peer_a,
                self.peer_ids,
                self.peer_weights,
                self.peer_out,
                self.cold_count,
                self.expected_seq,
            )
        )


class PreparedKuiperPeerMoELayer:
    """Rank-1 SM120 prepared ``b12x`` NVFP4 MoE step (A16 decode / A4 prefill, fast skip on 0 cold rows)."""

    def __init__(
        self,
        experts,
        *,
        tokens: int,
        hidden_size: int,
        top_k: int,
        exchange,
        step_id: int,
        session,
        name: str,
        workspace,
        scratch: KuiperPeerScratch | None = None,
        is_final_step: bool = True,
    ):
        from hyperflare_recipes.components.moe import PreparedRoutedExperts

        device = experts.device
        self.device = device
        self.exchange = exchange
        self.step_id = int(step_id)
        self.is_final_step = bool(is_final_step)
        self.tokens = int(tokens)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)

        if scratch is None:
            scratch = KuiperPeerScratch.allocate(tokens, hidden_size, top_k, device)
            self._owns_scratch = True
        else:
            if (
                scratch.peer_a.shape != (tokens, hidden_size)
                or scratch.peer_ids.shape != (tokens, top_k)
                or scratch.peer_weights.shape != (tokens, top_k)
                or scratch.peer_out.shape != (tokens, hidden_size)
            ):
                raise ValueError("KuiperPeerScratch geometry disagrees with PreparedKuiperPeerMoELayer")
            self._owns_scratch = False

        # On SM120: A16 for small decode batches (tokens <= 64), calibrated A4 for prefill (tokens > 64).
        # Use functional PreparedRoutedExperts so b12x runs natively inside TorchInductor + CUDA graph pool!
        use_a4_prefill = tokens > DECODE_DIRECT_C2C_MAX_TOKENS
        self.routed = PreparedRoutedExperts(
            scratch.peer_a,
            experts,
            scratch.peer_ids,
            scratch.peer_weights,
            scratch.peer_out,
            session=session,
            name=name,
            workspace=workspace,
            a4_prefill=use_a4_prefill,
        ).functional(session=session)

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return ()

    def __call__(self) -> None:
        peer_a = torch.empty((self.tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        peer_ids = torch.empty((self.tokens, self.top_k), dtype=torch.int32, device=self.device)
        peer_weights = torch.empty((self.tokens, self.top_k), dtype=torch.float32, device=self.device)
        cold_count = torch.empty((1,), dtype=torch.int32, device=self.device)
        expected_seq = torch.empty((1,), dtype=torch.int64, device=self.device)
        self.exchange.wait_unpack_peer_step(
            cold_count=cold_count,
            expected_seq=expected_seq,
            peer_a=peer_a,
            peer_ids=peer_ids,
            peer_weights=peer_weights,
            step_id=self.step_id,
        )
        peer_out = self.routed(peer_a, peer_ids, peer_weights)
        self.exchange.pack_release_peer_step(
            cold_count=cold_count,
            expected_seq=expected_seq,
            peer_out=peer_out,
            step_id=self.step_id,
            top_k=self.top_k,
            is_final_step=self.is_final_step,
        )


class PreparedThreeTierMoE:
    """Rank-0 MoE block supporting 1-GPU TP1 GB300 Parallax (MegaMoE + 1-buffer TMA prefill) and legacy 2-GPU TP2."""

    def __init__(
        self,
        *,
        layer_idx: int,
        moe_step_idx: int,
        grace_order_idx: int | None = None,
        next_grace_layer_idx: int | None,
        is_first_grace_layer: bool,
        is_final_grace_layer: bool,
        source: torch.Tensor,
        weights,
        exchange,
        stage_ring: GraceStageRing | None,
        tier3_overlap: Tier3OverlapStream | None = None,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        trtllm_hbm_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_cold_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_grace_direct_runner: PreparedTrtllmTierRunner | None = None,
        routed_scaling_factor: float = 2.5,
        top_k: int = 8,
        num_experts: int = 256,
        session,
        name: str,
        workspace,
        examples=None,
        is_final_moe_step: bool = True,
    ):
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
        from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
        from hyperflare_recipes.components.moe_sm103 import Sm103Experts, Sm103RoutedExperts

        tokens, hidden = source.shape
        device = source.device
        self.layer_idx = int(layer_idx)
        self.moe_step_idx = int(moe_step_idx)
        self.is_final_moe_step = bool(is_final_moe_step)
        self.next_grace_layer_idx = next_grace_layer_idx
        self.is_first_grace_layer = bool(is_first_grace_layer)
        self.is_final_grace_layer = bool(is_final_grace_layer)
        self.tokens = int(tokens)
        self.hidden_size = int(hidden)
        self.top_k = int(top_k)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.num_experts = int(num_experts)
        self.exchange = exchange
        self.stage_ring = stage_ring
        self.parallax_stager = parallax_stager
        self.trtllm_hbm_runner = trtllm_hbm_runner
        self.trtllm_cold_runner = trtllm_cold_runner
        self.trtllm_grace_direct_runner = trtllm_grace_direct_runner
        self.weights = weights
        self.router_weight = weights.router
        self.correction_bias = weights.correction_bias
        self.dynamic_tier: KuiperDynamicTier | None = getattr(weights, "dynamic_tier", None)
        self.grace_preformatted_trtllm = bool(
            weights.tier3_grace is not None and getattr(weights.tier3_grace, "grace_preformatted_trtllm", False)
        )
        self.use_parallax_prefill = bool(
            tokens > DECODE_DIRECT_C2C_MAX_TOKENS
            and parallax_stager is not None
            and self.dynamic_tier is not None
            and self.grace_preformatted_trtllm
        )
        self.use_pre_attn_prefetch = bool(
            self.use_parallax_prefill and tokens >= PARALLAX_PREFILL_PRE_ATTN_MIN_TOKENS
        )
        self.use_staged_grace = bool(
            tokens > DECODE_DIRECT_C2C_MAX_TOKENS
            and weights.tier3_grace is not None
            and not self.use_parallax_prefill
        )
        self.tier3_overlap = None if (self.use_staged_grace or self.use_parallax_prefill) else tier3_overlap
        self.tier1_map, self.tier2_map, self.tier3_map = weights.tier_maps
        self.has_tier2 = bool(weights.has_tier2_rtx and exchange is not None)

        # Shared MLP is used across ALL modes (including MegaMoE fused epilogue!).
        if examples is not None:
            shared_scratch = MLPScratch(
                gate_up=declaration_tensor(examples, "glm5.moe.sh_gu", (tokens, 2 * weights.shared_intermediate_size), torch.bfloat16, device),
                intermediate=declaration_tensor(examples, "glm5.moe.sh_int", (tokens, weights.shared_intermediate_size), torch.bfloat16, device),
                output=declaration_tensor(examples, "glm5.moe.sh_out", (tokens, hidden), torch.bfloat16, device),
            )
        else:
            shared_scratch = MLPScratch.allocate(tokens, hidden, weights.shared_intermediate_size, device)
        self.shared_mlp = PreparedMLP(
            source,
            weights.shared,
            shared_scratch.gate_up,
            shared_scratch.intermediate,
            shared_scratch.output,
            session=session,
            name=f"{name}.shared",
            workspace=workspace,
            swiglu_limit=float("inf"),
            round_silu=False,
            activation_mode="auto",
        ).functional(session=session)

        # Mode 1: Standalone 1-GPU SM103 MegaMoE for TP1 decode (M <= 64, KUIPER_MEGA != 0).
        self.mega_moe = None
        self.mega_layer = None
        self.a1_gscale = (
            weights.tier1_hbm.input_global_scale
            if (weights.tier1_hbm is not None and hasattr(weights.tier1_hbm, "input_global_scale"))
            else None
        )
        if (
            mega_runtime is not None
            and not self.has_tier2
            and self.dynamic_tier is not None
            and self.grace_preformatted_trtllm
            and tokens <= DECODE_DIRECT_C2C_MAX_TOKENS
            and weights.tier1_hbm is not None
            and weights.tier3_grace is not None
            and weights.tier3_grace.trtllm is not None
        ):
            mod = _import_kuiper_megamoe()
            hbm = weights.tier1_hbm
            t3 = weights.tier3_grace.trtllm
            mv = mod.MegaWeightsView(
                mega_runtime,
                w13=hbm.w13,
                s13=hbm.w13_scale,
                w2=hbm.w2,
                s2=hbm.w2_scale,
                output1_scale=hbm.output1_scale,
                output1_gate_scale=hbm.output1_gate_scale,
                output2_scale=hbm.output2_scale,
                host=(
                    t3.w13,
                    t3.w13_scale,
                    t3.w2,
                    t3.w2_scale,
                    t3.output1_scale,
                    t3.output1_gate_scale,
                    t3.output2_scale,
                ),
            )
            lane_clusters = int(os.environ.get("KUIPER_MEGA_LANE", "4"))
            steal = os.environ.get("KUIPER_MEGA_STEAL", "0") == "1"
            self.mega_layer = mod.PreparedKuiperMegaLayer(
                runtime=mega_runtime,
                weights=mv,
                layer_idx=self.layer_idx,
                moe_step_idx=self.moe_step_idx,
                route_scale=self.routed_scaling_factor,
                lane_clusters=lane_clusters,
                steal=steal,
                num_r0_experts=int(self.dynamic_tier.num_r0_experts),
                max_predict_rows=int(self.dynamic_tier.max_predict_rows),
            )
            rt_handle = getattr(mega_runtime, "_kuiper_runtime_handle", None)
            if rt_handle is None:
                rt_handle = int(mod.register_runtime_handle(mega_runtime))
                setattr(mega_runtime, "_kuiper_runtime_handle", rt_handle)
            self.mega_moe = mod.PreparedKuiperMegaMoE(
                self.mega_layer,
                runtime_handle=rt_handle,
                use_dynamic_mover=True,
                use_persistent_peer=False,
            )
            self.router_proj = None
            self.router = None
            self.tier1 = None
            self.tier1_slices = ()
            self.tier1_by_size = {}
            self.tier3 = None
            self.tier3_is_sm103 = False
            self.tier3_slices = ()
            self.tier3_by_size = {}
            self.grace_order_idx = self.moe_step_idx if grace_order_idx is None else int(grace_order_idx)
            self.grace_slot = 0
            register_finalizer(session, lambda: None)
            return

        router_logits = declaration_tensor(examples, "glm5.moe.router_logits", (tokens, num_experts), torch.float32, device)
        if examples is not None:
            r_weights = declaration_tensor(examples, "glm5.moe.r_weights", (tokens, top_k), torch.float32, device)
            r_weights.fill_(1.0 / top_k)
            router_scratch = RouterScratch(
                selected_logits=declaration_tensor(examples, "glm5.moe.r_logits", (tokens, top_k), torch.float32, device),
                ids=declaration_tensor(examples, "glm5.moe.r_ids", (tokens, top_k), torch.int32, device),
                weights=r_weights,
            )
        else:
            router_scratch = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
        self.router_proj = UnquantizedProjection(
            source,
            weights.router,
            router_logits,
            session=session,
            name=f"{name}.router_proj",
        ).functional(session=session)
        self.router = PreparedRouter(
            router_logits,
            router_scratch,
            session=session,
            name=f"{name}.router",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=float(routed_scaling_factor),
            correction_bias=weights.correction_bias,
        ).functional(session=session)

        self.tier1 = None
        self.tier1_slices: tuple[tuple[int, int], ...] = ()
        self.tier1_by_size: dict[int, object] = {}
        self.use_trtllm_tier_runners = bool(
            self.trtllm_hbm_runner is not None
            and (self.use_parallax_prefill or self.grace_preformatted_trtllm)
        )
        if weights.tier1_hbm is not None and not self.use_trtllm_tier_runners:
            t1_out = declaration_tensor(examples, "glm5.moe.t1_out", (tokens, hidden), torch.bfloat16, device)
            t1_limit = _trtllm_max_tokens_for_experts(weights.tier1_hbm.num_experts)
            self.tier1_slices = tuple((s, min(s + t1_limit, tokens)) for s in range(0, tokens, t1_limit))
            for cnt in sorted({e - s for s, e in self.tier1_slices}):
                suffix = "" if cnt == tokens else f".chunk{cnt}"
                self.tier1_by_size[cnt] = PreparedRoutedExperts(
                    source[:cnt],
                    weights.tier1_hbm,
                    router_scratch.ids[:cnt],
                    router_scratch.weights[:cnt],
                    t1_out[:cnt],
                    session=session,
                    name=f"{name}.tier1_hbm{suffix}",
                    workspace=workspace,
                ).functional(session=session)
            self.tier1 = self.tier1_by_size[self.tier1_slices[0][1] - self.tier1_slices[0][0]]

        self.tier3 = None
        self.tier3_is_sm103 = False
        self.tier3_slices: tuple[tuple[int, int], ...] = ()
        self.tier3_by_size: dict[int, object] = {}
        self.grace_order_idx = self.moe_step_idx if grace_order_idx is None else int(grace_order_idx)
        self.grace_slot = self.grace_order_idx & 1
        if weights.tier3_grace is not None and not self.use_trtllm_tier_runners:
            t3_out = declaration_tensor(examples, "glm5.moe.t3_out", (tokens, hidden), torch.bfloat16, device)
            if self.use_staged_grace:
                if stage_ring is None:
                    raise ValueError("prefill M > 64 with Grace experts requires an allocated GraceStageRing")
                staged_view = stage_ring.bound_trtllm_view(
                    self.grace_slot, weights.tier3_grace, dynamic_tier=self.dynamic_tier
                )
                t3_limit = _trtllm_max_tokens_for_experts(staged_view.num_experts)
                self.tier3_slices = tuple((s, min(s + t3_limit, tokens)) for s in range(0, tokens, t3_limit))
                for cnt in sorted({e - s for s, e in self.tier3_slices}):
                    suffix = "" if cnt == tokens else f".chunk{cnt}"
                    self.tier3_by_size[cnt] = PreparedRoutedExperts(
                        source[:cnt],
                        staged_view,
                        router_scratch.ids[:cnt],
                        router_scratch.weights[:cnt],
                        t3_out[:cnt],
                        session=session,
                        name=f"{name}.tier3_staged{suffix}",
                        workspace=workspace,
                    ).functional(session=session)
                self.tier3 = self.tier3_by_size[self.tier3_slices[0][1] - self.tier3_slices[0][0]]
            else:
                self.tier3_slices = ((0, tokens),)
                if isinstance(weights.tier3_grace.cute, Sm103Experts):
                    self.tier3 = Sm103RoutedExperts(
                        source,
                        weights.tier3_grace.cute,
                        router_scratch.ids,
                        router_scratch.weights,
                        t3_out,
                        session=session,
                        name=f"{name}.tier3_c2c",
                        workspace=workspace,
                    ).functional(session=session)
                    self.tier3_is_sm103 = True
                else:
                    self.tier3 = PreparedRoutedExperts(
                        source,
                        weights.tier3_grace.cute,
                        router_scratch.ids,
                        router_scratch.weights,
                        t3_out,
                        session=session,
                        name=f"{name}.tier3_c2c",
                        workspace=workspace,
                    ).functional(session=session)
                self.tier3_by_size[tokens] = self.tier3

        register_finalizer(session, lambda: None)

    def prefetch_pre_attn(
        self,
        hidden_pre_attn: torch.Tensor,
        post_attn_norm_weight: torch.Tensor,
        rms_norm_eps: float,
    ) -> None:
        """TP1 Parallax pre-attention selective TMA prefetch (overlaps 8-SM mover with MLA attention)."""
        if not self.use_pre_attn_prefetch or self.parallax_stager is None:
            return
        m = int(hidden_pre_attn.shape[0])
        sample_rows = min(m, PARALLAX_PREFILL_PRE_ATTN_SAMPLE_TOKENS)
        stride = max(1, m // sample_rows)
        sub = hidden_pre_attn[::stride][:sample_rows]
        sub_f = sub.to(torch.float32)
        inv_rms = torch.rsqrt(sub_f.pow(2).mean(dim=-1, keepdim=True) + float(rms_norm_eps))
        normed = (sub_f * inv_rms).to(torch.bfloat16) * post_attn_norm_weight
        pred_logits = torch.matmul(normed, self.router_weight.t()).to(torch.float32)
        scores = torch.sigmoid(pred_logits)
        biased = scores + self.correction_bias.unsqueeze(0)
        pred_ids = torch.topk(biased, k=self.top_k, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
        parallax_prefill_pre_attn(
            pred_ids,
            self.parallax_stager.order_token,
            self.parallax_stager.handle,
            self.layer_idx,
            self.num_experts,
        )

    def prefetch_initial_if_needed(self) -> None:
        """Prefetch the very first MoE layer into its initial ring slot before layer 3 begins."""
        if self.use_staged_grace and self.is_first_grace_layer and self.stage_ring is not None:
            grace_stage_prefetch(
                *self.stage_ring.ring_tensors,
                self.stage_ring.handle,
                self.layer_idx,
                self.grace_slot,
                True,
                False,
            )

    def prefetch_next_during_attention(self) -> None:
        """Overlap staging of ``next_grace_layer_idx`` into ``slot ^ 1`` with current layer's MLA + Tier 1."""
        if self.use_staged_grace and self.next_grace_layer_idx is not None and self.stage_ring is not None:
            next_slot = (self.grace_slot + 1) & 1
            reuse_slot = self.grace_order_idx >= 1
            grace_stage_prefetch(
                *self.stage_ring.ring_tensors,
                self.stage_ring.handle,
                int(self.next_grace_layer_idx),
                next_slot,
                False,
                reuse_slot,
            )

    def _run_tier1(self, hidden_states: torch.Tensor, t1_ids: torch.Tensor, t1_w: torch.Tensor) -> torch.Tensor:
        if len(self.tier1_slices) == 1:
            return self.tier1(hidden_states, t1_ids, t1_w)
        parts = [
            self.tier1_by_size[end - start](hidden_states[start:end], t1_ids[start:end], t1_w[start:end])
            for start, end in self.tier1_slices
        ]
        return torch.cat(parts, dim=0)

    def _run_tier3_staged(self, hidden_states: torch.Tensor, t3_ids: torch.Tensor, t3_w: torch.Tensor) -> torch.Tensor:
        if len(self.tier3_slices) == 1:
            return self.tier3(hidden_states, t3_ids, t3_w)
        parts = [
            self.tier3_by_size[end - start](hidden_states[start:end], t3_ids[start:end], t3_w[start:end])
            for start, end in self.tier3_slices
        ]
        return torch.cat(parts, dim=0)

    def __call__(self, hidden_states: torch.Tensor, *, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        dyn = self.dynamic_tier

        # Mode 1: Standalone 1-GPU SM103 MegaMoE decode (M <= 64, KUIPER_MEGA != 0).
        if self.mega_moe is not None and dyn is not None:
            shared_out = self.shared_mlp(hidden_states)
            if valid_mask is not None:
                x_in = torch.where(valid_mask[:, None], hidden_states, torch.zeros_like(hidden_states)).contiguous()
                sh_in = torch.where(valid_mask[:, None], shared_out, torch.zeros_like(shared_out)).contiguous()
            else:
                x_in = hidden_states.contiguous()
                sh_in = shared_out.contiguous()
            out = self.mega_moe.forward(
                x_in,
                self.router_weight,
                self.correction_bias,
                self.a1_gscale,
                global_to_r0_map=dyn.global_to_r0_map,
                live_slot_map=dyn.live_slot_map,
                tier2_map=None,
                shared_out=sh_in,
                layer_epoch=dyn.layer_epoch,
                mover_queue_hdr=dyn.queue_header,
            )
            if valid_mask is not None:
                out = torch.where(valid_mask[:, None], out, torch.zeros_like(out))
            return out

        logits = self.router_proj(hidden_states).to(torch.float32)
        routes = self.router(logits)
        ids, route_w = routes.ids, routes.weights
        if valid_mask is not None:
            ids = torch.where(valid_mask[:, None], ids, -1)
            route_w = torch.where(valid_mask[:, None], route_w, torch.zeros_like(route_w))

        # 1. Immediately compact and publish cold Tier-2 routes to Rank 1 over MappedHost (.sys release).
        pending_peer = None
        if self.has_tier2:
            pending_peer = self.exchange.dispatch_cold_routes(
                hidden_states,
                ids,
                route_w,
                self.tier2_map,
                step_id=self.moe_step_idx,
                num_experts=self.num_experts,
            )

        # Mode 2: TP1 Parallax Prefill (M > 64) with 1-buffer selective TMA stager + PreparedTrtllmTierRunner (>128 slots)
        if self.use_parallax_prefill and self.parallax_stager is not None and dyn is not None:
            assert self.trtllm_hbm_runner is not None and self.trtllm_cold_runner is not None
            hbm = self.weights.tier1_hbm
            stager = self.parallax_stager
            t1_ids = torch.empty_like(ids)
            t1_w = torch.empty_like(route_w)
            t3_ids = torch.empty_like(ids)
            t3_w = torch.empty_like(route_w)
            parallax_prefill_delta_remap(
                ids,
                route_w,
                stager.order_token,
                t1_ids,
                t1_w,
                t3_ids,
                t3_w,
                stager.handle,
                self.layer_idx,
                self.num_experts,
                self.use_pre_attn_prefetch,
            )
            x_fp4, x_sf = quantize_bf16_activations_nvfp4(hidden_states, hbm.input_global_scale)
            out = self.shared_mlp(hidden_states)
            t1_out = torch.empty_like(hidden_states)
            trtllm_tier_run(
                x_fp4,
                x_sf,
                t1_ids,
                t1_w,
                hbm.w13,
                hbm.w13_scale,
                hbm.w2,
                hbm.w2_scale,
                hbm.output1_scale,
                hbm.output1_gate_scale,
                hbm.output2_scale,
                hbm.gate_alpha,
                t1_out,
                self.trtllm_hbm_runner.handle,
            )
            parallax_prefill_exit_and_wait(
                t1_out,
                stager.order_token,
                stager.handle,
                self.layer_idx,
                self.use_pre_attn_prefetch,
            )
            t3_out = torch.empty_like(hidden_states)
            trtllm_tier_run(
                x_fp4,
                x_sf,
                t3_ids,
                t3_w,
                stager.w13,
                stager.w13_scale,
                stager.w2,
                stager.w2_scale,
                stager.output1_scale,
                stager.output1_gate_scale,
                stager.output2_scale,
                stager.gate_alpha,
                t3_out,
                self.trtllm_cold_runner.handle,
            )
            return out + t1_out + t3_out

        # Mode 3: TP1 Parallax Decode Fallback (M <= 64, KUIPER_MEGA=0) via PreparedTrtllmTierRunner (>128 slots)
        if self.use_trtllm_tier_runners and self.trtllm_hbm_runner is not None:
            hbm = self.weights.tier1_hbm
            t3_trtllm = self.weights.tier3_grace.trtllm if self.weights.tier3_grace is not None else None
            dynamic_rcu_active = False
            if dyn is not None:
                if dyn.mover_binding_handle > 0:
                    from hyperflare_recipes.components.sm103_expert_mover import (
                        kuiper_dynamic_dispatch,
                        kuiper_epoch_exit,
                    )

                    t1_ids = torch.empty_like(ids)
                    t1_w = torch.empty_like(route_w)
                    t3_ids = torch.empty_like(ids)
                    t3_w = torch.empty_like(route_w)
                    qhdr = (
                        dyn.queue_header
                        if dyn.queue_header is not None
                        else torch.empty((0,), dtype=torch.uint8, device=ids.device)
                    )
                    kuiper_dynamic_dispatch(
                        ids,
                        route_w,
                        dyn.global_to_r0_map,
                        dyn.live_slot_map,
                        dyn.layer_epoch,
                        qhdr,
                        t1_ids,
                        t1_w,
                        t3_ids,
                        t3_w,
                        dyn.mover_layer_idx,
                        dyn.max_predict_rows,
                        dyn.mover_binding_handle,
                    )
                    dynamic_rcu_active = True
                else:
                    valid = (ids >= 0) & (ids < self.num_experts)
                    r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, ids, 0).long()], -1)
                    r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_r0_experts)
                    hbm_s = torch.where(r0_ok, dyn.live_slot_map[torch.where(r0_ok, r0, 0).long()], -1)
                    in_hbm = r0_ok & (hbm_s >= 0)
                    in_cold = r0_ok & (hbm_s < 0) & (r0 < dyn.num_host_experts)
                    t1_ids = torch.where(in_hbm, hbm_s, -1).to(torch.int32).contiguous()
                    t1_w = torch.where(in_hbm, route_w, torch.zeros_like(route_w)).contiguous()
                    t3_ids = torch.where(in_cold, r0, -1).to(torch.int32).contiguous()
                    t3_w = torch.where(in_cold, route_w, torch.zeros_like(route_w)).contiguous()
            else:
                t1_ids, t1_w = remap_routes_for_tier(ids, route_w, self.tier1_map, num_experts=self.num_experts)
                t3_ids, t3_w = (
                    remap_routes_for_tier(ids, route_w, self.tier3_map, num_experts=self.num_experts)
                    if t3_trtllm is not None
                    else (None, None)
                )

            x_fp4, x_sf = quantize_bf16_activations_nvfp4(hidden_states, hbm.input_global_scale)
            out = self.shared_mlp(hidden_states)
            t1_ids_m, t1_w_m = trtllm_sentinel_mask(t1_ids, t1_w, self.trtllm_hbm_runner.num_local_experts)
            t1_out = torch.empty_like(hidden_states)
            trtllm_tier_run(
                x_fp4,
                x_sf,
                t1_ids_m,
                t1_w_m,
                hbm.w13,
                hbm.w13_scale,
                hbm.w2,
                hbm.w2_scale,
                hbm.output1_scale,
                hbm.output1_gate_scale,
                hbm.output2_scale,
                hbm.gate_alpha,
                t1_out,
                self.trtllm_hbm_runner.handle,
            )
            if dynamic_rcu_active:
                kuiper_epoch_exit(t1_out, dyn.layer_epoch, dyn.mover_binding_handle)
            out = out + t1_out
            if t3_trtllm is not None and self.trtllm_grace_direct_runner is not None and t3_ids is not None:
                t3_ids_m, t3_w_m = trtllm_sentinel_mask(t3_ids, t3_w, self.trtllm_grace_direct_runner.num_local_experts)
                t3_out = torch.empty_like(hidden_states)
                trtllm_tier_run(
                    x_fp4,
                    x_sf,
                    t3_ids_m,
                    t3_w_m,
                    t3_trtllm.w13,
                    t3_trtllm.w13_scale,
                    t3_trtllm.w2,
                    t3_trtllm.w2_scale,
                    t3_trtllm.output1_scale,
                    t3_trtllm.output1_gate_scale,
                    t3_trtllm.output2_scale,
                    t3_trtllm.gate_alpha,
                    t3_out,
                    self.trtllm_grace_direct_runner.handle,
                )
                out = out + t3_out
            return out

        # Mode 4A. Legacy TP2 Prefill (M > 64) with Option B2 2-buffer staged Grace ring
        if self.use_staged_grace and self.stage_ring is not None:
            if dyn is not None:
                grace_stage_wait(
                    ids,
                    *self.stage_ring.ring_tensors,
                    self.stage_ring.handle,
                    self.grace_slot,
                )
                t1_ids = torch.empty_like(ids)
                t1_w = torch.empty_like(route_w)
                t3_ids = torch.empty_like(ids)
                t3_w = torch.empty_like(route_w)
                grace_stage_remap_dynamic(
                    ids,
                    route_w,
                    dyn.global_to_r0_map,
                    self.stage_ring.order_token,
                    t1_ids,
                    t1_w,
                    t3_ids,
                    t3_w,
                    self.stage_ring.handle,
                    self.layer_idx,
                    self.grace_slot,
                    self.num_experts,
                )
                out = self.shared_mlp(hidden_states)
                if self.tier1_by_size:
                    out = out + self._run_tier1(hidden_states, t1_ids, t1_w)
                if self.tier3_by_size:
                    out = out + self._run_tier3_staged(hidden_states, t3_ids, t3_w)
                grace_stage_release(
                    out,
                    self.stage_ring.order_token,
                    self.stage_ring.handle,
                    self.layer_idx,
                    self.grace_slot,
                    self.is_final_grace_layer,
                )
            else:
                out = self.shared_mlp(hidden_states)
                if self.tier1_by_size:
                    t1_ids, t1_w = remap_routes_for_tier(ids, route_w, self.tier1_map, num_experts=self.num_experts)
                    out = out + self._run_tier1(hidden_states, t1_ids, t1_w)
                if self.tier3_by_size:
                    t3_ids, t3_w = remap_routes_for_tier(ids, route_w, self.tier3_map, num_experts=self.num_experts)
                    grace_stage_wait(
                        t3_ids,
                        *self.stage_ring.ring_tensors,
                        self.stage_ring.handle,
                        self.grace_slot,
                    )
                    t3_out = self._run_tier3_staged(hidden_states, t3_ids, t3_w)
                    grace_stage_release(
                        t3_out,
                        self.stage_ring.order_token,
                        self.stage_ring.handle,
                        self.layer_idx,
                        self.grace_slot,
                        self.is_final_grace_layer,
                    )
                    out = out + t3_out
        else:
            # 2B. Decode / verification (M <= 64): dynamic RCU dispatch + concurrent Tier-3 C2C + Tier-1 HBM + Shared MLP.
            dynamic_rcu_active = False
            if dyn is not None:
                if dyn.mover_binding_handle > 0:
                    from hyperflare_recipes.components.sm103_expert_mover import (
                        kuiper_dynamic_dispatch,
                        kuiper_epoch_exit,
                    )

                    t1_ids = torch.empty_like(ids)
                    t1_w = torch.empty_like(route_w)
                    t3_ids = torch.empty_like(ids)
                    t3_w = torch.empty_like(route_w)
                    qhdr = (
                        dyn.queue_header
                        if dyn.queue_header is not None
                        else torch.empty((0,), dtype=torch.uint8, device=ids.device)
                    )
                    kuiper_dynamic_dispatch(
                        ids,
                        route_w,
                        dyn.global_to_r0_map,
                        dyn.live_slot_map,
                        dyn.layer_epoch,
                        qhdr,
                        t1_ids,
                        t1_w,
                        t3_ids,
                        t3_w,
                        dyn.mover_layer_idx,
                        dyn.max_predict_rows,
                        dyn.mover_binding_handle,
                    )
                    dynamic_rcu_active = True
                else:
                    # Static fallback when mover runtime is not bound (e.g. unit test).
                    valid = (ids >= 0) & (ids < self.num_experts)
                    r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, ids, 0).long()], -1)
                    r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_r0_experts)
                    hbm = torch.where(r0_ok, dyn.live_slot_map[torch.where(r0_ok, r0, 0).long()], -1)
                    in_hbm = r0_ok & (hbm >= 0)
                    in_cold = r0_ok & (hbm < 0) & (r0 < dyn.num_host_experts)
                    t1_ids = torch.where(in_hbm, hbm, -1).to(torch.int32).contiguous()
                    t1_w = torch.where(in_hbm, route_w, torch.zeros_like(route_w)).contiguous()
                    t3_ids = torch.where(in_cold, r0, -1).to(torch.int32).contiguous()
                    t3_w = torch.where(in_cold, route_w, torch.zeros_like(route_w)).contiguous()
            else:
                t1_ids, t1_w = (
                    remap_routes_for_tier(ids, route_w, self.tier1_map, num_experts=self.num_experts)
                    if self.tier1_by_size
                    else (None, None)
                )
                t3_ids, t3_w = (
                    remap_routes_for_tier(ids, route_w, self.tier3_map, num_experts=self.num_experts)
                    if self.tier3_by_size
                    else (None, None)
                )

            use_async_t3 = bool(
                self.tier3 is not None
                and self.tier3_is_sm103
                and self.tier3_overlap is not None
                and t3_ids is not None
            )
            if use_async_t3:
                t3_out = torch.empty_like(hidden_states)
                t3_scratch = torch.empty(
                    self.tier3.workspace_nbytes, dtype=torch.uint8, device=hidden_states.device
                )
                t3_buffers = self.tier3._local_buffers(hidden_states)
                tier3_c2c_async_launch(
                    hidden_states,
                    t3_ids,
                    t3_w,
                    t3_out,
                    t3_scratch,
                    t3_buffers,
                    self.tier3.plan.handle,
                    self.tier3_overlap.handle,
                )

            out = self.shared_mlp(hidden_states)

            if self.tier1_by_size and t1_ids is not None:
                t1_out = self._run_tier1(hidden_states, t1_ids, t1_w)
                if dynamic_rcu_active:
                    kuiper_epoch_exit(t1_out, dyn.layer_epoch, dyn.mover_binding_handle)
                out = out + t1_out
            elif dynamic_rcu_active:
                kuiper_epoch_exit(out, dyn.layer_epoch, dyn.mover_binding_handle)

            if use_async_t3:
                tier3_c2c_async_join(
                    t3_out,
                    hidden_states,
                    t3_ids,
                    t3_w,
                    t3_scratch,
                    t3_buffers,
                    self.tier3_overlap.handle,
                )
                out = out + t3_out
            elif self.tier3 is not None and t3_ids is not None:
                out = out + self.tier3(hidden_states, t3_ids, t3_w)

        # 3. Acquire-wait on Rank 1's completion header (.sys acquire) and scatter-add cold BF16 rows.
        if pending_peer is not None:
            out = self.exchange.finish_cold_routes(out, pending_peer, is_final_step=self.is_final_moe_step)

        return out
