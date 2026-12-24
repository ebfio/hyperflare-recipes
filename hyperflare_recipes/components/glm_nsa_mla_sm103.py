# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-MoE-DSA 656-byte Interleaved-RoPE Sparse MLA on SM103 (ModelType.GLM_NSA).

Each 656-byte latent KV record stores:
  * bytes [0:512]   — 512 x E4M3 quantized ``kv_a_layernorm(kv_pass)`` (4 tiles of 128)
  * bytes [512:528] — 4 x FP32 inline group-128 scales (``absmax / 448.0``)
  * bytes [528:656] — 64 x BF16 interleaved-RoPE ``k_rope``

Note on ``GlmMoeDsa`` config trap: raw ``config.json`` checkpoints set
``"head_dim": 192`` (equal to ``qk_nope_head_dim``), while ``GlmMoeDsaConfig``
overrides ``head_dim = qk_rope_head_dim = 64`` at load time. Rotary frequencies
MUST always be derived from ``qk_rope_head_dim = 64`` with ``rope_theta = 8,000,000``
and ``rope_interleave = True``.

Also provides GlmLoop Cycle-1 dual-bank Sparse+SWA MLA primitives:
  * ``return_lse=True`` on ``Sm103GlmNsaSparseMLA`` / ``Sm103GlmNsaPrefillSparseMLA``
    returning base-2 ``log2`` LSE (explicitly converting FlashInfer Cake natural-log LSE
    via ``* GLM_NSA_LOG2E``);
  * fused ``_glm_nsa_dual_bank_mla`` / ``Sm103GlmNsaDualBankMLA`` (single online-softmax pass
    over Bank A paged top-k + Bank B circular SWA ring + private verify candidates, NO dedup);
  * ``_glm_nsa_swa_mla`` / ``Sm103GlmNsaSwaMLA`` (prefill / large-batch Bank B returning
    ``(out_b, lse_b_log2)``);
  * ``merge_banks_lse_triton`` / ``merge_banks_lse_reference`` (exact FP32 base-2 LSE merge
    with ``-inf`` empty-row guard);
  * ``commit_swa_latent_triton`` / ``commit_swa_latent_reference`` (656-byte circular scatter
    committing only accepted ``counts[b]`` tokens per row).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, warmup_triton
from ignition.preparation.tuning import declare, register_finalizer

from .native_operator import native_contract, native_plan
from .sparse_mla_sm103 import (
    CAKE_DECODE_ROWS,
    CAKE_PREFILL_ROWS,
    PARTIAL_ROWS,
    TRITON_ROWS,
    _BLOCK_H,
    _BLOCK_N,
    _CONFIG,
    _COPY_BLOCK,
    _COPY_CONFIG,
    _MERGE_CONFIG,
    _merge_splits,
    splits_for,
)

from hyperflare_recipes.components.handle_registry import WeakHandleRegistry

GLM_NSA_RECORD_BYTES = 656
GLM_NSA_NOPE_DIM = 512
GLM_NSA_ROPE_DIM = 64
GLM_NSA_HEADS = 64
GLM_NSA_PAGE_TOKENS = 64
GLM_NSA_LOG2E = 1.4426950408889634
GLM_NSA_RECORD_WORDS = GLM_NSA_RECORD_BYTES // 4  # 164 int32 words

_OWNERS: WeakHandleRegistry[object] = WeakHandleRegistry("GLM_NSA sparse MLA owner")


@dataclass(frozen=True)
class GlmNsaCakeQuery:
    rows: int
    slice_rows: int
    latent_rows: int


GLM_NSA_CAKE_CONTRACT = native_contract(
    component_id="flare.sm103_cake_glm_nsa_mla",
    query_type=GlmNsaCakeQuery,
    tactics=lambda query: ("cake",),
)


# ---------------------------------------------------------------------------
# Interleaved RoPE (qk_rope_head_dim=64, rope_theta=8_000_000, interleave=True)
# ---------------------------------------------------------------------------


def compute_glm_dsa_inv_freq(
    *,
    qk_rope_head_dim: int = GLM_NSA_ROPE_DIM,
    rope_theta: float = 8_000_000.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute inverse rotary frequencies using ``qk_rope_head_dim`` (never ``head_dim``)."""
    if type(qk_rope_head_dim) is not int or qk_rope_head_dim != GLM_NSA_ROPE_DIM:
        raise ValueError(f"GlmMoeDsa rotary requires qk_rope_head_dim == 64, got {qk_rope_head_dim!r}")
    if rope_theta <= 0:
        raise ValueError("rope_theta must be positive")
    exponents = torch.arange(0, qk_rope_head_dim, 2, dtype=torch.float32, device=device) / float(qk_rope_head_dim)
    return 1.0 / (float(rope_theta) ** exponents)


def build_glm_mrope_axis_map(
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> tuple[int, ...]:
    """Build GLM-5.4 interleaved 3D mRoPE pair-to-axis map matching ``vllm_iluvatar`` ``glm_loop/layout.py``.

    For ``mrope_section=(8, 12, 12)`` (32 frequency pairs -> 64 dims), produces::

        (0, 1, 2) * 8 + (1, 1, 2, 1, 1, 2, 2, 2)

    where axis 0 (temporal) exhausts after pair 23 and subsequent ``pair % 3`` lookups advance to
    the next non-exhausted axis.
    """
    if (
        not isinstance(mrope_section, (tuple, list))
        or len(mrope_section) != 3
        or any(type(x) is not int or x < 0 for x in mrope_section)
    ):
        raise ValueError(f"mrope_section must be a 3-tuple of non-negative ints, got {mrope_section!r}")
    total = sum(mrope_section)
    if total <= 0:
        raise ValueError(f"mrope_section must have positive sum, got {mrope_section!r}")
    remaining = list(mrope_section)
    axes: list[int] = []
    for pair in range(total):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return tuple(axes)


def build_glm_mrope_axes_tensor(
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    *,
    device: torch.device | str = "cpu",
    persistent: bool = False,
) -> torch.Tensor:
    """Build the 32-element ``int32`` mRoPE axis lookup buffer (optionally persistent on CUDA)."""
    axes = build_glm_mrope_axis_map(mrope_section)
    if len(axes) != GLM_NSA_ROPE_DIM // 2:
        raise ValueError(
            f"GLM_NSA mRoPE requires sum(mrope_section) == {GLM_NSA_ROPE_DIM // 2}, got {len(axes)}"
        )
    tensor = torch.tensor(axes, dtype=torch.int32, device=device)
    if persistent:
        from ignition.preparation.persistent import persistent_copy
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        persisted = persistent_copy(tensor)
        record_numeric_tensor(persisted)
        return persisted
    return tensor


def resolve_interleaved_rope_positions(
    positions: torch.Tensor,
    rows: int,
    mrope_axes: torch.Tensor | None,
) -> tuple[bool, int, int, torch.Tensor]:
    """Validate rotary position shape (``[rows]``, ``[rows, 1]``, or ``[rows, 3]``) without GPU syncs."""
    if positions.ndim == 1:
        if positions.shape[0] != rows:
            raise ValueError(f"1D positions length {positions.shape[0]} != rows {rows}")
        return False, positions.stride(0), 0, positions
    if positions.ndim == 2 and positions.shape[0] == rows and positions.shape[1] == 1:
        return False, positions.stride(0), 0, positions
    if positions.ndim == 2 and positions.shape[0] == rows and positions.shape[1] == 3:
        if mrope_axes is None:
            raise ValueError("3-axis rotary positions [rows, 3] require a 32-element mrope_axes tensor")
        if (
            mrope_axes.ndim != 1
            or mrope_axes.numel() != GLM_NSA_ROPE_DIM // 2
            or mrope_axes.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                f"mrope_axes must be a 1D int32/int64 tensor of length {GLM_NSA_ROPE_DIM // 2}, "
                f"got {mrope_axes.dtype} {tuple(mrope_axes.shape)}"
            )
        if mrope_axes.device != positions.device:
            raise ValueError(f"mrope_axes device {mrope_axes.device} != positions device {positions.device}")
        axes = mrope_axes if mrope_axes.is_contiguous() else mrope_axes.contiguous()
        return True, positions.stride(0), positions.stride(1), axes
    raise ValueError(
        f"interleaved RoPE positions must have shape [{rows}], [{rows}, 1], or [{rows}, 3], "
        f"got {tuple(positions.shape)}"
    )


def apply_interleaved_rope_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    attention_scaling: float = 1.0,
    mrope_axes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact PyTorch match to ``GlmMoeDsa`` / ``GlmLoop`` interleaved RoPE (1D or 3D mRoPE).

    ``x`` has shape ``[rows, ..., 64]`` (BF16 or FP32) and ``positions`` has shape ``[rows]``,
    ``[rows, 1]``, or ``[rows, 3]`` (with 32-element ``mrope_axes``). Even/odd input pairs
    ``(x[..., 0::2], x[..., 1::2])`` rotate into half-split output
    ``cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)``.
    """
    if x.shape[-1] != GLM_NSA_ROPE_DIM:
        raise ValueError(f"interleaved RoPE slice requires trailing dim 64, got {x.shape[-1]}")
    rows = x.shape[0]
    is_mrope, _, _, axes = resolve_interleaved_rope_positions(positions, rows, mrope_axes)
    orig_dtype = x.dtype
    inv_f32 = inv_freq.to(device=x.device, dtype=torch.float32)
    if is_mrope:
        pair_pos = positions[:, axes.to(device=positions.device, dtype=torch.long)]  # [rows, 32]
        pair_valid = pair_pos >= 0
        safe_pos = pair_pos.clamp_min(0).to(torch.float32)
        freqs = safe_pos * inv_f32[None, :]
    else:
        pos_1d = positions if positions.ndim == 1 else positions[:, 0]
        pair_valid = (pos_1d >= 0)[:, None]  # [rows, 1]
        safe_pos = pos_1d.clamp_min(0).to(torch.float32)
        freqs = safe_pos[:, None] * inv_f32[None, :]
    cos = (freqs.cos() * float(attention_scaling)).to(orig_dtype).to(torch.float32)
    sin = (freqs.sin() * float(attention_scaling)).to(orig_dtype).to(torch.float32)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        pair_valid = pair_valid.unsqueeze(1)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out_lo = torch.where(pair_valid, (x1 * cos - x2 * sin).to(orig_dtype), torch.zeros_like(x1, dtype=orig_dtype))
    out_hi = torch.where(pair_valid, (x2 * cos + x1 * sin).to(orig_dtype), torch.zeros_like(x2, dtype=orig_dtype))
    return torch.cat((out_lo, out_hi), dim=-1)


@triton.jit
def _interleaved_rope_qk_kernel(
    QPtr,
    KPtr,
    PosPtr,
    AxesPtr,
    InvFreqPtr,
    QOutPtr,
    KOutPtr,
    q_row_stride,
    q_head_stride,
    k_row_stride,
    q_out_row_stride,
    q_out_head_stride,
    k_out_row_stride,
    pos_row_stride,
    pos_col_stride,
    attention_scaling,
    HEADS: tl.constexpr,
    IS_MROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    pair = tl.arange(0, 32)
    if IS_MROPE:
        axis = tl.load(AxesPtr + pair).to(tl.int64)
        pos = tl.load(PosPtr + row * pos_row_stride + axis * pos_col_stride)
    else:
        pos = tl.load(PosPtr + row * pos_row_stride)
    valid = pos >= 0
    safe_pos = tl.where(valid, pos, 0).to(tl.float32)
    freq = safe_pos * tl.load(InvFreqPtr + pair).to(tl.float32)
    cos = (tl.cos(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    sin = (tl.sin(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)

    if head < HEADS:
        q_base = QPtr + row * q_row_stride + head * q_head_stride
        q1 = tl.load(q_base + 2 * pair).to(tl.float32)
        q2 = tl.load(q_base + 2 * pair + 1).to(tl.float32)
        qr_lo = tl.where(valid, (q1 * cos - q2 * sin).to(tl.bfloat16), 0.0).to(tl.bfloat16)
        qr_hi = tl.where(valid, (q2 * cos + q1 * sin).to(tl.bfloat16), 0.0).to(tl.bfloat16)
        qo_base = QOutPtr + row * q_out_row_stride + head * q_out_head_stride
        tl.store(qo_base + pair, qr_lo)
        tl.store(qo_base + 32 + pair, qr_hi)
    else:
        k_base = KPtr + row * k_row_stride
        k1 = tl.load(k_base + 2 * pair).to(tl.float32)
        k2 = tl.load(k_base + 2 * pair + 1).to(tl.float32)
        kr_lo = tl.where(valid, (k1 * cos - k2 * sin).to(tl.bfloat16), 0.0).to(tl.bfloat16)
        kr_hi = tl.where(valid, (k2 * cos + k1 * sin).to(tl.bfloat16), 0.0).to(tl.bfloat16)
        ko_base = KOutPtr + row * k_out_row_stride
        tl.store(ko_base + pair, kr_lo)
        tl.store(ko_base + 32 + pair, kr_hi)


def apply_interleaved_rope_qk(
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    attention_scaling: float = 1.0,
    mrope_axes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q_rope [rows, heads, 64]`` and ``k_rope [rows, 64]`` with 64-dim interleaved 1D/3D mRoPE."""
    rows, heads, q_dim = q_rope.shape
    if q_dim != GLM_NSA_ROPE_DIM or k_rope.shape != (rows, GLM_NSA_ROPE_DIM):
        raise ValueError("GLM_NSA RoPE expects q_rope [rows, heads, 64] and k_rope [rows, 64]")
    is_mrope, pos_row_stride, pos_col_stride, axes_arg = resolve_interleaved_rope_positions(
        positions, rows, mrope_axes
    )
    if q_rope.device.type != "cuda":
        qr = apply_interleaved_rope_reference(
            q_rope, positions, inv_freq, attention_scaling=attention_scaling, mrope_axes=mrope_axes
        )
        kr = apply_interleaved_rope_reference(
            k_rope, positions, inv_freq, attention_scaling=attention_scaling, mrope_axes=mrope_axes
        )
        if q_out is not None:
            q_out.copy_(qr)
            qr = q_out
        if k_out is not None:
            k_out.copy_(kr)
            kr = k_out
        return qr, kr
    q_dst = torch.empty_like(q_rope) if q_out is None else q_out
    k_dst = torch.empty_like(k_rope) if k_out is None else k_out
    torch.library.wrap_triton(_interleaved_rope_qk_kernel)[(rows, heads + 1)](
        q_rope,
        k_rope,
        positions,
        axes_arg,
        inv_freq,
        q_dst,
        k_dst,
        q_rope.stride(0),
        q_rope.stride(1),
        k_rope.stride(0),
        q_dst.stride(0),
        q_dst.stride(1),
        k_dst.stride(0),
        pos_row_stride,
        pos_col_stride,
        float(attention_scaling),
        HEADS=heads,
        IS_MROPE=is_mrope,
        num_warps=2,
    )
    return q_dst, k_dst


# ---------------------------------------------------------------------------
# 656-byte GLM_NSA Latent + BF16 k_rope Cache Writer & Dequantizer
# ---------------------------------------------------------------------------


@triton.jit
def _write_glm_nsa_cache_kernel(
    LatentPtr,
    KRopePtr,
    SlotsPtr,
    CacheU8Ptr,
    CacheF32Ptr,
    CacheBF16Ptr,
    latent_row_stride,
    krope_row_stride,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(SlotsPtr + row).to(tl.int64)
    if slot < 0:
        return
    # Quantize 512-dim BF16 latent into 4 x 128 E4M3 groups + 4 x FP32 scales.
    for g in tl.static_range(4):
        cols = g * 128 + tl.arange(0, 128)
        vals = tl.load(LatentPtr + row * latent_row_stride + cols).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=0)
        scale = tl.where(amax > 0.0, tl.div_rn(amax, 448.0), 1.0)
        scaled = tl.where(amax > 0.0, tl.div_rn(vals, scale), 0.0)
        q = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(CacheU8Ptr + slot * 656 + cols, q.to(tl.uint8, bitcast=True))
        tl.store(CacheF32Ptr + slot * (656 // 4) + (512 // 4) + g, tl.where(amax > 0.0, scale, 0.0))

    rope_cols = tl.arange(0, 64)
    k_rope = tl.load(KRopePtr + row * krope_row_stride + rope_cols).to(tl.bfloat16)
    tl.store(CacheBF16Ptr + slot * (656 // 2) + (528 // 2) + rope_cols, k_rope)


def write_glm_nsa_mla_cache(
    kv_nope_normed: torch.Tensor,
    k_rope_rotated: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Write ``[rows, 512]`` BF16 latent + ``[rows, 64]`` BF16 k_rope into 656-byte cache records."""
    rows = kv_nope_normed.shape[0]
    if (
        kv_nope_normed.shape != (rows, GLM_NSA_NOPE_DIM)
        or kv_nope_normed.dtype != torch.bfloat16
        or k_rope_rotated.shape != (rows, GLM_NSA_ROPE_DIM)
        or k_rope_rotated.dtype != torch.bfloat16
        or slots.shape != (rows,)
        or cache.dtype != torch.uint8
        or cache.shape[-1] != GLM_NSA_RECORD_BYTES
        or not cache.is_contiguous()
    ):
        raise ValueError(
            "GLM_NSA cache writer requires BF16 [rows, 512] latent, BF16 [rows, 64] k_rope, "
            "1D slots, and contiguous uint8 [..., 656] cache"
        )
    flat = cache.reshape(-1, GLM_NSA_RECORD_BYTES)
    if kv_nope_normed.device.type != "cuda":
        for r in range(rows):
            slot = int(slots[r].item())
            if slot < 0:
                continue
            groups = kv_nope_normed[r].float().view(4, 128)
            amax = groups.abs().amax(dim=1)
            scales = torch.where(amax > 0, amax / 448.0, torch.zeros_like(amax))
            safe_scales = torch.where(amax > 0, scales, torch.ones_like(scales))
            q_e4m3 = (groups / safe_scales[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            flat[slot, :512].copy_(q_e4m3.view(torch.uint8).reshape(512))
            flat[slot, 512:528].view(torch.float32).copy_(scales)
            flat[slot, 528:656].view(torch.bfloat16).copy_(k_rope_rotated[r])
        return
    torch.library.wrap_triton(_write_glm_nsa_cache_kernel)[(rows,)](
        kv_nope_normed,
        k_rope_rotated,
        slots,
        flat,
        flat.view(torch.float32),
        flat.view(torch.bfloat16),
        kv_nope_normed.stride(0),
        k_rope_rotated.stride(0),
        num_warps=4,
    )


def dequantize_glm_nsa_records_cpu(records: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference CPU reader unpacking 656-byte GLM_NSA records into ``(latent [N, 512], k_rope [N, 64])`` BF16."""
    flat = records.reshape(-1, GLM_NSA_RECORD_BYTES)
    n = flat.shape[0]
    q = flat[:, :512].view(torch.float8_e4m3fn).to(torch.float32).view(n, 4, 128)
    scales = flat[:, 512:528].view(torch.float32).view(n, 4, 1)
    latent = (q * scales).reshape(n, 512).to(torch.bfloat16)
    k_rope = flat[:, 528:656].view(torch.bfloat16).reshape(n, 64).clone()
    return latent, k_rope


# ---------------------------------------------------------------------------
# Base-2 LSE Conversion, Dual-Bank Merge, and Circular SWA Commit Helpers
# ---------------------------------------------------------------------------


def convert_cake_lse_ln_to_log2(
    lse_ln: torch.Tensor,
    selected_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert FlashInfer Cake natural-log ``lse [rows, heads]`` FP32 into base-2 ``log2`` LSE.

    Empty rows (``selected_lengths <= 0``) or sentinel/non-finite negative entries map to ``-inf``.
    """
    if lse_ln.ndim != 2 or lse_ln.dtype != torch.float32:
        raise ValueError(f"Cake LSE conversion expects FP32 [rows, heads], got {lse_ln.dtype} {tuple(lse_ln.shape)}")
    neg_inf = torch.full_like(lse_ln, float("-inf"))
    valid = torch.isfinite(lse_ln) & (lse_ln > -1.0e30)
    if selected_lengths is not None:
        if selected_lengths.shape != (lse_ln.shape[0],):
            raise ValueError("selected_lengths must have shape [rows]")
        valid = valid & (selected_lengths > 0).unsqueeze(1)
    return torch.where(valid, lse_ln * GLM_NSA_LOG2E, neg_inf)


def merge_banks_lse_reference(
    out_a: torch.Tensor,
    lse_a_log2: torch.Tensor,
    out_b: torch.Tensor,
    lse_b_log2: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 base-2 LSE merge with ``-inf`` empty-row guard returning BF16 ``[rows, heads, dim]``."""
    if (
        out_a.ndim != 3
        or out_b.shape != out_a.shape
        or lse_a_log2.shape != out_a.shape[:2]
        or lse_b_log2.shape != out_a.shape[:2]
    ):
        raise ValueError(
            "merge_banks_lse requires out_a/out_b [rows, heads, dim] and lse_a/lse_b [rows, heads]"
        )
    la = lse_a_log2.to(torch.float32)
    lb = lse_b_log2.to(torch.float32)
    m = torch.maximum(la, lb)
    both_empty = torch.isneginf(m) | (~torch.isfinite(m) & (m < 0))
    base = torch.where(both_empty, torch.zeros_like(m), m)
    a_empty = torch.isneginf(la)
    b_empty = torch.isneginf(lb)
    wa = torch.where(a_empty, torch.zeros_like(la), torch.exp2(torch.where(a_empty, torch.zeros_like(la), la - base)))
    wb = torch.where(b_empty, torch.zeros_like(lb), torch.exp2(torch.where(b_empty, torch.zeros_like(lb), lb - base)))
    denom = torch.clamp(wa + wb, min=1.0e-38)
    merged = (wa.unsqueeze(-1) * out_a.to(torch.float32) + wb.unsqueeze(-1) * out_b.to(torch.float32)) / denom.unsqueeze(-1)
    merged = torch.where(both_empty.unsqueeze(-1), torch.zeros_like(merged), merged)
    return merged.to(torch.bfloat16)


@triton.jit
def _merge_banks_lse_kernel(
    OutAPtr,
    LseAPtr,
    OutBPtr,
    LseBPtr,
    OutPtr,
    oa_row_stride,
    oa_head_stride,
    la_row_stride,
    ob_row_stride,
    ob_head_stride,
    lb_row_stride,
    o_row_stride,
    o_head_stride,
    DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    dims = tl.arange(0, DIM)
    la = tl.load(LseAPtr + row * la_row_stride + head).to(tl.float32)
    lb = tl.load(LseBPtr + row * lb_row_stride + head).to(tl.float32)
    m = tl.maximum(la, lb)
    neg_inf: tl.constexpr = -float("inf")
    both_empty = m == neg_inf
    base = tl.where(both_empty, 0.0, m)
    a_empty = la == neg_inf
    b_empty = lb == neg_inf
    wa = tl.where(a_empty, 0.0, tl.math.exp2(tl.where(a_empty, 0.0, la - base)))
    wb = tl.where(b_empty, 0.0, tl.math.exp2(tl.where(b_empty, 0.0, lb - base)))
    denom = tl.maximum(wa + wb, 1.0e-38)
    va = tl.load(OutAPtr + row * oa_row_stride + head * oa_head_stride + dims).to(tl.float32)
    vb = tl.load(OutBPtr + row * ob_row_stride + head * ob_head_stride + dims).to(tl.float32)
    merged = tl.where(both_empty, 0.0, (wa * va + wb * vb) / denom)
    tl.store(
        OutPtr + row * o_row_stride + head * o_head_stride + dims,
        merged.to(OutPtr.dtype.element_ty),
    )


def merge_banks_lse_triton(
    out_a: torch.Tensor,
    lse_a_log2: torch.Tensor,
    out_b: torch.Tensor,
    lse_b_log2: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge Bank A and Bank B absorptive MLA outputs using FP32 base-2 LSE with ``-inf`` empty guards."""
    if (
        out_a.ndim != 3
        or out_b.shape != out_a.shape
        or lse_a_log2.shape != out_a.shape[:2]
        or lse_b_log2.shape != out_a.shape[:2]
    ):
        raise ValueError(
            "merge_banks_lse_triton requires out_a/out_b [rows, heads, dim] and lse_a/lse_b [rows, heads]"
        )
    if out_a.device.type != "cuda":
        merged = merge_banks_lse_reference(out_a, lse_a_log2, out_b, lse_b_log2)
        if out is not None:
            out.copy_(merged)
            return out
        return merged
    rows, heads, dim = out_a.shape
    if dim != GLM_NSA_NOPE_DIM:
        raise ValueError(f"merge_banks_lse_triton requires dim == 512, got {dim}")
    dst = torch.empty((rows, heads, dim), dtype=torch.bfloat16, device=out_a.device) if out is None else out
    torch.library.wrap_triton(_merge_banks_lse_kernel)[(rows, heads)](
        out_a,
        lse_a_log2,
        out_b,
        lse_b_log2,
        dst,
        out_a.stride(0),
        out_a.stride(1),
        lse_a_log2.stride(0),
        out_b.stride(0),
        out_b.stride(1),
        lse_b_log2.stride(0),
        dst.stride(0),
        dst.stride(1),
        DIM=dim,
        num_warps=4,
    )
    return dst


def _swa_records_656(swa_layer: torch.Tensor):
    if (
        swa_layer.ndim != 3
        or swa_layer.dtype != torch.uint8
        or swa_layer.shape[-1] != GLM_NSA_RECORD_BYTES
        or swa_layer.stride(2) != 1
        or swa_layer.stride(1) != GLM_NSA_RECORD_BYTES
        or (swa_layer.stride(0) % 4) != 0
    ):
        raise ValueError(
            "SM103 GLM_NSA SWA cache requires uint8 [rows, window, 656] with contiguous (window, 656) "
            "and 4-byte aligned row stride"
        )
    return (
        swa_layer,
        swa_layer.view(torch.float32),
        swa_layer.view(torch.bfloat16),
        int(swa_layer.stride(0)),
        int(swa_layer.stride(0) // 4),
        int(swa_layer.stride(0) // 2),
    )


def _import_cake_backend():
    try:
        from flashinfer.experimental.cake.cake_dsa_sparse_attention_nondet_train import (
            cake_backend,
        )
    except ModuleNotFoundError:
        from flashinfer.experimental.cake_dsa_train import cake_backend
    return cake_backend


@contextmanager
def _scoped_cake_compute_sms(compute_sms: int | None):
    """Bound FlashInfer Cake SM-count queries to ``compute_sms`` around workspace/prepare calls."""
    if compute_sms is None or compute_sms <= 0:
        yield
        return
    cake_backend = _import_cake_backend()
    limit = int(compute_sms)
    orig_sm_count = getattr(cake_backend, "_sm_count", None)
    if orig_sm_count is None:
        yield
        return

    def _bounded_sm_count(device_index: int) -> int:
        return min(int(orig_sm_count(device_index)), limit)

    cake_backend._sm_count = _bounded_sm_count
    try:
        yield
    finally:
        cake_backend._sm_count = orig_sm_count


def commit_swa_latent_batched_reference(
    cand_records_stacked: torch.Tensor,
    swa_latent: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    counts: torch.Tensor,
    *,
    window: int = 128,
) -> None:
    """Reference CPU batched 656-byte circular scatter across all Cycle-1 SWA layers."""
    if (
        cand_records_stacked.ndim != 3
        or cand_records_stacked.dtype != torch.uint8
        or cand_records_stacked.shape[2] != GLM_NSA_RECORD_BYTES
        or swa_latent.ndim != 4
        or swa_latent.dtype != torch.uint8
        or swa_latent.shape[1] != cand_records_stacked.shape[0]
        or swa_latent.shape[2] != window
        or swa_latent.shape[3] != GLM_NSA_RECORD_BYTES
    ):
        raise ValueError(
            f"commit_swa_latent_batched expects cand_records_stacked [L, T, 656] and "
            f"swa_latent [R, L, {window}, 656] uint8"
        )
    num_layers = int(cand_records_stacked.shape[0])
    for layer_idx in range(num_layers):
        commit_swa_latent_reference(
            cand_records_stacked[layer_idx],
            swa_latent[:, layer_idx],
            starts,
            query_start_loc,
            state_rows,
            counts,
            window=window,
        )


@triton.jit
def _commit_swa_latent_batched_kernel(
    CandI32,
    SwaI32,
    Starts,
    Begins,
    StateRows,
    Counts,
    cand_layer_i32_stride,
    swa_row_i32_stride,
    swa_layer_i32_stride,
    WINDOW: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    distance = tl.program_id(1).to(tl.int64)
    layer = tl.program_id(2).to(tl.int64)
    word = tl.arange(0, BLOCK)
    start = tl.load(Starts + request).to(tl.int64)
    count = tl.load(Counts + request).to(tl.int64)
    begin = tl.load(Begins + request).to(tl.int64)
    state = tl.load(StateRows + request).to(tl.int64)
    end = start + count
    absolute = end - 1 - distance
    ring_slot = tl.maximum(absolute, 0) % WINDOW
    valid = (state > 0) & (count > 0) & (absolute >= start) & (word < WORDS)
    src_row = tl.where(valid, begin + (absolute - start), 0)
    vals = tl.load(
        CandI32 + layer * cand_layer_i32_stride + src_row * WORDS + word,
        mask=valid,
        other=0,
    )
    tl.store(
        SwaI32 + state * swa_row_i32_stride + layer * swa_layer_i32_stride + ring_slot * WORDS + word,
        vals,
        mask=valid,
    )


def commit_swa_latent_batched_triton(
    cand_records_stacked: torch.Tensor,
    swa_latent: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    counts: torch.Tensor,
    *,
    window: int = 128,
    max_query_tokens: int | None = None,
) -> None:
    """Commit ONLY ``counts[b]`` accepted 656B candidates across all ``L`` SWA layers in one Triton launch."""
    if (
        cand_records_stacked.ndim != 3
        or cand_records_stacked.dtype != torch.uint8
        or cand_records_stacked.shape[2] != GLM_NSA_RECORD_BYTES
        or not cand_records_stacked.is_contiguous()
    ):
        raise ValueError("commit_swa_latent_batched_triton requires contiguous uint8 [L, T, 656] cand_records")
    if (
        swa_latent.ndim != 4
        or swa_latent.dtype != torch.uint8
        or swa_latent.shape[1] != cand_records_stacked.shape[0]
        or swa_latent.shape[2] != window
        or swa_latent.shape[3] != GLM_NSA_RECORD_BYTES
        or swa_latent.stride(3) != 1
        or swa_latent.stride(2) != GLM_NSA_RECORD_BYTES
        or (swa_latent.stride(1) % 4) != 0
        or (swa_latent.stride(0) % 4) != 0
        or (swa_latent.storage_offset() % 4) != 0
    ):
        raise ValueError(
            f"commit_swa_latent_batched_triton requires uint8 [R, L, {window}, 656] swa_latent "
            "with contiguous (window, 656) and 4-byte aligned row/layer strides"
        )
    if cand_records_stacked.device.type != "cuda":
        commit_swa_latent_batched_reference(
            cand_records_stacked, swa_latent, starts, query_start_loc, state_rows, counts, window=window
        )
        return
    num_layers = int(cand_records_stacked.shape[0])
    batch = int(starts.shape[0])
    if batch == 0 or num_layers == 0:
        return
    span = int(window if max_query_tokens is None else min(window, max(1, int(max_query_tokens))))
    cand_i32 = cand_records_stacked.view(torch.int32)
    swa_i32 = swa_latent.view(torch.int32)
    cand_layer_i32_stride = int(cand_records_stacked.stride(0) // 4)
    swa_row_i32_stride = int(swa_latent.stride(0) // 4)
    swa_layer_i32_stride = int(swa_latent.stride(1) // 4)
    torch.library.wrap_triton(_commit_swa_latent_batched_kernel)[(batch, span, num_layers)](
        cand_i32,
        swa_i32,
        starts,
        query_start_loc,
        state_rows,
        counts,
        cand_layer_i32_stride,
        swa_row_i32_stride,
        swa_layer_i32_stride,
        WINDOW=int(window),
        WORDS=GLM_NSA_RECORD_WORDS,
        BLOCK=256,
        num_warps=4,
    )


def commit_swa_latent_reference(
    cand_records: torch.Tensor,
    swa_layer: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    counts: torch.Tensor,
    *,
    window: int = 128,
) -> None:
    """Reference CPU 656-byte circular scatter committing ONLY ``counts[b]`` accepted tokens per request."""
    if (
        cand_records.ndim != 2
        or cand_records.dtype != torch.uint8
        or cand_records.shape[1] != GLM_NSA_RECORD_BYTES
        or swa_layer.ndim != 3
        or swa_layer.dtype != torch.uint8
        or swa_layer.shape[1] != window
        or swa_layer.shape[2] != GLM_NSA_RECORD_BYTES
    ):
        raise ValueError(
            f"commit_swa_latent expects cand_records [T, 656] and swa_layer [R, {window}, 656] uint8"
        )
    batch = int(starts.shape[0])
    for req in range(batch):
        state = int(state_rows[req].item())
        count = int(counts[req].item())
        if state <= 0 or count <= 0:
            continue
        start = int(starts[req].item())
        begin = int(query_start_loc[req].item())
        end = start + count
        first_keep = max(start, end - window)
        for abs_pos in range(first_keep, end):
            src_row = begin + (abs_pos - start)
            ring_slot = abs_pos % window
            swa_layer[state, ring_slot].copy_(cand_records[src_row])


@triton.jit
def _commit_swa_latent_kernel(
    CandI32,
    SwaI32,
    Starts,
    Begins,
    StateRows,
    Counts,
    swa_i32_stride,
    WINDOW: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    distance = tl.program_id(1).to(tl.int64)
    word = tl.arange(0, BLOCK)
    start = tl.load(Starts + request).to(tl.int64)
    count = tl.load(Counts + request).to(tl.int64)
    begin = tl.load(Begins + request).to(tl.int64)
    state = tl.load(StateRows + request).to(tl.int64)
    end = start + count
    absolute = end - 1 - distance
    ring_slot = tl.maximum(absolute, 0) % WINDOW
    valid = (state > 0) & (count > 0) & (absolute >= start) & (word < WORDS)
    src_row = tl.where(valid, begin + (absolute - start), 0)
    vals = tl.load(CandI32 + src_row * WORDS + word, mask=valid, other=0)
    tl.store(SwaI32 + state * swa_i32_stride + ring_slot * WORDS + word, vals, mask=valid)


def commit_swa_latent_triton(
    cand_records: torch.Tensor,
    swa_layer: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    counts: torch.Tensor,
    *,
    window: int = 128,
    max_query_tokens: int | None = None,
) -> None:
    """Commit ONLY ``counts[b]`` accepted 656-byte candidate records into ``swa_layer`` circular rings."""
    if (
        cand_records.ndim != 2
        or cand_records.dtype != torch.uint8
        or cand_records.shape[1] != GLM_NSA_RECORD_BYTES
        or not cand_records.is_contiguous()
    ):
        raise ValueError("commit_swa_latent_triton requires contiguous uint8 [T, 656] cand_records")
    _swa_records_656(swa_layer)
    if swa_layer.shape[1] != window:
        raise ValueError(f"commit_swa_latent_triton window mismatch: tensor has {swa_layer.shape[1]}, expected {window}")
    if cand_records.device.type != "cuda":
        commit_swa_latent_reference(
            cand_records, swa_layer, starts, query_start_loc, state_rows, counts, window=window
        )
        return
    batch = int(starts.shape[0])
    if batch == 0:
        return
    span = int(window if max_query_tokens is None else min(window, max(1, int(max_query_tokens))))
    cand_i32 = cand_records.view(torch.int32)
    swa_i32 = swa_layer.view(torch.int32)
    swa_i32_stride = int(swa_layer.stride(0) // 4)
    torch.library.wrap_triton(_commit_swa_latent_kernel)[(batch, span)](
        cand_i32,
        swa_i32,
        starts,
        query_start_loc,
        state_rows,
        counts,
        swa_i32_stride,
        WINDOW=int(window),
        WORDS=GLM_NSA_RECORD_WORDS,
        BLOCK=256,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# SM103 Sparse MLA Kernels over 656-byte GLM_NSA Records
# ---------------------------------------------------------------------------


@triton.jit
def _dequantize_glm_nsa(
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    record,
    valid,
    BLOCK: tl.constexpr,
):
    dims = tl.arange(0, 512)
    groups = tl.arange(0, 4)
    rope_dims = tl.arange(0, 64)
    safe = tl.maximum(record, 0).to(tl.int64)
    values = tl.load(RecordsU8 + safe[:, None] * 656 + dims[None, :], mask=valid[:, None], other=0)
    scales = tl.load(
        RecordsF32 + safe[:, None] * (656 // 4) + (512 // 4) + groups[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    latent = values.to(tl.float8e4nv, bitcast=True).to(tl.float32).reshape(BLOCK, 4, 128)
    latent_bf16 = (latent * scales[:, :, None]).reshape(BLOCK, 512).to(tl.bfloat16)
    k_rope_bf16 = tl.load(
        RecordsBF16 + safe[:, None] * (656 // 2) + (528 // 2) + rope_dims[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    return latent_bf16, k_rope_bf16


@triton.jit
def _dequantize_glm_nsa_bank_b(
    SwaU8,
    SwaF32,
    SwaBF16,
    CandU8,
    CandF32,
    CandBF16,
    state_row,
    swa_u8_stride,
    swa_f32_stride,
    swa_bf16_stride,
    k_pos,
    req_start,
    req_begin,
    b_valid,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Dequantize a tile of Bank B records drawn from SWA ring history (k_pos < req_start) and candidates."""
    dims = tl.arange(0, 512)
    groups = tl.arange(0, 4)
    rope_dims = tl.arange(0, 64)
    is_cand = k_pos >= req_start
    hist_mask = b_valid & (~is_cand)
    cand_mask = b_valid & is_cand

    hist_slot = tl.where(hist_mask, k_pos % WINDOW, 0).to(tl.int64)
    cand_row = tl.where(cand_mask, req_begin + (k_pos - req_start), 0).to(tl.int64)
    safe_state = tl.maximum(state_row, 0).to(tl.int64)

    h_u8 = tl.load(
        SwaU8 + safe_state * swa_u8_stride + hist_slot[:, None] * 656 + dims[None, :],
        mask=hist_mask[:, None],
        other=0,
    )
    h_sc = tl.load(
        SwaF32 + safe_state * swa_f32_stride + hist_slot[:, None] * 164 + 128 + groups[None, :],
        mask=hist_mask[:, None],
        other=0.0,
    )
    h_kr = tl.load(
        SwaBF16 + safe_state * swa_bf16_stride + hist_slot[:, None] * 328 + 264 + rope_dims[None, :],
        mask=hist_mask[:, None],
        other=0.0,
    )

    c_u8 = tl.load(
        CandU8 + cand_row[:, None] * 656 + dims[None, :],
        mask=cand_mask[:, None],
        other=0,
    )
    c_sc = tl.load(
        CandF32 + cand_row[:, None] * 164 + 128 + groups[None, :],
        mask=cand_mask[:, None],
        other=0.0,
    )
    c_kr = tl.load(
        CandBF16 + cand_row[:, None] * 328 + 264 + rope_dims[None, :],
        mask=cand_mask[:, None],
        other=0.0,
    )

    values = tl.where(is_cand[:, None], c_u8, h_u8)
    scales = tl.where(is_cand[:, None], c_sc, h_sc)
    k_rope = tl.where(is_cand[:, None], c_kr, h_kr).to(tl.bfloat16)

    latent = values.to(tl.float8e4nv, bitcast=True).to(tl.float32).reshape(BLOCK, 4, 128)
    latent_bf16 = (latent * scales[:, :, None]).reshape(BLOCK, 512).to(tl.bfloat16)
    return latent_bf16, k_rope


@triton.autotune(configs=[_MERGE_CONFIG], key=[])
@triton.jit
def _merge_splits_with_lse(
    PartialOut,
    PartialLse,
    Output,
    LseOut,
    output_row_stride,
    output_head_stride,
    lse_row_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, DIM)
    partials = (splits * ROWS + row).to(tl.int64)
    lse = tl.load(PartialLse + partials * HEADS + head)
    top = tl.max(lse, axis=0)
    active = top > -float("inf")
    safe_top = tl.where(active, top, 0.0)
    weights = tl.where(active, tl.math.exp2(lse - safe_top), 0.0)
    denominator = tl.sum(weights, axis=0)
    values = tl.load(PartialOut + (partials[:, None] * HEADS + head) * DIM + dims[None, :])
    merged = tl.sum(values * weights[:, None], axis=0)
    merged = tl.where(denominator > 0.0, merged / tl.maximum(denominator, 1.0e-20), 0.0)
    final_lse = tl.where(denominator > 0.0, top + tl.math.log2(tl.maximum(denominator, 1.0e-20)), -float("inf"))
    tl.store(
        Output + row.to(tl.int64) * output_row_stride + head * output_head_stride + dims,
        merged.to(Output.dtype.element_ty),
    )
    tl.store(LseOut + row.to(tl.int64) * lse_row_stride + head, final_lse)


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _glm_nsa_sparse_mla(
    QNope,
    QRope,
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Selected,
    Counts,
    PageTable,
    Output,
    PartialOut,
    PartialLse,
    LseOut,
    qnope_row_stride,
    qnope_head_stride,
    qrope_row_stride,
    qrope_head_stride,
    selected_row_stride,
    page_table_row_stride,
    table_width,
    output_row_stride,
    output_head_stride,
    lse_row_stride,
    SCALE_LOG2: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    USE_PAGE_TABLE: tl.constexpr,
    WRITE_LSE: tl.constexpr = False,
):
    row = tl.program_id(0)
    head_block = tl.program_id(1)
    split = tl.program_id(2)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    columns = tl.arange(0, BLOCK_N)
    count = tl.load(Counts + row)

    q_nope = tl.load(
        QNope + row.to(tl.int64) * qnope_row_stride + heads[:, None] * qnope_head_stride + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )
    q_rope = tl.load(
        QRope + row.to(tl.int64) * qrope_row_stride + heads[:, None] * qrope_head_stride + rope_dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )

    maximum = tl.full((BLOCK_H,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_H,), tl.float32)
    accumulator = tl.zeros((BLOCK_H, 512), tl.float32)

    n_blocks = tl.cdiv(tl.minimum(tl.maximum(count.to(tl.int32), 0), WIDTH), BLOCK_N)
    for tile in range(split, n_blocks, SPLITS):
        column = tile * BLOCK_N + columns
        raw_idx = tl.load(
            Selected + row.to(tl.int64) * selected_row_stride + column,
            mask=(column < WIDTH) & (column < count),
            other=-1,
        )
        if USE_PAGE_TABLE:
            log_valid = raw_idx >= 0
            safe_log = tl.maximum(raw_idx, 0)
            page_col = safe_log // PAGE_TOKENS
            in_table = log_valid & (page_col < table_width)
            safe_col = tl.minimum(page_col, table_width - 1).to(tl.int64)
            phys_page = tl.load(
                PageTable + row.to(tl.int64) * page_table_row_stride + safe_col,
                mask=in_table,
                other=-1,
            )
            valid = in_table & (phys_page >= 0)
            record = tl.where(valid, phys_page * PAGE_TOKENS + (safe_log % PAGE_TOKENS), -1)
        else:
            record = raw_idx
            valid = record >= 0
        latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, valid, BLOCK_N)
        scores = (tl.dot(q_nope, tl.trans(latent)) + tl.dot(q_rope, tl.trans(k_rope))) * SCALE_LOG2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        following = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)
        accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(tl.bfloat16), latent)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = following

    attended = normalizer > 0
    output = tl.where(attended[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    if SPLITS == 1:
        tl.store(
            Output + row.to(tl.int64) * output_row_stride + heads[:, None] * output_head_stride + dims[None, :],
            output.to(Output.dtype.element_ty),
            mask=heads[:, None] < HEADS,
        )
        if WRITE_LSE:
            lse = tl.where(attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
            tl.store(LseOut + row.to(tl.int64) * lse_row_stride + heads, lse, mask=heads < HEADS)
    else:
        lse = tl.where(attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial = (split * ROWS + row).to(tl.int64)
        tl.store(PartialOut + (partial * HEADS + heads[:, None]) * 512 + dims[None, :], output, mask=heads[:, None] < HEADS)
        tl.store(PartialLse + partial * HEADS + heads, lse, mask=heads < HEADS)


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _glm_nsa_dual_bank_mla(
    QNope,
    QRope,
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Selected,
    Counts,
    PageTable,
    SwaU8,
    SwaF32,
    SwaBF16,
    CandU8,
    CandF32,
    CandBF16,
    Positions,
    Requests,
    Starts,
    QueryStartLoc,
    StateRows,
    Output,
    PartialOut,
    PartialLse,
    qnope_row_stride,
    qnope_head_stride,
    qrope_row_stride,
    qrope_head_stride,
    selected_row_stride,
    page_table_row_stride,
    table_width,
    swa_u8_stride,
    swa_f32_stride,
    swa_bf16_stride,
    output_row_stride,
    output_head_stride,
    SCALE_LOG2: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    USE_PAGE_TABLE: tl.constexpr,
):
    """Single-pass online-softmax MLA over Bank A (paged top-k) union Bank B (SWA ring + candidates), NO dedup."""
    row = tl.program_id(0)
    head_block = tl.program_id(1)
    split = tl.program_id(2)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    columns = tl.arange(0, BLOCK_N)

    q_nope = tl.load(
        QNope + row.to(tl.int64) * qnope_row_stride + heads[:, None] * qnope_head_stride + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )
    q_rope = tl.load(
        QRope + row.to(tl.int64) * qrope_row_stride + heads[:, None] * qrope_head_stride + rope_dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )

    maximum = tl.full((BLOCK_H,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_H,), tl.float32)
    accumulator = tl.zeros((BLOCK_H, 512), tl.float32)

    # Bank A tiles: top-k from paged cache pool.latent[phys_idx]
    count_a = tl.load(Counts + row)
    n_blocks_a = tl.cdiv(tl.minimum(tl.maximum(count_a.to(tl.int32), 0), WIDTH), BLOCK_N)
    for tile in range(split, n_blocks_a, SPLITS):
        column = tile * BLOCK_N + columns
        raw_idx = tl.load(
            Selected + row.to(tl.int64) * selected_row_stride + column,
            mask=(column < WIDTH) & (column < count_a),
            other=-1,
        )
        if USE_PAGE_TABLE:
            log_valid = raw_idx >= 0
            safe_log = tl.maximum(raw_idx, 0)
            page_col = safe_log // PAGE_TOKENS
            in_table = log_valid & (page_col < table_width)
            safe_col = tl.minimum(page_col, table_width - 1).to(tl.int64)
            phys_page = tl.load(
                PageTable + row.to(tl.int64) * page_table_row_stride + safe_col,
                mask=in_table,
                other=-1,
            )
            valid = in_table & (phys_page >= 0)
            record = tl.where(valid, phys_page * PAGE_TOKENS + (safe_log % PAGE_TOKENS), -1)
        else:
            record = raw_idx
            valid = record >= 0
        latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, valid, BLOCK_N)
        scores = (tl.dot(q_nope, tl.trans(latent)) + tl.dot(q_rope, tl.trans(k_rope))) * SCALE_LOG2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        following = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)
        accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(tl.bfloat16), latent)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = following

    # Bank B tiles: causal sliding window (<= 128) from SWA ring history + private candidate records (NO dedup!)
    pos = tl.load(Positions + row).to(tl.int64)
    req = tl.load(Requests + row).to(tl.int64)
    safe_req = tl.maximum(req, 0)
    req_start = tl.load(Starts + safe_req).to(tl.int64)
    req_begin = tl.load(QueryStartLoc + safe_req).to(tl.int64)
    state_row = tl.load(StateRows + safe_req).to(tl.int64)
    row_active = (pos >= 0) & (req >= 0) & (state_row > 0)
    win_start = tl.maximum(pos - (WINDOW - 1), 0)
    count_b = tl.where(row_active, (pos - win_start + 1).to(tl.int32), 0)
    n_blocks_b = tl.cdiv(count_b, BLOCK_N)
    for tile_b in range(split, n_blocks_b, SPLITS):
        off = tile_b * BLOCK_N + columns
        b_valid = row_active & (off < count_b)
        k_pos = win_start + off.to(tl.int64)
        latent_b, k_rope_b = _dequantize_glm_nsa_bank_b(
            SwaU8,
            SwaF32,
            SwaBF16,
            CandU8,
            CandF32,
            CandBF16,
            state_row,
            swa_u8_stride,
            swa_f32_stride,
            swa_bf16_stride,
            k_pos,
            req_start,
            req_begin,
            b_valid,
            WINDOW,
            BLOCK_N,
        )
        scores_b = (tl.dot(q_nope, tl.trans(latent_b)) + tl.dot(q_rope, tl.trans(k_rope_b))) * SCALE_LOG2
        scores_b = tl.where(b_valid[None, :], scores_b, -1.0e20)
        following = tl.maximum(maximum, tl.max(scores_b, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probabilities = tl.where(b_valid[None, :], tl.math.exp2(scores_b - following[:, None]), 0.0)
        accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(tl.bfloat16), latent_b)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = following

    attended = normalizer > 0
    output = tl.where(attended[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    if SPLITS == 1:
        tl.store(
            Output + row.to(tl.int64) * output_row_stride + heads[:, None] * output_head_stride + dims[None, :],
            output.to(Output.dtype.element_ty),
            mask=heads[:, None] < HEADS,
        )
    else:
        lse = tl.where(attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial = (split * ROWS + row).to(tl.int64)
        tl.store(PartialOut + (partial * HEADS + heads[:, None]) * 512 + dims[None, :], output, mask=heads[:, None] < HEADS)
        tl.store(PartialLse + partial * HEADS + heads, lse, mask=heads < HEADS)


@triton.autotune(configs=[_CONFIG], key=[])
@triton.jit
def _glm_nsa_swa_mla(
    QNope,
    QRope,
    SwaU8,
    SwaF32,
    SwaBF16,
    CandU8,
    CandF32,
    CandBF16,
    Positions,
    Requests,
    Starts,
    QueryStartLoc,
    StateRows,
    Output,
    LseOut,
    qnope_row_stride,
    qnope_head_stride,
    qrope_row_stride,
    qrope_head_stride,
    swa_u8_stride,
    swa_f32_stride,
    swa_bf16_stride,
    output_row_stride,
    output_head_stride,
    lse_row_stride,
    SCALE_LOG2: tl.constexpr,
    HEADS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Prefill / large-batch Bank B MLA over ``[ring_prefix (<=127) || chunk_kv (T)]`` returning ``(out_b, lse_b_log2)``."""
    row = tl.program_id(0)
    head_block = tl.program_id(1)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    columns = tl.arange(0, BLOCK_N)

    pos = tl.load(Positions + row).to(tl.int64)
    req = tl.load(Requests + row).to(tl.int64)
    safe_req = tl.maximum(req, 0)
    req_start = tl.load(Starts + safe_req).to(tl.int64)
    req_begin = tl.load(QueryStartLoc + safe_req).to(tl.int64)
    state_row = tl.load(StateRows + safe_req).to(tl.int64)
    row_active = (pos >= 0) & (req >= 0) & (state_row > 0)
    win_start = tl.maximum(pos - (WINDOW - 1), 0)
    count_b = tl.where(row_active, (pos - win_start + 1).to(tl.int32), 0)

    q_nope = tl.load(
        QNope + row.to(tl.int64) * qnope_row_stride + heads[:, None] * qnope_head_stride + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )
    q_rope = tl.load(
        QRope + row.to(tl.int64) * qrope_row_stride + heads[:, None] * qrope_head_stride + rope_dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )

    maximum = tl.full((BLOCK_H,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_H,), tl.float32)
    accumulator = tl.zeros((BLOCK_H, 512), tl.float32)

    n_blocks_b = tl.cdiv(count_b, BLOCK_N)
    for tile_b in range(0, n_blocks_b):
        off = tile_b * BLOCK_N + columns
        b_valid = row_active & (off < count_b)
        k_pos = win_start + off.to(tl.int64)
        latent_b, k_rope_b = _dequantize_glm_nsa_bank_b(
            SwaU8,
            SwaF32,
            SwaBF16,
            CandU8,
            CandF32,
            CandBF16,
            state_row,
            swa_u8_stride,
            swa_f32_stride,
            swa_bf16_stride,
            k_pos,
            req_start,
            req_begin,
            b_valid,
            WINDOW,
            BLOCK_N,
        )
        scores_b = (tl.dot(q_nope, tl.trans(latent_b)) + tl.dot(q_rope, tl.trans(k_rope_b))) * SCALE_LOG2
        scores_b = tl.where(b_valid[None, :], scores_b, -1.0e20)
        following = tl.maximum(maximum, tl.max(scores_b, axis=1))
        alpha = tl.math.exp2(maximum - following)
        probabilities = tl.where(b_valid[None, :], tl.math.exp2(scores_b - following[:, None]), 0.0)
        accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(tl.bfloat16), latent_b)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = following

    attended = normalizer > 0
    output = tl.where(attended[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    lse = tl.where(attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
    tl.store(
        Output + row.to(tl.int64) * output_row_stride + heads[:, None] * output_head_stride + dims[None, :],
        output.to(Output.dtype.element_ty),
        mask=heads[:, None] < HEADS,
    )
    tl.store(LseOut + row.to(tl.int64) * lse_row_stride + heads, lse, mask=heads < HEADS)


def glm_nsa_swa_mla_reference(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    swa_layer: torch.Tensor,
    cand_records: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    *,
    softmax_scale: float = 0.0625,
    window: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CPU/GPU reference for Bank B SWA MLA returning ``(out_b [T, H, 512], lse_b_log2 [T, H])``."""
    rows, heads, _ = q_nope.shape
    device = q_nope.device
    out_b = torch.zeros((rows, heads, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    lse_b = torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=device)

    cand_lat, cand_kr = dequantize_glm_nsa_records_cpu(cand_records.detach().cpu())
    cand_lat = cand_lat.to(device=device, dtype=torch.float32)
    cand_kr = cand_kr.to(device=device, dtype=torch.float32)

    swa_cache_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    scale_log2 = float(softmax_scale) * GLM_NSA_LOG2E

    for r in range(rows):
        pos = int(positions[r].item())
        req = int(requests[r].item())
        if pos < 0 or req < 0:
            continue
        st_row = int(state_rows[req].item())
        if st_row <= 0:
            continue
        req_start = int(starts[req].item())
        req_begin = int(query_start_loc[req].item())
        win_start = max(0, pos - (window - 1))
        if st_row not in swa_cache_cpu:
            hl, hk = dequantize_glm_nsa_records_cpu(swa_layer[st_row].detach().cpu().contiguous())
            swa_cache_cpu[st_row] = (hl.to(device=device, dtype=torch.float32), hk.to(device=device, dtype=torch.float32))
        hist_lat, hist_kr = swa_cache_cpu[st_row]

        k_lat_list: list[torch.Tensor] = []
        k_rope_list: list[torch.Tensor] = []
        for k_pos in range(win_start, pos + 1):
            if k_pos < req_start:
                slot = k_pos % window
                k_lat_list.append(hist_lat[slot])
                k_rope_list.append(hist_kr[slot])
            else:
                crow = req_begin + (k_pos - req_start)
                k_lat_list.append(cand_lat[crow])
                k_rope_list.append(cand_kr[crow])
        if not k_lat_list:
            continue
        k_lat = torch.stack(k_lat_list, dim=0)   # [K, 512]
        k_kr = torch.stack(k_rope_list, dim=0)   # [K, 64]
        qn = q_nope[r].to(torch.float32)         # [H, 512]
        qr = q_rope[r].to(torch.float32)         # [H, 64]
        scores_log2 = (qn @ k_lat.t() + qr @ k_kr.t()) * scale_log2  # [H, K]
        m = scores_log2.max(dim=-1, keepdim=True).values
        probs = torch.exp2(scores_log2 - m)
        denom = probs.sum(dim=-1, keepdim=True)
        out_r = (probs @ k_lat) / denom
        lse_r = (m + torch.log2(denom)).squeeze(-1)
        out_b[r] = out_r.to(torch.bfloat16)
        lse_b[r] = lse_r
    return out_b, lse_b


def glm_nsa_sparse_mla_reference(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    cache: torch.Tensor,
    selected: torch.Tensor,
    selected_lengths: torch.Tensor,
    *,
    page_table: torch.Tensor | None = None,
    softmax_scale: float = 0.0625,
    page_tokens: int = GLM_NSA_PAGE_TOKENS,
    return_lse: bool = False,
):
    """Pure-PyTorch CPU/GPU reference for Bank A sparse MLA over 656-byte GLM_NSA records."""
    rows, heads, _ = q_nope.shape
    device = q_nope.device
    flat_lat, flat_kr = dequantize_glm_nsa_records_cpu(cache.detach().cpu().contiguous())
    flat_lat = flat_lat.to(device=device, dtype=torch.float32)
    flat_kr = flat_kr.to(device=device, dtype=torch.float32)

    out_a = torch.zeros((rows, heads, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    lse_a = torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=device)
    scale_log2 = float(softmax_scale) * GLM_NSA_LOG2E
    width = int(selected.shape[1])

    for r in range(rows):
        cnt = min(max(int(selected_lengths[r].item()), 0), width)
        if cnt <= 0:
            continue
        rec_ids: list[int] = []
        for c in range(cnt):
            raw = int(selected[r, c].item())
            if raw < 0:
                continue
            if page_table is not None:
                pcol = raw // page_tokens
                if pcol >= page_table.shape[1]:
                    continue
                ppage = int(page_table[r, pcol].item())
                if ppage < 0:
                    continue
                rec_ids.append(ppage * page_tokens + (raw % page_tokens))
            else:
                rec_ids.append(raw)
        if not rec_ids:
            continue
        idx_t = torch.tensor(rec_ids, dtype=torch.long, device=device)
        k_lat = flat_lat.index_select(0, idx_t)
        k_kr = flat_kr.index_select(0, idx_t)
        qn = q_nope[r].to(torch.float32)
        qr = q_rope[r].to(torch.float32)
        scores_log2 = (qn @ k_lat.t() + qr @ k_kr.t()) * scale_log2
        m = scores_log2.max(dim=-1, keepdim=True).values
        probs = torch.exp2(scores_log2 - m)
        denom = probs.sum(dim=-1, keepdim=True)
        out_a[r] = ((probs @ k_lat) / denom).to(torch.bfloat16)
        lse_a[r] = (m + torch.log2(denom)).squeeze(-1)
    if return_lse:
        return out_a, lse_a
    return out_a


def glm_nsa_dual_bank_mla_reference(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    cache_a: torch.Tensor,
    selected: torch.Tensor,
    selected_lengths: torch.Tensor,
    swa_layer: torch.Tensor,
    cand_records: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    *,
    page_table: torch.Tensor | None = None,
    softmax_scale: float = 0.0625,
    page_tokens: int = GLM_NSA_PAGE_TOKENS,
    window: int = 128,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for Cycle-1 Dual-Bank MLA: softmax over ``[Q K_A^T || Q K_B^T]`` (NO dedup)."""
    out_a, lse_a = glm_nsa_sparse_mla_reference(
        q_nope,
        q_rope,
        cache_a,
        selected,
        selected_lengths,
        page_table=page_table,
        softmax_scale=softmax_scale,
        page_tokens=page_tokens,
        return_lse=True,
    )
    out_b, lse_b = glm_nsa_swa_mla_reference(
        q_nope,
        q_rope,
        swa_layer,
        cand_records,
        positions,
        requests,
        starts,
        query_start_loc,
        state_rows,
        softmax_scale=softmax_scale,
        window=window,
    )
    return merge_banks_lse_reference(out_a, lse_a, out_b, lse_b)


@triton.autotune(configs=[_COPY_CONFIG], key=[])
@triton.jit
def _gather_glm_nsa_records(
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Selected,
    Counts,
    PageTable,
    GatheredLatents,
    GatheredKRope,
    Indices,
    selected_row_stride,
    page_table_row_stride,
    table_width,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    USE_PAGE_TABLE: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = column < WIDTH
    count = tl.load(Counts + row)
    raw_idx = tl.load(
        Selected + row.to(tl.int64) * selected_row_stride + column,
        mask=inside & (column < count),
        other=-1,
    )
    if USE_PAGE_TABLE:
        log_valid = raw_idx >= 0
        safe_log = tl.maximum(raw_idx, 0)
        page_col = safe_log // PAGE_TOKENS
        in_table = log_valid & (page_col < table_width)
        safe_col = tl.minimum(page_col, table_width - 1).to(tl.int64)
        phys_page = tl.load(
            PageTable + row.to(tl.int64) * page_table_row_stride + safe_col,
            mask=in_table,
            other=-1,
        )
        valid = in_table & (phys_page >= 0)
        record = tl.where(valid, phys_page * PAGE_TOKENS + (safe_log % PAGE_TOKENS), -1)
    else:
        record = raw_idx
        valid = record >= 0
    slot = row * WIDTH + column
    tl.store(Indices + slot, tl.where(valid, slot, -1), mask=inside)
    latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, valid, BLOCK)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    tl.store(GatheredLatents + slot.to(tl.int64)[:, None] * 512 + dims[None, :], latent, mask=valid[:, None])
    tl.store(GatheredKRope + slot.to(tl.int64)[:, None] * 64 + rope_dims[None, :], k_rope, mask=valid[:, None])


@triton.autotune(configs=[_COPY_CONFIG], key=[])
@triton.jit
def _pull_glm_nsa_context(
    RecordsU8,
    RecordsF32,
    RecordsBF16,
    Table,
    End,
    LatentSlab,
    KRopeSlab,
    table_width,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    first = tl.program_id(0) * BLOCK
    end = tl.load(End)
    if first < end:
        token = first + tl.arange(0, BLOCK)
        live = token < end
        page = tl.load(Table + tl.minimum(token // PAGE_TOKENS, table_width - 1), mask=live, other=0).to(tl.int64)
        record = tl.where(live, page * PAGE_TOKENS + token % PAGE_TOKENS, -1)
        latent, k_rope = _dequantize_glm_nsa(RecordsU8, RecordsF32, RecordsBF16, record, live, BLOCK)
        dims = tl.arange(0, 512)
        rope_dims = tl.arange(0, 64)
        tl.store(LatentSlab + token.to(tl.int64)[:, None] * 512 + dims[None, :], latent, mask=live[:, None])
        tl.store(KRopeSlab + token.to(tl.int64)[:, None] * 64 + rope_dims[None, :], k_rope, mask=live[:, None])


@torch.library.custom_op("flare::sm103_cake_glm_nsa_mla", mutates_args=("output", "scratch"))
def _cake_glm_nsa(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    records: torch.Tensor,
    reads: list[torch.Tensor],
    output: torch.Tensor,
    scratch: list[torch.Tensor],
    handle: int,
) -> None:
    owner = _OWNERS[handle]
    if owner.q_nope is None:
        owner.run_functional(q_nope, q_rope, records, reads, output, scratch)
    else:
        owner.run_cake()


@_cake_glm_nsa.register_fake
def _fake_cake_glm_nsa(q_nope, q_rope, records, reads, output, scratch, handle) -> None:
    pass


@torch.library.custom_op("flare::sm103_cake_glm_nsa_mla_lse", mutates_args=("output", "lse_out", "scratch"))
def _cake_glm_nsa_with_lse(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    records: torch.Tensor,
    reads: list[torch.Tensor],
    output: torch.Tensor,
    lse_out: torch.Tensor,
    scratch: list[torch.Tensor],
    handle: int,
) -> None:
    owner = _OWNERS[handle]
    if owner.q_nope is None:
        owner.run_functional(q_nope, q_rope, records, reads, output, scratch, lse_out=lse_out)
    else:
        owner.run_cake(lse_out=lse_out)


@_cake_glm_nsa_with_lse.register_fake
def _fake_cake_glm_nsa_with_lse(q_nope, q_rope, records, reads, output, lse_out, scratch, handle) -> None:
    pass


def _records_656(cache: torch.Tensor):
    if cache.dtype != torch.uint8 or cache.shape[-1] != GLM_NSA_RECORD_BYTES or not cache.is_contiguous():
        raise ValueError("SM103 GLM_NSA sparse MLA requires contiguous 656-byte uint8 latent records")
    records = cache.reshape(-1, GLM_NSA_RECORD_BYTES)
    return records, records.view(torch.float32), records.view(torch.bfloat16)


def _check_glm_nsa_attention(q_nope: torch.Tensor, q_rope: torch.Tensor, output: torch.Tensor, lengths: torch.Tensor):
    rows, heads, dim = q_nope.shape
    if (
        dim != GLM_NSA_NOPE_DIM
        or q_nope.dtype != torch.bfloat16
        or q_nope.stride(2) != 1
        or q_rope.shape != (rows, heads, GLM_NSA_ROPE_DIM)
        or q_rope.dtype != torch.bfloat16
        or q_rope.stride(2) != 1
        or output.shape != q_nope.shape
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or lengths.shape != (rows,)
        or lengths.dtype != torch.int32
    ):
        raise ValueError(
            "SM103 GLM_NSA sparse MLA requires BF16 [rows, heads, 512] q_nope, BF16 [rows, heads, 64] q_rope, "
            "contiguous BF16 outputs, and int32 selected counts"
        )


def _check_page_table(page_table: torch.Tensor, rows: int) -> None:
    if (
        page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.shape[0] != rows
        or page_table.shape[1] < 1
        or page_table.stride(1) != 1
    ):
        raise ValueError(
            "SM103 GLM_NSA sparse MLA requires int32 [rows, blocks>=1] row-contiguous page_table"
        )


class _GlmNsaCakeAttention:
    """FlashInfer Cake DSA runners over 656-byte records with non-zero 64-dim interleaved RoPE."""

    def __init__(
        self,
        q_nope,
        q_rope,
        lengths,
        output,
        scale,
        *,
        slice_rows,
        latent_rows,
        return_lse: bool = False,
        compute_sms: int | None = None,
        session,
        name,
        workspace,
    ):
        if q_nope.shape[1] != GLM_NSA_HEADS:
            raise ValueError("Cake GLM_NSA sparse MLA requires 64 query heads")
        self.q_nope, self.q_rope, self.lengths, self.output, self.scale = q_nope, q_rope, lengths, output, scale
        self.return_lse = bool(return_lse)
        self.compute_sms = None if compute_sms is None else int(compute_sms)
        self.lse_output = (
            torch.full((q_nope.shape[0], GLM_NSA_HEADS), float("-inf"), dtype=torch.float32, device=q_nope.device)
            if self.return_lse
            else None
        )
        self.workspace = workspace
        rows = q_nope.shape[0]
        self.slice_rows = min(rows, slice_rows)
        self.slices = [(start, min(start + self.slice_rows, rows)) for start in range(0, rows, self.slice_rows)]
        cake_backend = _import_cake_backend()
        dsa_train_workspace_size = cake_backend.dsa_train_workspace_size

        width = self.slice_indices(*self.slices[0]).shape[1]
        with _scoped_cake_compute_sms(self.compute_sms):
            workspace_bytes = max(
                dsa_train_workspace_size(count, latent_rows, width, device=q_nope.device, backward=False)
                for count in {end - start for start, end in self.slices}
            )
        self.specs = (
            ((latent_rows, GLM_NSA_NOPE_DIM), torch.bfloat16),
            ((latent_rows, GLM_NSA_ROPE_DIM), torch.bfloat16),
            ((workspace_bytes,), torch.uint8),
            ((self.slice_rows, GLM_NSA_HEADS), torch.float32),
            ((self.slice_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), torch.bfloat16),
        )
        self.handle = _OWNERS.register(self)
        self.latents = torch.empty(0, dtype=torch.bfloat16, device=q_nope.device)
        self.k_rope = torch.empty(0, dtype=torch.bfloat16, device=q_nope.device)
        nbytes = sum((prod(shape) * dtype.itemsize + 255) // 256 * 256 for shape, dtype in self.specs)
        self.plan = native_plan(
            contract=GLM_NSA_CAKE_CONTRACT,
            query=GlmNsaCakeQuery(rows, self.slice_rows, latent_rows),
            device=q_nope.device,
            scratch_bytes=lambda tactic: nbytes,
            materialize=lambda tactic: tactic,
        )
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(run=lambda: None)),))
        register_finalizer(session, self.bind, workspace=workspace)

    def views(self):
        if isinstance(self.workspace, ScratchArena):
            return self.workspace.views(*self.specs)
        if not hasattr(self, "_private"):
            self._private = tuple(torch.empty(shape, dtype=dtype, device=self.q_nope.device) for shape, dtype in self.specs)
        return self._private

    def slice_indices(self, start, end):
        raise NotImplementedError

    def prepare_slice(self, q_nope, q_rope, latents, k_rope, indices, lengths, output, lse, residual, workspace):
        prepare_dsa_train = _import_cake_backend().prepare_dsa_train

        with _scoped_cake_compute_sms(self.compute_sms):
            return prepare_dsa_train(
                q_nope,
                q_rope,
                latents,
                k_rope,
                indices,
                topk_length=lengths,
                softmax_scale=self.scale,
                out=output,
                lse=lse,
                o_lo=residual,
                workspace_buffer=workspace,
                backward=False,
            )

    def bind(self):
        if self.q_nope is None:
            return
        self.latents, self.k_rope, self.forward_workspace, lse, residual = self.views()
        self.lse, self.residual = lse, residual
        self.runners = []
        for start, end in self.slices:
            count = end - start
            self.runners.append(
                self.prepare_slice(
                    self.q_nope[start:end],
                    self.q_rope[start:end],
                    self.latents,
                    self.k_rope,
                    self.slice_indices(start, end),
                    self.lengths[start:end],
                    self.output[start:end],
                    lse[:count],
                    residual[:count],
                    self.forward_workspace,
                )
            )

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        if self.q_nope is None:
            return
        self.runners = None
        self.q_nope = self.q_rope = self.lengths = self.output = self.workspace = None
        self.lse_output = None
        self.latents = self.k_rope = self.forward_workspace = self.lse = self.residual = None
        self._private = None
        if isinstance(self, _GatheredGlmNsaCake):
            self.selected = self.page_table = self.local = None
        else:
            self.positions = self.table = self.end = None

    def local_scratch(self, device):
        return [torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in self.specs]


class _GatheredGlmNsaCake(_GlmNsaCakeAttention):
    """Medium/large decode batches: gather selected 656B records into BF16 latents + k_rope and run Cake."""

    def __init__(
        self,
        q_nope,
        q_rope,
        records,
        selected,
        lengths,
        output,
        scale,
        *,
        page_table=None,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        return_lse: bool = False,
        compute_sms: int | None = None,
        session,
        name,
        workspace,
        examples=None,
    ):
        self.records, self.selected, self.page_table = records, selected, page_table
        self.use_page_table = page_table is not None
        self.width = selected.shape[1]
        slice_rows = min(q_nope.shape[0], CAKE_DECODE_ROWS)
        self.local = declaration_tensor(examples, "glm_nsa.cake.local", (slice_rows, self.width), torch.int32, q_nope.device)
        super().__init__(
            q_nope,
            q_rope,
            lengths,
            output,
            scale,
            slice_rows=slice_rows,
            latent_rows=slice_rows * self.width,
            return_lse=return_lse,
            compute_sms=compute_sms,
            session=session,
            name=name,
            workspace=workspace,
        )
        self.gather_options = {
            "WIDTH": self.width,
            "BLOCK": _COPY_BLOCK,
            "PAGE_TOKENS": int(page_tokens),
            "USE_PAGE_TABLE": self.use_page_table,
        }
        start, end = self.slices[0]
        self.gather = warmup_triton(
            _gather_glm_nsa_records.fn,
            self._gather_args(start, end),
            self._gather_grid(start, end),
            num_warps=_COPY_CONFIG.num_warps,
            num_stages=_COPY_CONFIG.num_stages,
            **self.gather_options,
        )

    def slice_indices(self, start, end):
        return self.local[: end - start]

    def _gather_args(self, start, end):
        rec_u8, rec_f32, rec_bf16 = self.records
        if self.use_page_table:
            pt_slice = self.page_table[start:end]
            pt_stride = self.page_table.stride(0)
            table_width = int(self.page_table.shape[1])
        else:
            pt_slice = self.selected[start:end]
            pt_stride = 0
            table_width = 1
        return (
            rec_u8,
            rec_f32,
            rec_bf16,
            self.selected[start:end],
            self.lengths[start:end],
            pt_slice,
            self.latents,
            self.k_rope,
            self.local,
            self.selected.stride(0),
            pt_stride,
            table_width,
        )

    def _gather_grid(self, start, end):
        return (end - start, triton.cdiv(self.width, _COPY_BLOCK), 1)

    def rebind_records(self, records):
        self.records = records

    def run_cake(self, *, lse_out: torch.Tensor | None = None):
        for (start, end), runner in zip(self.slices, self.runners, strict=True):
            launch_triton(
                _gather_glm_nsa_records,
                self.gather,
                self._gather_args(start, end),
                self._gather_grid(start, end),
                **self.gather_options,
            )
            runner.forward()
            if lse_out is not None:
                count = end - start
                lse_out[start:end].copy_(convert_cake_lse_ln_to_log2(self.lse[:count], self.lengths[start:end]))

    def run_functional(self, q_nope, q_rope, records, reads, output, scratch, *, lse_out: torch.Tensor | None = None):
        if self.use_page_table:
            selected, lengths, page_table = reads
            pt_stride = page_table.stride(0)
            table_width = int(page_table.shape[1])
        else:
            selected, lengths = reads
            page_table = None
            pt_stride = 0
            table_width = 1
        latents, k_rope, workspace, lse, residual, local = scratch
        rec_f32 = records.view(torch.float32)
        rec_bf16 = records.view(torch.bfloat16)
        for start, end in self.slices:
            pt_slice = page_table[start:end] if page_table is not None else selected[start:end]
            launch_triton(
                _gather_glm_nsa_records,
                self.gather,
                (
                    records,
                    rec_f32,
                    rec_bf16,
                    selected[start:end],
                    lengths[start:end],
                    pt_slice,
                    latents,
                    k_rope,
                    local,
                    selected.stride(0),
                    pt_stride,
                    table_width,
                ),
                self._gather_grid(start, end),
                **self.gather_options,
            )
            count = end - start
            self.prepare_slice(
                q_nope[start:end],
                q_rope[start:end],
                latents,
                k_rope,
                local[:count],
                lengths[start:end],
                output[start:end],
                lse[:count],
                residual[:count],
                workspace,
            ).forward()
            if lse_out is not None:
                lse_out[start:end].copy_(convert_cake_lse_ln_to_log2(lse[:count], lengths[start:end]))


class Sm103GlmNsaSparseMLA:
    """Sparse MLA on SM103 over 656-byte GLM_NSA records (BF16 q_nope [R, 64, 512] + BF16 q_rope [R, 64, 64]).

    When ``page_table`` (int32 ``[rows, blocks]``) is supplied, ``selected`` carries logical token positions
    and logical-to-physical page-table remapping executes fused inside the Triton decode/gather kernels.
    When ``page_table`` is ``None``, ``selected`` carries physical record indices directly.
    When ``return_lse=True``, ``__call__`` returns ``(output, lse_log2)`` with base-2 FP32 LSE.
    """

    def __init__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        cache: torch.Tensor,
        selected: torch.Tensor,
        cache_lengths: torch.Tensor,
        selected_lengths: torch.Tensor,
        output: torch.Tensor,
        *,
        softmax_scale: float = 0.0625,
        page_table: torch.Tensor | None = None,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        return_lse: bool = False,
        compute_sms: int | None = None,
        force_cake: bool = False,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        del cache_lengths
        rows, heads, _ = q_nope.shape
        _check_glm_nsa_attention(q_nope, q_rope, output, selected_lengths)
        if selected.dtype != torch.int32 or selected.shape[0] != rows or selected.stride(1) != 1:
            raise ValueError("SM103 GLM_NSA sparse MLA requires int32 [rows, width] selections")
        if page_table is not None:
            _check_page_table(page_table, rows)
        self.q_nope, self.q_rope = q_nope, q_rope
        self.selected, self.counts, self.output = selected, selected_lengths, output
        self.page_table = page_table
        self.use_page_table = page_table is not None
        self.return_lse = bool(return_lse)
        self.softmax_scale = float(softmax_scale)
        self.page_tokens = int(page_tokens)
        self.compute_sms = None if compute_sms is None else int(compute_sms)
        self.records = _records_656(cache)
        self.cake = None
        self.lse_out = (
            torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=q_nope.device)
            if self.return_lse
            else None
        )
        if q_nope.device.type != "cuda":
            self.output_shape = tuple(output.shape)
            self.splits = 1
            return
        if force_cake or rows > TRITON_ROWS:
            self.cake = _GatheredGlmNsaCake(
                q_nope,
                q_rope,
                self.records,
                selected,
                selected_lengths,
                output,
                float(softmax_scale),
                page_table=page_table,
                page_tokens=int(page_tokens),
                return_lse=self.return_lse,
                compute_sms=self.compute_sms,
                session=session,
                name=name,
                workspace=workspace,
                examples=examples,
            )
            return
        self.splits = splits_for(rows)
        if self.splits > 1 and self.splits * rows > PARTIAL_ROWS:
            raise ValueError(
                f"Sm103GlmNsaSparseMLA needs {self.splits * rows} partial rows, exceeding PARTIAL_ROWS={PARTIAL_ROWS}"
            )
        self.options = {
            "SCALE_LOG2": float(softmax_scale) * GLM_NSA_LOG2E,
            "HEADS": heads,
            "WIDTH": selected.shape[1],
            "ROWS": rows,
            "BLOCK_H": _BLOCK_H,
            "BLOCK_N": _BLOCK_N,
            "SPLITS": self.splits,
            "PAGE_TOKENS": int(page_tokens),
            "USE_PAGE_TABLE": self.use_page_table,
            "WRITE_LSE": bool(self.return_lse and self.splits == 1),
        }
        self.grid = (rows, triton.cdiv(heads, _BLOCK_H), self.splits)
        self.partial = declaration_tensor(examples, "glm_nsa.mla.partial", (PARTIAL_ROWS, heads, GLM_NSA_NOPE_DIM), torch.float32, q_nope.device)
        self.partial_lse = declaration_tensor(examples, "glm_nsa.mla.partial_lse", (PARTIAL_ROWS, heads), torch.float32, q_nope.device)
        self._bind_triton()
        self.compiled = warmup_triton(
            _glm_nsa_sparse_mla.fn,
            self.args,
            self.grid,
            num_warps=_CONFIG.num_warps,
            num_stages=_CONFIG.num_stages,
            **self.options,
        )
        if self.splits > 1:
            self.merge_options = {"HEADS": heads, "DIM": GLM_NSA_NOPE_DIM, "ROWS": rows, "SPLITS": self.splits}
            self.merge_grid = (rows, heads, 1)
            if self.return_lse:
                assert self.lse_out is not None
                self.merge_args = (
                    self.partial,
                    self.partial_lse,
                    output,
                    self.lse_out,
                    output.stride(0),
                    output.stride(1),
                    self.lse_out.stride(0),
                )
                self.merge = warmup_triton(
                    _merge_splits_with_lse.fn,
                    self.merge_args,
                    self.merge_grid,
                    num_warps=_MERGE_CONFIG.num_warps,
                    num_stages=_MERGE_CONFIG.num_stages,
                    **self.merge_options,
                )
            else:
                self.merge_args = (self.partial, self.partial_lse, output, output.stride(0), output.stride(1))
                self.merge = warmup_triton(
                    _merge_splits.fn,
                    self.merge_args,
                    self.merge_grid,
                    num_warps=_MERGE_CONFIG.num_warps,
                    num_stages=_MERGE_CONFIG.num_stages,
                    **self.merge_options,
                )

    def _bind_triton(self):
        qn, qr, s, o = self.q_nope, self.q_rope, self.selected, self.output
        rec_u8, rec_f32, rec_bf16 = self.records
        if self.use_page_table:
            pt, pt_stride, table_width = self.page_table, self.page_table.stride(0), int(self.page_table.shape[1])
        else:
            pt, pt_stride, table_width = s, 0, 1
        lse_dst = self.partial_lse if self.lse_out is None else self.lse_out
        self.args = (
            qn,
            qr,
            rec_u8,
            rec_f32,
            rec_bf16,
            s,
            self.counts,
            pt,
            o,
            self.partial,
            self.partial_lse,
            lse_dst,
            qn.stride(0),
            qn.stride(1),
            qr.stride(0),
            qr.stride(1),
            s.stride(0),
            pt_stride,
            table_width,
            o.stride(0),
            o.stride(1),
            lse_dst.stride(0),
        )

    def rebind_cache(self, cache: torch.Tensor):
        self.records = _records_656(cache)
        if self.cake is not None:
            self.cake.rebind_records(self.records)
        elif self.q_nope is not None and self.q_nope.device.type == "cuda":
            self._bind_triton()

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        if self.cake is not None:
            self.cake.functional(session=session)
            register_finalizer(session, self._release_examples)
        else:
            self._release_examples()
        return self

    def _release_examples(self):
        self.q_nope = self.q_rope = self.selected = self.counts = self.output = self.page_table = None
        self.lse_out = None
        self.args = self.partial = self.partial_lse = self.merge_args = None

    def __call__(
        self,
        q_nope=None,
        q_rope=None,
        selected=None,
        cache_lengths=None,
        selected_lengths=None,
        *,
        page_table=None,
        cache=None,
    ):
        del cache_lengths
        active_q = self.q_nope if q_nope is None else q_nope
        if active_q is not None and active_q.device.type != "cuda":
            qn = self.q_nope if q_nope is None else q_nope
            qr = self.q_rope if q_rope is None else q_rope
            sel = self.selected if selected is None else selected
            lens = self.counts if selected_lengths is None else selected_lengths
            pt = self.page_table if page_table is None else page_table
            raw_cache = self.records[0] if cache is None else cache
            return glm_nsa_sparse_mla_reference(
                qn,
                qr,
                raw_cache,
                sel,
                lens,
                page_table=pt if self.use_page_table else None,
                softmax_scale=self.softmax_scale,
                page_tokens=self.page_tokens,
                return_lse=self.return_lse,
            )

        if self.q_nope is None:
            rows = self.output_shape[0]
            if self.use_page_table:
                if page_table is None:
                    raise ValueError("paged Sm103GlmNsaSparseMLA requires page_table at call time")
                _check_page_table(page_table, rows)
            elif page_table is not None:
                raise ValueError("physical-slot Sm103GlmNsaSparseMLA cannot accept page_table at call time")
            records = self.records if cache is None else _records_656(cache)
            output = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=q_nope.device)
            if self.cake is not None:
                scratch = self.cake.local_scratch(q_nope.device)
                scratch.append(torch.empty((self.cake.slice_rows, self.cake.width), dtype=torch.int32, device=q_nope.device))
                reads = [selected, selected_lengths, page_table] if self.use_page_table else [selected, selected_lengths]
                if self.return_lse:
                    lse_out = torch.full((rows, self.output_shape[1]), float("-inf"), dtype=torch.float32, device=q_nope.device)
                    _cake_glm_nsa_with_lse(q_nope, q_rope, records[0], reads, output, lse_out, scratch, self.cake.handle)
                    return output, lse_out
                _cake_glm_nsa(q_nope, q_rope, records[0], reads, output, scratch, self.cake.handle)
                return output
            rows, heads, dim = self.output_shape
            partial = torch.empty((self.splits * rows, heads, dim), dtype=torch.float32, device=q_nope.device)
            lse = torch.empty((self.splits * rows, heads), dtype=torch.float32, device=q_nope.device)
            lse_out = (
                torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=q_nope.device)
                if self.return_lse
                else lse
            )
            if self.use_page_table:
                pt, pt_stride, table_width = page_table, page_table.stride(0), int(page_table.shape[1])
            else:
                pt, pt_stride, table_width = selected, 0, 1
            args = (
                q_nope,
                q_rope,
                *records,
                selected,
                selected_lengths,
                pt,
                output,
                partial,
                lse,
                lse_out,
                q_nope.stride(0),
                q_nope.stride(1),
                q_rope.stride(0),
                q_rope.stride(1),
                selected.stride(0),
                pt_stride,
                table_width,
                output.stride(0),
                output.stride(1),
                lse_out.stride(0),
            )
            launch_triton(_glm_nsa_sparse_mla, self.compiled, args, self.grid, **self.options)
            if self.splits > 1:
                if self.return_lse:
                    launch_triton(
                        _merge_splits_with_lse,
                        self.merge,
                        (partial, lse, output, lse_out, output.stride(0), output.stride(1), lse_out.stride(0)),
                        self.merge_grid,
                        **self.merge_options,
                    )
                else:
                    launch_triton(
                        _merge_splits,
                        self.merge,
                        (partial, lse, output, output.stride(0), output.stride(1)),
                        self.merge_grid,
                        **self.merge_options,
                    )
            return (output, lse_out) if self.return_lse else output
        if self.cake is not None:
            reads = [self.selected, self.counts, self.page_table] if self.use_page_table else [self.selected, self.counts]
            scratch_list = [
                self.cake.latents,
                self.cake.k_rope,
                self.cake.forward_workspace,
                self.cake.lse,
                self.cake.residual,
                self.cake.local,
            ]
            if self.return_lse:
                assert self.cake.lse_output is not None
                _cake_glm_nsa_with_lse(
                    self.q_nope,
                    self.q_rope,
                    self.records[0],
                    reads,
                    self.output,
                    self.cake.lse_output,
                    scratch_list,
                    self.cake.handle,
                )
                return self.output, self.cake.lse_output
            _cake_glm_nsa(
                self.q_nope,
                self.q_rope,
                self.records[0],
                reads,
                self.output,
                scratch_list,
                self.cake.handle,
            )
            return self.output
        launch_triton(_glm_nsa_sparse_mla, self.compiled, self.args, self.grid, **self.options)
        if self.splits > 1:
            if self.return_lse:
                launch_triton(_merge_splits_with_lse, self.merge, self.merge_args, self.merge_grid, **self.merge_options)
            else:
                launch_triton(_merge_splits, self.merge, self.merge_args, self.merge_grid, **self.merge_options)
        return (self.output, self.lse_out) if self.return_lse else self.output


PreparedGlmNsaSparseMLA = Sm103GlmNsaSparseMLA


class Sm103GlmNsaPrefillSparseMLA(_GlmNsaCakeAttention):
    """Single-request prefill on SM103 over 64-token 656-byte GLM_NSA pages."""

    def __init__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        selected_lengths: torch.Tensor,
        table: torch.Tensor,
        end: torch.Tensor,
        output: torch.Tensor,
        *,
        softmax_scale: float = 0.0625,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        return_lse: bool = False,
        compute_sms: int | None = None,
        session,
        name: str,
        workspace,
    ):
        _check_glm_nsa_attention(q_nope, q_rope, output, selected_lengths)
        if (
            positions.dtype != torch.int32
            or positions.shape[0] != q_nope.shape[0]
            or positions.stride(1) != 1
            or table.dtype != torch.int32
            or table.ndim != 1
            or table.stride(0) != 1
            or end.shape != (1,)
            or end.dtype != torch.int64
        ):
            raise ValueError(
                "SM103 GLM_NSA prefill sparse MLA requires int32 positions, int32 1D block table, and int64[1] end"
            )
        self.records, self.positions, self.table, self.end = _records_656(cache), positions, table, end
        self.softmax_scale = float(softmax_scale)
        self.page_tokens = int(page_tokens)
        self.compute_sms = None if compute_sms is None else int(compute_sms)
        if q_nope.device.type != "cuda":
            self.q_nope, self.q_rope, self.lengths, self.output = q_nope, q_rope, selected_lengths, output
            self.return_lse = bool(return_lse)
            self.output_shape = tuple(output.shape)
            return
        super().__init__(
            q_nope,
            q_rope,
            selected_lengths,
            output,
            float(softmax_scale),
            slice_rows=CAKE_PREFILL_ROWS,
            latent_rows=table.shape[0] * int(page_tokens),
            return_lse=return_lse,
            compute_sms=self.compute_sms,
            session=session,
            name=name,
            workspace=workspace,
        )
        self.pull_options = {"PAGE_TOKENS": int(page_tokens), "BLOCK": _COPY_BLOCK}
        self.pull_grid = (triton.cdiv(table.shape[0] * int(page_tokens), _COPY_BLOCK), 1, 1)
        self.pull = warmup_triton(
            _pull_glm_nsa_context.fn,
            self._pull_args(),
            self.pull_grid,
            num_warps=_COPY_CONFIG.num_warps,
            num_stages=_COPY_CONFIG.num_stages,
            **self.pull_options,
        )

    def slice_indices(self, start, end):
        return self.positions[start:end]

    def _pull_args(self):
        rec_u8, rec_f32, rec_bf16 = self.records
        return (rec_u8, rec_f32, rec_bf16, self.table, self.end, self.latents, self.k_rope, self.table.shape[0])

    def rebind_cache(self, cache: torch.Tensor):
        self.records = _records_656(cache)

    def run_cake(self, *, lse_out: torch.Tensor | None = None):
        launch_triton(_pull_glm_nsa_context, self.pull, self._pull_args(), self.pull_grid, **self.pull_options)
        for (start, stop), runner in zip(self.slices, self.runners, strict=True):
            runner.forward()
            if lse_out is not None:
                count = stop - start
                lse_out[start:stop].copy_(convert_cake_lse_ln_to_log2(self.lse[:count], self.lengths[start:stop]))

    def run_functional(self, q_nope, q_rope, records, reads, output, scratch, *, lse_out: torch.Tensor | None = None):
        positions, lengths, table, end = reads
        latents, k_rope, workspace, lse, residual = scratch
        launch_triton(
            _pull_glm_nsa_context,
            self.pull,
            (records, records.view(torch.float32), records.view(torch.bfloat16), table, end, latents, k_rope, table.shape[0]),
            self.pull_grid,
            **self.pull_options,
        )
        for start, stop in self.slices:
            count = stop - start
            self.prepare_slice(
                q_nope[start:stop],
                q_rope[start:stop],
                latents,
                k_rope,
                positions[start:stop],
                lengths[start:stop],
                output[start:stop],
                lse[:count],
                residual[:count],
                workspace,
            ).forward()
            if lse_out is not None:
                lse_out[start:stop].copy_(convert_cake_lse_ln_to_log2(lse[:count], lengths[start:stop]))

    def functional(self, *, session):
        if self.q_nope is not None and self.q_nope.device.type != "cuda":
            self.output_shape = tuple(self.output.shape)
            self.q_nope = self.q_rope = self.lengths = self.output = None
            return self
        return super().functional(session=session)

    def __call__(self, q_nope=None, q_rope=None, positions=None, selected_lengths=None, table=None, end=None, *, cache=None):
        active_q = self.q_nope if q_nope is None else q_nope
        if active_q is not None and active_q.device.type != "cuda":
            qn = self.q_nope if q_nope is None else q_nope
            qr = self.q_rope if q_rope is None else q_rope
            sel = self.positions if positions is None else positions
            lens = self.lengths if selected_lengths is None else selected_lengths
            tbl = self.table if table is None else table
            raw_cache = self.records[0] if cache is None else cache
            pt = tbl.unsqueeze(0).expand(qn.shape[0], -1)
            return glm_nsa_sparse_mla_reference(
                qn,
                qr,
                raw_cache,
                sel,
                lens,
                page_table=pt,
                softmax_scale=self.softmax_scale,
                page_tokens=self.page_tokens,
                return_lse=self.return_lse,
            )

        if self.q_nope is None:
            output = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=q_nope.device)
            records = self.records if cache is None else _records_656(cache)
            if self.return_lse:
                lse_out = torch.full((self.output_shape[0], self.output_shape[1]), float("-inf"), dtype=torch.float32, device=q_nope.device)
                _cake_glm_nsa_with_lse(
                    q_nope,
                    q_rope,
                    records[0],
                    [positions, selected_lengths, table, end],
                    output,
                    lse_out,
                    self.local_scratch(q_nope.device),
                    self.handle,
                )
                return output, lse_out
            _cake_glm_nsa(
                q_nope,
                q_rope,
                records[0],
                [positions, selected_lengths, table, end],
                output,
                self.local_scratch(q_nope.device),
                self.handle,
            )
            return output
        if self.return_lse:
            assert self.lse_output is not None
            _cake_glm_nsa_with_lse(
                self.q_nope,
                self.q_rope,
                self.records[0],
                [self.positions, self.lengths, self.table, self.end],
                self.output,
                self.lse_output,
                [self.latents, self.k_rope, self.forward_workspace, self.lse, self.residual],
                self.handle,
            )
            return self.output, self.lse_output
        _cake_glm_nsa(
            self.q_nope,
            self.q_rope,
            self.records[0],
            [self.positions, self.lengths, self.table, self.end],
            self.output,
            [self.latents, self.k_rope, self.forward_workspace, self.lse, self.residual],
            self.handle,
        )
        return self.output


class Sm103GlmNsaDualBankMLA:
    """Fused single-pass online-softmax Dual-Bank MLA for GlmLoop Cycle-1 decode / speculative verify."""

    def __init__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        cache_a: torch.Tensor,
        selected: torch.Tensor,
        selected_lengths: torch.Tensor,
        swa_layer: torch.Tensor,
        cand_records: torch.Tensor,
        positions: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        output: torch.Tensor,
        *,
        softmax_scale: float = 0.0625,
        page_table: torch.Tensor | None = None,
        page_tokens: int = GLM_NSA_PAGE_TOKENS,
        window: int = 128,
        compute_sms: int | None = None,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        del session, name, workspace
        self.compute_sms = None if compute_sms is None else int(compute_sms)
        rows, heads, _ = q_nope.shape
        _check_glm_nsa_attention(q_nope, q_rope, output, selected_lengths)
        if selected.dtype != torch.int32 or selected.shape[0] != rows or selected.stride(1) != 1:
            raise ValueError("Sm103GlmNsaDualBankMLA requires int32 [rows, width] selections")
        if page_table is not None:
            _check_page_table(page_table, rows)
        _swa_records_656(swa_layer)
        _records_656(cand_records)
        if cand_records.shape != (rows, GLM_NSA_RECORD_BYTES):
            raise ValueError(f"Sm103GlmNsaDualBankMLA expects cand_records [{rows}, 656], got {tuple(cand_records.shape)}")
        if swa_layer.shape[1] != window:
            raise ValueError(f"Sm103GlmNsaDualBankMLA swa_layer window mismatch: {swa_layer.shape[1]} != {window}")

        self.output_shape = tuple(output.shape)
        self.use_page_table = page_table is not None
        self.softmax_scale = float(softmax_scale)
        self.page_tokens = int(page_tokens)
        self.window = int(window)
        self.width = int(selected.shape[1])
        self.records_a = _records_656(cache_a)
        self.swa_layer = swa_layer

        if q_nope.device.type != "cuda":
            self.splits = 1
            self.compiled = None
            self.merge = None
            return

        self.splits = splits_for(rows)
        if self.splits > 1 and self.splits * rows > PARTIAL_ROWS:
            raise ValueError(
                f"Sm103GlmNsaDualBankMLA needs {self.splits * rows} partial rows, exceeding PARTIAL_ROWS={PARTIAL_ROWS}"
            )
        self.options = {
            "SCALE_LOG2": float(softmax_scale) * GLM_NSA_LOG2E,
            "HEADS": heads,
            "WIDTH": self.width,
            "ROWS": rows,
            "WINDOW": int(window),
            "BLOCK_H": _BLOCK_H,
            "BLOCK_N": _BLOCK_N,
            "SPLITS": self.splits,
            "PAGE_TOKENS": int(page_tokens),
            "USE_PAGE_TABLE": self.use_page_table,
        }
        self.grid = (rows, triton.cdiv(heads, _BLOCK_H), self.splits)
        partial = declaration_tensor(examples, "glm_nsa.dual.partial", (PARTIAL_ROWS, heads, GLM_NSA_NOPE_DIM), torch.float32, q_nope.device)
        partial_lse = declaration_tensor(examples, "glm_nsa.dual.partial_lse", (PARTIAL_ROWS, heads), torch.float32, q_nope.device)
        args = self._build_args(
            q_nope,
            q_rope,
            self.records_a,
            selected,
            selected_lengths,
            page_table,
            swa_layer,
            cand_records,
            positions,
            requests,
            starts,
            query_start_loc,
            state_rows,
            output,
            partial,
            partial_lse,
        )
        self.compiled = warmup_triton(
            _glm_nsa_dual_bank_mla.fn,
            args,
            self.grid,
            num_warps=_CONFIG.num_warps,
            num_stages=_CONFIG.num_stages,
            **self.options,
        )
        self.merge = None
        if self.splits > 1:
            self.merge_options = {"HEADS": heads, "DIM": GLM_NSA_NOPE_DIM, "ROWS": rows, "SPLITS": self.splits}
            self.merge_grid = (rows, heads, 1)
            self.merge = warmup_triton(
                _merge_splits.fn,
                (partial, partial_lse, output, output.stride(0), output.stride(1)),
                self.merge_grid,
                num_warps=_MERGE_CONFIG.num_warps,
                num_stages=_MERGE_CONFIG.num_stages,
                **self.merge_options,
            )

    def _build_args(
        self,
        q_nope,
        q_rope,
        records_a,
        selected,
        selected_lengths,
        page_table,
        swa_layer,
        cand_records,
        positions,
        requests,
        starts,
        query_start_loc,
        state_rows,
        output,
        partial,
        partial_lse,
    ):
        rec_u8, rec_f32, rec_bf16 = records_a
        swa_u8, swa_f32, swa_bf16, swa_u8_s, swa_f32_s, swa_bf16_s = _swa_records_656(swa_layer)
        cand_u8, cand_f32, cand_bf16 = _records_656(cand_records)
        if self.use_page_table:
            assert page_table is not None
            pt, pt_stride, table_width = page_table, page_table.stride(0), int(page_table.shape[1])
        else:
            pt, pt_stride, table_width = selected, 0, 1
        return (
            q_nope,
            q_rope,
            rec_u8,
            rec_f32,
            rec_bf16,
            selected,
            selected_lengths,
            pt,
            swa_u8,
            swa_f32,
            swa_bf16,
            cand_u8,
            cand_f32,
            cand_bf16,
            positions,
            requests,
            starts,
            query_start_loc,
            state_rows,
            output,
            partial,
            partial_lse,
            q_nope.stride(0),
            q_nope.stride(1),
            q_rope.stride(0),
            q_rope.stride(1),
            selected.stride(0),
            pt_stride,
            table_width,
            swa_u8_s,
            swa_f32_s,
            swa_bf16_s,
            output.stride(0),
            output.stride(1),
        )

    def functional(self, *, session=None):
        del session
        return self

    def __call__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        selected: torch.Tensor,
        selected_lengths: torch.Tensor,
        cand_records: torch.Tensor,
        positions: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        *,
        page_table: torch.Tensor | None = None,
        cache_a: torch.Tensor | None = None,
        swa_layer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        swa = self.swa_layer if swa_layer is None else swa_layer
        if q_nope.device.type != "cuda":
            raw_a = self.records_a[0] if cache_a is None else cache_a
            return glm_nsa_dual_bank_mla_reference(
                q_nope,
                q_rope,
                raw_a,
                selected,
                selected_lengths,
                swa,
                cand_records,
                positions,
                requests,
                starts,
                query_start_loc,
                state_rows,
                page_table=page_table if self.use_page_table else None,
                softmax_scale=self.softmax_scale,
                page_tokens=self.page_tokens,
                window=self.window,
            )
        rows, heads, dim = self.output_shape
        records_a = self.records_a if cache_a is None else _records_656(cache_a)
        output = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=q_nope.device)
        partial = torch.empty((self.splits * rows, heads, dim), dtype=torch.float32, device=q_nope.device)
        lse = torch.empty((self.splits * rows, heads), dtype=torch.float32, device=q_nope.device)
        args = self._build_args(
            q_nope,
            q_rope,
            records_a,
            selected,
            selected_lengths,
            page_table,
            swa,
            cand_records,
            positions,
            requests,
            starts,
            query_start_loc,
            state_rows,
            output,
            partial,
            lse,
        )
        launch_triton(_glm_nsa_dual_bank_mla, self.compiled, args, self.grid, **self.options)
        if self.splits > 1:
            launch_triton(
                _merge_splits,
                self.merge,
                (partial, lse, output, output.stride(0), output.stride(1)),
                self.merge_grid,
                **self.merge_options,
            )
        return output


class Sm103GlmNsaSwaMLA:
    """Prefill / large-batch Bank B SWA MLA returning ``(out_b [T, 64, 512], lse_b_log2 [T, 64])``."""

    def __init__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        swa_layer: torch.Tensor,
        cand_records: torch.Tensor,
        positions: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        output: torch.Tensor,
        *,
        softmax_scale: float = 0.0625,
        window: int = 128,
        session=None,
        name: str = "",
        workspace=None,
    ):
        del session, name, workspace
        rows, heads, dim = q_nope.shape
        if (
            dim != GLM_NSA_NOPE_DIM
            or q_nope.dtype != torch.bfloat16
            or q_rope.shape != (rows, heads, GLM_NSA_ROPE_DIM)
            or q_rope.dtype != torch.bfloat16
            or output.shape != q_nope.shape
            or output.dtype != torch.bfloat16
        ):
            raise ValueError("Sm103GlmNsaSwaMLA requires BF16 [T, H, 512] q_nope/output and [T, H, 64] q_rope")
        _swa_records_656(swa_layer)
        _records_656(cand_records)
        self.output_shape = tuple(output.shape)
        self.softmax_scale = float(softmax_scale)
        self.window = int(window)
        self.swa_layer = swa_layer

        if q_nope.device.type != "cuda":
            self.compiled = None
            return

        lse_ex = torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=q_nope.device)
        self.options = {
            "SCALE_LOG2": float(softmax_scale) * GLM_NSA_LOG2E,
            "HEADS": heads,
            "WINDOW": int(window),
            "BLOCK_H": _BLOCK_H,
            "BLOCK_N": _BLOCK_N,
        }
        self.grid = (rows, triton.cdiv(heads, _BLOCK_H), 1)
        args = self._build_args(
            q_nope,
            q_rope,
            swa_layer,
            cand_records,
            positions,
            requests,
            starts,
            query_start_loc,
            state_rows,
            output,
            lse_ex,
        )
        self.compiled = warmup_triton(
            _glm_nsa_swa_mla.fn,
            args,
            self.grid,
            num_warps=_CONFIG.num_warps,
            num_stages=_CONFIG.num_stages,
            **self.options,
        )

    def _build_args(
        self,
        q_nope,
        q_rope,
        swa_layer,
        cand_records,
        positions,
        requests,
        starts,
        query_start_loc,
        state_rows,
        output,
        lse_out,
    ):
        swa_u8, swa_f32, swa_bf16, swa_u8_s, swa_f32_s, swa_bf16_s = _swa_records_656(swa_layer)
        cand_u8, cand_f32, cand_bf16 = _records_656(cand_records)
        return (
            q_nope,
            q_rope,
            swa_u8,
            swa_f32,
            swa_bf16,
            cand_u8,
            cand_f32,
            cand_bf16,
            positions,
            requests,
            starts,
            query_start_loc,
            state_rows,
            output,
            lse_out,
            q_nope.stride(0),
            q_nope.stride(1),
            q_rope.stride(0),
            q_rope.stride(1),
            swa_u8_s,
            swa_f32_s,
            swa_bf16_s,
            output.stride(0),
            output.stride(1),
            lse_out.stride(0),
        )

    def functional(self, *, session=None):
        del session
        return self

    def __call__(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        cand_records: torch.Tensor,
        positions: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        *,
        swa_layer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        swa = self.swa_layer if swa_layer is None else swa_layer
        if q_nope.device.type != "cuda":
            return glm_nsa_swa_mla_reference(
                q_nope,
                q_rope,
                swa,
                cand_records,
                positions,
                requests,
                starts,
                query_start_loc,
                state_rows,
                softmax_scale=self.softmax_scale,
                window=self.window,
            )
        rows, heads, _ = self.output_shape
        output = torch.zeros(self.output_shape, dtype=torch.bfloat16, device=q_nope.device)
        lse_out = torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=q_nope.device)
        args = self._build_args(
            q_nope,
            q_rope,
            swa,
            cand_records,
            positions,
            requests,
            starts,
            query_start_loc,
            state_rows,
            output,
            lse_out,
        )
        launch_triton(_glm_nsa_swa_mla, self.compiled, args, self.grid, **self.options)
        return output, lse_out
