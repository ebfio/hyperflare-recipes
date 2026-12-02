# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103-native Triton DFlash2 circular FP8 KV ring writer and non-causal split-K GQA attention.

Replaces SM120-only ``PreparedPagedKVWriter``, ``PreparedWindowStaging``, and
``PreparedPagedAttention`` (``b12x.attention.paged``) for DFlash2 on GB300 SM103
(and also executes cleanly on SM120 for testing) while attending directly over
the circular FP8 draft KV rings with zero staging copy.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedChunkedAllGather
from hyperflare_recipes.components.dflash2 import _inverse, _norm, _rotary
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_batch import rotary_positions
from ignition.preparation.examples import declaration_tensor


@triton.jit
def _sm103_write_draft_kv_ring_kernel(
    KeyPtr,
    ValPtr,
    HistKeyPtr,
    HistValPtr,
    SlotsPtr,
    k_s0,
    k_s1,
    v_s0,
    v_s1,
    hk_s0,
    hk_s1,
    hk_s2,
    hv_s0,
    hv_s1,
    hv_s2,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    slot = tl.load(SlotsPtr + tok)
    if slot < 0:
        return
    state_row = slot // WINDOW
    pos_mod = slot % WINDOW
    d = tl.arange(0, HEAD_DIM)
    k = tl.load(KeyPtr + tok * k_s0 + kv_h * k_s1 + d).to(tl.float32)
    v = tl.load(ValPtr + tok * v_s0 + kv_h * v_s1 + d).to(tl.float32)
    k_fp8 = tl.maximum(tl.minimum(k, 448.0), -448.0).to(tl.float8e4nv)
    v_fp8 = tl.maximum(tl.minimum(v, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(HistKeyPtr + state_row * hk_s0 + pos_mod * hk_s1 + kv_h * hk_s2 + d, k_fp8)
    tl.store(HistValPtr + state_row * hv_s0 + pos_mod * hv_s1 + kv_h * hv_s2 + d, v_fp8)


def write_draft_kv_ring(
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Write BF16 draft context K/V into circular FP8 E4M3 continuation rings (respecting row_bytes stride)."""
    tokens, kv_heads, head_dim = key.shape
    window = int(history_key.shape[1])
    if key.device.type != "cuda":
        valid = slots >= 0
        if bool(valid.any()):
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            s = slots[idx]
            rows = s // window
            pos = s % window
            history_key[rows, pos] = key[idx].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            history_value[rows, pos] = value[idx].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return
    torch.library.wrap_triton(_sm103_write_draft_kv_ring_kernel)[(tokens, kv_heads)](
        key,
        value,
        history_key,
        history_value,
        slots,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        history_key.stride(0),
        history_key.stride(1),
        history_key.stride(2),
        history_value.stride(0),
        history_value.stride(1),
        history_value.stride(2),
        WINDOW=window,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


@triton.jit
def _sm103_dflash2_gqa_splitk_kernel(
    QueryPtr,
    KeyPtr,
    ValPtr,
    HistKeyPtr,
    HistValPtr,
    StartsPtr,
    StateRowsPtr,
    LengthsPtr,
    QueryStartLocPtr,
    PartOutPtr,
    PartLsePtr,
    q_s0,
    q_s1,
    k_s0,
    k_s1,
    v_s0,
    v_s1,
    hk_s0,
    hk_s1,
    hk_s2,
    hv_s0,
    hv_s1,
    hv_s2,
    po_s0,
    po_s1,
    po_s2,
    po_s3,
    pl_s0,
    pl_s1,
    pl_s2,
    softmax_scale_log2,
    GQA_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_Q_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    prop_len = tl.load(LengthsPtr + b).to(tl.int32)
    qi = tl.arange(0, BLOCK_Q_PAD)
    d = tl.arange(0, HEAD_DIM)
    q_count = BLOCK_SIZE * GQA_GROUP

    po_base = PartOutPtr + b * po_s0 + kv_h * po_s1 + split_id * po_s2
    pl_base = PartLsePtr + b * pl_s0 + kv_h * pl_s1 + split_id * pl_s2

    if prop_len <= 0:
        tl.store(pl_base + qi, tl.full((BLOCK_Q_PAD,), float("-inf"), dtype=tl.float32), mask=qi < q_count)
        tl.store(
            po_base + qi[:, None] * po_s3 + d[None, :],
            tl.zeros((BLOCK_Q_PAD, HEAD_DIM), dtype=tl.float32),
            mask=(qi < q_count)[:, None],
        )
        return

    q_start = tl.load(QueryStartLocPtr + b).to(tl.int64)
    start_pos = tl.load(StartsPtr + b).to(tl.int64)
    srow = tl.load(StateRowsPtr + b).to(tl.int64)

    tok_i = qi // GQA_GROUP
    gh_i = qi % GQA_GROUP
    head_i = kv_h * GQA_GROUP + gh_i
    q_valid = (qi < q_count) & (tok_i < prop_len)

    q = tl.load(
        QueryPtr + (q_start + tok_i)[:, None] * q_s0 + head_i[:, None] * q_s1 + d[None, :],
        mask=q_valid[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_Q_PAD,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q_PAD,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q_PAD, HEAD_DIM), dtype=tl.float32)

    # 1. Attend over this split's slice of circular FP8 target history [hist_start .. start_pos - 1].
    hist_len = tl.maximum(tl.minimum(start_pos, WINDOW), 0)
    hist_start = start_pos - hist_len
    chunk = tl.cdiv(hist_len, SPLIT_K)
    s_begin = split_id * chunk
    s_end = tl.minimum(s_begin + chunk, hist_len)

    hk_base = HistKeyPtr + srow * hk_s0 + kv_h * hk_s2
    hv_base = HistValPtr + srow * hv_s0 + kv_h * hv_s2

    n_pos = s_begin
    while n_pos < s_end:
        offs_n = n_pos + tl.arange(0, BLOCK_N)
        n_mask = offs_n < s_end
        ring_idx = (hist_start + offs_n) % WINDOW
        k_fp8 = tl.load(hk_base + ring_idx[:, None] * hk_s1 + d[None, :], mask=n_mask[:, None], other=0.0)
        v_fp8 = tl.load(hv_base + ring_idx[:, None] * hv_s1 + d[None, :], mask=n_mask[:, None], other=0.0)
        k_bf16 = k_fp8.to(tl.bfloat16)
        v_bf16 = v_fp8.to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k_bf16), out_dtype=tl.float32) * softmax_scale_log2
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_bf16, out_dtype=tl.float32)
        m_i = m_new
        n_pos += BLOCK_N

    # 2. Split 0 also attends non-causally over the proposal block's BF16 K/V tokens.
    if split_id == 0:
        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < prop_len
        kp = tl.load(
            KeyPtr + (q_start + p_offs)[:, None] * k_s0 + kv_h * k_s1 + d[None, :],
            mask=p_mask[:, None],
            other=0.0,
        )
        vp = tl.load(
            ValPtr + (q_start + p_offs)[:, None] * v_s0 + kv_h * v_s1 + d[None, :],
            mask=p_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(kp), out_dtype=tl.float32) * softmax_scale_log2
        qk = tl.where(p_mask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(qk - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vp, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_norm = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))
    tl.store(pl_base + qi, lse, mask=qi < q_count)
    tl.store(po_base + qi[:, None] * po_s3 + d[None, :], out_norm, mask=(qi < q_count)[:, None])


@triton.jit
def _sm103_dflash2_gqa_combine_kernel(
    PartOutPtr,
    PartLsePtr,
    LengthsPtr,
    QueryStartLocPtr,
    OutPtr,
    po_s0,
    po_s1,
    po_s2,
    po_s3,
    pl_s0,
    pl_s1,
    pl_s2,
    o_s0,
    o_s1,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)
    tok_i = tl.program_id(2).to(tl.int64)

    prop_len = tl.load(LengthsPtr + b).to(tl.int64)
    if tok_i >= prop_len:
        return
    q_start = tl.load(QueryStartLocPtr + b).to(tl.int64)

    gh = tl.arange(0, GQA_GROUP)
    d = tl.arange(0, HEAD_DIM)
    qi = tok_i * GQA_GROUP + gh
    head_i = kv_h * GQA_GROUP + gh

    m_max = tl.full((GQA_GROUP,), float("-inf"), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(PartLsePtr + b * pl_s0 + kv_h * pl_s1 + s * pl_s2 + qi)
        m_max = tl.maximum(m_max, lse_s)

    w_sum = tl.zeros((GQA_GROUP,), dtype=tl.float32)
    acc = tl.zeros((GQA_GROUP, HEAD_DIM), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        lse_s = tl.load(PartLsePtr + b * pl_s0 + kv_h * pl_s1 + s * pl_s2 + qi)
        w_s = tl.where(m_max == float("-inf"), 0.0, tl.exp2(lse_s - m_max))
        part_s = tl.load(PartOutPtr + b * po_s0 + kv_h * po_s1 + s * po_s2 + qi[:, None] * po_s3 + d[None, :])
        w_sum += w_s
        acc += part_s * w_s[:, None]

    inv_w = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    out = (acc * inv_w[:, None]).to(tl.bfloat16)
    tl.store(OutPtr + (q_start + tok_i) * o_s0 + head_i[:, None] * o_s1 + d[None, :], out)


def dflash2_gqa_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    """Pure PyTorch FP32 reference for non-causal DFlash2 GQA over circular FP8 rings + BF16 proposals."""
    tokens, num_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    window = history_key.shape[1]
    gqa_group = num_heads // kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros_like(query)
    batch = int(starts.numel())

    for b in range(batch):
        prop_len = int(lengths[b].item())
        if prop_len <= 0:
            continue
        q_off = int(query_start_loc[b].item())
        start_pos = int(starts[b].item())
        srow = int(state_rows[b].item())
        hist_len = max(0, min(start_pos, window))
        hist_start = start_pos - hist_len

        q_b = query[q_off : q_off + prop_len].float()  # [P, H, D]
        kp_b = key[q_off : q_off + prop_len].float()   # [P, Hkv, D]
        vp_b = value[q_off : q_off + prop_len].float()

        if hist_len > 0:
            ring_idx = (torch.arange(hist_len, device=query.device, dtype=torch.int64) + hist_start) % window
            kh_b = history_key[srow, ring_idx].to(torch.bfloat16).float()
            vh_b = history_value[srow, ring_idx].to(torch.bfloat16).float()
            k_all = torch.cat((kh_b, kp_b), dim=0)  # [hist_len + P, Hkv, D]
            v_all = torch.cat((vh_b, vp_b), dim=0)
        else:
            k_all = kp_b
            v_all = vp_b

        # Expand KV heads across GQA group.
        k_exp = k_all.repeat_interleave(gqa_group, dim=1)  # [N, H, D]
        v_exp = v_all.repeat_interleave(gqa_group, dim=1)
        scores = torch.einsum("phd,nhd->hpn", q_b, k_exp) * scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("hpn,nhd->phd", probs, v_exp)
        out[q_off : q_off + prop_len] = attn.to(query.dtype)
    return out


def sm103_dflash2_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    block_size: int,
    split_k: int = 4,
) -> torch.Tensor:
    """Launch SM103-native non-causal split-K GQA directly over circular FP8 history rings + BF16 proposals."""
    if query.device.type != "cuda":
        return dflash2_gqa_reference(
            query, key, value, history_key, history_value, starts, state_rows, lengths, query_start_loc
        )
    tokens, num_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    batch = int(starts.numel())
    window = int(history_key.shape[1])
    gqa_group = num_heads // kv_heads
    if num_heads % kv_heads != 0:
        raise ValueError(f"GQA requires num_heads ({num_heads}) divisible by kv_heads ({kv_heads})")
    if block_size <= 0 or block_size > 16:
        raise ValueError(f"SM103 DFlash2 attention supports block_size in [1, 16], got {block_size}")

    q_count = block_size * gqa_group
    block_q_pad = triton.next_power_of_2(max(16, q_count))
    block_p = 16
    block_n = 64
    softmax_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634

    part_out = torch.empty((batch, kv_heads, split_k, q_count, head_dim), dtype=torch.float32, device=query.device)
    part_lse = torch.empty((batch, kv_heads, split_k, q_count), dtype=torch.float32, device=query.device)
    out = torch.zeros_like(query)

    torch.library.wrap_triton(_sm103_dflash2_gqa_splitk_kernel)[(batch, kv_heads, split_k)](
        query,
        key,
        value,
        history_key,
        history_value,
        starts,
        state_rows,
        lengths,
        query_start_loc,
        part_out,
        part_lse,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        history_key.stride(0),
        history_key.stride(1),
        history_key.stride(2),
        history_value.stride(0),
        history_value.stride(1),
        history_value.stride(2),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_out.stride(3),
        part_lse.stride(0),
        part_lse.stride(1),
        part_lse.stride(2),
        softmax_scale_log2,
        GQA_GROUP=gqa_group,
        BLOCK_SIZE=block_size,
        BLOCK_Q_PAD=block_q_pad,
        BLOCK_N=block_n,
        BLOCK_P=block_p,
        WINDOW=window,
        HEAD_DIM=head_dim,
        SPLIT_K=split_k,
        num_warps=4,
    )
    torch.library.wrap_triton(_sm103_dflash2_gqa_combine_kernel)[(batch, kv_heads, block_size)](
        part_out,
        part_lse,
        lengths,
        query_start_loc,
        out,
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_out.stride(3),
        part_lse.stride(0),
        part_lse.stride(1),
        part_lse.stride(2),
        out.stride(0),
        out.stride(1),
        GQA_GROUP=gqa_group,
        HEAD_DIM=head_dim,
        SPLIT_K=split_k,
        num_warps=4,
    )
    return out


class Sm103PreparedContext:
    """SM103-native drop-in replacement for ``dflash2.PreparedContext`` (zero b12x SM120 KV writer)."""

    def __init__(
        self,
        weights,
        auxiliary,
        metadata,
        pool,
        *,
        session,
        name,
        workspace,
        runtime=None,
        coordinator=None,
        compact_prefill=False,
        examples=None,
    ):
        c, a = weights.config.draft, weights.config.draft.attention
        self.window = a.window
        tokens, hidden = auxiliary.shape[0], c.text["hidden_size"]
        compact = compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > self.window
        if compact and tokens != self.window:
            raise ValueError("compact prefill context requires one retained window of auxiliary rows")
        self.compact = compact
        _, kv_heads = a.local(weights.shard)
        self.kv_heads, self.key_dim, self.value_dim = kv_heads, a.key_dim, a.value_dim
        self.inverse = _inverse(a, auxiliary.device)
        local = declaration_tensor(
            examples,
            "dflash.context.local",
            (tokens, hidden // weights.shard.world_size),
            torch.bfloat16,
            auxiliary.device,
        )
        projected = declaration_tensor(
            examples, "dflash.context.projected", (tokens, hidden), torch.bfloat16, auxiliary.device
        )
        self.project = prepare_projection(
            auxiliary,
            weights.draft.projection,
            local,
            session=session,
            name=name + ".project",
            workspace=workspace,
        ).functional(session=session)
        self.gather = PreparedChunkedAllGather(
            local,
            projected,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".gather",
        )
        self.gather.functional(session=session)
        self.norm = _norm(weights.draft.hidden_norm, c.text["rms_norm_eps"])
        kv_shape = (tokens, c.layers * kv_heads * (a.key_dim + a.value_dim))
        kv = declaration_tensor(examples, "dflash.context.kv", kv_shape, torch.bfloat16, auxiliary.device)
        self.project_kv = prepare_projection(
            projected,
            weights.draft.context_kv,
            kv,
            session=session,
            name=name + ".kv",
            workspace=workspace,
        ).functional(session=session)
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            norm = _norm(layer.key_norm, c.text["rms_norm_eps"])
            hist_k = pool.reserved_region(f"draft{index}.key")
            hist_v = pool.reserved_region(f"draft{index}.value")
            self.layers.append((norm, hist_k, hist_v))

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if not self.compact:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            valid = (positions >= 0) & (offset >= 0) & (offset < count)
            valid &= offset >= (count - self.window).clamp_min(0)
            states = m.state_rows[m.requests]
        else:
            count = counts[0].long()
            kept = count.clamp(max=self.window)
            offsets = torch.arange(auxiliary.shape[0], device=auxiliary.device)
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(0, m.positions.numel() - 1)
            positions = m.positions[indices]
            valid = (offsets < kept) & (positions >= 0)
            states = m.state_rows[0]
        rope, axes = positions, rotary_positions(m)
        if axes is not m.positions:
            rope = axes[indices] if self.compact else axes
        slots = torch.where(valid, states * self.window + positions.remainder(self.window), -1)
        projected = self.norm(self.gather(self.project(auxiliary)))
        kv = self.project_kv(projected)
        key_shape = (auxiliary.shape[0], self.kv_heads, self.key_dim)
        val_shape = (auxiliary.shape[0], self.kv_heads, self.value_dim)
        width = self.kv_heads * self.key_dim
        chunks = kv.view(auxiliary.shape[0], len(self.layers), width + self.kv_heads * self.value_dim)
        for index, (norm, hist_k, hist_v) in enumerate(self.layers):
            key = _rotary(norm(chunks[:, index, :width].view(key_shape)), rope, self.inverse).contiguous()
            value = chunks[:, index, width:].view(val_shape).contiguous()
            write_draft_kv_ring(key, value, hist_k, hist_v, slots)

    def scratch_tensors(self):
        return ()


class Sm103DraftAttention:
    """SM103-native drop-in replacement for ``dflash2.DraftAttention`` (zero window staging, zero b12x)."""

    def __init__(
        self,
        index,
        weights,
        source,
        config,
        shard,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        coordinator,
        session,
        name,
        workspace,
    ):
        del metadata
        a, self.window = config.attention, config.attention.window
        self.block_size = int(scratch.block_size)
        self.qkv = prepare_projection(
            source,
            weights.qkv,
            scratch.qkv,
            session=session,
            name=name + ".qkv",
            workspace=workspace,
        ).functional(session=session)
        self.q_norm = _norm(weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = _norm(weights.key_norm, config.text["rms_norm_eps"])
        self.inverse = _inverse(a, source.device)
        self.history_key = pool.reserved_region(f"draft{index}.key")
        self.history_value = pool.reserved_region(f"draft{index}.value")
        self.output = prepare_projection(
            scratch.attended.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".output",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedAllReduce(
            scratch.partial,
            scratch.output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)
        self.hidden_size = config.text["hidden_size"]
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.value_shape = tuple(scratch.value.shape)

    def functional(self):
        return self

    def project(self, source, metadata):
        m = metadata
        q_width = self.query_shape[1] * self.query_shape[2]
        kv_width = self.key_shape[1] * self.key_shape[2]
        projected = self.qkv(source)
        q, k, v = projected.split((q_width, kv_width, self.value_shape[1] * self.value_shape[2]), -1)
        query = _rotary(self.q_norm(q.view(self.query_shape)), rotary_positions(m), self.inverse).contiguous()
        key = _rotary(self.k_norm(k.view(self.key_shape)), rotary_positions(m), self.inverse).contiguous()
        value = v.view(self.value_shape).contiguous()
        return projected, query, key, value

    def attend(self, query, key, value, metadata):
        m = metadata
        return sm103_dflash2_gqa(
            query,
            key,
            value,
            self.history_key,
            self.history_value,
            m.starts,
            m.state_rows,
            m.lengths,
            m.query_start_loc,
            block_size=self.block_size,
        )

    def __call__(self, source, metadata):
        _, query, key, value = self.project(source, metadata)
        attended = self.attend(query, key, value, metadata)
        return self.reduce(self.output(attended.flatten(1)))
