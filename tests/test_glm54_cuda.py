# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for GLM-5.4 (GlmLoop) SM103 Triton and FlashInfer Cake kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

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
    commit_swa_latent_reference,
    commit_swa_latent_triton,
    glm_nsa_dual_bank_mla_reference,
    glm_nsa_sparse_mla_reference,
    merge_banks_lse_reference,
    merge_banks_lse_triton,
    write_glm_nsa_mla_cache,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.glm54.attention import (
    PreparedGlm54Attention,
    build_rotary_inv_freq,
    token_slots_from_pages,
)
from hyperflare_recipes.recipes.glm54.config import DAMP_GATE_RMS_NORM_EPS, Glm54Config
from hyperflare_recipes.recipes.glm54.decoder import enter_region_fused, enter_region_reference
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU (Gate-2 window)")


def test_enter_region_fused_cuda_parity():
    torch.manual_seed(7)
    device = torch.device("cuda")
    T, H = 16, 6144
    h25 = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    h53 = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    h81 = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    w0 = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.05
    b0 = torch.tensor([0.15], dtype=torch.bfloat16, device=device)
    w1 = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.05
    b1 = torch.tensor([-0.25], dtype=torch.bfloat16, device=device)

    h26_t, c0_t, beta0_t = enter_region_fused(h25, None, None, w0, b0, eps=DAMP_GATE_RMS_NORM_EPS)
    h26_r, c0_r, beta0_r = enter_region_reference(h25, None, None, w0, b0, eps=DAMP_GATE_RMS_NORM_EPS)
    assert torch.equal(h26_t, h26_r)
    assert torch.equal(c0_t, c0_r)
    assert torch.allclose(beta0_t.float(), beta0_r.float(), atol=1e-2, rtol=1e-2)

    h54_t, c1_t, beta1_t = enter_region_fused(h53, c0_r, beta0_r, w1, b1, eps=DAMP_GATE_RMS_NORM_EPS)
    h54_r, c1_r, beta1_r = enter_region_reference(h53, c0_r, beta0_r, w1, b1, eps=DAMP_GATE_RMS_NORM_EPS)
    assert torch.equal(h54_t, h54_r)
    assert torch.equal(c1_t, c1_r)
    assert torch.allclose(beta1_t.float(), beta1_r.float(), atol=1e-2, rtol=1e-2)

    h82_t, _, beta2_t = enter_region_fused(h81, c1_r, beta1_r, None, None, eps=DAMP_GATE_RMS_NORM_EPS)
    h82_r, _, beta2_r = enter_region_reference(h81, c1_r, beta1_r, None, None, eps=DAMP_GATE_RMS_NORM_EPS)
    assert torch.equal(h82_t, h82_r)
    assert beta2_t is None and beta2_r is None


def test_merge_banks_lse_triton_cuda_parity():
    torch.manual_seed(11)
    device = torch.device("cuda")
    rows, heads, dim = 8, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM
    out_a = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    out_b = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    la = torch.randn((rows, heads), dtype=torch.float32, device=device) * 4.0
    lb = torch.randn((rows, heads), dtype=torch.float32, device=device) * 4.0
    la[1] = float("-inf")
    lb[2] = float("-inf")
    la[3] = float("-inf")
    lb[3] = float("-inf")
    out_a[3] = 100.0
    out_b[3] = -100.0

    got = merge_banks_lse_triton(out_a, la, out_b, lb)
    ref = merge_banks_lse_reference(out_a, la, out_b, lb)
    assert torch.allclose(got.float(), ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(got[1], out_b[1])
    assert torch.equal(got[2], out_a[2])
    assert torch.equal(got[3], torch.zeros_like(got[3]))


@pytest.mark.parametrize(
    "case_name,starts_l,qsl_l,state_l,counts_l,max_q",
    [
        ("partial_and_zero", [200, 178], [0, 8, 16], [1, 2], [3, 0], 8),
        ("verify_w8_partial_1_3_7_wrap", [200, 126, 255, 0], [0, 8, 16, 24, 32], [1, 2, 3, 0], [1, 3, 7, 0], 8),
        ("start_zero_small_count", [0, 0], [0, 8, 16], [1, 2], [1, 0], 8),
        ("prefill_exceeds_window", [10], [0, 200], [1], [200], None),
    ],
)
def test_commit_swa_latent_triton_cuda_parity(case_name, starts_l, qsl_l, state_l, counts_l, max_q):
    del case_name
    torch.manual_seed(17)
    device = torch.device("cuda")
    window = 128
    # Simulate non-contiguous StateStorage stride (256B aligned)
    row_stride = ((2 * window * GLM_NSA_RECORD_BYTES + 255) // 256) * 256
    backing_t = torch.randint(0, 200, (4, row_stride), dtype=torch.uint8, device=device)
    backing_r_cpu = backing_t.clone().cpu()
    swa_t = backing_t[:, : window * GLM_NSA_RECORD_BYTES].view(4, window, GLM_NSA_RECORD_BYTES)
    swa_r_cpu = backing_r_cpu[:, : window * GLM_NSA_RECORD_BYTES].view(4, window, GLM_NSA_RECORD_BYTES)

    cand = torch.randint(1, 255, (qsl_l[-1], GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    starts = torch.tensor(starts_l, dtype=torch.int64, device=device)
    qsl = torch.tensor(qsl_l, dtype=torch.int32, device=device)
    state_rows = torch.tensor(state_l, dtype=torch.int64, device=device)
    counts = torch.tensor(counts_l, dtype=torch.int32, device=device)

    commit_swa_latent_triton(cand, swa_t, starts, qsl, state_rows, counts, window=window, max_query_tokens=max_q)
    commit_swa_latent_reference(
        cand.cpu(), swa_r_cpu, starts.cpu(), qsl.cpu(), state_rows.cpu(), counts.cpu(), window=window
    )
    assert torch.equal(swa_t.cpu(), swa_r_cpu)


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_dual_bank_and_swa_mla_triton_cuda_parity(rows: int):
    """Verify fused Triton Dual-Bank AND split Bank-A (Triton/FlashInfer Cake return_lse=True) + Bank-B SWA + merge."""
    torch.manual_seed(23 + rows)
    device = torch.device("cuda")
    heads, window, page_tokens = GLM_NSA_HEADS, 128, GLM_NSA_PAGE_TOKENS
    scale = 0.0625

    cache_a = torch.zeros((4, page_tokens, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    swa_layer = torch.zeros((3, window, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)

    # Fill 144 tokens in Bank A and 128 history tokens (16..143) in Bank B
    a_lat = torch.randn((144, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.2
    a_kr = torch.randn((144, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.2
    write_glm_nsa_mla_cache(a_lat, a_kr, torch.arange(144, dtype=torch.int32, device=device), cache_a)

    b_hist = torch.zeros((144, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    write_glm_nsa_mla_cache(
        torch.randn((144, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.randn((144, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.arange(144, dtype=torch.int32, device=device),
        b_hist,
    )
    for p in range(16, 144):
        swa_layer[1, p % window].copy_(b_hist[p])

    cand = torch.zeros((rows, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    write_glm_nsa_mla_cache(
        torch.randn((rows, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.randn((rows, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.arange(rows, dtype=torch.int32, device=device),
        cand,
    )

    width = 64
    active_rows = rows if rows == 1 else rows - 1
    selected = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    for r in range(active_rows):
        selected[r, :32] = torch.arange(112, 144, dtype=torch.int32, device=device)
    selected_lengths = torch.full((rows,), 32, dtype=torch.int32, device=device)
    if rows > 1:
        selected_lengths[-1] = 0  # padded inactive row

    page_table = torch.tensor([[0, 1, 2, 3]] * rows, dtype=torch.int32, device=device)
    pos_list = [144 + r for r in range(active_rows)] + ([] if rows == 1 else [-1])
    positions = torch.tensor(pos_list, dtype=torch.int64, device=device)
    requests = torch.zeros((rows,), dtype=torch.int64, device=device)
    starts = torch.tensor([144], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, active_rows], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1], dtype=torch.int64, device=device)

    # Exercise head-major transposed q_nope matching PreparedGlm54Attention.query_absorption(...).transpose(0, 1)
    q_nope_ex = torch.empty((rows, heads, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    q_rope_ex = torch.empty((rows, heads, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)
    q_nope = (torch.randn((heads, rows, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.1).transpose(0, 1)
    q_rope = torch.randn((rows, heads, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.1

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"glm54-dual-decode-{rows}",
        workload_schema="glm54-cuda-test",
        numerical_policy="glm54-cuda-test",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        dual_op = Sm103GlmNsaDualBankMLA(
            q_nope_ex,
            q_rope_ex,
            cache_a,
            selected,
            selected_lengths,
            swa_layer,
            cand,
            positions,
            requests,
            starts,
            qsl,
            state_rows,
            torch.empty_like(q_nope_ex),
            softmax_scale=scale,
            page_table=page_table,
            window=window,
            session=session,
            name=f"cuda.dual.{rows}",
            workspace=arena,
        ).functional(session=session)
        mla_a = Sm103GlmNsaSparseMLA(
            q_nope_ex,
            q_rope_ex,
            cache_a,
            selected,
            selected_lengths,
            selected_lengths,
            torch.empty_like(q_nope_ex),
            softmax_scale=scale,
            page_table=page_table,
            return_lse=True,
            session=session,
            name=f"cuda.a.{rows}",
            workspace=arena,
        ).functional(session=session)
        swa_b = Sm103GlmNsaSwaMLA(
            q_nope_ex,
            q_rope_ex,
            swa_layer,
            cand,
            positions,
            requests,
            starts,
            qsl,
            state_rows,
            torch.empty_like(q_nope_ex),
            softmax_scale=scale,
            window=window,
        ).functional(session=session)
        if mla_a.cake is not None:
            session.tune(show_progress=False)

    got_dual = dual_op(
        q_nope,
        q_rope,
        selected,
        selected_lengths,
        cand,
        positions,
        requests,
        starts,
        qsl,
        state_rows,
        page_table=page_table,
        cache_a=cache_a,
        swa_layer=swa_layer,
    )
    ref_dual = glm_nsa_dual_bank_mla_reference(
        q_nope,
        q_rope,
        cache_a,
        selected,
        selected_lengths,
        swa_layer,
        cand,
        positions,
        requests,
        starts,
        qsl,
        state_rows,
        page_table=page_table,
        softmax_scale=scale,
        window=window,
    )
    ref_a, ref_lse_a = glm_nsa_sparse_mla_reference(
        q_nope,
        q_rope,
        cache_a,
        selected,
        selected_lengths,
        page_table=page_table,
        softmax_scale=scale,
        return_lse=True,
    )

    assert (got_dual.float() - ref_dual.float()).abs().max().item() < 1e-2
    if rows > 1:
        assert torch.equal(got_dual[-1], torch.zeros_like(got_dual[-1]))

    # Compare split Bank A (Triton for rows<=4, real FlashInfer Cake for rows>4) + Bank B SWA + merge_banks_lse_triton
    out_a, lse_a = mla_a(q_nope, q_rope, selected, selected_lengths, selected_lengths, page_table=page_table, cache=cache_a)
    out_b, lse_b = swa_b(q_nope, q_rope, cand, positions, requests, starts, qsl, state_rows, swa_layer=swa_layer)
    got_split = merge_banks_lse_triton(out_a, lse_a, out_b, lse_b)

    assert (out_a.float() - ref_a.float()).abs().max().item() < 1e-2
    assert (lse_a[:active_rows] - ref_lse_a[:active_rows]).abs().max().item() < 1e-3
    if rows > 1:
        assert torch.isneginf(lse_a[-1]).all()
        assert torch.equal(got_split[-1], torch.zeros_like(got_split[-1]))
    assert (got_split.float() - ref_dual.float()).abs().max().item() < 1e-2
    assert (got_split.float() - got_dual.float()).abs().max().item() < 1e-2


@pytest.mark.parametrize("seq_len", [64, 256, 512])
def test_cake_prefill_dual_bank_lse_cuda_parity(seq_len: int):
    """Verify FlashInfer Cake Sm103GlmNsaPrefillSparseMLA(return_lse=True) ln->log2 + SWA + merge on SM103."""
    torch.manual_seed(101 + seq_len)
    device = torch.device("cuda")
    heads, window, page_tokens = GLM_NSA_HEADS, 128, GLM_NSA_PAGE_TOKENS
    scale = 0.0625
    prefix_len = 64
    total_kv = prefix_len + seq_len
    pages = (total_kv + page_tokens - 1) // page_tokens

    cache_a = torch.zeros((pages, page_tokens, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    write_glm_nsa_mla_cache(
        torch.randn((total_kv, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.randn((total_kv, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.arange(total_kv, dtype=torch.int32, device=device),
        cache_a,
    )

    swa_layer = torch.zeros((3, window, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    hist = torch.zeros((prefix_len, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    write_glm_nsa_mla_cache(
        torch.randn((prefix_len, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.randn((prefix_len, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.arange(prefix_len, dtype=torch.int32, device=device),
        hist,
    )
    for p in range(prefix_len):
        swa_layer[1, p % window].copy_(hist[p])

    cand = torch.zeros((seq_len, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    write_glm_nsa_mla_cache(
        torch.randn((seq_len, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.randn((seq_len, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.2,
        torch.arange(seq_len, dtype=torch.int32, device=device),
        cand,
    )

    k_width = 64
    sel_pos = torch.full((seq_len, k_width), -1, dtype=torch.int32, device=device)
    sel_lens = torch.zeros((seq_len,), dtype=torch.int32, device=device)
    for t in range(seq_len - 1):
        n_sel = min(k_width, prefix_len + t + 1)
        sel_pos[t, :n_sel] = torch.arange(prefix_len + t + 1 - n_sel, prefix_len + t + 1, dtype=torch.int32, device=device)
        sel_lens[t] = n_sel
    # Leave final row Bank-A empty (sel_lens[-1] == 0) to verify -inf Bank-A LSE falls back cleanly to Bank B!

    table_1d = torch.arange(pages, dtype=torch.int32, device=device)
    end_t = torch.tensor([total_kv], dtype=torch.int64, device=device)
    q_nope_ex = torch.empty((seq_len, heads, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    q_rope_ex = torch.empty((seq_len, heads, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)
    q_nope = (torch.randn((heads, seq_len, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.1).transpose(0, 1)
    q_rope = torch.randn((seq_len, heads, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.1

    positions = torch.arange(prefix_len, prefix_len + seq_len, dtype=torch.int64, device=device)
    requests = torch.zeros((seq_len,), dtype=torch.int64, device=device)
    starts = torch.tensor([prefix_len], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1], dtype=torch.int64, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"glm54-cake-prefill-{seq_len}",
        workload_schema="glm54-cuda-test",
        numerical_policy="glm54-cuda-test",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prefill_a = Sm103GlmNsaPrefillSparseMLA(
            q_nope_ex,
            q_rope_ex,
            cache_a,
            sel_pos,
            sel_lens,
            table_1d,
            end_t,
            torch.empty_like(q_nope_ex),
            softmax_scale=scale,
            return_lse=True,
            session=session,
            name=f"prefill.a.{seq_len}",
            workspace=arena,
        ).functional(session=session)
        swa_b = Sm103GlmNsaSwaMLA(
            q_nope_ex,
            q_rope_ex,
            swa_layer,
            cand,
            positions,
            requests,
            starts,
            qsl,
            state_rows,
            torch.empty_like(q_nope_ex),
            softmax_scale=scale,
            window=window,
        ).functional(session=session)
        session.tune(show_progress=False)

    out_a, lse_a = prefill_a(q_nope, q_rope, sel_pos, sel_lens, table_1d, end_t, cache=cache_a)
    out_b, lse_b = swa_b(q_nope, q_rope, cand, positions, requests, starts, qsl, state_rows, swa_layer=swa_layer)
    got_merged = merge_banks_lse_triton(out_a, lse_a, out_b, lse_b)

    pt_2d = table_1d.unsqueeze(0).expand(seq_len, -1)
    ref_a, ref_lse_a = glm_nsa_sparse_mla_reference(
        q_nope, q_rope, cache_a, sel_pos, sel_lens, page_table=pt_2d, softmax_scale=scale, return_lse=True
    )
    ref_merged = glm_nsa_dual_bank_mla_reference(
        q_nope,
        q_rope,
        cache_a,
        sel_pos,
        sel_lens,
        swa_layer,
        cand,
        positions,
        requests,
        starts,
        qsl,
        state_rows,
        page_table=pt_2d,
        softmax_scale=scale,
        window=window,
    )
    assert (out_a.float() - ref_a.float()).abs().max().item() < 1e-2
    assert (lse_a[:-1] - ref_lse_a[:-1]).abs().max().item() < 1e-3
    assert torch.isneginf(lse_a[-1]).all()
    assert torch.equal(got_merged[-1], out_b[-1])
    assert (got_merged.float() - ref_merged.float()).abs().max().item() < 1e-2


def test_glm_loop_multilayer_prefill_verify_commit_decode_cuda_parity():
    """End-to-end 6-phys -> 8-virtual-slot GlmLoop parity across prefill, verify (w=8), partial commit [1,3,7], decode."""
    torch.manual_seed(2026)
    device = torch.device("cuda")
    H = 6144
    cfg = Glm54Config.from_dict(
        {
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
            "text_config": {
                "model_type": "glm_loop_text",
                "vocab_size": 1024,
                "hidden_size": H,
                "num_hidden_layers": 6,
                "first_k_dense_replace": 6,
                "num_attention_heads": 64,
                "num_key_value_heads": 64,
                "q_lora_rank": 2048,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
                "head_dim": 192,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "indexer_types": ["full", "shared", "full", "shared", "full", "shared"],
                "rope_parameters": {"rope_theta": 8_000_000.0, "rope_interleave": True},
                "rms_norm_eps": 1e-5,
                "loop_start_layer": 2,
                "loop_end_layer": 4,
                "loop_cycles": 2,
                "loop_swa_window": 128,
            },
        }
    )

    def make_weights(is_full: bool):
        s = 0.01
        w = {
            "q_a_proj": torch.randn((cfg.q_lora_rank, H), dtype=torch.bfloat16, device=device) * s,
            "q_a_layernorm.weight": torch.ones((cfg.q_lora_rank,), dtype=torch.bfloat16, device=device),
            "q_b_proj": torch.randn((64 * 256, cfg.q_lora_rank), dtype=torch.bfloat16, device=device) * s,
            "kv_a_proj_with_mqa": torch.randn((576, H), dtype=torch.bfloat16, device=device) * s,
            "kv_a_layernorm.weight": torch.ones((512,), dtype=torch.bfloat16, device=device),
            "kv_b_absorb": torch.randn((64, 192, 512), dtype=torch.bfloat16, device=device) * s,
            "kv_b_expand": torch.randn((64, 256, 512), dtype=torch.bfloat16, device=device) * s,
            "o_proj": torch.randn((H, 64 * 256), dtype=torch.bfloat16, device=device) * s,
        }
        if is_full:
            w["indexer.wq_b"] = torch.randn((32 * 128, cfg.q_lora_rank), dtype=torch.bfloat16, device=device) * s
            w["indexer.wk"] = torch.randn((128, H), dtype=torch.bfloat16, device=device) * s
            w["indexer.weights_proj"] = torch.randn((32, H), dtype=torch.bfloat16, device=device) * s
            w["indexer.k_norm.weight"] = torch.ones((128,), dtype=torch.bfloat16, device=device)
            w["indexer.k_norm.bias"] = torch.zeros((128,), dtype=torch.bfloat16, device=device)
        return w

    phys_weights = [make_weights(cfg.indexer_schedule.target_types[p] == "full") for p in range(6)]
    damp_gates = [
        (
            torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.02,
            torch.tensor([0.12], dtype=torch.bfloat16, device=device),
        ),
        (
            torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.02,
            torch.tensor([-0.18], dtype=torch.bfloat16, device=device),
        ),
    ]
    pool_gpu = ContinuationPool.allocate(cfg, slots=4, pages=32, device=device)
    pool_ref = ContinuationPool.allocate(cfg, slots=4, pages=32, device=device)
    inv_freq = build_rotary_inv_freq(cfg, device)
    cycle0_anchor_set = frozenset(cfg.layout.cycle0_anchor_slots)

    def rms_norm_ref(x, weight, eps):
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
        return ((xf * inv).to(torch.bfloat16).float() * weight.float()).to(torch.bfloat16)

    def attn_ref(phys, is_later, loop_idx, h, positions, token_slots, page_table, selection, metadata, mode):
        w = phys_weights[phys]
        rows = h.shape[0]
        q_a = (h.float() @ w["q_a_proj"].float().t()).to(torch.bfloat16)
        q_resid = rms_norm_ref(q_a, w["q_a_layernorm.weight"], cfg.rms_norm_eps)
        kv_a = (h.float() @ w["kv_a_proj_with_mqa"].float().t()).to(torch.bfloat16)
        kv_nope = rms_norm_ref(kv_a[:, :512], w["kv_a_layernorm.weight"], cfg.rms_norm_eps)
        q_full = (q_resid.float() @ w["q_b_proj"].float().t()).to(torch.bfloat16).view(rows, 64, 256)
        q_nope = q_full[:, :, :192]
        q_rope, k_rope = apply_interleaved_rope_qk(
            q_full[:, :, 192:], kv_a[:, 512:], positions, inv_freq, attention_scaling=cfg.attention_scaling
        )
        q_abs = torch.einsum("rhd,hdn->rhn", q_nope.float(), w["kv_b_absorb"].float()).to(torch.bfloat16)
        sel_idx, sel_len = selection
        if not is_later:
            write_glm_nsa_mla_cache(kv_nope, k_rope, token_slots, pool_ref.latent_cache(phys))
            attended = glm_nsa_sparse_mla_reference(
                q_abs,
                q_rope,
                pool_ref.latent_cache(phys),
                sel_idx,
                sel_len,
                page_table=page_table,
                softmax_scale=cfg.softmax_scale,
                return_lse=False,
            )
            swa_rec = None
        else:
            cand = torch.zeros((rows, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
            cand_slots = torch.where(positions >= 0, torch.arange(rows, device=device, dtype=torch.int32), -1)
            write_glm_nsa_mla_cache(kv_nope, k_rope, cand_slots, cand)
            attended = glm_nsa_dual_bank_mla_reference(
                q_abs,
                q_rope,
                pool_ref.latent_cache(phys),
                sel_idx,
                sel_len,
                pool_ref.swa_latent_layer(loop_idx),
                cand,
                positions,
                metadata.requests,
                metadata.starts,
                metadata.query_start_loc,
                metadata.state_rows,
                page_table=page_table,
                softmax_scale=cfg.softmax_scale,
                window=128,
            )
            if mode == "verify":
                swa_rec = (loop_idx, cand)
            else:
                commit_swa_latent_triton(
                    cand,
                    pool_ref.swa_latent_layer(loop_idx),
                    metadata.starts,
                    metadata.query_start_loc,
                    metadata.state_rows,
                    metadata.lengths,
                    window=128,
                    max_query_tokens=metadata.max_query_tokens,
                )
                swa_rec = None
        expanded = torch.einsum("rhn,hvn->rhv", attended.float(), w["kv_b_expand"].float()).to(torch.bfloat16)
        out = (expanded.reshape(rows, -1).float() @ w["o_proj"].float().t()).to(torch.bfloat16)
        return out, swa_rec

    def build_layers(mode: str, rows: int, meta: Metadata):
        layers = []
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"glm54-e2e-{mode}-{rows}",
            workload_schema="glm54-e2e",
            numerical_policy="glm54-e2e",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            src_ex = torch.empty((rows, H), dtype=torch.bfloat16, device=device)
            for slot in range(cfg.effective_layers):
                phys = cfg.layout.slot_to_physical(slot)
                layers.append(
                    PreparedGlm54Attention(
                        slot,
                        phys,
                        phys_weights[phys],
                        src_ex,
                        pool_gpu,
                        meta.token_page_table,
                        inv_freq,
                        config=cfg,
                        mode=mode,
                        is_full_indexer=cfg.layout.slot_runs_full_indexer(slot),
                        is_later_cycle=cfg.layout.is_later_cycle(slot),
                        loop_idx=cfg.layout.slot_loop_idx(slot),
                        metadata=meta,
                        session=session,
                        name=f"{mode}.s{slot}_p{phys}",
                        workspace=arena,
                    )
                )
            session.tune(show_progress=False)
        return layers

    def run_pass(layers, h_in: torch.Tensor, meta: Metadata, mode: str, *, prefill_end=None):
        h_gpu, h_ref = h_in.clone(), h_in.clone()
        c_g = b_g = c_r = b_r = None
        sel = None
        anchors = {}
        deferred_g, deferred_r = [], []
        slots_t = token_slots_from_pages(meta.positions, meta.token_page_table)
        vis_len = (meta.positions + 1).to(torch.int32)
        for slot, attn in enumerate(layers):
            reg = cfg.layout.region_index_before_slot(slot)
            if reg is not None:
                gw, gb = damp_gates[reg] if reg < len(damp_gates) else (None, None)
                h_gpu, c_g, b_g = enter_region_fused(h_gpu, c_g, b_g, gw, gb, eps=DAMP_GATE_RMS_NORM_EPS)
                h_ref, c_r, b_r = enter_region_reference(h_ref, c_r, b_r, gw, gb, eps=DAMP_GATE_RMS_NORM_EPS)
            shared = anchors[cfg.layout.slot_anchor_slot(slot)] if attn.is_later_cycle else sel
            out_g, out_sel, rec_g = attn(
                h_gpu,
                meta.positions,
                slots_t,
                meta.token_page_table,
                vis_len,
                metadata=meta,
                shared_selection=shared,
                prefill_end=prefill_end,
            )
            out_r, rec_r = attn_ref(
                attn.physical_layer_idx,
                attn.is_later_cycle,
                attn.loop_idx,
                h_ref,
                meta.positions,
                slots_t,
                meta.token_page_table,
                out_sel,
                meta,
                mode,
            )
            h_gpu = (h_gpu.float() + out_g.float()).to(torch.bfloat16)
            h_ref = (h_ref.float() + out_r.float()).to(torch.bfloat16)
            if not attn.is_later_cycle:
                sel = out_sel
                if slot in cycle0_anchor_set:
                    anchors[slot] = out_sel
            if rec_g is not None:
                deferred_g.append(rec_g)
            if rec_r is not None:
                deferred_r.append(rec_r)
        return h_gpu, h_ref, deferred_g, deferred_r

    blocks = 8
    req_prefill_lens = [160, 125, 196]
    req_pages = [
        torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32, device=device),
        torch.tensor([4, 5, 6, 7, -1, -1, -1, -1], dtype=torch.int32, device=device),
        torch.tensor([8, 9, 10, 11, -1, -1, -1, -1], dtype=torch.int32, device=device),
    ]

    # 1. Prefill 3 requests crossing SWA window=128 (FlashInfer Cake prefill return_lse=True + SWA + merge)
    for req_i, T in enumerate(req_prefill_lens):
        meta_p = Metadata.allocate(T, 1, blocks, device, max_query_tokens=T)
        meta_p.set(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([T], dtype=torch.int32, device=device),
            torch.tensor([req_i + 1], dtype=torch.int64, device=device),
            req_pages[req_i].unsqueeze(0),
            torch.zeros((1, T), dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
        )
        layers_p = build_layers("prefill", T, meta_p)
        h_in = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.3
        h_gpu, h_ref, _, _ = run_pass(
            layers_p, h_in, meta_p, "prefill", prefill_end=torch.tensor([T], dtype=torch.int64, device=device)
        )
        assert torch.allclose(h_gpu.float(), h_ref.float(), atol=1e-1, rtol=5e-2)

    # 2. Speculative Verify width=8 across 3 requests (rows=24 -> real FlashInfer Cake return_lse=True + SWA + merge)
    meta_v = Metadata.allocate(24, 3, blocks, device, samples=24, max_query_tokens=8)
    meta_v.set(
        torch.tensor(req_prefill_lens, dtype=torch.int64, device=device),
        torch.tensor([8, 8, 8], dtype=torch.int32, device=device),
        torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
        torch.stack(req_pages, dim=0),
        torch.zeros((3, 8), dtype=torch.int64, device=device),
        torch.tensor([3], dtype=torch.int32, device=device),
    )
    layers_v = build_layers("verify", 24, meta_v)
    swa_before_verify = pool_gpu.swa_latent.clone()
    h_in_v = torch.randn((24, H), dtype=torch.bfloat16, device=device) * 0.3
    h_gpu_v, h_ref_v, deferred_g, deferred_r = run_pass(layers_v, h_in_v, meta_v, "verify")
    assert torch.allclose(h_gpu_v.float(), h_ref_v.float(), atol=5e-2, rtol=3e-2)
    assert len(deferred_g) == cfg.layout.num_swa_layers == 2
    assert torch.equal(pool_gpu.swa_latent, swa_before_verify)

    # 3. Partial commit counts=[1, 3, 7] and verify all rejected draft slots are untouched
    accept_counts = torch.tensor([1, 3, 7], dtype=torch.int32, device=device)
    for lidx, cand_g in deferred_g:
        commit_swa_latent_triton(
            cand_g,
            pool_gpu.swa_latent_layer(lidx),
            meta_v.starts,
            meta_v.query_start_loc,
            meta_v.state_rows,
            accept_counts,
            window=128,
            max_query_tokens=8,
        )
    for lidx, cand_r in deferred_r:
        commit_swa_latent_triton(
            cand_r,
            pool_ref.swa_latent_layer(lidx),
            meta_v.starts,
            meta_v.query_start_loc,
            meta_v.state_rows,
            accept_counts,
            window=128,
            max_query_tokens=8,
        )
    for req_i, (st, acc) in enumerate(zip(req_prefill_lens, (1, 3, 7), strict=True)):
        for rej_off in range(acc, 8):
            ring_slot = (st + rej_off) % 128
            for lidx in range(cfg.layout.num_swa_layers):
                assert torch.equal(
                    pool_gpu.swa_latent_layer(lidx)[req_i + 1, ring_slot],
                    swa_before_verify[req_i + 1, lidx, ring_slot],
                )

    # 4. Post-commit Decode (rows=3 <= TRITON_ROWS -> fused Sm103GlmNsaDualBankMLA reading exact committed SWA ring)
    new_starts = [s + a for s, a in zip(req_prefill_lens, (1, 3, 7), strict=True)]
    meta_d = Metadata.allocate(3, 3, blocks, device, samples=3, max_query_tokens=1)
    meta_d.set(
        torch.tensor(new_starts, dtype=torch.int64, device=device),
        torch.tensor([1, 1, 1], dtype=torch.int32, device=device),
        torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
        torch.stack(req_pages, dim=0),
        torch.zeros((3, 1), dtype=torch.int64, device=device),
        torch.tensor([3], dtype=torch.int32, device=device),
    )
    layers_d = build_layers("decode", 3, meta_d)
    h_in_d = torch.randn((3, H), dtype=torch.bfloat16, device=device) * 0.3
    h_gpu_d, h_ref_d, _, _ = run_pass(layers_d, h_in_d, meta_d, "decode")
    assert torch.allclose(h_gpu_d.float(), h_ref_d.float(), atol=5e-2, rtol=3e-2)
