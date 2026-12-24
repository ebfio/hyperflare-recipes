# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for the isolated GLM-5.4 (GlmLoop) SM103 Parallax recipe."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dflash2_geometry import (
    DFlash2Config,
    normalize_dflash2_speculator_config,
)
from hyperflare_recipes.components.fp8_indexer import build_glm_dsa_indexer_schedule
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    GLM_NSA_HEADS,
    GLM_NSA_LOG2E,
    GLM_NSA_NOPE_DIM,
    GLM_NSA_RECORD_BYTES,
    GLM_NSA_ROPE_DIM,
    Sm103GlmNsaDualBankMLA,
    Sm103GlmNsaPrefillSparseMLA,
    Sm103GlmNsaSparseMLA,
    Sm103GlmNsaSwaMLA,
    commit_swa_latent_triton,
    convert_cake_lse_ln_to_log2,
    dequantize_glm_nsa_records_cpu,
    glm_nsa_dual_bank_mla_reference,
    glm_nsa_sparse_mla_reference,
    glm_nsa_swa_mla_reference,
    merge_banks_lse_reference,
    merge_banks_lse_triton,
    write_glm_nsa_mla_cache,
)
from hyperflare_recipes.recipes import recipes as all_recipes, resolve as resolve_recipe
from hyperflare_recipes.recipes.glm54.bootstrap import REBUILD_COMPONENTS, WORKLOAD_SCHEMA
from hyperflare_recipes.recipes.glm54.config import (
    ARCHITECTURE,
    DAMP_GATE_RMS_NORM_EPS,
    MODEL_TYPE,
    Glm54Config,
    GlmLoopLayout,
    resolve_glm54_quantization,
)
from hyperflare_recipes.recipes.glm54.decoder import (
    PreparedGlm54Decoder,
    enter_region_fused,
    enter_region_reference,
)
from hyperflare_recipes.recipes.glm54.dflash import load_glm54_dflash2_config
from hyperflare_recipes.recipes.glm54.frontend import chat_template_asset
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, continuation_layout, page_bytes
from hyperflare_recipes.recipes.glm54.recipe import (
    RECIPE as GLM54_RECIPE,
    Glm54Parameters,
    _exact_page_bytes,
    _exact_state_row_bytes,
)
from hyperflare_recipes.recipes.glm54.weights import (
    Glm54LayerWeights,
    Rank0ModelWeights,
    select_glm54_tensor_names,
)

_ENV_GLM54_DIR = os.environ.get("GLM54_CHECKPOINT_DIR", "")
_ENV_DFLASH2_CFG = os.environ.get("GLM54_DFLASH2_CONFIG", "")
REAL_GLM54_DIR = Path(_ENV_GLM54_DIR) if _ENV_GLM54_DIR else Path("__unset_glm54_checkpoint__")
REAL_DFLASH2_CFG = Path(_ENV_DFLASH2_CFG) if _ENV_DFLASH2_CFG else Path("__unset_glm54_dflash2_config__")


def _minimal_glm54_config_dict() -> dict:
    return {
        "model_type": MODEL_TYPE,
        "architectures": [ARCHITECTURE],
        "eos_token_id": [154820, 154827, 154829],
        "text_config": {
            "model_type": "glm_loop_text",
            "vocab_size": 154880,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 78,
            "num_nextn_predict_layers": 1,
            "first_k_dense_replace": 3,
            "loop_prelude_layers": 26,
            "loop_layers": 28,
            "loop_coda_layers": 24,
            "loop_cycles": 2,
            "loop_swa_window": 128,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "routed_scaling_factor": 2.5,
            "rms_norm_eps": 1e-5,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "rope_interleave": True,
            "rope_parameters": {
                "rope_theta": 8_000_000,
                "rope_type": "default",
                "mrope_section": [8, 12, 12],
            },
            "max_position_embeddings": 1_048_576,
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "ignore": ["lm_head", "*visual*"],
        },
    }


def _dflash2_speculator_dict() -> dict:
    if REAL_DFLASH2_CFG.is_file():
        return json.loads(REAL_DFLASH2_CFG.read_text())
    return {
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": [82, 88, 94, 100, 106],
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 154880,
        "dtype": "bfloat16",
        "mask_token_id": 154856,
        "sample_from_anchor": False,
        "selector_rank": 256,
        "selector_top_k": 16,
        "sliding_window_non_causal": True,
        "speculators_config": {"algorithm": "dflash2"},
        "speculators_model_type": "dflash2",
        "speculators_version": "0.10.0a21",
        "tie_word_embeddings": False,
        "transformer_layer_config": {
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "layer_types": ["sliding_attention"] * 5,
            "max_position_embeddings": 1048576,
            "model_type": "qwen3",
            "num_attention_heads": 96,
            "num_hidden_layers": 5,
            "num_key_value_heads": 12,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 8_000_000.0, "rope_type": "default"},
            "sliding_window": 2048,
            "tie_word_embeddings": False,
            "use_sliding_window": True,
            "vocab_size": 154880,
        },
    }


# ---------------------------------------------------------------------------
# 1. GlmLoopLayout (78 -> 106, 21 indexers, Cycle-0 -> Cycle-1 anchors, boundaries)
# ---------------------------------------------------------------------------


def test_glm_loop_layout_topology_and_anchor_reuse():
    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    layout = cfg.layout

    assert layout.num_physical_layers == 78
    assert layout.prelude_layers == 26
    assert layout.loop_body_layers == 28
    assert layout.coda_layers == 24
    assert layout.effective_layers == 106
    assert layout.num_swa_layers == 28
    assert layout.region_boundaries == (26, 54, 82)

    # Physical mapping across all 106 virtual slots
    for s in range(0, 26):
        assert layout.slot_to_physical(s) == s
        assert layout.slot_cycle(s) == 0
        assert not layout.is_later_cycle(s)
        assert layout.slot_loop_idx(s) is None
        assert layout.slot_region_name(s) == "prelude"
    for s in range(26, 54):
        assert layout.slot_to_physical(s) == s
        assert layout.slot_cycle(s) == 0
        assert not layout.is_later_cycle(s)
        assert layout.slot_loop_idx(s) is None
        assert layout.slot_region_name(s) == "loop_cycle_0"
    for s in range(54, 82):
        assert layout.slot_to_physical(s) == s - 28
        assert layout.slot_cycle(s) == 1
        assert layout.is_later_cycle(s)
        assert layout.slot_loop_idx(s) == s - 54
        assert layout.slot_region_name(s) == "loop_cycle_1"
    for s in range(82, 106):
        assert layout.slot_to_physical(s) == s - 28
        assert layout.slot_cycle(s) == 0
        assert not layout.is_later_cycle(s)
        assert layout.slot_loop_idx(s) is None
        assert layout.slot_region_name(s) == "coda"

    # Region boundaries occur strictly before virtual slots 26, 54, 82
    for s in range(106):
        expected_region = {26: 0, 54: 1, 82: 2}.get(s)
        assert layout.region_index_before_slot(s) == expected_region

    # Exactly 21 full physical indexers across Prelude(8) + Cycle 0(7) + Coda(6); ZERO in Cycle 1
    assert layout.full_indexer_physical_layers == (
        0, 1, 2, 6, 10, 14, 18, 22,
        26, 30, 34, 38, 42, 46, 50,
        54, 58, 62, 66, 70, 74,
    )
    assert len(layout.full_indexer_physical_layers) == 21
    assert layout.cycle0_anchor_slots == (26, 30, 34, 38, 42, 46, 50)
    assert len(layout.full_indexer_virtual_slots) == 21
    assert all(not layout.slot_runs_full_indexer(s) for s in range(54, 82))

    # Cycle-1 slots 54+4k..57+4k reuse Cycle-0 anchor 26+4k
    for k in range(7):
        expected_anchor = 26 + 4 * k
        for offset in range(4):
            assert layout.slot_anchor_slot(54 + 4 * k + offset) == expected_anchor
    # Coda slots 82..105 use coda full anchors 82, 86, 90, 94, 98, 102
    assert layout.slot_anchor_slot(82) == 82
    assert layout.slot_anchor_slot(85) == 82
    assert layout.slot_anchor_slot(105) == 102


def test_glm_loop_layout_rejects_invalid_bounds():
    sched = build_glm_dsa_indexer_schedule(
        {
            "num_hidden_layers": 78,
            "indexer_types": ["full" if (i < 3 or (i - 2) % 4 == 0) else "shared" for i in range(78)],
        },
        include_mtp=False,
    )
    with pytest.raises(ValueError, match="full-indexer anchor"):
        GlmLoopLayout(78, 27, 54, 2, 128, sched)
    with pytest.raises(ValueError, match="loop_cycles >= 2"):
        GlmLoopLayout(78, 26, 54, 1, 128, sched)


# ---------------------------------------------------------------------------
# 2. Damp Gate (enter_region): exact BF16-before-RMSNorm(eps=1e-6) parity
# ---------------------------------------------------------------------------


def test_enter_region_bf16_before_rmsnorm_eps_1e6_parity():
    torch.manual_seed(17)
    T, H = 5, 6144
    h25 = torch.randn((T, H), dtype=torch.bfloat16) * 0.5
    h53 = torch.randn((T, H), dtype=torch.bfloat16) * 0.5
    h81 = torch.randn((T, H), dtype=torch.bfloat16) * 0.5
    w0 = torch.randn((1, H), dtype=torch.bfloat16) * 0.05
    b0 = torch.tensor([0.15], dtype=torch.bfloat16)
    w1 = torch.randn((1, H), dtype=torch.bfloat16) * 0.05
    b1 = torch.tensor([-0.25], dtype=torch.bfloat16)

    # Region 0 (before slot 26)
    h26, c0, beta0 = enter_region_fused(h25, None, None, w0, b0, eps=DAMP_GATE_RMS_NORM_EPS)
    assert h26.dtype == torch.bfloat16 and c0.dtype == torch.bfloat16 and beta0 is not None and beta0.dtype == torch.bfloat16
    assert beta0.shape == (T, 1)
    assert torch.equal(h26, h25)
    assert h26.data_ptr() != c0.data_ptr()  # distinct storage prevents in-place residual clobber!
    h26_mut = h26.clone()
    h26_mut.fill_(99.0)
    assert torch.equal(c0, h25)

    # Verify exact Deep-Spark/vllm-iluvatar equations step-by-step
    inv0 = torch.rsqrt(h26.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ht0 = (h26.float() * inv0).to(torch.bfloat16)
    exp_beta0 = torch.sigmoid(ht0.float() @ w0.float().t() + b0.float()).to(torch.bfloat16)
    assert torch.equal(beta0, exp_beta0)

    # Region 1 (before slot 54): FP32 blend -> BF16 round BEFORE unweighted RMSNorm(eps=1e-6)
    h54, c1, beta1 = enter_region_fused(h53, c0, beta0, w1, b1, eps=DAMP_GATE_RMS_NORM_EPS)
    exp_h54 = (c0.float() + beta0.float() * (h53.float() - c0.float())).to(torch.bfloat16)
    assert torch.equal(h54, exp_h54)
    assert h54.data_ptr() != c1.data_ptr()
    inv1 = torch.rsqrt(exp_h54.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ht1 = (exp_h54.float() * inv1).to(torch.bfloat16)
    exp_beta1 = torch.sigmoid(ht1.float() @ w1.float().t() + b1.float()).to(torch.bfloat16)
    assert torch.equal(beta1, exp_beta1)

    # Region 2 (before slot 82): final blend only, gate=None
    h82, _, beta2 = enter_region_fused(h81, c1, beta1, None, None, eps=DAMP_GATE_RMS_NORM_EPS)
    exp_h82 = (c1.float() + beta1.float() * (h81.float() - c1.float())).to(torch.bfloat16)
    assert torch.equal(h82, exp_h82)
    assert beta2 is None

    # Prove eps=1e-6 differs measurably from eps=1e-5 on small-magnitude activations (unsaturating logit ~0.4)
    tiny = torch.full((1, H), 1e-3, dtype=torch.bfloat16)
    w_ones = torch.full((1, H), 1e-4, dtype=torch.bfloat16)
    b_zero = torch.zeros((1,), dtype=torch.bfloat16)
    _, _, b_1e6 = enter_region_reference(tiny, None, None, w_ones, b_zero, eps=1e-6)
    _, _, b_1e5 = enter_region_reference(tiny, None, None, w_ones, b_zero, eps=1e-5)
    assert not torch.equal(b_1e6, b_1e5)


# ---------------------------------------------------------------------------
# 3. Dual-Bank Attention + FP32 Base-2 LSE Merge + Cake ln->log2 Conversion
# ---------------------------------------------------------------------------


def test_cake_lse_ln_to_log2_and_empty_row_merge_guards():
    # Natural log -> base-2 log2 conversion
    lse_ln = torch.tensor(
        [[1.0, 2.5, -0.5, 0.0], [3.0, -1e35, float("nan"), 1.0], [2.0, 2.0, 2.0, 2.0]],
        dtype=torch.float32,
    )
    sel_lens = torch.tensor([4, 4, 0], dtype=torch.int32)
    lse_log2 = convert_cake_lse_ln_to_log2(lse_ln, sel_lens)

    assert torch.allclose(lse_log2[0], lse_ln[0] * GLM_NSA_LOG2E, atol=1e-6)
    assert torch.isclose(lse_log2[1, 0], torch.tensor(3.0 * GLM_NSA_LOG2E))
    assert torch.isneginf(lse_log2[1, 1])  # sentinel -1e35 -> -inf
    assert torch.isneginf(lse_log2[1, 2])  # NaN -> -inf
    assert torch.all(torch.isneginf(lse_log2[2]))  # selected_lengths == 0 -> -inf

    # Merge guards: A-only, B-only, both-empty (even with non-zero garbage in empty bank!)
    out_a = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    out_b = torch.randn((4, 2, 8), dtype=torch.bfloat16)
    out_a[1] = 1234.0
    out_b[2] = -5678.0
    out_a[3] = 999.0
    out_b[3] = -999.0

    la = torch.tensor([[2.0, 3.0], [float("-inf"), float("-inf")], [1.5, -0.5], [float("-inf"), float("-inf")]])
    lb = torch.tensor([[2.0, 1.0], [0.25, -1.0], [float("-inf"), float("-inf")], [float("-inf"), float("-inf")]])
    merged = merge_banks_lse_triton(out_a, la, out_b, lb)
    assert merged.dtype == torch.bfloat16
    assert torch.isfinite(merged).all()
    # Row 0 head 0: equal LSE -> 0.5 * (out_a + out_b)
    assert torch.allclose(merged[0, 0].float(), 0.5 * (out_a[0, 0].float() + out_b[0, 0].float()), atol=2e-2)
    # Row 0 head 1: la=3, lb=1 -> wa=1, wb=exp2(-2)=0.25 -> 0.8*a + 0.2*b
    assert torch.allclose(merged[0, 1].float(), 0.8 * out_a[0, 1].float() + 0.2 * out_b[0, 1].float(), atol=2e-2)
    # Row 1: A empty -> exact out_b
    assert torch.equal(merged[1], out_b[1])
    # Row 2: B empty -> exact out_a
    assert torch.equal(merged[2], out_a[2])
    # Row 3: both empty -> exact 0.0
    assert torch.equal(merged[3], torch.zeros_like(merged[3]))


def test_dual_bank_no_dedup_and_exact_softmax_equivalence():
    torch.manual_seed(42)
    rows, heads, window, page_tokens = 3, GLM_NSA_HEADS, 128, 64
    scale = 0.0625

    # Allocate Bank A paged cache (4 pages = 256 tokens) and Bank B SWA ring (2 state rows)
    cache_a = torch.zeros((4, page_tokens, GLM_NSA_RECORD_BYTES), dtype=torch.uint8)
    swa_layer = torch.zeros((3, window, GLM_NSA_RECORD_BYTES), dtype=torch.uint8)

    # Populate 140 historical tokens (0..139) with DISTINCT Cycle-0 (Bank A) vs Cycle-1 (Bank B) latents!
    hist_a_lat = torch.randn((140, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16) * 0.2
    hist_a_kr = torch.randn((140, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16) * 0.2
    # Non-trivial page permutation: logical pages [0, 1, 2] -> physical pages [3, 1, 0]
    page_perm = [3, 1, 0, 2]
    slots_a = torch.tensor([page_perm[p // page_tokens] * page_tokens + (p % page_tokens) for p in range(140)], dtype=torch.int32)
    write_glm_nsa_mla_cache(hist_a_lat, hist_a_kr, slots_a, cache_a)

    # Populate SWA ring for state_row=1 with last 128 historical tokens (12..139)
    hist_b_lat = torch.randn((140, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16) * 0.2
    hist_b_kr = torch.randn((140, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16) * 0.2
    tmp_hist_b = torch.zeros((140, GLM_NSA_RECORD_BYTES), dtype=torch.uint8)
    write_glm_nsa_mla_cache(hist_b_lat, hist_b_kr, torch.arange(140, dtype=torch.int32), tmp_hist_b)
    for p in range(12, 140):
        swa_layer[1, p % window].copy_(tmp_hist_b[p])

    # Current step: 2 candidate tokens at positions 140, 141 for request 0 (state_row=1), plus 1 padded row (-1)
    cand_lat = torch.randn((rows, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16) * 0.2
    cand_kr = torch.randn((rows, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16) * 0.2
    cand_records = torch.zeros((rows, GLM_NSA_RECORD_BYTES), dtype=torch.uint8)
    write_glm_nsa_mla_cache(cand_lat, cand_kr, torch.tensor([0, 1, -1], dtype=torch.int32), cand_records)

    # Also write candidate Cycle-0 records at logical positions 140, 141 into Bank A so Bank A & Bank B OVERLAP!
    cand_a_lat = torch.randn((2, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16) * 0.2
    cand_a_kr = torch.randn((2, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16) * 0.2
    cand_a_slots = torch.tensor([page_perm[p // page_tokens] * page_tokens + (p % page_tokens) for p in (140, 141)], dtype=torch.int32)
    write_glm_nsa_mla_cache(cand_a_lat, cand_a_kr, cand_a_slots, cache_a)

    # Bank A selection includes overlapping positions [135, 136, 140] for row 0 and [10, 139, 140, 141] for row 1
    selected = torch.full((rows, 8), -1, dtype=torch.int32)
    selected[0, :3] = torch.tensor([135, 136, 140], dtype=torch.int32)
    selected[1, :4] = torch.tensor([10, 139, 140, 141], dtype=torch.int32)
    selected_lengths = torch.tensor([3, 4, 0], dtype=torch.int32)
    page_table = torch.tensor([page_perm, page_perm, page_perm], dtype=torch.int32)
    positions = torch.tensor([140, 141, -1], dtype=torch.int64)
    requests = torch.tensor([0, 0, 0], dtype=torch.int64)
    starts = torch.tensor([140], dtype=torch.int64)
    query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
    state_rows = torch.tensor([1], dtype=torch.int64)

    q_nope = torch.randn((rows, heads, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16) * 0.1
    q_rope = torch.randn((rows, heads, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16) * 0.1

    # Path 1: Dual-Bank single-call reference / operator
    dual_op = Sm103GlmNsaDualBankMLA(
        q_nope, q_rope, cache_a, selected, selected_lengths, swa_layer, cand_records,
        positions, requests, starts, query_start_loc, state_rows,
        torch.empty_like(q_nope), softmax_scale=scale, page_table=page_table, window=window,
        session=SimpleNamespace(), name="test.dual", workspace=None,
    )
    out_dual = dual_op(
        q_nope, q_rope, selected, selected_lengths, cand_records,
        positions, requests, starts, query_start_loc, state_rows,
        page_table=page_table, cache_a=cache_a, swa_layer=swa_layer,
    )

    # Path 2: Split Bank A (return_lse=True) + Bank B (Sm103GlmNsaSwaMLA) + merge_banks_lse_triton
    mla_a = Sm103GlmNsaSparseMLA(
        q_nope, q_rope, cache_a, selected, selected_lengths, selected_lengths,
        torch.empty_like(q_nope), softmax_scale=scale, page_table=page_table, return_lse=True,
        session=SimpleNamespace(), name="test.a", workspace=None,
    )
    out_a, lse_a = mla_a(q_nope, q_rope, selected, selected_lengths, selected_lengths, page_table=page_table)
    swa_b = Sm103GlmNsaSwaMLA(
        q_nope, q_rope, swa_layer, cand_records, positions, requests, starts, query_start_loc, state_rows,
        torch.empty_like(q_nope), softmax_scale=scale, window=window,
    )
    out_b, lse_b = swa_b(q_nope, q_rope, cand_records, positions, requests, starts, query_start_loc, state_rows)
    out_merged = merge_banks_lse_triton(out_a, lse_a, out_b, lse_b)

    assert torch.equal(out_dual, out_merged)
    # Padded row 2 must be exact 0.0 with -inf LSE in both banks
    assert torch.equal(out_dual[2], torch.zeros_like(out_dual[2]))
    assert torch.all(torch.isneginf(lse_a[2]))
    assert torch.all(torch.isneginf(lse_b[2]))

    # Path 3: Direct concatenated single-softmax ground truth over [Bank A || Bank B] (NO dedup!)
    flat_a_lat, flat_a_kr = dequantize_glm_nsa_records_cpu(cache_a)
    cand_b_lat, cand_b_kr = dequantize_glm_nsa_records_cpu(cand_records)
    ring_lat, ring_kr = dequantize_glm_nsa_records_cpu(swa_layer[1])
    for r, sel_list, pos in [(0, [135, 136, 140], 140), (1, [10, 139, 140, 141], 141)]:
        a_phys = [page_perm[p // page_tokens] * page_tokens + (p % page_tokens) for p in sel_list]
        ka_l = flat_a_lat[a_phys].float()
        ka_r = flat_a_kr[a_phys].float()
        kb_l_list, kb_r_list = [], []
        for kp in range(max(0, pos - 127), pos + 1):
            if kp < 140:
                kb_l_list.append(ring_lat[kp % window].float())
                kb_r_list.append(ring_kr[kp % window].float())
            else:
                kb_l_list.append(cand_b_lat[kp - 140].float())
                kb_r_list.append(cand_b_kr[kp - 140].float())
        k_all_l = torch.cat([ka_l, torch.stack(kb_l_list, dim=0)], dim=0)
        k_all_r = torch.cat([ka_r, torch.stack(kb_r_list, dim=0)], dim=0)
        # Verify Bank A + Bank B includes BOTH copies of overlapping position 140 (NO dedup!)
        assert k_all_l.shape[0] == len(sel_list) + 128
        logits = (q_nope[r].float() @ k_all_l.t() + q_rope[r].float() @ k_all_r.t()) * scale
        probs = torch.softmax(logits, dim=-1)
        gt = (probs @ k_all_l).to(torch.bfloat16)
        assert torch.allclose(out_dual[r].float(), gt.float(), atol=5e-3, rtol=5e-3)

    # Verify return_lse=False backward compatibility on Sm103GlmNsaSparseMLA and Sm103GlmNsaPrefillSparseMLA
    mla_plain = Sm103GlmNsaSparseMLA(
        q_nope, q_rope, cache_a, selected, selected_lengths, selected_lengths,
        torch.empty_like(q_nope), softmax_scale=scale, page_table=page_table, return_lse=False,
        session=SimpleNamespace(), name="test.plain", workspace=None,
    )
    out_plain = mla_plain(q_nope, q_rope, selected, selected_lengths, selected_lengths, page_table=page_table)
    assert isinstance(out_plain, torch.Tensor)
    assert torch.equal(out_plain, out_a)

    prefill_lse = Sm103GlmNsaPrefillSparseMLA(
        q_nope, q_rope, cache_a, selected, selected_lengths, page_table[0],
        torch.tensor([142], dtype=torch.int64), torch.empty_like(q_nope),
        softmax_scale=scale, return_lse=True,
        session=SimpleNamespace(), name="test.prefill_lse", workspace=None,
    )
    pf_out, pf_lse = prefill_lse(q_nope, q_rope, selected, selected_lengths, page_table[0], torch.tensor([142], dtype=torch.int64))
    assert torch.equal(pf_out, out_a)
    assert torch.allclose(pf_lse[:2], lse_a[:2], atol=1e-5)
    assert torch.all(torch.isneginf(pf_lse[2]))


# ---------------------------------------------------------------------------
# 4. ContinuationPool Layout Exactness & Speculative Verify SWA Rollback Invariant
# ---------------------------------------------------------------------------


def test_pool_layout_byte_exactness_and_swa_strided_views():
    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    assert page_bytes(cfg) == _exact_page_bytes() == 78 * 64 * 656 + 21 * 64 * 132 == 3_452_160
    assert cfg.kv_bytes_per_token() == 53_940

    layout_plain = continuation_layout(cfg, draft_config=None)
    assert layout_plain.row_bytes == _exact_state_row_bytes(dflash2=False)

    dflash_cfg = DFlash2Config.from_dict(
        _dflash2_speculator_dict(),
        target_hidden=cfg.hidden_size,
        target_vocabulary=cfg.vocab_size,
        target_layers=cfg.effective_layers,
        expected={"num_hidden_layers": 5, "num_attention_heads": 96, "num_key_value_heads": 12, "head_dim": 64},
    )
    layout_df = continuation_layout(cfg, draft_config=dflash_cfg)
    assert layout_df.row_bytes == _exact_state_row_bytes(dflash2=True)

    pool = ContinuationPool.allocate(cfg, slots=4, pages=2, device="cpu", draft_config=dflash_cfg)
    assert tuple(pool.swa_latent.shape) == (4, 28, 128, 656)
    assert pool.swa_latent.dtype == torch.uint8
    # Strided view over StateStorage row_bytes must allow .view(float32) / .view(bfloat16) / .view(int32)
    layer0 = pool.swa_latent_layer(0)
    assert tuple(layer0.shape) == (4, 128, 656)
    assert layer0.stride(0) == layout_df.row_bytes
    assert layer0.stride(0) % 256 == 0
    assert layer0.view(torch.float32).shape == (4, 128, 164)
    assert layer0.view(torch.bfloat16).shape == (4, 128, 328)
    assert layer0.view(torch.int32).shape == (4, 128, 164)


def test_speculative_verify_rollback_preserves_swa_ring_and_commits_only_accepted():
    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    pool = ContinuationPool.allocate(cfg, slots=4, pages=2, device="cpu")
    window = cfg.layout.loop_swa_window
    swa_layer = pool.swa_latent_layer(5)

    # Seed pre-verify history:
    #   req 0 (state_row=1): positions 72..199 committed (P=200)
    #   req 1 (state_row=2): positions 50..177 committed (P=178)
    for pos in range(72, 200):
        swa_layer[1, pos % window].fill_((pos % 200) + 1)
    for pos in range(50, 178):
        swa_layer[2, pos % window].fill_(((pos + 37) % 200) + 1)
    before_req0 = swa_layer[1].clone()
    before_req1 = swa_layer[2].clone()

    # Speculative verify candidates: W=8 per request (total 16 packed rows)
    cand = torch.zeros((16, GLM_NSA_RECORD_BYTES), dtype=torch.uint8)
    for j in range(8):
        cand[j].fill_(210 + j)       # req 0 candidates for positions 200..207
        cand[8 + j].fill_(230 + j)   # req 1 candidates for positions 178..185

    starts = torch.tensor([200, 178], dtype=torch.int64)
    qsl = torch.tensor([0, 8, 16], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)

    # Partial acceptance: req 0 accepts ONLY 3 tokens (200, 201, 202; rejects 203..207);
    # req 1 accepts 0 tokens (rejects all 8)!
    counts = torch.tensor([3, 0], dtype=torch.int32)
    commit_swa_latent_triton(cand, swa_layer, starts, qsl, state_rows, counts, window=window, max_query_tokens=8)

    # Req 1: ZERO bytes changed across all 128 ring slots!
    assert torch.equal(swa_layer[2], before_req1)

    # Req 0: slots 200%128, 201%128, 202%128 updated to cand[0..2]; ALL other 125 slots untouched (preserving 75..199)!
    accepted_slots = {(200 + j) % window for j in range(3)}
    for j in range(3):
        assert torch.equal(swa_layer[1, (200 + j) % window], cand[j])
    for slot in range(window):
        if slot not in accepted_slots:
            assert torch.equal(swa_layer[1, slot], before_req0[slot])

    # Prefill chunk > 128 tokens (300 tokens at start=0): only final 128 tokens (172..299) land in ring
    cand_pf = torch.arange(300, dtype=torch.int64).remainder(251).to(torch.uint8)[:, None].expand(300, GLM_NSA_RECORD_BYTES).contiguous()
    commit_swa_latent_triton(
        cand_pf,
        swa_layer,
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0, 300], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int64),
        torch.tensor([300], dtype=torch.int32),
        window=window,
        max_query_tokens=300,
    )
    for abs_pos in range(172, 300):
        assert torch.equal(swa_layer[3, abs_pos % window], cand_pf[abs_pos])


# ---------------------------------------------------------------------------
# 5. Real Config, DFlash-2 Speculator Normalization, Tensor Selection & Rebuild Manifest
# ---------------------------------------------------------------------------


def test_real_glm54_config_and_dflash2_speculator_parsing(tmp_path: Path):
    if REAL_GLM54_DIR.is_dir() and (REAL_GLM54_DIR / "config.json").is_file():
        cfg = Glm54Config.load(REAL_GLM54_DIR)
        ql = resolve_glm54_quantization(cfg.raw)
        assert len(ql) == 75 * 256 * 3  # 57,600 NVFP4 routed expert projections
    else:
        cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())

    assert cfg.num_hidden_layers == 78
    assert cfg.effective_layers == 106
    assert cfg.rope_theta == 8_000_000.0
    assert cfg.mrope_section == (8, 12, 12)
    assert cfg.damp_norm_eps == 1e-6
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.index_norm_eps == 1e-6
    assert len(cfg.target_moe_layers) == 75
    assert cfg.target_moe_layers[0] == 3 and cfg.target_moe_layers[-1] == 77

    # Parse real Inferact/GLM-5.4-DFlash2 speculators v0.10.0a21 config
    df_dir = tmp_path / "glm54-dflash2"
    df_dir.mkdir()
    (df_dir / "config.json").write_text(json.dumps(_dflash2_speculator_dict()))
    df_cfg = load_glm54_dflash2_config(df_dir, cfg)
    assert df_cfg.layers == 5
    assert df_cfg.target_layers == (81, 87, 93, 99, 105)
    assert df_cfg.is_causal is False
    assert df_cfg.sample_from_anchor is False
    assert df_cfg.block_size == 8
    assert df_cfg.noise_token == 154856
    assert df_cfg.conv_kernel_size == 2
    assert df_cfg.conv_group_size == 16
    assert df_cfg.attention.heads == 96
    assert df_cfg.attention.kv_heads == 12
    assert df_cfg.attention.key_dim == 64
    assert df_cfg.attention.theta == 8_000_000.0
    assert df_cfg.attention.window == 2048

    # Verify legacy flat dflash_config (GLM-5.3 style) passes through normalize_dflash2_speculator_config unchanged
    legacy = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "num_hidden_layers": 6,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention"] * 6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 8_000_000.0},
        "rms_norm_eps": 1e-5,
        "vocab_size": 154880,
        "dflash_config": {
            "target_layer_ids": [1, 16, 31, 46, 61, 76],
            "block_size": 8,
            "mask_token_id": 154856,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    assert normalize_dflash2_speculator_config(legacy) is legacy
    legacy_cfg = DFlash2Config.from_dict(
        legacy, target_hidden=6144, target_vocabulary=154880, target_layers=78, expected={"num_hidden_layers": 6}
    )
    assert legacy_cfg.target_layers == (1, 16, 31, 46, 61, 76)


def test_weight_key_selection_and_rebuild_components_damp_gates():
    sample_keys = [
        "lm_head.weight",
        "loop_region_gate_1_0.weight",
        "loop_region_gate_1_0.bias",
        "loop_region_gate_1_1.weight",
        "loop_region_gate_1_1.bias",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.77.mlp.down_proj.weight",
        "model.language_model.layers.78.eh_proj.weight",  # MTP physical layer 78 skipped
        "model.visual.blocks.0.attn.qkv.weight",          # visual tower skipped when language_model_only=True
    ]
    selected = select_glm54_tensor_names(sample_keys, num_physical_layers=78, language_model_only=True)
    assert "lm_head.weight" in selected
    assert "loop_region_gate_1_0.weight" in selected
    assert "loop_region_gate_1_1.bias" in selected
    assert "model.language_model.embed_tokens.weight" in selected
    assert "model.language_model.layers.77.mlp.down_proj.weight" in selected
    assert "model.language_model.layers.78.eh_proj.weight" not in selected
    assert "model.visual.blocks.0.attn.qkv.weight" not in selected

    # Verify declare_weights enumerates weights.loop_damp_gates via REBUILD_COMPONENTS
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    w0, b0 = torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)
    w1, b1 = torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)
    dummy_weights = Rank0ModelWeights(
        config=cfg,
        shard=None,
        embedding=torch.zeros((4, 6144), dtype=torch.bfloat16),
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.zeros((4, 6144), dtype=torch.bfloat16),
        layers=(),
        loop_damp_gates=((w0, b0), (w1, b1)),
        placement=None,  # type: ignore[arg-type]
        allocated_bytes=0,
    )
    decl = declare_weights(dummy_weights, components=REBUILD_COMPONENTS)
    view_names = {name for name, *_ in declared_views(decl)}
    assert "weights.loop_damp_gates[0][0]" in view_names
    assert "weights.loop_damp_gates[0][1]" in view_names
    assert "weights.loop_damp_gates[1][0]" in view_names
    assert "weights.loop_damp_gates[1][1]" in view_names
    assert WORKLOAD_SCHEMA == "glm54-parallax-v1"


# ---------------------------------------------------------------------------
# 6. Chat Template Patch Application & SHA-256 Verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_GLM54_DIR / "chat_template.jinja").is_file(),
    reason="RadixArk/GLM-5.4-NVFP4/chat_template.jinja not present on host",
)
def test_chat_template_patch_applies_cleanly_to_glm54_jinja(tmp_path: Path):
    asset = chat_template_asset(REAL_GLM54_DIR)
    text = asset["text"]
    assert text.count("{%- mark -%}") == 6
    assert "Reasoning Effort:" in text[: text.index("{%- mark -%}")]
    assert asset["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()

    # Fail closed on altered chat_template.jinja bytes
    bad_dir = tmp_path / "bad_tpl"
    bad_dir.mkdir()
    (bad_dir / "chat_template.jinja").write_bytes((REAL_GLM54_DIR / "chat_template.jinja").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match"):
        chat_template_asset(bad_dir)


# ---------------------------------------------------------------------------
# 8. Decoder Tap-82 Toggle & Physical/Virtual Slot Wiring
# ---------------------------------------------------------------------------


def test_decoder_tap_82_post_damp_toggle_and_commit_wiring():
    """Verify tap_82_post_damp=False vs True captures pre-damp vs post-damp at boundary 82, and verify commit()."""
    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    pool = ContinuationPool.allocate(cfg, slots=2, pages=2, device="cpu")
    H = cfg.hidden_size

    # Build a lightweight mock PreparedGlm54Decoder exercising the exact __call__ + commit loop
    class _FakeLayer:
        def __init__(self, slot: int, phys: int, is_later: bool, loop_idx: int | None):
            self.virtual_slot_idx = slot
            self.physical_layer_idx = phys
            self.is_later_cycle = is_later
            self.loop_idx = loop_idx
            self.seen_shared_sel = None

        def __call__(self, residual, positions, token_slots, page_table, visible_lengths, *, metadata=None, shared_selection=None, **kw):
            self.seen_shared_sel = shared_selection
            # Distinct per-slot deterministic shift
            out = (residual.float() + 0.01 * (self.virtual_slot_idx + 1)).to(torch.bfloat16)
            sel = shared_selection if self.is_later_cycle else (
                torch.full((residual.shape[0], 1), self.virtual_slot_idx, dtype=torch.int32),
                torch.ones((residual.shape[0],), dtype=torch.int32),
            )
            swa_rec = None
            if self.is_later_cycle:
                cand = torch.full((residual.shape[0], GLM_NSA_RECORD_BYTES), (self.loop_idx + 1) % 250, dtype=torch.uint8)
                swa_rec = (self.loop_idx, cand)
            return out, sel, swa_rec

    def _run_decoder(tap_82_post_damp: bool):
        dec = object.__new__(PreparedGlm54Decoder)
        dec.layout = cfg.layout
        dec.weights = SimpleNamespace(
            config=SimpleNamespace(
                vocab_size=cfg.vocab_size,
                draft=SimpleNamespace(target_layers=(81, 87, 93, 99, 105)),
            )
        )
        dec.loop_damp_gates = (
            (torch.zeros((1, H), dtype=torch.bfloat16), torch.tensor([0.0], dtype=torch.bfloat16)),
            (torch.zeros((1, H), dtype=torch.bfloat16), torch.tensor([0.0], dtype=torch.bfloat16)),
        )
        dec.damp_eps = DAMP_GATE_RMS_NORM_EPS
        dec.tap_82_post_damp = tap_82_post_damp
        dec.cycle0_anchor_set = frozenset(cfg.layout.cycle0_anchor_slots)
        dec.pool = pool
        dec.mode = "verify"
        dec.sample = False
        dec.eps = cfg.rms_norm_eps
        dec.norm_w = torch.ones((H,), dtype=torch.bfloat16)
        dec.feedback = None
        dec.scoring_fn = None
        dec.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.shape[0], H), dtype=torch.bfloat16)

        captured = {}

        class _FakeCap:
            def begin(self, metadata):
                buf = torch.zeros((metadata.token_ids.shape[0], 5 * H), dtype=torch.bfloat16)
                return (buf,)

            def __call__(self, cap, hidden, col):
                cap[0][:, col : col + H].copy_(hidden)
                captured[col // H] = hidden.clone()

        dec.context_capture = _FakeCap()
        dec.layers = tuple(
            _FakeLayer(
                s,
                cfg.layout.slot_to_physical(s),
                cfg.layout.is_later_cycle(s),
                cfg.layout.slot_loop_idx(s),
            )
            for s in range(cfg.layout.effective_layers)
        )
        meta = SimpleNamespace(
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int64),
            positions=torch.tensor([10, 11, 12], dtype=torch.int64),
            token_page_table=torch.zeros((3, 2), dtype=torch.int32),
            live_counts=torch.tensor([3, 1], dtype=torch.int32),
            starts=torch.tensor([10], dtype=torch.int64),
            lengths=torch.tensor([3], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
            state_rows=torch.tensor([1], dtype=torch.int64),
            requests=torch.tensor([0, 0, 0], dtype=torch.int64),
            sample_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
            max_query_tokens=3,
        )
        _, _, aux, records = dec(meta)
        return dec, meta, aux, records, captured

    dec_pre, meta, aux_pre, records, cap_pre = _run_decoder(tap_82_post_damp=False)
    dec_post, _, aux_post, _, cap_post = _run_decoder(tap_82_post_damp=True)

    # Cycle-1 slots received exact Cycle-0 anchor selections (54..57 -> 26, 78..81 -> 50)
    assert int(dec_pre.layers[54].seen_shared_sel[0][0, 0].item()) == 26
    assert int(dec_pre.layers[57].seen_shared_sel[0][0, 0].item()) == 26
    assert int(dec_pre.layers[58].seen_shared_sel[0][0, 0].item()) == 30
    assert int(dec_pre.layers[81].seen_shared_sel[0][0, 0].item()) == 50

    # Tap 0 (slot 81 / 1-based layer 82) differs between pre-damp and post-damp (sigmoid(0)=0.5 blends c_1 and h_81!)
    assert not torch.equal(cap_pre[0], cap_post[0])
    # Downstream taps (87, 93, 99, 105) are identical in both modes
    for tap_idx in (1, 2, 3, 4):
        assert torch.equal(cap_pre[tap_idx], cap_post[tap_idx])

    # Verify deferred SWA records were returned without mutating pool.swa_latent, then commit ONLY 2 of 3 tokens!
    assert records is not None and len(records) == 28
    assert torch.equal(pool.swa_latent[1], torch.zeros_like(pool.swa_latent[1]))
    dec_pre.commit(torch.tensor([2], dtype=torch.int32), records, meta)
    # Positions 10, 11 committed; rejected position 12 stays zero!
    assert int(pool.swa_latent[1, 0, 10, 0].item()) == 1
    assert int(pool.swa_latent[1, 0, 11, 0].item()) == 1
    assert int(pool.swa_latent[1, 0, 12, 0].item()) == 0
    assert int(pool.swa_latent[1, 27, 11, 0].item()) == 28
    assert int(pool.swa_latent[1, 27, 12, 0].item()) == 0


# ---------------------------------------------------------------------------
# 9. Recipe Auto-Detection & Isolation (glm54 vs glm5)
# ---------------------------------------------------------------------------


def test_recipe_auto_detection_glm54_and_glm5_no_regression(tmp_path: Path):
    names = [r.name for r in all_recipes()]
    assert "glm54" in names
    assert "glm5" in names

    # GLM-5.4 GlmLoopForConditionalGeneration -> glm54
    glm54_dir = tmp_path / "glm54_ckpt"
    glm54_dir.mkdir()
    (glm54_dir / "config.json").write_text(json.dumps(_minimal_glm54_config_dict()))
    resolved54 = resolve_recipe(str(glm54_dir))
    assert resolved54.recipe.name == "glm54"
    assert resolved54.checkpoint.architecture == ARCHITECTURE

    # GLM-5.3 GlmMoeDsaForCausalLM -> glm5 (zero regression!)
    glm53_dir = tmp_path / "glm53_ckpt"
    glm53_dir.mkdir()
    (glm53_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm_moe_dsa",
                "architectures": ["GlmMoeDsaForCausalLM"],
                "max_position_embeddings": 202752,
            }
        )
    )
    resolved53 = resolve_recipe(str(glm53_dir))
    assert resolved53.recipe.name in ("glm5", "glm53")
    assert GLM54_RECIPE.inspect_replacement(glm53_dir, GLM54_RECIPE.checkpoints[0]) is None
    assert GLM54_RECIPE.inspect_replacement(glm54_dir, GLM54_RECIPE.checkpoints[0]) is not None

    # Verify parameter placement defaults match Spec Section 4
    params_mxfp8 = GLM54_RECIPE.parameters
    from dataclasses import replace
    from hyperflare_recipes.parameters import OnlineMXFP8Parameters
    p_mx = replace(params_mxfp8, online_mxfp8=OnlineMXFP8Parameters(enabled=True))
    p_bf = replace(params_mxfp8, online_mxfp8=OnlineMXFP8Parameters(enabled=False))
    assert p_mx._default_counts() == (134, 0, 122)
    assert p_bf._default_counts() == (128, 0, 128)


# ---------------------------------------------------------------------------
# 9. Real PreparedGlm54Decoder.__init__ Physical-MoE Weight-Sharing Wiring
# ---------------------------------------------------------------------------


def test_prepared_glm54_decoder_init_shares_physical_weights_and_moe_steps(monkeypatch):
    """Verify 106 virtual layers share 78 physical weights and pass physical_layer_idx to MoE."""
    from dataclasses import replace
    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.recipes.glm54 import attention as glm54_attn_mod
    from hyperflare_recipes.recipes.glm54 import decoder as glm54_dec_mod
    from hyperflare_recipes.recipes.glm54.weights import ThreeTierMoEWeights

    def _fake_prepare_projection(src, weight, out, *, session, name, workspace, activation_mode="auto"):
        del src, out, session, name, workspace, activation_mode

        class _Bound:
            def functional(self, *, session):
                del session
                return lambda x: torch.zeros((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)

        return _Bound()

    class _FakeBmm:
        def __init__(self, src, weight, out, **kw):
            del src, out, kw
            self.w = weight

        def functional(self, *, session):
            del session
            return lambda x: torch.zeros((x.shape[0], x.shape[1], self.w.shape[1]), dtype=torch.bfloat16)

    class _FakeIndexer:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class _FakeMLP:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, *, session):
            del session
            return lambda x: torch.zeros_like(x)

    moe_calls: list[tuple[int, int, str]] = []

    class _FakeThreeTierMoE:
        def __init__(self, *, layer_idx, moe_step_idx, name, **kwargs):
            del kwargs
            self.layer_idx = layer_idx
            self.moe_step_idx = moe_step_idx
            moe_calls.append((layer_idx, moe_step_idx, name))

        def prefetch_pre_attn(self, *args, **kwargs):
            pass

    class _FakeEmbed:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, *, session, dynamic_inputs=True):
            del session, dynamic_inputs
            return lambda *, token_ids, num_rows: torch.zeros((token_ids.shape[0], 6144), dtype=torch.bfloat16)

    monkeypatch.setattr(glm54_attn_mod, "prepare_projection", _fake_prepare_projection)
    monkeypatch.setattr(linear_mod, "prepare_projection", _fake_prepare_projection)
    monkeypatch.setattr(glm54_attn_mod, "BatchedUnquantizedProjection", _FakeBmm)
    monkeypatch.setattr(glm54_attn_mod, "PreparedGlmDsaFP8Indexer", _FakeIndexer)
    monkeypatch.setattr(glm54_attn_mod, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(glm54_dec_mod, "PreparedMLP", _FakeMLP)
    monkeypatch.setattr(glm54_dec_mod, "PreparedThreeTierMoE", _FakeThreeTierMoE)
    monkeypatch.setattr(glm54_dec_mod, "PreparedEmbedding", _FakeEmbed)
    monkeypatch.setattr(glm54_dec_mod, "register_finalizer", lambda *a, **kw: None)

    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    pool = ContinuationPool.allocate(cfg, slots=2, pages=2, device="cpu")

    # Build lightweight shared dummy 78 physical layer weights (tiny shapes where mocked!)
    from hyperflare_recipes.components.weights import MLPWeights

    shared_attn = {
        "q_a_proj": torch.empty((2048, 1), dtype=torch.bfloat16),
        "q_a_layernorm.weight": torch.ones((2048,), dtype=torch.bfloat16),
        "q_b_proj": torch.empty((64 * 256, 1), dtype=torch.bfloat16),
        "kv_a_proj_with_mqa": torch.empty((576, 1), dtype=torch.bfloat16),
        "kv_a_layernorm.weight": torch.ones((512,), dtype=torch.bfloat16),
        "kv_b_absorb": torch.empty((64, 192, 512), dtype=torch.bfloat16),
        "kv_b_expand": torch.empty((64, 256, 512), dtype=torch.bfloat16),
        "o_proj": torch.empty((6144, 1), dtype=torch.bfloat16),
    }
    shared_res = {
        "input_layernorm.weight": torch.ones((6144,), dtype=torch.bfloat16),
        "post_attention_layernorm.weight": torch.ones((6144,), dtype=torch.bfloat16),
    }
    dummy_dense = MLPWeights(torch.empty((1, 1)), torch.empty((1, 1)))
    dummy_moe = ThreeTierMoEWeights(
        router=torch.empty((1,)),
        correction_bias=torch.empty((1,)),
        shared=dummy_dense,
        shared_intermediate_size=2048,
        tier1_hbm=None,
        tier3_grace=None,
        tier_maps=(torch.empty((1,)), torch.empty((1,))),
        placement=None,  # type: ignore[arg-type]
        dynamic_tier=None,
    )
    phys_layers = tuple(
        Glm54LayerWeights(
            attention={**shared_attn, "q_a_layernorm.weight": torch.full((2048,), float(p), dtype=torch.bfloat16)},
            mlp=dummy_dense if p < 3 else dummy_moe,
            residual=shared_res,
        )
        for p in range(78)
    )

    weights = Rank0ModelWeights(
        config=cfg,
        shard=None,
        embedding=torch.empty((4, 6144), dtype=torch.bfloat16),
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.empty((4, 6144), dtype=torch.bfloat16),
        layers=phys_layers,
        loop_damp_gates=(
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
        ),
        placement=None,  # type: ignore[arg-type]
        allocated_bytes=0,
    )
    meta = SimpleNamespace(
        token_ids=torch.zeros((4,), dtype=torch.int64),
        sample_indices=torch.zeros((4,), dtype=torch.int64),
        token_page_table=torch.zeros((4, 2), dtype=torch.int32),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
        positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        requests=torch.zeros((4,), dtype=torch.int64),
        starts=torch.zeros((1,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
    )
    from hyperflare_recipes.components.glm_nsa_mla_sm103 import compute_glm_dsa_inv_freq
    from hyperflare_recipes.recipes.glm54.decoder import Glm54Scratch

    dec = PreparedGlm54Decoder(
        weights,
        Glm54Scratch(logits=torch.zeros((4, 154880), dtype=torch.float32)),
        pool,
        meta,
        compute_glm_dsa_inv_freq(device="cpu"),
        mode="verify",
        sample=False,
        session=SimpleNamespace(),
        name="test_dec",
        workspace=None,
    )

    # 106 virtual layers built from 78 physical layers with ZERO weight duplication
    assert len(dec.layers) == 106
    for s in range(54, 82):
        assert dec.layers[s].physical_layer_idx == s - 28
        assert dec.layers[s].attention.q_a_norm_w is dec.layers[s - 28].attention.q_a_norm_w
        assert dec.layers[s].attention.is_later_cycle is True
        assert dec.layers[s].attention.indexer is None
        assert dec.layers[s].attention.loop_idx == s - 54
    assert sum(1 for l in dec.layers if l.attention.indexer is not None) == 21

    # MoE layers (103 virtual MoE slots = 23 prelude + 28 cycle0 + 28 cycle1 + 24 coda)
    # MUST pass physical_layer_idx (3..77) and mover moe_step_idx (0..74), NEVER virtual slot >= 78!
    assert len(moe_calls) == 103
    for phys_idx, step_idx, _ in moe_calls:
        assert 3 <= phys_idx <= 77
        assert step_idx == phys_idx - 3
    # Slot 54 (Cycle 1) and slot 26 (Cycle 0) pass identical physical layer 26 / step 23
    assert dec.layers[26].mlp.layer_idx == 26 and dec.layers[26].mlp.moe_step_idx == 23
    assert dec.layers[54].mlp.layer_idx == 26 and dec.layers[54].mlp.moe_step_idx == 23
    # Slot 105 (Coda) passes physical layer 77 / step 74
    assert dec.layers[105].mlp.layer_idx == 77 and dec.layers[105].mlp.moe_step_idx == 74



def test_glm54_parameters_tap_82_manifest_and_costs(tmp_path: Path):
    from dataclasses import replace
    from ignition.parameters import ParameterContext

    p_default = GLM54_RECIPE.parameters
    ctx = ParameterContext(world_size=1)
    assert ("glm54.tap_82_post_damp", True) not in [(k, v) for k, _, v in p_default.manifest_parameters(ctx)]

    p_post = replace(p_default, tap_82_post_damp=True)
    entries = {k: v for k, _, v in p_post.manifest_parameters(ctx)}
    assert entries["glm54.tap_82_post_damp"] is True

    costs_df = p_default.adjust_rank_costs(GLM54_RECIPE.ranks[1], ctx)
    assert costs_df.page_bytes == _exact_page_bytes() == 3_452_160
    assert costs_df.state_row_bytes == _exact_state_row_bytes(dflash2=True)
    p_plain = p_default.without_speculation()
    costs_plain = p_plain.adjust_rank_costs(GLM54_RECIPE.plain_ranks[1], ctx)
    assert costs_plain.state_row_bytes == _exact_state_row_bytes(dflash2=False)

    # Default Hub draft repo ID validates cleanly offline; explicit missing local path fails closed.
    from ignition.errors import UsageError

    p_default.validate(ctx)
    assert p_default.resolved_draft_spec() == "Inferact/GLM-5.4-DFlash2"
    assert p_default.resolved_draft_path() is None
    with pytest.raises(UsageError, match="valid draft checkpoint directory"):
        replace(p_default, draft_checkpoint=str(tmp_path / "missing-draft")).validate(ctx)


# ---------------------------------------------------------------------------
# 10. SM103 Kernel Optimizations: TRITON_ROWS=16, Hoisted cand_slots, Batched SWA Commit,
#     MegaMoE shared_mlp Overlap Controls, compute_sms Plumbing, & @with_autotune_effort
# ---------------------------------------------------------------------------


def test_triton_rows_16_and_glm54_dual_bank_dispatch(monkeypatch):
    """TRITON_ROWS=16 routes M=1..16 Cycle-1 verify/decode to fused Dual-Bank and keeps splits*rows <= PARTIAL_ROWS."""
    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.components.glm_nsa_mla_sm103 import compute_glm_dsa_inv_freq
    from hyperflare_recipes.components.sparse_mla_sm103 import PARTIAL_ROWS, TRITON_ROWS, splits_for
    from hyperflare_recipes.recipes.glm54 import attention as glm54_attn_mod

    assert TRITON_ROWS == 16
    for rows in range(1, TRITON_ROWS + 1):
        sp = splits_for(rows)
        assert sp * rows <= PARTIAL_ROWS
        if rows <= 8:
            assert sp == 32
        else:
            assert sp == 16

    def _fake_prepare_projection(src, weight, out, *, session, name, workspace, activation_mode="auto", **kw):
        del src, out, session, name, workspace, activation_mode, kw

        class _Bound:
            def functional(self, *, session):
                del session
                return lambda x: torch.zeros((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)

        return _Bound()

    class _FakeBmm:
        def __init__(self, src, weight, out, **kw):
            del src, out, kw
            self.w = weight

        def functional(self, *, session):
            del session
            return lambda x: torch.zeros((x.shape[0], x.shape[1], self.w.shape[1]), dtype=torch.bfloat16)

    monkeypatch.setattr(glm54_attn_mod, "prepare_projection", _fake_prepare_projection)
    monkeypatch.setattr(linear_mod, "prepare_projection", _fake_prepare_projection)
    monkeypatch.setattr(glm54_attn_mod, "BatchedUnquantizedProjection", _FakeBmm)
    monkeypatch.setattr(glm54_attn_mod, "register_finalizer", lambda *a, **kw: None)

    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    pool = ContinuationPool.allocate(cfg, slots=2, pages=2, device="cpu")
    inv_freq = compute_glm_dsa_inv_freq(device="cpu")
    attn_w = {
        "q_a_proj": torch.empty((2048, 1), dtype=torch.bfloat16),
        "q_a_layernorm.weight": torch.ones((2048,), dtype=torch.bfloat16),
        "q_b_proj": torch.empty((64 * 256, 1), dtype=torch.bfloat16),
        "kv_a_proj_with_mqa": torch.empty((576, 1), dtype=torch.bfloat16),
        "kv_a_layernorm.weight": torch.ones((512,), dtype=torch.bfloat16),
        "kv_b_absorb": torch.empty((64, 192, 512), dtype=torch.bfloat16),
        "kv_b_expand": torch.empty((64, 256, 512), dtype=torch.bfloat16),
        "o_proj": torch.empty((6144, 1), dtype=torch.bfloat16),
    }

    for mode, rows, expect_fused in (
        ("verify", 1, True),
        ("verify", 4, True),
        ("verify", 5, True),
        ("verify", 8, True),
        ("verify", 12, True),
        ("verify", 16, True),
        ("decode", 16, True),
        ("verify", 17, False),
        ("prefill", 8, False),
    ):
        src = torch.empty((rows, 6144), dtype=torch.bfloat16)
        pt = torch.zeros((rows, 2), dtype=torch.int32)
        op = glm54_attn_mod.PreparedGlm54Attention(
            54,
            26,
            attn_w,
            src,
            pool,
            pt,
            inv_freq,
            config=cfg,
            mode=mode,
            is_full_indexer=False,
            is_later_cycle=True,
            loop_idx=0,
            session=SimpleNamespace(),
            name=f"test.{mode}.{rows}",
            workspace=None,
        )
        assert op.use_fused_dual_bank is expect_fused
        assert (op.dual_bank_mla is not None) is expect_fused
        assert (op.mla is not None) is (not expect_fused)
        assert (op.swa_mla is not None) is (not expect_fused)


def test_hoisted_cand_slots_and_batched_swa_commit_cpu_parity(monkeypatch):
    """Verify hoisted cand_slots bit-equality, 28-layer batched SWA commit parity, and zero-copy decoder commit."""
    from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
        GLM_NSA_RECORD_BYTES,
        commit_swa_latent_batched_triton,
        commit_swa_latent_reference,
        compute_glm_dsa_inv_freq,
    )
    from hyperflare_recipes.recipes.glm54 import attention as glm54_attn_mod
    from hyperflare_recipes.recipes.glm54 import decoder as glm54_dec_mod
    from hyperflare_recipes.recipes.glm54.weights import Glm54LayerWeights, Rank0ModelWeights

    # 1. Exact bit-equality of hoisted cand_slots vs legacy torch.full formulation
    positions = torch.tensor([-1, 0, 5, -1, 127, 128, -1, 255], dtype=torch.int64)
    hoisted = torch.where(
        positions >= 0,
        torch.arange(positions.shape[0], dtype=torch.int32),
        -1,
    )
    legacy = torch.where(
        positions >= 0,
        torch.arange(positions.shape[0], dtype=torch.int32),
        torch.full((positions.shape[0],), -1, dtype=torch.int32),
    )
    assert hoisted.dtype == torch.int32
    assert torch.equal(hoisted, legacy)

    # 2. 28-layer batched commit vs 28x per-layer commit on real ContinuationPool.swa_latent (non-contiguous row stride)
    torch.manual_seed(4242)
    cfg_full = Glm54Config.from_dict(_minimal_glm54_config_dict())
    pool_batched = ContinuationPool.allocate(cfg_full, slots=4, pages=2, device="cpu")
    pool_ref = ContinuationPool.allocate(cfg_full, slots=4, pages=2, device="cpu")
    init_bytes = torch.randint(0, 200, pool_batched.swa_latent.shape, dtype=torch.uint8)
    pool_batched.swa_latent.copy_(init_bytes)
    pool_ref.swa_latent.copy_(init_bytes)

    cand_all = torch.randint(1, 255, (28, 32, GLM_NSA_RECORD_BYTES), dtype=torch.uint8)
    starts = torch.tensor([200, 126, 255, 0], dtype=torch.int64)
    qsl = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32)
    state_rows = torch.tensor([1, 2, 3, 0], dtype=torch.int64)
    counts = torch.tensor([1, 3, 7, 0], dtype=torch.int32)

    commit_swa_latent_batched_triton(
        cand_all,
        pool_batched.swa_latent,
        starts,
        qsl,
        state_rows,
        counts,
        window=128,
        max_query_tokens=8,
    )
    for lidx in range(28):
        commit_swa_latent_reference(
            cand_all[lidx],
            pool_ref.swa_latent_layer(lidx),
            starts,
            qsl,
            state_rows,
            counts,
            window=128,
        )
    assert torch.equal(pool_batched.swa_latent, pool_ref.swa_latent)

    # 3. Verify PreparedGlm54Decoder.__call__ hoists cand_slots, returns _DeferredSwaRecords slab, and commits via batched path
    tiny_cfg = Glm54Config.from_dict(
        {
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
            "text_config": {
                "model_type": "glm_loop_text",
                "vocab_size": 64,
                "hidden_size": 6144,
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
    pool_dec = ContinuationPool.allocate(tiny_cfg, slots=4, pages=4, device="cpu")
    seen_cand_slots: list[torch.Tensor] = []

    class _MockAttn:
        def __init__(self, vslot, phys, *args, is_later_cycle=False, loop_idx=None, **kwargs):
            del args, kwargs
            self.virtual_slot_idx = vslot
            self.physical_layer_idx = phys
            self.is_later_cycle = is_later_cycle
            self.loop_idx = loop_idx

        def __call__(self, h, pos, slots, pt, vis, *, metadata=None, shared_selection=None, prefill_end=None, cand_slots=None, cand_records=None):
            del pos, slots, pt, vis, metadata, prefill_end
            sel = shared_selection if shared_selection is not None else (torch.zeros((h.shape[0], 1), dtype=torch.int32), torch.ones((h.shape[0],), dtype=torch.int32))
            if not self.is_later_cycle:
                return torch.zeros_like(h), sel, None
            assert cand_slots is not None and cand_records is not None
            seen_cand_slots.append(cand_slots)
            cand_records.fill_(17 + int(self.loop_idx))
            return torch.zeros_like(h), sel, (self.loop_idx, cand_records)

    class _MockMLP:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, *, session):
            del session
            return lambda x: torch.zeros_like(x)

    class _MockEmbed:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, *, session, dynamic_inputs=True):
            del session, dynamic_inputs
            return lambda *, token_ids, num_rows: torch.zeros((token_ids.shape[0], 6144), dtype=torch.bfloat16)

    batched_commit_calls: list[tuple[tuple[int, ...], int]] = []
    orig_batched_commit = glm54_dec_mod.commit_swa_latent_batched_triton

    def _spy_batched_commit(stacked, swa_latent, st, qsl_t, sr, cnt, *, window=128, max_query_tokens=None):
        batched_commit_calls.append((tuple(stacked.shape), int(window)))
        return orig_batched_commit(stacked, swa_latent, st, qsl_t, sr, cnt, window=window, max_query_tokens=max_query_tokens)

    monkeypatch.setattr(glm54_dec_mod, "PreparedGlm54Attention", _MockAttn)
    monkeypatch.setattr(glm54_dec_mod, "PreparedMLP", _MockMLP)
    monkeypatch.setattr(glm54_dec_mod, "PreparedEmbedding", _MockEmbed)
    monkeypatch.setattr(glm54_dec_mod, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(glm54_dec_mod, "commit_swa_latent_batched_triton", _spy_batched_commit)

    from hyperflare_recipes.components.weights import MLPWeights

    dummy_mlp = MLPWeights(torch.empty((1, 1)), torch.empty((1, 1)))
    dummy_res = {
        "input_layernorm.weight": torch.ones((6144,), dtype=torch.bfloat16),
        "post_attention_layernorm.weight": torch.ones((6144,), dtype=torch.bfloat16),
    }
    phys_layers = tuple(Glm54LayerWeights(attention={}, mlp=dummy_mlp, residual=dummy_res) for _ in range(6))
    weights = Rank0ModelWeights(
        config=tiny_cfg,
        shard=None,
        embedding=torch.empty((64, 6144), dtype=torch.bfloat16),
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.empty((64, 6144), dtype=torch.bfloat16),
        layers=phys_layers,
        loop_damp_gates=(
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
        ),
        placement=None,  # type: ignore[arg-type]
        allocated_bytes=0,
    )
    meta = SimpleNamespace(
        token_ids=torch.zeros((8,), dtype=torch.int64),
        sample_indices=torch.zeros((8,), dtype=torch.int64),
        token_page_table=torch.zeros((8, 2), dtype=torch.int32),
        live_counts=torch.tensor([7, 1], dtype=torch.int32),
        positions=torch.tensor([10, 11, 12, 13, 14, 15, 16, -1], dtype=torch.int64),
        requests=torch.zeros((8,), dtype=torch.int64),
        starts=torch.tensor([10], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
        max_query_tokens=8,
    )
    dec = glm54_dec_mod.PreparedGlm54Decoder(
        weights,
        glm54_dec_mod.Glm54Scratch(logits=torch.zeros((8, 64), dtype=torch.float32)),
        pool_dec,
        meta,
        compute_glm_dsa_inv_freq(device="cpu"),
        mode="verify",
        sample=False,
        session=SimpleNamespace(),
        name="test_hoist_batch",
        workspace=None,
    )
    swa_before = pool_dec.swa_latent.clone()
    _, _, _, records = dec(meta)
    assert len(seen_cand_slots) == 2
    assert seen_cand_slots[0] is seen_cand_slots[1]  # hoisted single tensor shared by all Cycle-1 layers
    assert torch.equal(seen_cand_slots[0], torch.tensor([0, 1, 2, 3, 4, 5, 6, -1], dtype=torch.int32))
    assert isinstance(records, tuple) and len(records) == 2
    assert isinstance(records, glm54_dec_mod._DeferredSwaRecords)
    assert records.stacked is not None and records.stacked.shape == (2, 8, GLM_NSA_RECORD_BYTES)
    assert torch.equal(pool_dec.swa_latent, swa_before)  # verify never mutates SWA ring before commit!

    dec.commit(torch.tensor([3], dtype=torch.int32), records, meta)
    assert batched_commit_calls == [((2, 8, GLM_NSA_RECORD_BYTES), 128)]
    for lidx in range(2):
        for off in range(3):
            assert torch.all(pool_dec.swa_latent[1, lidx, (10 + off) % 128] == (17 + lidx))
        for off in range(3, 8):
            assert torch.equal(
                pool_dec.swa_latent[1, lidx, (10 + off) % 128],
                swa_before[1, lidx, (10 + off) % 128],
            )


def test_combine_routed_shared_and_concurrent_shared_expert_guard():
    """Verify combine_routed_shared masking, ConcurrentSharedExpert empty-plan guard, and dynamic STATE_ROWS SWA view."""
    from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
    from hyperflare_recipes.components.glm_nsa_mla_sm103 import commit_swa_latent_batched_triton
    from hyperflare_recipes.components.three_tier_moe import combine_routed_shared

    routed = torch.tensor([[1.0, -2.0, 3.5, 4.0], [9.0, 9.0, 9.0, 9.0]], dtype=torch.bfloat16)
    shared = torch.tensor([[0.5, 2.0, -1.5, 0.25], [float("nan"), float("inf"), -7.0, 1.0]], dtype=torch.bfloat16)
    valid_mask = torch.tensor([True, False])
    out = combine_routed_shared(routed, shared, valid_mask=valid_mask)
    assert torch.equal(out[0], (routed[0].float() + shared[0].float()).to(torch.bfloat16))
    assert torch.equal(out[1], torch.zeros(4, dtype=torch.bfloat16))

    # Default ConcurrentSharedExpert still rejects empty parallel_plans unless allow_external_main=True
    with pytest.raises(ValueError, match="arena and concurrent main-stream plans"):
        ConcurrentSharedExpert(SimpleNamespace(), parallel_plans=(), session=SimpleNamespace(), workspace=SimpleNamespace())

    # Dynamic STATE_ROWS growth: pool.swa_latent must expose full reserved_backing extent (e.g. 64 > initial 4)
    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    base_pool = ContinuationPool.allocate(cfg, slots=4, pages=2, device="cpu")
    grown_reserved = torch.zeros((64, base_pool.layout.row_bytes), dtype=torch.uint8)
    grown_pool = ContinuationPool(
        base_pool.backing,
        base_pool.layout,
        base_pool.memory_capacity,
        base_pool.pages,
        grown_reserved,
        base_pool.config,
        base_pool.is_dflash2,
    )
    assert grown_pool.swa_latent.shape == (64, 28, 128, GLM_NSA_RECORD_BYTES)
    assert grown_pool.swa_latent.stride(0) == base_pool.layout.row_bytes
    assert grown_pool.swa_latent_layer(27).shape == (64, 128, GLM_NSA_RECORD_BYTES)
    # Commit into high dynamic state_row=42 (> initial slots=4) without clipping or touching row 41/43.
    cand = torch.full((28, 2, GLM_NSA_RECORD_BYTES), 77, dtype=torch.uint8)
    commit_swa_latent_batched_triton(
        cand,
        grown_pool.swa_latent,
        starts=torch.tensor([10], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        state_rows=torch.tensor([42], dtype=torch.int64),
        counts=torch.tensor([2], dtype=torch.int32),
        window=128,
    )
    assert int(grown_pool.swa_latent[42, 0, 10, 0].item()) == 77
    assert int(grown_pool.swa_latent[42, 27, 11, 0].item()) == 77
    assert int(grown_pool.swa_latent[41].sum().item()) == 0
    assert int(grown_pool.swa_latent[43].sum().item()) == 0


def test_glm54_compute_sms_wiring_and_bootstrap_autotune_decorator(monkeypatch, tmp_path: Path):
    """Verify @with_autotune_effort on glm54/bootstrap.py, compute_sms=144 plumbing, and 8192/C=4 config shapes."""
    import inspect
    from dataclasses import replace

    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.components.glm_nsa_mla_sm103 import compute_glm_dsa_inv_freq
    from hyperflare_recipes.components.sm103_projection import DenseProjectionQuery, PackedProjectionQuery, _validate_query
    from hyperflare_recipes.components.sparse_mla_sm103 import TRITON_ROWS
    from hyperflare_recipes.recipes.glm54 import attention as glm54_attn_mod
    from hyperflare_recipes.recipes.glm54 import bootstrap as glm54_boot_mod
    from hyperflare_recipes.recipes.glm54 import decoder as glm54_dec_mod
    from hyperflare_recipes.recipes.glm54.weights import Glm54LayerWeights, Rank0ModelWeights, ThreeTierMoEWeights

    # 1. glm54/bootstrap.py:prepare_rank carries @with_autotune_effort and @torch.no_grad()
    boot_src = inspect.getsource(glm54_boot_mod)
    assert "@with_autotune_effort\n@torch.no_grad()\ndef prepare_rank(" in boot_src
    assert hasattr(glm54_boot_mod.prepare_rank, "__wrapped__")

    # 2. Query dataclasses accept compute_sms=144 and reject non-positive values
    dq = DenseProjectionQuery(8, 6144, 2048, "bfloat16", compute_sms=144)
    assert dq.compute_sms == 144
    pq = PackedProjectionQuery(
        recipe="mxfp8",
        rows=8,
        in_features=6144,
        padded_in_features=6144,
        out_features=2048,
        global_scale_kind="none",
        workspace_form="provided",
        compute_sms=144,
    )
    _validate_query(pq, None)
    with pytest.raises(ValueError, match="compute_sms"):
        _validate_query(replace(pq, compute_sms=0), None)

    # 3. compute_sms=144 reaches prepare_projection, indexer, DualBankMLA, SparseMLA, PreparedMLP, ThreeTierMoE, and head
    recorded: dict[str, list[int | None]] = {
        "proj": [],
        "indexer": [],
        "dual": [],
        "sparse": [],
        "mlp": [],
        "moe": [],
        "head": [],
    }

    def _spy_prepare_projection(src, weight, out, *, session, name, workspace, activation_mode="auto", compute_sms=None):
        del src, out, session, name, workspace, activation_mode
        recorded["proj"].append(compute_sms)

        class _Bound:
            def functional(self, *, session):
                del session
                return lambda x: torch.zeros((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)

        return _Bound()

    class _SpyBmm:
        def __init__(self, src, weight, out, **kw):
            del src, out, kw
            self.w = weight

        def functional(self, *, session):
            del session
            return lambda x: torch.zeros((x.shape[0], x.shape[1], self.w.shape[1]), dtype=torch.bfloat16)

    class _SpyIndexer:
        def __init__(self, *args, compute_sms=None, **kwargs):
            del args, kwargs
            recorded["indexer"].append(compute_sms)

    class _SpyDual:
        def __init__(self, *args, compute_sms=None, **kwargs):
            del args, kwargs
            recorded["dual"].append(compute_sms)

        def functional(self, *, session):
            del session
            return self

    class _SpySparse:
        def __init__(self, *args, compute_sms=None, **kwargs):
            del args, kwargs
            recorded["sparse"].append(compute_sms)

        def functional(self, *, session):
            del session
            return self

    class _SpyMLP:
        def __init__(self, *args, compute_sms=None, **kwargs):
            del args, kwargs
            recorded["mlp"].append(compute_sms)

        def functional(self, *, session):
            del session
            return lambda x: torch.zeros_like(x)

    class _SpyMoE:
        def __init__(self, *args, compute_sms=None, shared_mlp_overlap=None, **kwargs):
            del args, kwargs
            recorded["moe"].append(compute_sms)
            self.shared_mlp_overlap = shared_mlp_overlap

    class _SpyHead:
        def __init__(self, *args, compute_sms=None, **kwargs):
            del args, kwargs
            recorded["head"].append(compute_sms)

    class _SpyEmbed:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, *, session, dynamic_inputs=True):
            del session, dynamic_inputs
            return lambda *, token_ids, num_rows: torch.zeros((token_ids.shape[0], 6144), dtype=torch.bfloat16)

    monkeypatch.setattr(glm54_attn_mod, "prepare_projection", _spy_prepare_projection)
    monkeypatch.setattr(linear_mod, "prepare_projection", _spy_prepare_projection)
    monkeypatch.setattr(glm54_attn_mod, "BatchedUnquantizedProjection", _SpyBmm)
    monkeypatch.setattr(glm54_attn_mod, "PreparedGlmDsaFP8Indexer", _SpyIndexer)
    monkeypatch.setattr(glm54_attn_mod, "Sm103GlmNsaDualBankMLA", _SpyDual)
    monkeypatch.setattr(glm54_attn_mod, "Sm103GlmNsaSparseMLA", _SpySparse)
    monkeypatch.setattr(glm54_attn_mod, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(glm54_dec_mod, "PreparedMLP", _SpyMLP)
    monkeypatch.setattr(glm54_dec_mod, "PreparedThreeTierMoE", _SpyMoE)
    monkeypatch.setattr(glm54_dec_mod, "PreparedVocabularyProjection", _SpyHead)
    monkeypatch.setattr(glm54_dec_mod, "PreparedEmbedding", _SpyEmbed)
    monkeypatch.setattr(glm54_dec_mod, "register_finalizer", lambda *a, **kw: None)

    cfg = Glm54Config.from_dict(_minimal_glm54_config_dict())
    pool = ContinuationPool.allocate(cfg, slots=2, pages=2, device="cpu")
    from hyperflare_recipes.components.weights import MLPWeights

    shared_attn = {
        "q_a_proj": torch.empty((2048, 1), dtype=torch.bfloat16),
        "q_a_layernorm.weight": torch.ones((2048,), dtype=torch.bfloat16),
        "q_b_proj": torch.empty((64 * 256, 1), dtype=torch.bfloat16),
        "kv_a_proj_with_mqa": torch.empty((576, 1), dtype=torch.bfloat16),
        "kv_a_layernorm.weight": torch.ones((512,), dtype=torch.bfloat16),
        "kv_b_absorb": torch.empty((64, 192, 512), dtype=torch.bfloat16),
        "kv_b_expand": torch.empty((64, 256, 512), dtype=torch.bfloat16),
        "o_proj": torch.empty((6144, 1), dtype=torch.bfloat16),
    }
    shared_res = {
        "input_layernorm.weight": torch.ones((6144,), dtype=torch.bfloat16),
        "post_attention_layernorm.weight": torch.ones((6144,), dtype=torch.bfloat16),
    }
    dummy_dense = MLPWeights(torch.empty((1, 1)), torch.empty((1, 1)))
    dummy_moe = ThreeTierMoEWeights(
        router=torch.empty((1,)),
        correction_bias=torch.empty((1,)),
        shared=dummy_dense,
        shared_intermediate_size=2048,
        tier1_hbm=None,
        tier3_grace=None,
        tier_maps=(torch.empty((1,)), torch.empty((1,))),
        placement=None,  # type: ignore[arg-type]
        dynamic_tier=None,
    )
    phys_layers = tuple(
        Glm54LayerWeights(attention=shared_attn, mlp=dummy_dense if p < 3 else dummy_moe, residual=shared_res)
        for p in range(78)
    )
    weights = Rank0ModelWeights(
        config=cfg,
        shard=None,
        embedding=torch.empty((4, 6144), dtype=torch.bfloat16),
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.empty((4, 6144), dtype=torch.bfloat16),
        layers=phys_layers,
        loop_damp_gates=(
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
        ),
        placement=None,  # type: ignore[arg-type]
        allocated_bytes=0,
    )
    meta = SimpleNamespace(
        token_ids=torch.zeros((16,), dtype=torch.int64),
        sample_indices=torch.zeros((16,), dtype=torch.int64),
        token_page_table=torch.zeros((16, 2), dtype=torch.int32),
        live_counts=torch.tensor([16, 1], dtype=torch.int32),
        positions=torch.arange(16, dtype=torch.int64),
        requests=torch.zeros((16,), dtype=torch.int64),
        starts=torch.zeros((1,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
    )
    glm54_dec_mod.PreparedGlm54Decoder(
        weights,
        glm54_dec_mod.Glm54Scratch(logits=torch.zeros((16, 154880), dtype=torch.float32)),
        pool,
        meta,
        compute_glm_dsa_inv_freq(device="cpu"),
        mode="verify",
        sample=True,
        compute_sms=144,
        session=SimpleNamespace(),
        name="test_sms144",
        workspace=None,
    )
    assert len(recorded["proj"]) == 106 * 4 and all(v == 144 for v in recorded["proj"])
    assert len(recorded["indexer"]) == 21 and all(v == 144 for v in recorded["indexer"])
    assert len(recorded["dual"]) == 28 and all(v == 144 for v in recorded["dual"])
    assert len(recorded["sparse"]) == 78 and all(v == 144 for v in recorded["sparse"])
    assert len(recorded["mlp"]) == 3 and all(v == 144 for v in recorded["mlp"])
    assert len(recorded["moe"]) == 103 and all(v == 144 for v in recorded["moe"])
    assert recorded["head"] == [144]

    # 4. Production GLM-5.4 PreparationConfig (prefill_chunk_size=8192, max_concurrency=4, DFlash2):
    #    every speculative verify packed shape satisfies p <= TRITON_ROWS (16)!
    prod_params = replace(GLM54_RECIPE.parameters, prefill_chunk=8192, max_concurrency=4)
    prod_cfg = glm54_boot_mod.PreparationConfig(
        parameters=prod_params,
        draft_snapshot=tmp_path,
    )
    assert prod_cfg.prefill_chunk_size == 8192
    assert prod_cfg.max_active == 4
    assert prod_cfg.speculative_round_shapes
    assert all(p <= TRITON_ROWS for _, _, p in prod_cfg.speculative_round_shapes)

