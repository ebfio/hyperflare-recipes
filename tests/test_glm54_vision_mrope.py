# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM103 CUDA parity tests for GLM-5.4 Vision Tower, Video Contract, and 3D mRoPE [8, 12, 12]."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

from hyperflare_recipes.components.fp8_indexer import (
    PreparedGlmDsaFP8Indexer,
    glm_dsa_indexer_reference_cpu,
    norm_rope_and_write_fp8_index_keys,
    rope_index_queries,
)
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    GLM_NSA_HEADS,
    GLM_NSA_NOPE_DIM,
    GLM_NSA_PAGE_TOKENS,
    GLM_NSA_RECORD_BYTES,
    GLM_NSA_ROPE_DIM,
    apply_interleaved_rope_qk,
    apply_interleaved_rope_reference,
    build_glm_mrope_axes_tensor,
    build_glm_mrope_axis_map,
    compute_glm_dsa_inv_freq,
    glm_nsa_dual_bank_mla_reference,
    glm_nsa_sparse_mla_reference,
    write_glm_nsa_mla_cache,
)
from hyperflare_recipes.components.image_specs import GLM54_IMAGE_SPEC, GLM54_VIDEO_SPEC
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata,
    PreparedBatch,
    RotaryBatch,
    RotaryBatchInputs,
    prepare_batch,
    rotary_positions,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.glm54 import vision as glm54_vision_mod
from hyperflare_recipes.recipes.glm54.attention import (
    PreparedGlm54Attention,
    build_mrope_axes,
    build_rotary_inv_freq,
    token_slots_from_pages,
)
from hyperflare_recipes.recipes.glm54.bootstrap import REBUILD_COMPONENTS
from hyperflare_recipes.recipes.glm54.config import ARCHITECTURE, MODEL_TYPE, Glm54Config
from hyperflare_recipes.recipes.glm54.contract import VISION as GLM54_CONTRACT_VISION, prepare as prepare_contract
from hyperflare_recipes.recipes.glm54.decoder import PreparedGlm54Decoder
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, continuation_layout
from hyperflare_recipes.recipes.glm54.recipe import (
    RECIPE as GLM54_RECIPE,
    _VISION_INPUT_BYTES,
    _VISION_SLOT_BYTES,
    _VISION_WEIGHTS_BYTES,
    _exact_state_row_bytes,
)
from hyperflare_recipes.recipes.glm54.vision import (
    GlmLoopPatchMerger,
    GlmLoopVisionConfig,
    GlmLoopVisionMLP,
    GlmLoopVisionModel,
    PreparedVision,
    VisionMetadata,
    VisionScratch,
    VisionWeights,
)
from hyperflare_recipes.recipes.glm54.vision_state import (
    FEATURES,
    PATCH_CAPACITIES,
    PreparedVisionGeneration,
    VisionInputs,
)
from hyperflare_recipes.recipes.glm54.weights import Rank0ModelWeights, select_glm54_tensor_names
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.sampling import DeviceRequestState
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.parameters import ParameterContext, VisionParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import image_settings, prepare_frontend
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

_ENV_GLM54_DIR = os.environ.get("GLM54_CHECKPOINT_DIR", "")
REAL_GLM54_DIR = Path(_ENV_GLM54_DIR) if _ENV_GLM54_DIR else Path("__unset_glm54_checkpoint__")
REAL_VISION_SHARD = REAL_GLM54_DIR / "model-00282-of-00282.safetensors"

CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")


# ---------------------------------------------------------------------------
# Independent Reference Implementations (matching Deep-Spark/vllm-iluvatar)
# ---------------------------------------------------------------------------


def _glm_loop_mrope_reference(
    x: torch.Tensor,
    positions_3d: torch.Tensor,
    *,
    rope_theta: float = 8_000_000.0,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Independent reference matching the GlmLoop HuggingFace reference implementation."""
    orig_dtype = x.dtype
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, 64, 2, dtype=torch.float32, device=x.device) / 64.0))
    # Compute 3-axis frequencies [3, rows, 32]
    safe_pos = positions_3d.clamp_min(0).to(torch.float32)  # [rows, 3]
    freqs_all = safe_pos.transpose(0, 1)[:, :, None] * inv_freq[None, None, :]  # [3, rows, 32]

    # Exact GlmLoop interleaved axis assignment
    remaining = list(mrope_section)
    chosen = []
    for pair in range(32):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        chosen.append(freqs_all[axis, :, pair])
        remaining[axis] -= 1
    freqs = torch.stack(chosen, dim=-1)  # [rows, 32]

    emb = torch.cat((freqs, freqs), dim=-1)  # [rows, 64]
    cos = (emb.cos() * float(attention_scaling)).to(orig_dtype).to(torch.float32)
    sin = (emb.sin() * float(attention_scaling)).to(orig_dtype).to(torch.float32)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    # Interleaved -> split-half reorder followed by standard rotate_half
    xf = x.to(torch.float32)
    x_split = torch.cat((xf[..., 0::2], xf[..., 1::2]), dim=-1)
    x_rot_half = torch.cat((-x_split[..., 32:], x_split[..., :32]), dim=-1)
    rotated = (x_split * cos + x_rot_half * sin).to(orig_dtype)

    # Zero out padded rows where any axis < 0
    valid = (positions_3d >= 0).all(dim=-1).view(positions_3d.shape[0], *([1] * (x.ndim - 1)))
    return torch.where(valid, rotated, torch.zeros_like(rotated))


def _minimal_glm54_config_with_vision() -> dict:
    return {
        "model_type": MODEL_TYPE,
        "architectures": [ARCHITECTURE],
        "eos_token_id": [154820, 154827, 154829],
        "image_token_id": 154854,
        "video_token_id": 154855,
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
        "vision_config": {
            "attention_bias": True,
            "attention_dropout": 0.0,
            "depth": 24,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "image_size": 448,
            "in_channels": 3,
            "intermediate_size": 4096,
            "model_type": "glm_loop_vision",
            "num_heads": 16,
            "out_hidden_size": 6144,
            "patch_size": 14,
            "projection_intermediate_size": 10240,
            "rms_norm_eps": 1e-5,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }


def _make_multimodal_positions_3d(device: torch.device | str) -> torch.Tensor:
    """Text prefix (2) + 2x3 image grid + large-offset spatial stress rows (for tail pairs 24..31) + padding."""
    return torch.tensor(
        [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            [50000, 120000, 480000],
            [50000, 390000, 90000],
            [-1, -1, -1],
        ],
        dtype=torch.int64,
        device=device,
    )


# ---------------------------------------------------------------------------
# 1. Image & Video Spec Validation
# ---------------------------------------------------------------------------


def test_glm54_image_spec_and_video_spec_graceful_fallback():
    model = _minimal_glm54_config_with_vision()
    processor = {
        "processor_class": "Glm5NextProcessor",
        "image_processor": {
            "image_processor_type": "Glm5NextImageProcessor",
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "patch_expand_factor": 1,
            "min_image_tokens": 16,
            "max_image_tokens": 8000,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "do_rescale": True,
        },
    }
    assert image_settings(processor, model, GLM54_IMAGE_SPEC) == {"glm": {}}

    # Fail closed on wrong model_type (e.g. glm5_next instead of glm_loop)
    bad_model = {**model, "model_type": "glm5_next"}
    with pytest.raises(ValueError, match="model_type"):
        image_settings(processor, bad_model, GLM54_IMAGE_SPEC)

    # On Flare v0.7.7 (no VideoInputSpec), GLM54_VIDEO_SPEC degrades cleanly to None
    from ignition.preparation import frontend as ignition_frontend

    if not hasattr(ignition_frontend, "VideoInputSpec"):
        assert GLM54_VIDEO_SPEC is None


@pytest.mark.skipif(
    not (REAL_GLM54_DIR / "processor_config.json").is_file(),
    reason="RadixArk/GLM-5.4-NVFP4 checkpoint not present on host",
)
def test_glm54_image_spec_validates_real_checkpoint():
    frontend = prepare_frontend(
        REAL_GLM54_DIR,
        eos_token_ids=[154820, 154827, 154829],
        image_spec=GLM54_IMAGE_SPEC,
        preprocessor=REAL_GLM54_DIR / "processor_config.json",
    )
    assert frontend["image"] == {"glm": {}}


# ---------------------------------------------------------------------------
# 2. Exact 32-Pair Interleaved mRoPE [8, 12, 12] (MLA + FP8 Indexer, CPU)
# ---------------------------------------------------------------------------


def test_build_glm_mrope_axis_map_exact_8_12_12():
    axes = build_glm_mrope_axis_map((8, 12, 12))
    expected = (0, 1, 2) * 8 + (1, 1, 2, 1, 1, 2, 2, 2)
    assert axes == expected
    assert len(axes) == 32
    assert axes.count(0) == 8
    assert axes.count(1) == 12
    assert axes.count(2) == 12
    # Explicitly verify tail is NOT naive alternating (1, 2, 1, 2, 1, 2, 1, 2)
    assert axes[24:] != (1, 2, 1, 2, 1, 2, 1, 2)

    t = build_glm_mrope_axes_tensor((8, 12, 12), device="cpu")
    assert t.dtype == torch.int32 and tuple(t.shape) == (32,)
    assert tuple(t.tolist()) == expected


def test_mrope_cpu_mla_and_indexer_exact_parity():
    torch.manual_seed(101)
    inv_freq = compute_glm_dsa_inv_freq(device="cpu")
    axes = build_glm_mrope_axes_tensor((8, 12, 12), device="cpu")
    pos_3d = _make_multimodal_positions_3d("cpu")
    rows = pos_3d.shape[0]

    q_rope = torch.randn((rows, 8, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16)
    k_rope = torch.randn((rows, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16)

    # 1. Text-only T=H=W: bit-exact equivalence across [rows], [rows, 1], and [rows, 3]
    pos_1d = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1], dtype=torch.int64)
    pos_2d_1 = pos_1d[:, None]
    pos_text_3d = pos_1d[:, None].expand(rows, 3).contiguous()

    q1, k1 = apply_interleaved_rope_qk(q_rope, k_rope, pos_1d, inv_freq)
    q2, k2 = apply_interleaved_rope_qk(q_rope, k_rope, pos_2d_1, inv_freq)
    q3, k3 = apply_interleaved_rope_qk(q_rope, k_rope, pos_text_3d, inv_freq, mrope_axes=axes)
    assert torch.equal(q1, q2) and torch.equal(k1, k2)
    assert torch.equal(q1, q3) and torch.equal(k1, k3)

    # 2. True 3D [T, H, W] distinct axes: bit-exact match vs independent GlmLoop reference
    q_m, k_m = apply_interleaved_rope_qk(q_rope, k_rope, pos_3d, inv_freq, mrope_axes=axes)
    q_ref = _glm_loop_mrope_reference(q_rope, pos_3d)
    k_ref = _glm_loop_mrope_reference(k_rope, pos_3d)
    assert torch.equal(q_m, q_ref)
    assert torch.equal(k_m, k_ref)
    # Padded row (-1) must be exact 0.0
    assert torch.equal(q_m[-1], torch.zeros_like(q_m[-1]))
    assert torch.equal(k_m[-1], torch.zeros_like(k_m[-1]))
    # Distinct spatial axes MUST differ from collapsed 1D temporal-only positions and from naive tail
    q_1d_t, _ = apply_interleaved_rope_qk(q_rope, k_rope, pos_3d[:, 0], inv_freq)
    assert not torch.equal(q_m[2:10], q_1d_t[2:10])
    naive_axes = torch.tensor((0, 1, 2) * 8 + (1, 2, 1, 2, 1, 2, 1, 2), dtype=torch.int32)
    q_naive, _ = apply_interleaved_rope_qk(q_rope, k_rope, pos_3d, inv_freq, mrope_axes=naive_axes)
    # Rows 8..9 exercise high-index tail pairs 24..31 where GLM (1,1,2,1,1,2,2,2) diverges from naive (1,2)*4!
    assert not torch.equal(q_m[8:10], q_naive[8:10])

    # 3. Fail closed when 3-column positions omit mrope_axes
    with pytest.raises(ValueError, match="mrope_axes"):
        apply_interleaved_rope_qk(q_rope, k_rope, pos_3d, inv_freq)

    # 4. FP8 DSA Indexer CPU parity (queries + keys)
    idx_q = torch.randn((rows, 32, 128), dtype=torch.bfloat16)
    idx_k = torch.randn((rows, 128), dtype=torch.bfloat16)
    kn_w = torch.randn((128,), dtype=torch.bfloat16)
    kn_b = torch.randn((128,), dtype=torch.bfloat16)
    slots = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1], dtype=torch.int32)

    iq_1 = rope_index_queries(idx_q, pos_1d, inv_freq)
    iq_3t = rope_index_queries(idx_q, pos_text_3d, inv_freq, mrope_axes=axes)
    assert torch.equal(iq_1, iq_3t)

    iq_m = rope_index_queries(idx_q, pos_3d, inv_freq, mrope_axes=axes)
    iq_ref = torch.cat((_glm_loop_mrope_reference(idx_q[:, :, :64], pos_3d), idx_q[:, :, 64:]), dim=-1)
    assert torch.equal(iq_m, iq_ref)

    cache1 = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    cache3 = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    k1_out = norm_rope_and_write_fp8_index_keys(idx_k, kn_w, kn_b, 1e-6, pos_1d, inv_freq, slots, cache1)
    k3_out = norm_rope_and_write_fp8_index_keys(
        idx_k, kn_w, kn_b, 1e-6, pos_text_3d, inv_freq, slots, cache3, mrope_axes=axes
    )
    assert torch.equal(k1_out, k3_out)
    assert torch.equal(cache1, cache3)

    cache_m = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    km_out = norm_rope_and_write_fp8_index_keys(
        idx_k, kn_w, kn_b, 1e-6, pos_3d, inv_freq, slots, cache_m, mrope_axes=axes
    )
    normed = F.layer_norm(idx_k.float(), (128,), kn_w.float(), kn_b.float(), eps=1e-6).to(torch.bfloat16)
    km_ref = torch.cat((_glm_loop_mrope_reference(normed[:, :64], pos_3d), normed[:, 64:]), dim=-1)
    assert torch.equal(km_out, km_ref)


# ---------------------------------------------------------------------------
# 3. GLM-5.4 Vision Tower Invariants: Unclamped SwiGLU, eps=1e-5, Real Weights
# ---------------------------------------------------------------------------


def test_glm54_vision_unclamped_swiglu_and_eps_1e5(monkeypatch):
    vcfg = GlmLoopVisionConfig.from_dict(_minimal_glm54_config_with_vision()["vision_config"])

    # 1. GlmLoopVisionMLP: verify NO +/-10.0 SwiGLU clamping
    mlp = GlmLoopVisionMLP(vcfg, bias=True).eval()
    with torch.no_grad():
        mlp.gate_proj.weight.zero_()
        mlp.gate_proj.bias.fill_(25.0)
        mlp.up_proj.weight.zero_()
        mlp.up_proj.bias.fill_(20.0)
        mlp.down_proj.weight.zero_()
        mlp.down_proj.weight[:, 0].fill_(1.0)
        mlp.down_proj.bias.zero_()
    x = torch.zeros((2, 1024), dtype=torch.float32)
    out = mlp(x)
    expected_unclamped = float(F.silu(torch.tensor(25.0)) * 20.0)  # ~500.0
    clamped_max = float(F.silu(torch.tensor(10.0)) * 10.0)        # ~100.0
    assert out[0, 0].item() > 490.0 and out[0, 0].item() > 4.0 * clamped_max
    assert torch.allclose(out[:, 0], torch.full((2,), expected_unclamped), atol=1e-3)

    # 2. GlmLoopPatchMerger: verify NO +/-10.0 SwiGLU clamping and LayerNorm(6144, eps=1e-5)
    merger = GlmLoopPatchMerger(dim=6144, context_dim=10240, eps=1e-5, bias=False).eval()
    assert merger.post_projection_norm.eps == 1e-5
    with torch.no_grad():
        merger.proj.weight.zero_()
        merger.proj.weight[0, 0] = 1.0
        merger.post_projection_norm.weight.fill_(1.0)
        merger.post_projection_norm.bias.fill_(1.0)  # makes post-norm constant 1.0 -> GELU(1.0) ~ 0.8413
        merger.gate_proj.weight.zero_()
        merger.gate_proj.weight[0, 0] = 30.0         # gate ~ 25.2 > 10.0
        merger.up_proj.weight.zero_()
        merger.up_proj.weight[0, 0] = 30.0           # up ~ 25.2 > 10.0
        merger.down_proj.weight.zero_()
        merger.down_proj.weight[0, 0] = 1.0
    m_in = torch.zeros((1, 6144), dtype=torch.float32)
    m_out = merger(m_in)
    g1 = float(F.gelu(torch.tensor(1.0)))
    exp_m = float(F.silu(torch.tensor(30.0 * g1)) * (30.0 * g1))  # ~637.0 >> 100.0
    assert m_out[0, 0].item() > 600.0
    assert abs(m_out[0, 0].item() - exp_m) < 1e-2

    # 3. PreparedVision MUST keep rms_norm_eps = 1e-5 everywhere (NO 1e-6 override!)
    with torch.device("meta"):
        module = GlmLoopVisionModel(vcfg).eval()
    for name in ("prepare_projection", "UnquantizedProjection", "PreparedVarlenAttention"):
        monkeypatch.setattr(glm54_vision_mod, name, lambda *args, **kwargs: object())
    dummy_params = {
        "patch_embed.proj.weight": torch.zeros((1024, 3, 2, 14, 14), dtype=torch.bfloat16),
        "patch_embed.proj.bias": torch.zeros((1024,), dtype=torch.bfloat16),
        "downsample.bias": torch.zeros((6144,), dtype=torch.bfloat16),
    }
    weights = VisionWeights(dummy_params, defaultdict(object), torch.zeros((6144, 4096), dtype=torch.bfloat16))
    scratch = VisionScratch.allocate(64, "cpu")
    assert scratch.merged.shape == (16, 6144) and scratch.output.shape == (16, 6144)
    PreparedVision(module, scratch, VisionMetadata.allocate(64, 1, "cpu"), weights, session=None)
    assert len(module.blocks) == 24
    assert module.post_layernorm.variance_epsilon == 1e-5
    assert module.merger.post_projection_norm.eps == 1e-5
    for block in module.blocks:
        assert block.norm1.variance_epsilon == 1e-5
        assert block.norm2.variance_epsilon == 1e-5
        assert block.attn.q_norm.variance_epsilon == 1e-5
        assert block.attn.k_norm.variance_epsilon == 1e-5


@pytest.mark.skipif(not REAL_VISION_SHARD.is_file(), reason="model-00282-of-00282.safetensors not present on host")
def test_glm54_vision_real_shard_inventory_and_downsample_equivalence():
    cfg = Glm54Config.load(REAL_GLM54_DIR, language_model_only=False)
    assert cfg.vision_enabled is True
    assert cfg.vision_config is not None
    vcfg = GlmLoopVisionConfig.from_dict(cfg.vision_config)
    with torch.device("meta"):
        vmod = GlmLoopVisionModel(vcfg)
    expected_keys = sorted("model.visual." + n for n, _ in vmod.named_parameters())

    total_bytes = 0
    vis_keys = []
    with safe_open(str(REAL_VISION_SHARD), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                vis_keys.append(k)
                t = f.get_tensor(k)
                assert t.dtype == torch.bfloat16, f"{k} expected bfloat16, got {t.dtype}"
                total_bytes += t.numel() * t.element_size()
        ds_w = f.get_tensor("model.visual.downsample.weight")
        ds_b = f.get_tensor("model.visual.downsample.bias")

    assert sorted(vis_keys) == expected_keys
    assert len(vis_keys) == 347
    assert total_bytes == _VISION_WEIGHTS_BYTES == 1_311_815_680

    # Verify Conv2d [6144, 1024, 2, 2] == Linear [6144, 4096] via permute(0, 2, 3, 1).reshape(6144, 4096)
    torch.manual_seed(9)
    hidden = torch.randn((16, 1024), dtype=torch.bfloat16)  # 4 merged tokens (4 * 2x2)
    conv_out = F.conv2d(hidden.view(-1, 2, 2, 1024).permute(0, 3, 1, 2).float(), ds_w.float(), ds_b.float(), stride=2)
    conv_out = conv_out.view(-1, 6144).to(torch.bfloat16)
    lin_w = ds_w.permute(0, 2, 3, 1).reshape(6144, 4096).contiguous()
    lin_out = F.linear(hidden.view(-1, 4096).float(), lin_w.float(), ds_b.float()).to(torch.bfloat16)
    assert torch.allclose(lin_out.float(), conv_out.float(), atol=1e-2, rtol=1e-2)
    assert (lin_out.float() - conv_out.float()).abs().max().item() < 1e-2


# ---------------------------------------------------------------------------
# 4. Contract, Parameters, HBM Accounting, Rotary Pool, and Vision Injection (CPU)
# ---------------------------------------------------------------------------


def test_glm54_parameters_vision_and_hbm_accounting():
    ctx = ParameterContext(world_size=1)
    p_default = GLM54_RECIPE.parameters
    assert p_default.vision is not None
    assert p_default.vision.separable_encoder is True
    assert p_default.vision_enabled is True
    assert p_default.vision.effective_image_concurrency(p_default.max_concurrency) == 4

    # CLI --no-vision alias disables vision identically to --language-model-only
    parser = argparse.ArgumentParser()
    p_default.add_arguments(parser, ctx)
    arities = p_default.option_arities(ctx)
    assert "--no-vision" in arities and "--language-model-only" in arities
    args = parser.parse_args(["--no-vision"])
    resolved_novis = p_default.resolve(args, None, "glm-5.4-nvfp4", ctx)
    assert resolved_novis.vision is not None
    assert resolved_novis.vision.language_model_only is True
    assert resolved_novis.vision_enabled is False

    # HBM delta: 4 image slots = 1,311,815,680 (weights) + 154,779,680 (inputs) + 4 * 100,663,296 (arena) = 1,869,248,544 B
    w_vis = p_default.adjust_weights_bytes(GLM54_RECIPE.checkpoints[0].device_bytes, ctx)
    w_novis = resolved_novis.adjust_weights_bytes(GLM54_RECIPE.checkpoints[0].device_bytes, ctx)
    assert w_vis - w_novis == _VISION_WEIGHTS_BYTES == 1_311_815_680

    c_vis = p_default.adjust_rank_costs(GLM54_RECIPE.ranks[1], ctx)
    c_novis = resolved_novis.adjust_rank_costs(GLM54_RECIPE.ranks[1], ctx)
    assert c_vis.state_row_bytes - c_novis.state_row_bytes == 256
    assert c_vis.state_row_bytes == _exact_state_row_bytes(dflash2=True, vision=True)
    assert c_novis.state_row_bytes == _exact_state_row_bytes(dflash2=True, vision=False)
    assert c_vis.graph_bytes - c_novis.graph_bytes == _VISION_INPUT_BYTES + 4 * _VISION_SLOT_BYTES
    total_inc_hbm = (w_vis - w_novis) + (c_vis.graph_bytes - c_novis.graph_bytes)
    assert total_inc_hbm == 1_869_248_544  # 1.741 GiB exact Spec Section 4.1 match!

    # Pool layout matches _exact_state_row_bytes for both vision_enabled=True and False
    cfg_vis = Glm54Config.from_dict(_minimal_glm54_config_with_vision(), language_model_only=False)
    cfg_lmo = Glm54Config.from_dict(_minimal_glm54_config_with_vision(), language_model_only=True)
    lay_vis = continuation_layout(cfg_vis, vision_enabled=True)
    lay_lmo = continuation_layout(cfg_lmo, vision_enabled=False)
    assert lay_vis.rotary_region == "rotary_offset"
    assert lay_lmo.rotary_region is None
    assert lay_vis.row_bytes == _exact_state_row_bytes(dflash2=False, vision=True)
    assert lay_lmo.row_bytes == _exact_state_row_bytes(dflash2=False, vision=False)
    assert lay_vis.row_bytes - lay_lmo.row_bytes == 256


def test_glm54_contract_image_only_video_and_text_only_and_rebuild_manifest():
    cfg_vis = Glm54Config.from_dict(_minimal_glm54_config_with_vision(), language_model_only=False)
    pool_vis = ContinuationPool.allocate(cfg_vis, slots=2, pages=2, device="cpu", vision_enabled=True)

    # Minimal buffers for contract codec_layout + history_regions
    buffers = {
        "state_pool": pool_vis.backing,
        "request_pending_token": torch.zeros((2,), dtype=torch.int64),
        "page_tables": torch.zeros((2, 2), dtype=torch.int32),
    }
    for name, tensor in pool_vis.pages.items():
        buffers[f"cache.{name}"] = tensor

    vis_fields = (*VisionInputs.allocate("cpu").buffers(), "vision_feature_slot")
    pf_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "token_ids",
        "prefill_positions",
        "query_lengths",
        "sample_enabled",
        "sampling_grammar_mask",
        "vision_token_indices",
        "vision_feature_slot",
    )
    sigs_vis = {
        "vision64": GraphSignature("vision", 1, 64, vis_fields),
        "prefill64": GraphSignature("prefill", 1, 64, pf_fields),
    }

    # 1. Image-only vision contract (3D mRoPE enabled, video tokens still rejected)
    c_img = prepare_contract(sigs_vis, buffers, pool_vis, image_slots=4, video_enabled=False)
    assert c_img["vision"] == {**GLM54_CONTRACT_VISION, "feature_slots": 4, "patch_features": 0}
    assert c_img["frontend"]["position_dimensions"] == 3
    assert c_img["frontend"]["image_preparation"] == p.GLM_IMAGE_PREPARATION
    assert c_img["frontend"]["image_layout"] == p.GLM_IMAGE_LAYOUT
    assert c_img["frontend"]["image_tokens"] == {"feature_token": 154854, "span": None}
    assert c_img["frontend"]["rejected_tokens"] == [154832, 154833, 154834, 154835, 154855]
    pf_graph = next(g for g in c_img["graphs"] if g["graph"] == "prefill64")
    pf_bufs = {inp["buffer"] for inp in pf_graph["inputs"]}
    assert {"prefill_positions", "vision_token_indices", "vision_feature_slot"} <= pf_bufs

    # 2. Image + Video contract (clears video tokens 154832, 154833, 154855 and adds video_feature_token)
    c_vid = prepare_contract(sigs_vis, buffers, pool_vis, image_slots=4, video_enabled=True)
    assert c_vid["frontend"]["image_tokens"] == {
        "feature_token": 154854,
        "video_feature_token": 154855,
        "span": None,
    }
    assert c_vid["frontend"]["rejected_tokens"] == [154834, 154835]

    # 3. Text-only contract (no vision graphs)
    sigs_txt = {"prefill64": GraphSignature("prefill", 1, 64, pf_fields)}
    c_txt = prepare_contract(sigs_txt, buffers, pool_vis, image_slots=0)
    assert c_txt["vision"]["feature_slots"] == 0 and c_txt["vision"]["patch_capacities"] == []
    assert c_txt["frontend"]["position_dimensions"] == 0
    pf_txt = next(g for g in c_txt["graphs"] if g["graph"] == "prefill64")
    pf_txt_bufs = {inp["buffer"] for inp in pf_txt["inputs"]}
    assert "prefill_positions" not in pf_txt_bufs
    assert "vision_token_indices" not in pf_txt_bufs

    # 4. REBUILD_COMPONENTS registers "vision" and declare_weights enumerates VisionWeights
    assert REBUILD_COMPONENTS["vision"] == "vision"
    vis_w = VisionWeights(
        parameters={"post_layernorm.weight": torch.ones((1024,), dtype=torch.bfloat16)},
        projections={"merger.proj": torch.zeros((6144, 6144), dtype=torch.bfloat16)},
        downsample=torch.zeros((6144, 4096), dtype=torch.bfloat16),
    )
    dummy_weights = Rank0ModelWeights(
        config=cfg_vis,
        shard=None,
        embedding=torch.zeros((4, 6144), dtype=torch.bfloat16),
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.zeros((4, 6144), dtype=torch.bfloat16),
        layers=(),
        loop_damp_gates=(
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
            (torch.zeros((1, 6144), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.bfloat16)),
        ),
        placement=None,  # type: ignore[arg-type]
        allocated_bytes=0,
        vision=vis_w,
    )
    decl = declare_weights(dummy_weights, components=REBUILD_COMPONENTS)
    view_names = {name for name, *_ in declared_views(decl)}
    assert "weights.vision.parameters['post_layernorm.weight']" in view_names
    assert "weights.vision.projections['merger.proj']" in view_names
    assert "weights.vision.downsample" in view_names

    # 5. select_glm54_tensor_names includes model.visual.* when language_model_only=False
    keys = ["lm_head.weight", "model.visual.downsample.weight", "model.language_model.layers.78.eh_proj.weight"]
    sel_vis = select_glm54_tensor_names(keys, num_physical_layers=78, language_model_only=False)
    assert "model.visual.downsample.weight" in sel_vis
    assert "model.language_model.layers.78.eh_proj.weight" not in sel_vis


def test_decoder_vision_inject_and_prepare_batch_selection():
    cfg_vis = Glm54Config.from_dict(_minimal_glm54_config_with_vision(), language_model_only=False)
    cfg_lmo = Glm54Config.from_dict(_minimal_glm54_config_with_vision(), language_model_only=True)
    pool_vis = ContinuationPool.allocate(cfg_vis, slots=4, pages=4, device="cpu", vision_enabled=True)
    pool_lmo = ContinuationPool.allocate(cfg_lmo, slots=4, pages=4, device="cpu", vision_enabled=False)

    requests = DeviceRequestState.allocate("cpu", vocab_size=cfg_vis.vocab_size, capacity=2)
    r_inputs = RotaryBatchInputs.allocate(16, 4, "cpu", capacity=2)
    b_inputs = BatchInputs.allocate(16, 4, "cpu", capacity=2)
    meta_pf = Metadata.allocate(16, 1, 4, "cpu")
    meta_dec = Metadata.allocate(2, 2, 4, "cpu")

    # rotary_offset_region drives prepare_batch selection (RotaryBatch vs PreparedBatch)
    from hyperflare_recipes.components.paged_batch import rotary_offset_region

    assert rotary_offset_region(pool_vis) is not None
    assert rotary_offset_region(pool_vis).shape == (4, 1)
    assert rotary_offset_region(pool_vis).dtype == torch.int64
    assert rotary_offset_region(pool_lmo) is None

    # Verify VisionState.validate_prefill & VisionState.inject inside PreparedGlm54Decoder.__call__
    v_prefill = PrefillVisionInputs.allocate(16, "cpu")
    v_state = VisionState(r_inputs, v_prefill, requests, image_token=154854, features=64, hidden=6144, image_slots=2)
    r_inputs.row_slot_ids[0] = 0
    r_inputs.row_generations[0] = 7
    v_state.generation[0] = 7
    v_state.count[0] = 4
    v_prefill.vision_feature_slot[0] = 1
    v_prefill.vision_token_indices[:8] = torch.tensor([-1, -1, 0, 1, 2, 3, -1, -1], dtype=torch.int32)
    # Seed distinct visual features in arena slot 1
    for feat_i in range(4):
        v_state.arena[1, feat_i].fill_(10.0 + feat_i)

    toks = torch.tensor([42, 43, 154854, 154854, 154854, 154854, 44, 45] + [0] * 8, dtype=torch.int64)
    lens = torch.tensor([8], dtype=torch.int32)
    assert bool(v_state.validate_prefill(toks, lens).item()) is True
    # Wrong token ID at visual position must fail validation!
    bad_toks = toks.clone()
    bad_toks[2] = 99
    assert bool(v_state.validate_prefill(bad_toks, lens).item()) is False

    # Exercise PreparedGlm54Decoder.__call__ injection right after embed_tokens
    seen_hidden = {}

    class _CaptureFirstLayer:
        is_later_cycle = False
        loop_idx = None

        def __call__(self, residual, positions, token_slots, page_table, visible_lengths, **kw):
            seen_hidden["val"] = residual.clone()
            sel = (torch.zeros((residual.shape[0], 1), dtype=torch.int32), torch.ones((residual.shape[0],), dtype=torch.int32))
            return residual, sel, None

    dec = object.__new__(PreparedGlm54Decoder)
    dec.layout = SimpleNamespace(
        region_boundaries=(1,),
        region_index_before_slot=lambda s: None,
        slot_anchor_slot=lambda s: 0,
    )
    dec.weights = SimpleNamespace(config=SimpleNamespace(vocab_size=cfg_vis.vocab_size, draft=None))
    dec.loop_damp_gates = ()
    dec.damp_eps = 1e-6
    dec.tap_82_post_damp = False
    dec.cycle0_anchor_set = frozenset()
    dec.pool = pool_vis
    dec.mode = "prefill"
    dec.vision = v_state
    dec.sample = False
    dec.eps = 1e-5
    dec.norm_w = torch.ones((6144,), dtype=torch.bfloat16)
    dec.feedback = None
    dec.scoring_fn = None
    dec.context_capture = None
    dec.embedding = lambda *, token_ids, num_rows: torch.full((token_ids.shape[0], 6144), 1.0, dtype=torch.bfloat16)
    dec.layers = (_CaptureFirstLayer(),)

    meta_run = SimpleNamespace(
        token_ids=toks[:8],
        positions=torch.arange(8, dtype=torch.int64),
        token_page_table=torch.zeros((8, 2), dtype=torch.int32),
        live_counts=torch.tensor([8, 1], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([8], dtype=torch.int32),
        sample_indices=torch.tensor([7], dtype=torch.int64),
    )
    dec(meta_run)
    h = seen_hidden["val"]
    assert torch.equal(h[0], torch.full((6144,), 1.0, dtype=torch.bfloat16))
    assert torch.equal(h[1], torch.full((6144,), 1.0, dtype=torch.bfloat16))
    for i in range(4):
        assert torch.equal(h[2 + i], torch.full((6144,), 10.0 + i, dtype=torch.bfloat16))
    assert torch.equal(h[6], torch.full((6144,), 1.0, dtype=torch.bfloat16))
    assert torch.equal(h[7], torch.full((6144,), 1.0, dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# 5. CUDA Parity: 3D mRoPE MLA + FP8 Indexer Kernels
# ---------------------------------------------------------------------------


@CUDA_ONLY
def test_mrope_cuda_mla_and_fp8_indexer_parity():
    torch.manual_seed(202)
    device = torch.device("cuda")
    inv_freq = compute_glm_dsa_inv_freq(device=device)
    axes = build_glm_mrope_axes_tensor((8, 12, 12), device=device)
    pos_3d = _make_multimodal_positions_3d(device)
    rows = pos_3d.shape[0]

    q_rope = torch.randn((rows, GLM_NSA_HEADS, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)
    k_rope = torch.randn((rows, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)

    # Text-only T=H=W: bit-exact across 1D [rows], 2D [rows, 1], and 3D [rows, 3] on CUDA!
    pos_1d = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1], dtype=torch.int64, device=device)
    q1, k1 = apply_interleaved_rope_qk(q_rope, k_rope, pos_1d, inv_freq)
    q2, k2 = apply_interleaved_rope_qk(q_rope, k_rope, pos_1d[:, None], inv_freq)
    q3, k3 = apply_interleaved_rope_qk(q_rope, k_rope, pos_1d[:, None].expand(rows, 3).contiguous(), inv_freq, mrope_axes=axes)
    assert torch.equal(q1, q2) and torch.equal(k1, k2)
    assert torch.equal(q1, q3) and torch.equal(k1, k3)

    # True 3D [T, H, W] distinct axes on CUDA vs independent GlmLoop reference
    q_cuda, k_cuda = apply_interleaved_rope_qk(q_rope, k_rope, pos_3d, inv_freq, mrope_axes=axes)
    q_ref = _glm_loop_mrope_reference(q_rope.cpu(), pos_3d.cpu())
    k_ref = _glm_loop_mrope_reference(k_rope.cpu(), pos_3d.cpu())
    q_err = (q_cuda.cpu().float() - q_ref.float()).abs().max().item()
    k_err = (k_cuda.cpu().float() - k_ref.float()).abs().max().item()
    assert q_err <= 2e-2, f"MLA Q mRoPE max err {q_err}"
    assert k_err <= 2e-2, f"MLA K mRoPE max err {k_err}"
    assert torch.equal(q_cuda[-1], torch.zeros_like(q_cuda[-1]))
    assert torch.equal(k_cuda[-1], torch.zeros_like(k_cuda[-1]))

    # FP8 Indexer queries + keys Triton kernels with 3D mRoPE on CUDA
    idx_q = torch.randn((rows, 32, 128), dtype=torch.bfloat16, device=device)
    idx_k = torch.randn((rows, 128), dtype=torch.bfloat16, device=device)
    kn_w = torch.randn((128,), dtype=torch.bfloat16, device=device)
    kn_b = torch.randn((128,), dtype=torch.bfloat16, device=device)
    slots = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1], dtype=torch.int32, device=device)

    iq_1 = rope_index_queries(idx_q, pos_1d, inv_freq)
    iq_3t = rope_index_queries(idx_q, pos_1d[:, None].expand(rows, 3).contiguous(), inv_freq, mrope_axes=axes)
    assert torch.equal(iq_1, iq_3t)

    iq_cuda = rope_index_queries(idx_q, pos_3d, inv_freq, mrope_axes=axes)
    iq_ref = torch.cat((_glm_loop_mrope_reference(idx_q[:, :, :64].cpu(), pos_3d.cpu()), idx_q[:, :, 64:].cpu()), dim=-1)
    iq_err = (iq_cuda.cpu().float() - iq_ref.float()).abs().max().item()
    assert iq_err <= 2e-2, f"Indexer Q mRoPE max err {iq_err}"
    assert torch.equal(iq_cuda[:, :, 64:], idx_q[:, :, 64:])

    cache_1 = torch.zeros((2, 64 * 132), dtype=torch.uint8, device=device)
    cache_3t = torch.zeros((2, 64 * 132), dtype=torch.uint8, device=device)
    out_1 = torch.empty_like(idx_k)
    out_3t = torch.empty_like(idx_k)
    norm_rope_and_write_fp8_index_keys(idx_k, kn_w, kn_b, 1e-6, pos_1d, inv_freq, slots, cache_1, out=out_1)
    norm_rope_and_write_fp8_index_keys(
        idx_k, kn_w, kn_b, 1e-6, pos_1d[:, None].expand(rows, 3).contiguous(), inv_freq, slots, cache_3t, out=out_3t, mrope_axes=axes
    )
    assert torch.equal(out_1, out_3t)
    assert torch.equal(cache_1, cache_3t)

    cache_m = torch.zeros((2, 64 * 132), dtype=torch.uint8, device=device)
    out_m = torch.empty_like(idx_k)
    norm_rope_and_write_fp8_index_keys(idx_k, kn_w, kn_b, 1e-6, pos_3d, inv_freq, slots, cache_m, out=out_m, mrope_axes=axes)
    normed_cpu = F.layer_norm(idx_k.cpu().float(), (128,), kn_w.cpu().float(), kn_b.cpu().float(), eps=1e-6).to(torch.bfloat16)
    km_ref = torch.cat((_glm_loop_mrope_reference(normed_cpu[:, :64], pos_3d.cpu()), normed_cpu[:, 64:]), dim=-1)
    km_err = (out_m.cpu().float() - km_ref.float()).abs().max().item()
    assert km_err <= 3e-2, f"Indexer K mRoPE max err {km_err}"


# ---------------------------------------------------------------------------
# 6. CUDA Parity: PreparedVision vs GlmLoopVisionModel on REAL Checkpoint Shard
# ---------------------------------------------------------------------------


@CUDA_ONLY
@pytest.mark.skipif(not REAL_VISION_SHARD.is_file(), reason="model-00282-of-00282.safetensors not present on host")
def test_glm54_prepared_vision_cuda_parity_real_weights():
    device = torch.device("cuda")
    cfg = Glm54Config.load(REAL_GLM54_DIR, language_model_only=False)
    vcfg = GlmLoopVisionConfig.from_dict(cfg.vision_config)

    # Load all 347 real BF16 vision tensors from model-00282-of-00282.safetensors
    state_dict: dict[str, torch.Tensor] = {}
    with safe_open(str(REAL_VISION_SHARD), framework="pt", device=str(device)) as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                state_dict[k] = f.get_tensor(k)
    assert len(state_dict) == 347

    # Pure PyTorch GlmLoopVisionModel reference (unclamped SwiGLU, rms_norm_eps=1e-5)
    ref_model = GlmLoopVisionModel(vcfg).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    missing, unexpected = ref_model.load_state_dict(
        {k.removeprefix("model.visual."): v for k, v in state_dict.items()}, strict=True
    )
    assert not missing and not unexpected

    # PreparedVision (capacity 256 -> 64 merged output features of dim 6144)
    capacity = 256
    live_patches = 64  # 8x8 patch grid -> 4x4 = 16 merged visual tokens
    with torch.device("meta"):
        prep_mod = GlmLoopVisionModel(vcfg).eval().requires_grad_(False)
    vis_weights = VisionWeights.from_state_dict(prep_mod, state_dict, device=device)
    vis_scratch = VisionScratch.allocate(capacity, device)
    vis_meta_prep = VisionMetadata.allocate(capacity, 1, device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-vision-parity-test",
        workload_schema="glm54-vision-parity",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        encoder = PreparedVision(
            prep_mod,
            vis_scratch,
            vis_meta_prep,
            vis_weights,
            session=session,
            name="vision256",
            projection_workspace=arena,
            attention_workspace=arena,
        )
        encoder.functional(session=session)
        assert encoder.scratch is None and encoder.metadata is None
        session.tune(show_progress=False)
    del vis_scratch  # Prove encoder works with VisionScratch freed!

    # Build realistic 8x8 patch grid (merge-block ordered) + padded tail
    torch.manual_seed(303)
    pixels = torch.zeros((capacity, 1176), dtype=torch.bfloat16, device=device)
    pixels[:live_patches] = torch.randn((live_patches, 1176), dtype=torch.bfloat16, device=device) * 0.5
    coords = []
    for by in range(4):
        for bx in range(4):
            for dy in range(2):
                for dx in range(2):
                    coords.append([by * 2 + dy, bx * 2 + dx])
    pos_ids = torch.zeros((capacity, 2), dtype=torch.int64, device=device)
    pos_ids[:live_patches] = torch.tensor(coords, dtype=torch.int64, device=device)
    cu = torch.tensor([0, live_patches], dtype=torch.int32, device=device)
    num_p = torch.tensor([live_patches], dtype=torch.int32, device=device)

    with torch.no_grad():
        got = encoder(pixels, VisionMetadata(pos_ids, cu, num_p))
        ref_live = ref_model(pixels[:live_patches], pos_ids[:live_patches], cu)

    assert got.shape == (capacity // 4, 6144) and got.dtype == torch.bfloat16
    assert torch.isfinite(got).all()
    # Padded output features [16:64] must be exact 0.0
    assert torch.equal(got[live_patches // 4 :], torch.zeros_like(got[live_patches // 4 :]))

    # Compare against both BF16 and FP32 PyTorch references: across 24 BF16 ViT blocks + merger,
    # PyTorch BF16 vs FP32 itself has cos~0.9979 / rel_l2~0.067, and PreparedVision tracks FP32 even closer.
    ref_fp32 = GlmLoopVisionModel(vcfg).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    ref_fp32.load_state_dict(
        {k.removeprefix("model.visual."): v.float() for k, v in state_dict.items()}, strict=True
    )
    with torch.no_grad():
        ref_live_fp32 = ref_fp32(pixels[:live_patches].float(), pos_ids[:live_patches], cu)
    got_live_f = got[: live_patches // 4].float()
    diff = (got_live_f - ref_live.float()).abs()
    diff_fp32 = (got_live_f - ref_live_fp32).abs()
    cos_sim = F.cosine_similarity(got_live_f.reshape(-1), ref_live.float().reshape(-1), dim=0).item()
    rel_l2 = (diff.norm() / ref_live.float().norm().clamp_min(1e-6)).item()
    cos_fp32 = F.cosine_similarity(got_live_f.reshape(-1), ref_live_fp32.reshape(-1), dim=0).item()
    rel_l2_fp32 = (diff_fp32.norm() / ref_live_fp32.norm().clamp_min(1e-6)).item()
    cos_bf16_fp32 = F.cosine_similarity(ref_live.float().reshape(-1), ref_live_fp32.reshape(-1), dim=0).item()
    print(
        f"VISION_PARITY bf16(cos={cos_sim:.6f}, rel_l2={rel_l2:.6f}, max_abs={diff.max().item():.6f}) "
        f"fp32(cos={cos_fp32:.6f}, rel_l2={rel_l2_fp32:.6f}, max_abs={diff_fp32.max().item():.6f}) "
        f"ref_bf16_vs_fp32(cos={cos_bf16_fp32:.6f})"
    )
    assert cos_sim > 0.998, f"PreparedVision vs GlmLoopVisionModel cosine={cos_sim:.6f}, rel_l2={rel_l2:.6f}"
    assert rel_l2 < 0.05, f"PreparedVision vs GlmLoopVisionModel rel_l2={rel_l2:.6f}, max_abs={diff.max().item():.4f}"
    assert cos_fp32 >= cos_bf16_fp32 - 0.001, (
        f"PreparedVision vs FP32 cosine={cos_fp32:.6f} regressed below PyTorch BF16 cosine={cos_bf16_fp32:.6f}"
    )

    # Verify PreparedVisionGeneration publishes exact output into VisionState.arena with error=0
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=2)
    requests.status[0] = 1
    requests.generation[0] = 11
    r_inputs = RotaryBatchInputs.allocate(64, 4, device, capacity=2)
    v_inputs = VisionInputs.allocate(device)
    v_prefill = PrefillVisionInputs.allocate(64, device)
    v_state = VisionState(r_inputs, v_prefill, requests, image_token=154854, features=FEATURES, hidden=6144, image_slots=2)
    completion = CompletionOutputs.allocate((2, 2, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)

    v_inputs.vision_pixel_values[:live_patches].copy_(pixels[:live_patches].float())
    v_inputs.vision_position_ids[:live_patches].copy_(pos_ids[:live_patches])
    v_inputs.vision_cu_seqlens.copy_(cu)
    v_inputs.vision_num_patches.copy_(num_p)
    v_inputs.vision_slot.fill_(0)
    v_inputs.vision_generation.fill_(11)
    v_inputs.vision_feature_offset.fill_(0)
    v_prefill.vision_feature_slot.fill_(1)

    gen = PreparedVisionGeneration(encoder, v_inputs, v_state, completion, frame, sequence)
    pub_out, errors = gen.forward()
    assert int(errors.item()) == 0
    assert int(v_state.count[0].item()) == live_patches // 4
    assert int(v_state.generation[0].item()) == 11
    assert torch.equal(v_state.arena[1, : live_patches // 4], pub_out[: live_patches // 4])


# ---------------------------------------------------------------------------
# 7. CUDA End-to-End: RotaryBatch + commit_rotary + Cycle-1 SWA Bank B + DFlash2
# ---------------------------------------------------------------------------


@CUDA_ONLY
def test_rotary_batch_commit_rotary_cycle1_swa_and_dflash2_cuda():
    torch.manual_seed(404)
    device = torch.device("cuda")
    cfg = Glm54Config.from_dict(_minimal_glm54_config_with_vision(), language_model_only=False)
    # Build tiny DFlash2 config (1 layer) to verify Sm103PreparedContext with 3D rotary_positions
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from hyperflare_recipes.components.sm103_dflash2 import Sm103PreparedContext

    df_dict = {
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
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 1048576,
            "model_type": "qwen3",
            "num_attention_heads": 96,
            "num_hidden_layers": 1,
            "num_key_value_heads": 12,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 8_000_000.0, "rope_type": "default"},
            "sliding_window": 2048,
            "tie_word_embeddings": False,
            "use_sliding_window": True,
            "vocab_size": 154880,
        },
    }
    from hyperflare_recipes.recipes.glm54.dflash import GLM54_DFLASH2_EXPECTED

    df_expected = dict(GLM54_DFLASH2_EXPECTED, num_hidden_layers=1)
    df_cfg = DFlash2Config.from_dict(
        df_dict,
        target_hidden=6144,
        target_vocabulary=154880,
        target_layers=106,
        expected=df_expected,
    )
    pool = ContinuationPool.allocate(cfg, slots=4, pages=8, device=device, draft_config=df_cfg, vision_enabled=True)
    assert pool.rotary_offset is not None

    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=2)
    requests.status[0] = 1
    requests.generation[0] = 5
    requests.consumed_tokens[0] = 0
    requests.pending_token[0] = -1

    blocks = 4
    r_inputs = RotaryBatchInputs.allocate(16, blocks, device, capacity=2)
    r_inputs.request_state_rows[0] = 1
    r_inputs.row_slot_ids[0] = 0
    r_inputs.row_generations[0] = 5
    r_inputs.live_rows[0] = 1
    r_inputs.page_tables[0] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)

    # Multimodal prompt of 8 tokens: 2 text + 4 image (2x2) + 2 text -> max_3d = 5 -> rope_delta = (5+1) - 8 = -2!
    prompt_3d = torch.tensor(
        [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 3, 2],
            [2, 3, 3],
            [4, 4, 4],
            [5, 5, 5],
        ],
        dtype=torch.int64,
        device=device,
    )
    r_inputs.token_ids[:8] = torch.tensor([10, 11, 154854, 154854, 154854, 154854, 12, 13], dtype=torch.int64, device=device)
    r_inputs.prefill_positions[:8].copy_(prompt_3d)
    r_inputs.query_lengths[0] = 8
    r_inputs.sample_enabled[0] = 1

    meta_pf = Metadata.allocate(16, 1, blocks, device)
    meta_dec = Metadata.allocate(2, 2, blocks, device)
    batch_pf = prepare_batch(r_inputs, requests, meta_pf, mode="prefill", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=64)
    batch_dec = prepare_batch(r_inputs, requests, meta_dec, mode="decode", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=64)
    assert isinstance(batch_pf, RotaryBatch) and isinstance(batch_dec, RotaryBatch)

    totals = torch.zeros((1, max(8, 2 * requests.capacity)), dtype=torch.bfloat16, device=device)
    totals[0, requests.capacity] = 1
    present = torch.tensor([True, False], dtype=torch.bool, device=device)
    m_pf = batch_pf.begin(totals, present=present)
    assert m_pf.positions[:8].tolist() == list(range(8))
    assert (m_pf.positions[8:] == -1).all()
    rp_pf = rotary_positions(m_pf)
    assert rp_pf.shape == (16, 3)
    assert torch.equal(rp_pf[:8], prompt_3d)
    assert (rp_pf[8:] == -1).all()

    # Exercise Cycle-0 (slot 26, phys 26, full indexer) + Cycle-1 (slot 54, phys 26, Dual-Bank SWA) with 3D mRoPE!
    inv_freq = build_rotary_inv_freq(cfg, device)
    mrope_axes = build_mrope_axes(cfg, device)
    H = cfg.hidden_size
    w_phys = {
        "q_a_proj": torch.randn((2048, H), dtype=torch.bfloat16, device=device) * 0.02,
        "q_a_layernorm.weight": torch.ones((2048,), dtype=torch.bfloat16, device=device),
        "q_b_proj": torch.randn((64 * 256, 2048), dtype=torch.bfloat16, device=device) * 0.02,
        "kv_a_proj_with_mqa": torch.randn((576, H), dtype=torch.bfloat16, device=device) * 0.02,
        "kv_a_layernorm.weight": torch.ones((512,), dtype=torch.bfloat16, device=device),
        "kv_b_absorb": torch.randn((64, 192, 512), dtype=torch.bfloat16, device=device) * 0.02,
        "kv_b_expand": torch.randn((64, 256, 512), dtype=torch.bfloat16, device=device) * 0.02,
        "o_proj": torch.randn((H, 64 * 256), dtype=torch.bfloat16, device=device) * 0.02,
        "indexer.wq_b": torch.randn((32 * 128, 2048), dtype=torch.bfloat16, device=device) * 0.02,
        "indexer.wk": torch.randn((128, H), dtype=torch.bfloat16, device=device) * 0.02,
        "indexer.weights_proj": torch.randn((32, H), dtype=torch.bfloat16, device=device) * 0.02,
        "indexer.k_norm.weight": torch.ones((128,), dtype=torch.bfloat16, device=device),
        "indexer.k_norm.bias": torch.zeros((128,), dtype=torch.bfloat16, device=device),
    }

    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-mrope-swa-test",
        workload_schema="glm54-mrope-swa",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        src_pf = torch.empty((16, H), dtype=torch.bfloat16, device=device)
        src_dec = torch.empty((2, H), dtype=torch.bfloat16, device=device)
        attn_c0_pf = PreparedGlm54Attention(
            26, 26, w_phys, src_pf, pool, m_pf.token_page_table, inv_freq,
            config=cfg, mode="prefill", is_full_indexer=True, is_later_cycle=False,
            metadata=m_pf, mrope_axes=mrope_axes, session=session, name="c0.pf", workspace=arena,
        )
        attn_c1_pf = PreparedGlm54Attention(
            54, 26, w_phys, src_pf, pool, m_pf.token_page_table, inv_freq,
            config=cfg, mode="prefill", is_full_indexer=False, is_later_cycle=True, loop_idx=0,
            metadata=m_pf, mrope_axes=mrope_axes, session=session, name="c1.pf", workspace=arena,
        )
        attn_c0_dec = PreparedGlm54Attention(
            26, 26, w_phys, src_dec, pool, meta_dec.token_page_table, inv_freq,
            config=cfg, mode="decode", is_full_indexer=True, is_later_cycle=False,
            metadata=meta_dec, mrope_axes=mrope_axes, session=session, name="c0.dec", workspace=arena,
        )
        attn_c1_dec = PreparedGlm54Attention(
            54, 26, w_phys, src_dec, pool, meta_dec.token_page_table, inv_freq,
            config=cfg, mode="decode", is_full_indexer=False, is_later_cycle=True, loop_idx=0,
            metadata=meta_dec, mrope_axes=mrope_axes, session=session, name="c1.dec", workspace=arena,
        )
        session.tune(show_progress=False)

    # Run Prefill Cycle-0 + Cycle-1 with 3D rotary_positions
    h_pf = torch.randn((16, H), dtype=torch.bfloat16, device=device) * 0.2
    slots_pf = token_slots_from_pages(m_pf.positions, m_pf.token_page_table)
    vis_pf = torch.where(m_pf.positions >= 0, m_pf.positions + 1, 0).to(torch.int32)
    pf_end = torch.tensor([8], dtype=torch.int64, device=device)

    out_c0_pf, sel_pf, _ = attn_c0_pf(h_pf, m_pf.positions, slots_pf, m_pf.token_page_table, vis_pf, metadata=m_pf, prefill_end=pf_end)
    out_c1_pf, _, _ = attn_c1_pf(h_pf, m_pf.positions, slots_pf, m_pf.token_page_table, vis_pf, metadata=m_pf, shared_selection=sel_pf, prefill_end=pf_end)
    assert torch.isfinite(out_c0_pf[:8]).all() and torch.isfinite(out_c1_pf[:8]).all()

    # Verify Cycle-1 SWA ring slot 0..7 received 3D-mRoPE-rotated k_rope (bytes 528:656), NOT 1D-rotated!
    kv_a_ref = (h_pf[:8].float() @ w_phys["kv_a_proj_with_mqa"].float().t()).to(torch.bfloat16)
    _, expected_k_rope_3d = apply_interleaved_rope_qk(
        torch.zeros((8, 1, 64), dtype=torch.bfloat16, device=device),
        kv_a_ref[:, 512:],
        prompt_3d,
        inv_freq,
        mrope_axes=mrope_axes,
    )
    stored_swa_krope = pool.swa_latent_layer(0)[1, :8, 528:656].view(torch.bfloat16).reshape(8, 64)
    assert (stored_swa_krope.float() - expected_k_rope_3d.float()).abs().max().item() <= 2e-2

    # Verify DFlash2 temporal-axis slicing during prefill: Sm103PreparedContext uses rotary_positions[:, 0]
    from hyperflare_recipes.components.head_norm_rope import rotary_cos_sin

    cs_3d = rotary_cos_sin(rp_pf[:8], inv_freq, torch.bfloat16)
    cs_t_only = rotary_cos_sin(prompt_3d[:, 0], inv_freq, torch.bfloat16)
    assert torch.equal(cs_3d[0], cs_t_only[0]) and torch.equal(cs_3d[1], cs_t_only[1])

    # Commit rotary offset on prefill finish -> exact delta = (5 + 1) - 8 = -2!
    batch_pf.finish(m_pf)
    assert int(pool.rotary_offset[1, 0].item()) == -2
    assert int(requests.consumed_tokens[0].item()) == 8

    # Decode step at logical position 8 -> rotary_positions = [[8 + (-2)]] = [[6]] (shape [2, 1])!
    requests.pending_token[0] = 99
    r_inputs.query_lengths[0] = 1
    m_dec = batch_dec.begin(totals, present=present)
    assert int(m_dec.positions[0].item()) == 8 and int(m_dec.positions[1].item()) == -1
    rp_dec = rotary_positions(m_dec)
    assert rp_dec.shape == (2, 1)
    assert int(rp_dec[0, 0].item()) == 6 and int(rp_dec[1, 0].item()) == -1

    # Run Decode Cycle-0 + Cycle-1 with shifted [2, 1] rotary_positions + 1D SWA ring at slot 8
    h_dec = torch.randn((2, H), dtype=torch.bfloat16, device=device) * 0.2
    slots_dec = token_slots_from_pages(m_dec.positions, m_dec.token_page_table)
    vis_dec = torch.where(m_dec.positions >= 0, m_dec.positions + 1, 0).to(torch.int32)
    out_c0_dec, sel_dec, _ = attn_c0_dec(h_dec, m_dec.positions, slots_dec, m_dec.token_page_table, vis_dec, metadata=m_dec)
    out_c1_dec, _, _ = attn_c1_dec(h_dec, m_dec.positions, slots_dec, m_dec.token_page_table, vis_dec, metadata=m_dec, shared_selection=sel_dec)
    assert torch.isfinite(out_c0_dec[:1]).all() and torch.isfinite(out_c1_dec[:1]).all()

    # Confirm decode token landed in SWA ring slot 8 (1D logical position 8) rotated at shifted rotary pos 6!
    kv_a_d = (h_dec[:1].float() @ w_phys["kv_a_proj_with_mqa"].float().t()).to(torch.bfloat16)
    _, expected_kr_dec = apply_interleaved_rope_qk(
        torch.zeros((1, 1, 64), dtype=torch.bfloat16, device=device),
        kv_a_d[:, 512:],
        torch.tensor([6], dtype=torch.int64, device=device),
        inv_freq,
    )
    stored_dec_krope = pool.swa_latent_layer(0)[1, 8, 528:656].view(torch.bfloat16).reshape(1, 64)
    assert (stored_dec_krope.float() - expected_kr_dec.float()).abs().max().item() <= 2e-2


def test_glm54_config_rejects_mismatched_vision_out_hidden_size():
    """Verify Glm54Config fails closed with ValueError (not NameError) on vision geometry mismatch."""
    cfg_path = REAL_GLM54_DIR / "config.json"
    if not cfg_path.is_file():
        pytest.skip("GLM-5.4 checkpoint not present")
    raw = json.loads(cfg_path.read_text())
    raw["vision_config"] = {**raw["vision_config"], "out_hidden_size": 4096}
    with pytest.raises(ValueError, match="out_hidden_size"):
        Glm54Config.from_dict(raw, language_model_only=False)
    # Text-only mode bypasses vision_config geometry check cleanly
    text_only = Glm54Config.from_dict(raw, language_model_only=True)
    assert text_only.language_model_only is True


def test_glm54_vision_real_shard_cpu_forward_and_eps_1e5_sensitivity():
    """Load all 347 real GLM-5.4 vision tensors on CPU, verify downsample GEMM parity and eps=1e-5 sensitivity."""
    shard_path = REAL_GLM54_DIR / "model-00282-of-00282.safetensors"
    cfg_path = REAL_GLM54_DIR / "config.json"
    if not shard_path.is_file() or not cfg_path.is_file():
        pytest.skip("GLM-5.4 vision shard not present")

    from safetensors.torch import load_file

    cfg_json = json.loads(cfg_path.read_text())
    vcfg = GlmLoopVisionConfig.from_dict(cfg_json["vision_config"])
    sd = load_file(str(shard_path), device="cpu")
    vis_sd = {k.removeprefix("model.visual."): v for k, v in sd.items() if k.startswith("model.visual.")}
    assert len(vis_sd) == 347

    mod = GlmLoopVisionModel(vcfg).to(dtype=torch.bfloat16).eval()
    missing, unexpected = mod.load_state_dict(vis_sd, strict=True)
    assert not missing and not unexpected

    torch.manual_seed(7)
    pixels = torch.randn((16, 1176), dtype=torch.bfloat16)
    pos_ids = torch.tensor(
        [
            [0, 0], [0, 1], [1, 0], [1, 1],
            [0, 2], [0, 3], [1, 2], [1, 3],
            [2, 0], [2, 1], [3, 0], [3, 1],
            [2, 2], [2, 3], [3, 2], [3, 3],
        ],
        dtype=torch.int64,
    )
    cu = torch.tensor([0, 16], dtype=torch.int32)
    with torch.no_grad():
        out_ref = mod(pixels, pos_ids, cu)
        vw = VisionWeights.from_state_dict(mod, sd, prefix="model.visual.", device="cpu")
        h = mod.patch_embed(pixels)
        rope = mod.rotary_pos_emb(h, pos_ids)
        for blk in mod.blocks:
            h = blk(h, cu_seqlens=cu, position_embeddings=rope)
        h_ln = mod.post_layernorm(h)
        down_gemm = F.linear(h_ln.view(-1, 4096), vw.downsample, vw.parameters["downsample.bias"])
        out_gemm = mod.merger(down_gemm)
        for norm in (mod.post_layernorm, *(n for blk in mod.blocks for n in (blk.norm1, blk.norm2))):
            norm.variance_epsilon = 1e-6
        out_1e6 = mod(pixels, pos_ids, cu)

    assert out_ref.shape == (4, 6144)
    assert out_ref.dtype == torch.bfloat16
    assert torch.isfinite(out_ref).all()
    assert torch.equal(out_ref, out_gemm)
    assert float((out_ref.float() - out_1e6.float()).abs().max()) > 1e-2
