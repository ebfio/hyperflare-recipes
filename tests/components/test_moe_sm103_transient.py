# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify persistent=False NVFP4 expert preparation avoids leaking CoreStorage allocations."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch

from hyperflare_recipes.components import moe_sm103


def _install_fake_flashinfer(monkeypatch):
    fp4_mod = ModuleType("flashinfer.fp4_quantization")
    fp4_mod.block_scale_interleave = lambda x: x.clone()

    fused_mod = ModuleType("flashinfer.fused_moe.core")
    fused_mod._maybe_get_cached_w3_w1_permute_indices = (
        lambda cache, t, tile, **kw: torch.arange(t.shape[0], dtype=torch.long)
    )
    fused_mod.get_w2_permute_indices_with_cache = (
        lambda cache, t, tile, **kw: torch.arange(t.shape[0], dtype=torch.long)
    )

    cute_mod = ModuleType("flashinfer.cute_dsl.utils")
    cute_mod.convert_sf_to_mma_layout = lambda t, **kw: t.clone()

    for name, mod in (
        ("flashinfer", ModuleType("flashinfer")),
        ("flashinfer.fp4_quantization", fp4_mod),
        ("flashinfer.fused_moe", ModuleType("flashinfer.fused_moe")),
        ("flashinfer.fused_moe.core", fused_mod),
        ("flashinfer.cute_dsl", ModuleType("flashinfer.cute_dsl")),
        ("flashinfer.cute_dsl.utils", cute_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def test_prepare_trtllm_nvfp4_experts_transient_skips_persistent_alloc(monkeypatch):
    _install_fake_flashinfer(monkeypatch)
    persistent_calls = []

    def _track_empty(shape, *, dtype, device):
        persistent_calls.append(("empty", tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    def _track_zeros(shape, *, dtype, device):
        persistent_calls.append(("zeros", tuple(shape), dtype))
        return torch.zeros(shape, dtype=dtype, device=device)

    monkeypatch.setattr(moe_sm103, "persistent_empty", _track_empty)
    monkeypatch.setattr(moe_sm103, "persistent_zeros", _track_zeros)

    experts, hidden, inter = 2, 128, 128
    w13 = torch.zeros((experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    s13 = torch.zeros((experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn)
    w2 = torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8)
    s2 = torch.zeros((experts, hidden, inter // 16), dtype=torch.float8_e4m3fn)
    scales = (
        torch.ones(experts, dtype=torch.float32),
        torch.ones(experts, dtype=torch.float32),
        torch.ones(experts, dtype=torch.float32),
        torch.ones(experts, dtype=torch.float32),
    )

    res_transient = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13.clone(), s13, w2.clone(), s2, scales, swiglu_limit=7.0, persistent=False
    )
    assert persistent_calls == []

    res_persistent = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13.clone(), s13, w2.clone(), s2, scales, swiglu_limit=7.0, persistent=True
    )
    assert len(persistent_calls) >= 7
    assert torch.equal(res_transient.w13_scale.view(torch.uint8), res_persistent.w13_scale.view(torch.uint8))
    assert torch.equal(res_transient.output1_scale, res_persistent.output1_scale)
    assert torch.equal(res_transient.clamp_limit, res_persistent.clamp_limit)


def test_prepare_cute_w4a16_experts_transient_skips_persistent_alloc(monkeypatch):
    _install_fake_flashinfer(monkeypatch)
    persistent_calls = []

    def _track_empty(shape, *, dtype, device):
        persistent_calls.append(tuple(shape))
        return torch.empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(moe_sm103, "persistent_empty", _track_empty)

    experts, hidden, inter = 2, 128, 128
    w13 = torch.zeros((experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    s13 = torch.zeros((experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn)
    w2 = torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8)
    s2 = torch.zeros((experts, hidden, inter // 16), dtype=torch.float8_e4m3fn)
    g13 = torch.ones(experts, dtype=torch.float32)
    g2 = torch.ones(experts, dtype=torch.float32)

    moe_sm103.prepare_cute_w4a16_experts(w13.clone(), s13, w2.clone(), s2, g13, g2, persistent=False)
    assert persistent_calls == []
