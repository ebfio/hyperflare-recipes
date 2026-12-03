# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for SM103 dense projection dispatch and seam extension compile guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import linear, sm103_inkling2_seams_kernel, sm103_projection


def test_unquantized_dense_projection_calls_dense_out_directly(monkeypatch):
    calls = []

    def _forbid_bf16_out(*_args, **_kwargs):
        raise AssertionError("UnquantizedProjection dense path must call dense_out, not bf16_out")

    def _record_dense_out(src, rhs, out, handle):
        calls.append((src, rhs, out, handle))
        out.copy_(src @ rhs.T)

    monkeypatch.setattr(sm103_projection, "bf16_out", _forbid_bf16_out)
    monkeypatch.setattr(sm103_projection, "dense_out", _record_dense_out)

    source = torch.randn((2, 4), dtype=torch.bfloat16)
    weight = torch.randn((3, 4), dtype=torch.bfloat16)
    alt_weight = torch.randn((3, 4), dtype=torch.bfloat16)
    bound_output = torch.empty((2, 3), dtype=torch.bfloat16)

    proj = object.__new__(linear.UnquantizedProjection)
    proj.dense = True
    proj.weight = weight
    proj.bias = None
    proj.output = bound_output
    proj.plan = SimpleNamespace(handle=42)

    # Bound output path
    result = proj(source)
    assert result is bound_output
    assert torch.allclose(result, source @ weight.T)
    assert calls == [(source, weight, bound_output, 42)]

    # Explicit weight override path
    calls.clear()
    explicit_output = torch.empty((2, 3), dtype=torch.bfloat16)
    result = proj(source, explicit_output, weight=alt_weight)
    assert result is explicit_output
    assert torch.allclose(result, source @ alt_weight.T)
    assert calls == [(source, alt_weight, explicit_output, 42)]

    # Functional output allocation path
    calls.clear()
    proj.output = None
    proj.output_layout = (tuple(bound_output.shape), bound_output.stride(), bound_output.dtype)
    result = proj(source)
    assert result.shape == (2, 3) and result.dtype == torch.bfloat16
    assert torch.allclose(result, source @ weight.T)
    assert len(calls) == 1 and calls[0][3] == 42


def test_unquantized_dense_projection_traces_under_fullgraph_compile(monkeypatch):
    def _forbid_bf16_out(*_args, **_kwargs):
        raise AssertionError("bf16_out must not be invoked during compiled dense projection")

    def _traceable_dense_out(src, rhs, out, _handle):
        out.copy_(src @ rhs.T)

    monkeypatch.setattr(sm103_projection, "bf16_out", _forbid_bf16_out)
    monkeypatch.setattr(sm103_projection, "dense_out", _traceable_dense_out)

    source = torch.randn((2, 4), dtype=torch.bfloat16)
    weight = torch.randn((3, 4), dtype=torch.bfloat16)

    proj = object.__new__(linear.UnquantizedProjection)
    proj.dense = True
    proj.weight = weight
    proj.bias = None
    proj.output = None
    proj.output_layout = ((2, 3), (3, 1), torch.bfloat16)
    proj.plan = SimpleNamespace(handle=99)

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_dense(x):
        return proj(x)

    assert torch.allclose(compiled_dense(source), source @ weight.T)


def test_sm103_seams_loaded_if_ready_skips_during_fullgraph_compile(monkeypatch):
    sentinel = object()
    x = torch.tensor([1, 2], dtype=torch.int32)

    # Case 1: Even when the extension is already loaded eagerly, compilation must return None
    # so callers stay on the traceable PyTorch/Flare path rather than calling raw pybind11 ops.
    monkeypatch.setattr(sm103_inkling2_seams_kernel, "_LOADED_MODULE", sentinel)
    assert sm103_inkling2_seams_kernel.loaded_if_ready(x.device) is sentinel

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_preloaded(t):
        return t + 1 if sm103_inkling2_seams_kernel.loaded_if_ready(t.device) is None else t

    assert torch.equal(compiled_preloaded(x), x + 1)

    # Case 2: When unloaded on an SM103 CUDA device, compilation must return None before
    # reaching initialize(). Dynamo probes torch.cuda.is_current_stream_capturing() at
    # the start of every trace, so it is answered rather than forbidden here.
    monkeypatch.setattr(sm103_inkling2_seams_kernel, "_LOADED_MODULE", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(sm103_inkling2_seams_kernel, "is_sm103", lambda _dev: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        sm103_inkling2_seams_kernel,
        "initialize",
        lambda *args, **kwargs: pytest.fail("initialize() must not be called while compiling"),
    )

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_unloaded_default_device(t):
        return t + 2 if sm103_inkling2_seams_kernel.loaded_if_ready() is None else t

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_unloaded_cuda_device(t):
        return t + 3 if sm103_inkling2_seams_kernel.loaded_if_ready(torch.device("cuda", 0)) is None else t

    assert torch.equal(compiled_unloaded_default_device(x), x + 2)
    assert torch.equal(compiled_unloaded_cuda_device(x), x + 3)

    # Eager non-CUDA device returns None cleanly without triggering CUDA checks.
    assert sm103_inkling2_seams_kernel.loaded_if_ready(torch.device("cpu")) is None
