# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral CPU unit tests for DeepSeek V4.1 single-GPU SM103 steering sidecars."""

from __future__ import annotations

import copy
import hashlib
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace

import pytest
import torch
from hyperflare_recipes.components.expert_placement import ExpertPlacement
from hyperflare_recipes.components.megamoe import MegaMoeGeometry
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
from hyperflare_recipes.recipes.deepseek41 import contract as ds_contract
from hyperflare_recipes.recipes.deepseek41 import reference_experts as ref_experts_mod
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.reference_experts import ReferenceExperts
from hyperflare_recipes.recipes.deepseek41.reference_metadata import (
    ReferenceDecodeMetadata,
    ReferencePrefillMetadata,
    resolve_token_steering_scale,
)
from hyperflare_recipes.recipes.deepseek41.reference_model import (
    ReferenceModel,
    _SteeredAttentionForward,
    declare_reference_weights,
    extract_steered_shared_experts,
)
from hyperflare_recipes.recipes.deepseek41.reference_speculation import (
    ReferenceSpeculation,
)
from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar,
    steer_attention,
    steer_shared_expert,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declared_views
from safetensors.torch import save_file
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


def _write_sidecar(path: Path, *, hidden_size: int = 128, layers: tuple[int, ...] = (1, 2)) -> Path:
    gen = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        direction = torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
        direction = (direction / direction.norm()).to(torch.bfloat16)
        gain = (1.0 + 0.1 * torch.randn((hidden_size,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(0.35 + 0.1 * layer, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = direction
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _install_fake_deepinfer_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeInputMetadataV4VL:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    meta_utils = ModuleType("deepinfer.model_executor.model_metadata_utils")
    meta_utils.derive_compress_ratios = lambda cfg: (cfg.dense_ratios, cfg.sparse_ratios)
    input_meta = ModuleType("deepinfer.model_executor.input_metadata")
    input_meta.InputMetadataV4VL = _FakeInputMetadataV4VL
    model_exec = ModuleType("deepinfer.model_executor")
    deepinfer_pkg = ModuleType("deepinfer")

    for name, mod in (
        ("deepinfer", deepinfer_pkg),
        ("deepinfer.model_executor", model_exec),
        ("deepinfer.model_executor.model_metadata_utils", meta_utils),
        ("deepinfer.model_executor.input_metadata", input_meta),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


class _PicklableAttn(nn.Module):
    def __init__(self, hidden_size: int, bias: float):
        super().__init__()
        self.register_buffer("offset", torch.full((hidden_size,), bias, dtype=torch.bfloat16))

    def forward(self, hidden_states, kv_cache, input_metadata, hidden_states_bf16=None, runtime=None):
        del kv_cache, input_metadata, hidden_states_bf16, runtime
        return (hidden_states.float() + self.offset.float()).to(torch.bfloat16)


class _PicklablePreWrappedForward:
    def __init__(self, attn: _PicklableAttn, multiplier: float):
        self.attn = attn
        self.multiplier = multiplier

    def __call__(self, hidden_states, kv_cache, input_metadata, hidden_states_bf16=None, runtime=None):
        del kv_cache, input_metadata, hidden_states_bf16, runtime
        return (hidden_states.float() * self.multiplier + self.attn.offset.float()).to(torch.bfloat16)


class _PicklableLayer(nn.Module):
    def __init__(self, hidden_size: int, bias: float):
        super().__init__()
        self.self_attn = _PicklableAttn(hidden_size, bias)


class _PicklableRefModel(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_PicklableLayer(hidden_size, 0.1 * (i + 1)) for i in range(num_layers)])
        self.draft = None
        self.lm_head = nn.Linear(hidden_size, 16, bias=False)
        self.experts = SimpleNamespace(weights={f"layers.{i}.ffn": () for i in range(num_layers)})
        self.steering = None


class _FakeMegaMoeOp:
    def __init__(self, geometry: MegaMoeGeometry, rows: int, routed_out: torch.Tensor, *, host_tier=None, indirection=False):
        self.workspace = SimpleNamespace(geometry=geometry, buffer=torch.empty(0, dtype=torch.int8))
        self.plan = SimpleNamespace(
            query=SimpleNamespace(rows=rows, host_shared_first=True, indirection=indirection),
            handle=7,
        )
        self.matrices = [torch.empty(0)]
        self.host_tier = host_tier
        self.control = torch.zeros(1, dtype=torch.int32)
        self.live_slot_map = torch.zeros(1, dtype=torch.int32)
        self.layer_epoch = torch.zeros(1, dtype=torch.int32)
        self._routed_out = routed_out
        self._x = torch.empty((rows, geometry.hidden), dtype=torch.float8_e4m3fn)
        self._sf = torch.empty((rows, geometry.hidden // 128), dtype=torch.int32)
        self._ids = torch.zeros((rows, geometry.top_k), dtype=torch.int32)
        self._probs = torch.zeros((rows, geometry.top_k), dtype=torch.float32)
        self._shared_sf = (
            torch.empty((rows, geometry.hidden // 128), dtype=torch.int32) if geometry.shared_experts else None
        )
        self.encoded_calls: list[dict] = []

    def encoded_inputs(self):
        return self._x, self._sf, self._ids, self._probs, self._shared_sf, (64 if self._shared_sf is not None else 1)

    def encoded(self, source, inputs=None, *, staged=None, layer_entered=False):
        self.encoded_calls.append({"shape": tuple(source.shape), "staged": staged, "layer_entered": layer_entered})
        return self._routed_out.clone()


def _make_reference_experts(
    *,
    rows: int = 4,
    hidden: int = 128,
    intermediate: int = 128,
    shared_experts: int = 0,
    routed_out: torch.Tensor | None = None,
    clamp: float | None = 7.0,
    shared_gate_up_proj=None,
    shared_down_proj=None,
    steering=None,
    host_tier=None,
    indirection: bool = False,
) -> tuple[ReferenceExperts, _FakeMegaMoeOp]:
    geom = MegaMoeGeometry(4, max(rows, 16), 2, hidden, intermediate, shared_experts)
    if routed_out is None:
        routed_out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    op = _FakeMegaMoeOp(geom, rows, routed_out, host_tier=host_tier, indirection=indirection)
    experts = ReferenceExperts(
        {rows: op},
        weight=torch.zeros((4, hidden), dtype=torch.bfloat16),
        bias=torch.zeros((4,), dtype=torch.float32),
        image_bias=None,
        placement=torch.arange(4, dtype=torch.int32).reshape(4, 1),
        scaling=1.0,
        scoring_func="sqrtsoftplus",
        clamp=clamp,
        shared_gate_up_proj=shared_gate_up_proj,
        shared_down_proj=shared_down_proj,
        steering=steering,
    )
    return experts, op


def test_sm103_parameters_and_preparation_config_admit_steering_sidecar(tmp_path: Path) -> None:
    sidecar = _write_sidecar(tmp_path / "sm103.safetensors")
    sm103_gpu = SimpleNamespace(capability=(10, 3), total_bytes=256 << 30, free_bytes=250 << 30, index=0)
    ctx = ParameterContext(gpus=(sm103_gpu,), world_size=1, checkpoint=None, root=None)

    params = DeepSeek41Parameters(steering_sidecar=str(sidecar))
    params.validate(ctx)

    manifest_entries = {
        key: (scope, value) for key, scope, value in params.manifest_parameters(ctx)
    }
    expected_sha = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert manifest_entries["deepseek41.steering_sidecar_sha256"] == (
        ParameterScope.TARGET_WEIGHT,
        expected_sha,
    )

    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(steering_sidecar=str(tmp_path / "missing.safetensors")).validate(ctx)

    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    placements = tuple((f"layers.{i}.ffn", target) for i in range(40)) + tuple(
        (f"mtp.{i}.ffn", draft) for i in range(3)
    )
    sm103_cfg = SM103Config(placements)
    cfg = ds_bootstrap.PreparationConfig(
        devices=(0,),
        kernel_cache=tmp_path,
        sm103=sm103_cfg,
        parameters=replace(
            DeepSeek41Parameters(),
            row_shard_prefill=False,
            expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None),
            steering_sidecar=str(sidecar),
        ),
    )
    assert cfg.steering_sidecar == str(sidecar)


def test_resolve_token_steering_scale_and_reference_metadata_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_deepinfer_metadata(monkeypatch)

    cfg = SimpleNamespace(window_size=(8,), dense_ratios=(1,), sparse_ratios=(2,))
    geometry = SimpleNamespace(window_tokens=11, verification_width=4, page_tokens=16)

    # 1. Decode metadata propagates source.steering_scale verbatim (and None when unsteered).
    decode_builder = ReferenceDecodeMetadata(cfg, geometry)
    decode_meta = Metadata.allocate(4, 2, 4, torch.device("cpu"), max_query_tokens=2, steering=True)
    decode_meta.set(
        torch.tensor([3, 7], dtype=torch.int64),
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int64),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.tensor([[10, 11], [20, 0]], dtype=torch.int64),
        torch.tensor([2], dtype=torch.int32),
        steering_scales=torch.tensor([0.25, 0.75], dtype=torch.float32),
    )
    dec_out = decode_builder(decode_meta)
    assert dec_out.steering_scale is decode_meta.steering_scale
    assert torch.equal(
        resolve_token_steering_scale(dec_out),
        torch.tensor([[0.25], [0.25], [0.75], [0.0]], dtype=torch.float32),
    )

    unsteered_decode = Metadata.allocate(4, 2, 4, torch.device("cpu"), max_query_tokens=2, steering=False)
    assert decode_builder(unsteered_decode).steering_scale is None
    assert resolve_token_steering_scale(decode_builder(unsteered_decode)) is None

    # 2. Prefill metadata propagates steering_scale and builds compacted YOCO consumer suffix scale.
    prefill_builder = ReferencePrefillMetadata(cfg, geometry, yoco_keep_tokens=16)
    tokens = 32
    per_token_scales = torch.linspace(0.05, 1.0, tokens, dtype=torch.float32).unsqueeze(1)

    for length in (28, 10, 0):
        prefill_source = Metadata.allocate(tokens, 1, 4, torch.device("cpu"), steering=True)
        prefill_source.starts.fill_(0)
        prefill_source.lengths.fill_(length)
        prefill_source.state_rows.fill_(1)
        prefill_source.page_table.fill_(0)
        positions = torch.arange(tokens, dtype=torch.int64)
        prefill_source.positions.copy_(torch.where(positions < length, positions, -1))
        prefill_source.token_ids.copy_(torch.where(positions < length, positions + 1, 0))
        prefill_source.steering_scale.copy_(torch.where((positions < length)[:, None], per_token_scales, 0.0))

        prefill_out = prefill_builder(prefill_source)
        assert prefill_out.steering_scale is prefill_source.steering_scale
        # Encoder layers see total_q == 32 -> resolve selects full steering_scale.
        assert resolve_token_steering_scale(prefill_out) is prefill_source.steering_scale

        # YOCO consumer layers receive shallow copy with total_q == keep (16).
        consumer_meta = copy.copy(prefill_out)
        consumer_meta.total_q = 16
        consumer_scale = resolve_token_steering_scale(consumer_meta)
        assert consumer_scale is not None
        assert consumer_scale.shape == (16, 1)
        assert consumer_scale.dtype == torch.float32
        kept = min(length, 16)
        clip_prefix = max(0, length - kept)
        expected = torch.zeros((16, 1), dtype=torch.float32)
        if kept > 0:
            expected[:kept] = prefill_source.steering_scale[clip_prefix : clip_prefix + kept]
        assert torch.equal(consumer_scale, expected)

    # Unsteered prefill omits consumer steering scale.
    unsteered_prefill = Metadata.allocate(tokens, 1, 4, torch.device("cpu"), steering=False)
    unsteered_prefill.lengths.fill_(20)
    unsteered_prefill.page_table.fill_(0)
    unsteered_out = prefill_builder(unsteered_prefill)
    assert unsteered_out.steering_scale is None
    assert not hasattr(unsteered_out, "_yoco_consumer_steering_scale")


def test_steered_attention_forward_bind_steering_pickle_and_weight_declaration(tmp_path: Path) -> None:
    hidden = 128
    sidecar_path = _write_sidecar(tmp_path / "attn_steer.safetensors", hidden_size=hidden, layers=(1, 2))
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=3)

    model = _PicklableRefModel(hidden, num_layers=3)
    # Simulate bind_sm103_decode_optimizations wrapping layer 2's attn.forward before bind_steering.
    layer2_attn = model.model.layers[2].self_attn
    layer2_attn.forward = _PicklablePreWrappedForward(layer2_attn, multiplier=1.5)

    # Unsteered weight declaration omits the steering component.
    unsteered_decl = declare_reference_weights(model)
    assert not any("steering" in path for path, *_ in declared_views(unsteered_decl))

    ReferenceModel.bind_steering(model, steering)
    assert model.steering is steering
    assert not isinstance(model.model.layers[0].self_attn.__dict__.get("forward"), _SteeredAttentionForward)
    assert isinstance(model.model.layers[1].self_attn.forward, _SteeredAttentionForward)
    assert isinstance(model.model.layers[2].self_attn.forward, _SteeredAttentionForward)

    # Double-binding and out-of-range layer indices fail closed.
    with pytest.raises(ValueError, match="already bound"):
        ReferenceModel.bind_steering(model, steering)
    bad_steering = SteeringSidecar(layers={5: steering.layers[1]}, sha256=steering.sha256)
    with pytest.raises(ValueError, match="out of range"):
        ReferenceModel.bind_steering(_PicklableRefModel(hidden, num_layers=3), bad_steering)

    # Verify numerical steering, bit-exact scale==0 preservation (including -0.0), and fail-closed scale==None.
    gen = torch.Generator().manual_seed(99)
    x = torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16)
    x[0, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    scales = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)
    meta = SimpleNamespace(is_prompt=False, total_q=4, steering_scale=scales)
    zero_meta = SimpleNamespace(is_prompt=False, total_q=4, steering_scale=torch.zeros((4, 1), dtype=torch.float32))
    none_meta = SimpleNamespace(is_prompt=False, total_q=4, steering_scale=None)

    raw_l0 = _PicklableAttn.forward(model.model.layers[0].self_attn, x, None, meta)
    raw_l1 = _PicklableAttn.forward(model.model.layers[1].self_attn, x, None, meta)
    raw_l2 = _PicklablePreWrappedForward(layer2_attn, multiplier=1.5)(x, None, meta)

    assert torch.equal(model.model.layers[0].self_attn(x, None, meta).view(torch.uint16), raw_l0.view(torch.uint16))

    out_l1 = model.model.layers[1].self_attn(x, None, meta)
    exp_l1 = steer_attention(raw_l1, steering.layers[1], scales)
    assert torch.equal(out_l1.view(torch.uint16), exp_l1.view(torch.uint16))
    assert torch.equal(
        model.model.layers[1].self_attn(x, None, zero_meta).view(torch.uint16),
        raw_l1.view(torch.uint16),
    )

    out_l2 = model.model.layers[2].self_attn(x, None, input_metadata=meta)
    exp_l2 = steer_attention(raw_l2, steering.layers[2], scales)
    assert torch.equal(out_l2.view(torch.uint16), exp_l2.view(torch.uint16))
    assert not torch.equal(out_l2[2].view(torch.uint16), raw_l2[2].view(torch.uint16))

    with pytest.raises(ValueError, match="requires per-token scale"):
        model.model.layers[1].self_attn(x, None, none_meta)

    # Pickle round-trip must succeed without recursion for both plain and pre-wrapped layers,
    # and SteeringSidecar must remain immutable (MappingProxyType) after unpickling.
    unpickled = pickle.loads(pickle.dumps(model))
    assert isinstance(unpickled.steering.layers, MappingProxyType)
    assert unpickled.steering.sha256 == steering.sha256
    assert torch.equal(unpickled.model.layers[1].self_attn(x, None, meta).view(torch.uint16), exp_l1.view(torch.uint16))
    assert torch.equal(unpickled.model.layers[2].self_attn(x, None, meta).view(torch.uint16), exp_l2.view(torch.uint16))

    # Declared weights include all steering tensors (alpha_tensor, direction, attention_gain_delta).
    steered_decl = declare_reference_weights(model)
    steering_views = {
        path: tensor for path, _, tensor, _, _ in declared_views(steered_decl) if path.startswith("weights.steering.")
    }
    assert len(steering_views) == 6
    for layer_idx in (1, 2):
        for field in ("alpha_tensor", "direction", "attention_gain_delta"):
            key = f"weights.steering.layers[{layer_idx}].{field}"
            assert steering_views[key] is getattr(steering.layers[layer_idx], field)


def test_reference_experts_unfused_shared_steering_and_mhc_seam_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 128
    rows = 4
    sidecar_path = _write_sidecar(tmp_path / "mlp_steer.safetensors", hidden_size=hidden, layers=(1,))
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=4)
    layer_steering = steering.layers[1]

    gen = torch.Generator().manual_seed(123)
    routed_fixed = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    x_bf16 = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    shared_gate_up = nn.Linear(hidden, 2 * hidden, bias=False, dtype=torch.bfloat16)
    shared_down = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        shared_gate_up.weight.normal_(std=0.05, generator=gen)
        shared_down.weight.normal_(std=0.05, generator=gen)

    def fake_shared_swiglu(x: torch.Tensor, clamp: float):
        gate, up = x.float().chunk(2, dim=-1)
        act = (torch.nn.functional.silu(gate.clamp(-clamp, clamp)) * up.clamp(-clamp, clamp)).to(torch.bfloat16)
        return act, torch.ones((x.shape[0], 1), dtype=torch.int32)

    class _TupleInputLinear(nn.Module):
        def __init__(self, inner: nn.Linear):
            super().__init__()
            self.inner = inner

        def forward(self, inp):
            x_in = inp[0] if isinstance(inp, tuple) else inp
            return self.inner(x_in)

    monkeypatch.setattr(ref_experts_mod, "_gate", lambda *args, **kwargs: None)
    monkeypatch.setattr(ref_experts_mod, "_shared_swiglu_cast_fp8", fake_shared_swiglu)

    # Constructor fail-closed invariants.
    with pytest.raises(ValueError, match="both gate_up and down"):
        _make_reference_experts(shared_gate_up_proj=shared_gate_up, shared_down_proj=None)
    with pytest.raises(ValueError, match="finite positive swiglu clamp"):
        _make_reference_experts(
            shared_gate_up_proj=shared_gate_up, shared_down_proj=_TupleInputLinear(shared_down), clamp=0.0
        )
    with pytest.raises(ValueError, match="requires unfused shared-expert projections"):
        _make_reference_experts(steering=layer_steering)
    with pytest.raises(ValueError, match="shared_experts=0"):
        _make_reference_experts(
            shared_experts=1,
            shared_gate_up_proj=shared_gate_up,
            shared_down_proj=_TupleInputLinear(shared_down),
            steering=layer_steering,
        )

    experts, _ = _make_reference_experts(
        rows=rows,
        hidden=hidden,
        shared_experts=0,
        routed_out=routed_fixed,
        clamp=7.0,
        shared_gate_up_proj=shared_gate_up,
        shared_down_proj=_TupleInputLinear(shared_down),
        steering=layer_steering,
    )

    scales = torch.tensor([[0.0], [0.4], [1.0], [0.0]], dtype=torch.float32)
    meta = SimpleNamespace(
        is_prompt=False,
        total_q=rows,
        valid_token_mask=torch.ones((rows,), dtype=torch.bool),
        images_seq_mask=None,
        steering_scale=scales,
    )
    zero_meta = SimpleNamespace(
        is_prompt=False,
        total_q=rows,
        valid_token_mask=torch.ones((rows,), dtype=torch.bool),
        images_seq_mask=None,
        steering_scale=torch.zeros((rows, 1), dtype=torch.float32),
    )

    raw_shared = shared_down(fake_shared_swiglu(shared_gate_up(x_bf16), 7.0)[0])
    expected_steered = routed_fixed + steer_shared_expert(raw_shared, layer_steering, scales)
    expected_zero = routed_fixed + raw_shared

    actual_steered = experts(None, x_bf16, meta)
    assert torch.equal(actual_steered.view(torch.uint16), expected_steered.view(torch.uint16))
    # Verify routed_out itself was never steered (diff vs unsteered equals shared_out delta only).
    actual_zero = experts(None, x_bf16, zero_meta)
    assert torch.equal(actual_zero.view(torch.uint16), expected_zero.view(torch.uint16))
    assert torch.equal(actual_steered[0].view(torch.uint16), expected_zero[0].view(torch.uint16))
    assert not torch.equal(actual_steered[2].view(torch.uint16), expected_zero[2].view(torch.uint16))

    # Missing steering_scale fails closed.
    none_meta = SimpleNamespace(
        is_prompt=False,
        total_q=rows,
        valid_token_mask=torch.ones((rows,), dtype=torch.bool),
        images_seq_mask=None,
        steering_scale=None,
    )
    with pytest.raises(ValueError, match="requires per-token scale"):
        experts(None, x_bf16, none_meta)

    # Verify decouple=True path (SM103 dynamic mover + aux stream + SM103 router) ALSO runs shared expert + steering.
    decoupled_experts, decoupled_op = _make_reference_experts(
        rows=rows,
        hidden=hidden,
        shared_experts=0,
        routed_out=routed_fixed,
        clamp=7.0,
        shared_gate_up_proj=shared_gate_up,
        shared_down_proj=_TupleInputLinear(shared_down),
        steering=layer_steering,
        host_tier=SimpleNamespace(predictor_binding=SimpleNamespace(queue_header=torch.zeros(1, dtype=torch.int32))),
        indirection=True,
    )
    decoupled_experts.bind_sm103_aux_stream(42)
    decoupled_experts._sm103_router_handles = {rows: 1}
    decoupled_experts._sm103_router_part_buf = torch.zeros(1)

    events: list[str] = []
    import hyperflare_recipes.components.megamoe as megamoe_mod

    monkeypatch.setattr(megamoe_mod, "_layer_enter_snapshot_op", lambda *a, **kw: events.append("snapshot"))
    monkeypatch.setattr(megamoe_mod, "_predict_only_op", lambda *a, **kw: events.append("predict"))
    monkeypatch.setattr(decoupled_experts, "_run_gate", lambda *a, **kw: events.append("gate"))

    decoupled_out = decoupled_experts(None, x_bf16, meta)
    assert events == ["snapshot", "gate", "predict"]
    assert decoupled_op.encoded_calls[-1]["layer_entered"] is True
    assert torch.equal(decoupled_out.view(torch.uint16), expected_steered.view(torch.uint16))

    # Verify fused_norm_cast_kwargs dummy_shared_sf behavior with and without mHC seam overlap.
    kw_no_overlap = experts.fused_norm_cast_kwargs(rows)
    assert "extra_sf_out" in kw_no_overlap
    assert kw_no_overlap["extra_sf_out"].shape == (rows, hidden // 128)
    assert kw_no_overlap["extra_sf_out"].dtype == torch.int32
    assert kw_no_overlap["extra_sf_block_m"] == 128

    experts._mhc_seam_overlap_rows = frozenset({rows})
    kw_with_overlap = experts.fused_norm_cast_kwargs(rows)
    assert "extra_sf_out" not in kw_with_overlap
    assert "extra_sf_block_m" not in kw_with_overlap


def test_shared_swiglu_cast_fp8_fake_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide exact-contract fakes when deepinfer / tile_kernels are absent on CPU test hosts.
    if "tile_kernels.quant.common" not in sys.modules:
        linear_mod = ModuleType("deepinfer.model_executor.layers.linear")
        linear_mod.get_fp8_casting_granularity = lambda: 32
        common_mod = ModuleType("tile_kernels.quant.common")

        def _get_cast_output_config(fmt, group, **kwargs):
            return SimpleNamespace(fmt=fmt, group=group, **kwargs)

        def _alloc_scaling_factors(out_shape, cfg, device):
            rows, cols = out_shape
            aligned_m = ((rows * 4 + 15) // 16) * 16 // 4
            return torch.empty_strided((rows, cols // 128), (1, aligned_m), dtype=torch.int32, device=device)

        common_mod.get_cast_output_config = _get_cast_output_config
        common_mod.alloc_scaling_factors = _alloc_scaling_factors
        common_mod.cast_epilogue = lambda sf, cfg: sf

        for name, mod in (
            ("deepinfer", ModuleType("deepinfer")),
            ("deepinfer.model_executor", ModuleType("deepinfer.model_executor")),
            ("deepinfer.model_executor.layers", ModuleType("deepinfer.model_executor.layers")),
            ("deepinfer.model_executor.layers.linear", linear_mod),
            ("tile_kernels", ModuleType("tile_kernels")),
            ("tile_kernels.quant", ModuleType("tile_kernels.quant")),
            ("tile_kernels.quant.common", common_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    with FakeTensorMode():
        for rows in (1, 16, 144, 256):
            fake_in = torch.empty((rows, 4608), dtype=torch.bfloat16)
            out_fp8, out_sf = torch.ops.flare.shared_swiglu_cast_fp8(fake_in, 7.0)
            assert out_fp8.shape == (rows, 2304)
            assert out_fp8.dtype == torch.float8_e4m3fn
            assert out_sf.shape == (rows, 2304 // 128)
            assert out_sf.dtype == torch.int32
            assert out_sf.stride(0) == 1


def test_reference_speculation_passes_steering_scales_to_metadata_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hyperflare_recipes.recipes.deepseek41.reference_speculation as ref_spec_mod

    sampler_mod = ModuleType("deepinfer.model_executor.layers.sampler_utils")
    sampler_mod.get_logits = lambda hidden, weight, vocab: torch.zeros((hidden.shape[0], vocab), dtype=torch.float32)
    for name, mod in (
        ("deepinfer", ModuleType("deepinfer")),
        ("deepinfer.model_executor", ModuleType("deepinfer.model_executor")),
        ("deepinfer.model_executor.layers", ModuleType("deepinfer.model_executor.layers")),
        ("deepinfer.model_executor.layers.sampler_utils", sampler_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    rows, vocab, hidden = 2, 16, 8
    captured_pack_calls: list[torch.Tensor | None] = []
    orig_pack = Metadata.pack

    def _spy_pack(*args, **kwargs):
        captured_pack_calls.append(kwargs.get("steering_scales"))
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(ref_spec_mod.Metadata, "pack", classmethod(lambda cls, *a, **kw: _spy_pack(*a, **kw)))
    monkeypatch.setattr(ref_spec_mod, "save_hidden", lambda *a, **kw: None)

    class _FakeHistory:
        def __call__(self, packed):
            return SimpleNamespace(ngrams=None)

        def commit(self, *args, **kwargs):
            return None

    class _FakeTargetModel:
        def __init__(self, observed: list[torch.Tensor | None], target_tokens: int):
            self.cfg = SimpleNamespace(vocab_size=vocab)
            self.lm_head = SimpleNamespace(weight=None)
            self.draft = SimpleNamespace(
                window_size=4,
                forward_drafts=lambda tokens, md, caches, block_size: torch.zeros(
                    (rows * block_size, hidden), dtype=torch.bfloat16
                ),
                post_norm=lambda h: h,
            )
            self._observed = observed
            self._target_tokens = target_tokens

        def __call__(self, caches, md):
            self._observed.append(md.steering_scale)
            return SimpleNamespace(hidden_states=torch.zeros((self._target_tokens, hidden), dtype=torch.bfloat16))

    for width in (1, 2):
        depth = width - 1
        for has_steering in (True, False):
            captured_pack_calls.clear()
            inputs = BatchInputs.allocate(rows, 2, torch.device("cpu"), capacity=4, steering=has_steering)
            if has_steering:
                inputs.steering_scales.copy_(torch.tensor([0.25, 0.75, 0.0, 0.0], dtype=torch.float32))
            inputs.live_rows.fill_(rows)
            inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1], dtype=torch.int32))
            inputs.query_lengths[:rows].fill_(width)

            first = Metadata.allocate(rows, rows, 2, torch.device("cpu"), steering=has_steering)
            first.set(
                torch.tensor([2, 2], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 2], dtype=torch.int64),
                torch.zeros((rows, 2), dtype=torch.int32),
                torch.tensor([[3], [5]], dtype=torch.int64),
                torch.tensor([rows], dtype=torch.int32),
                steering_scales=inputs.steering_scales if has_steering else None,
            )
            observed_scales: list[torch.Tensor | None] = []

            def _markov_run(base_logits, prior, drafts, probabilities, valid, seed, offset, tile_masses=None):
                drafts.fill_(7)
                probabilities.fill_(1.0 / vocab)
                valid.fill_(True)

            spec = object.__new__(ReferenceSpeculation)
            spec.rows = rows
            spec.width = width
            spec.target_tokens = rows * width
            spec.prefix_limits = None
            spec.allocator = None
            spec.transaction = SimpleNamespace(begin=lambda offered: None, commit=lambda *a: None) if depth else None
            spec.target_head_proj = None
            spec.draft_head_proj = None
            spec.markov_proposals = SimpleNamespace(run=_markov_run) if depth else None
            spec.use_vocab_block_sampling = False
            spec.use_tile_masses = False
            spec.vocab_blocks = 1
            spec.proposal_generation = torch.zeros(4, dtype=torch.int64)
            spec.proposal_offset = torch.zeros(4, dtype=torch.int64)
            spec.pool = SimpleNamespace(
                reserved_region=lambda name: torch.zeros((4, hidden)),
                geometry=SimpleNamespace(window_tokens=64),
            )
            spec.caches = None
            spec.batch = SimpleNamespace(
                inputs=inputs,
                requests=SimpleNamespace(
                    capacity=4,
                    vocab_size=vocab,
                    generation=torch.zeros(4, dtype=torch.int64),
                    seed=torch.zeros(4, dtype=torch.int64),
                ),
                _has_steering=has_steering,
                validate=lambda: (None, None),
                begin=lambda v, present=None, _first=first: _first,
            )
            spec.history = _FakeHistory()
            spec.metadata = lambda packed, ngram_token_ids=None: SimpleNamespace(
                steering_scale=packed.steering_scale,
                build_dflash_input=lambda *a, **kw: None,
            )
            spec.model = _FakeTargetModel(observed_scales, rows * width)
            spec.target = SimpleNamespace(
                layout={"probabilities": ((rows, width, vocab), torch.float32), "valid": ((rows, width), torch.bool)},
                run=lambda scratch, logits, candidates=None: None,
            )
            spec.verification = SimpleNamespace(
                scratch_layout=lambda *a, **kw: {},
                run=lambda *a, **kw: torch.ones((rows,), dtype=torch.int32),
            )
            spec.commit = lambda logits, acceptance=None, inputs=None: SimpleNamespace(
                emitted_count=torch.ones((rows,), dtype=torch.int32)
            )

            spec._run()
            expected_pack_count = 2 if depth else 1
            assert len(captured_pack_calls) == expected_pack_count
            if has_steering:
                assert all(call is inputs.steering_scales for call in captured_pack_calls)
                expected_scales = torch.tensor(
                    [[0.25]] * width + [[0.75]] * width,
                    dtype=torch.float32,
                )
                assert torch.equal(observed_scales[0], expected_scales)
            else:
                assert all(call is None for call in captured_pack_calls)
                assert observed_scales[0] is None


def test_extract_steered_shared_experts_and_sm103_contract_binding(tmp_path: Path) -> None:
    sidecar_path = _write_sidecar(tmp_path / "extract.safetensors", hidden_size=128, layers=(1, 3))
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=128, layer_count=4)

    layers = [SimpleNamespace()]
    for i in range(4):
        w1 = torch.full((256, 128), float(i + 1))
        w2 = torch.full((128, 128), float(i + 10))
        layers.append(
            SimpleNamespace(
                experts=SimpleNamespace(
                    shared_experts=[SimpleNamespace(linear1=SimpleNamespace(weight=w1), linear2=SimpleNamespace(weight=w2))]
                )
            )
        )
    params = SimpleNamespace(model=SimpleNamespace(module=SimpleNamespace(module=layers)))
    assert extract_steered_shared_experts(params, None) is None
    extracted = extract_steered_shared_experts(params, steering)
    assert set(extracted) == {1, 3}
    assert extracted[1][0] is layers[2].experts.shared_experts[0].linear1.weight
    assert extracted[3][1] is layers[4].experts.shared_experts[0].linear2.weight

    # Verify SM103 contract preparation binds core_parameters.steering_scale and steering_scales on text graphs.
    inputs = BatchInputs.allocate(256, 4, torch.device("cpu"), capacity=4, steering=True)
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_inputs = (*row_inputs, "steering_scales", "sampling_grammar_mask")
    buffers = dict(
        inputs.buffers(),
        sampling_grammar_mask=torch.zeros((4, 1), dtype=torch.int32),
        state_pool=torch.zeros((8, 64), dtype=torch.uint8),
        request_pending_token=torch.zeros((4,), dtype=torch.int64),
        completion_records=torch.zeros((2, 4, 8), dtype=torch.int32),
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.zeros((1,), dtype=torch.int64),
        memory_capacity=torch.tensor([8, 4], dtype=torch.int32),
        speculative_prefix_limits=torch.zeros((4,), dtype=torch.int32),
        proposal_confidence=torch.zeros((2, 4, 3), dtype=torch.float32),
        admission_row_slot_ids=torch.zeros((4,), dtype=torch.int32),
        admission_row_generations=torch.zeros((4,), dtype=torch.int64),
        admission_parameters=torch.zeros((4, 6), dtype=torch.float32),
        admission_live_rows=torch.zeros((1,), dtype=torch.int32),
        admission_seeds=torch.zeros((4,), dtype=torch.uint64),
        admission_request_state_rows=torch.zeros((4, 8), dtype=torch.int64),
        admission_histogram=torch.zeros((4, 129280), dtype=torch.int32),
        command_kind=torch.zeros((4,), dtype=torch.int32),
        command_source=torch.zeros((4,), dtype=torch.int64),
        command_destination=torch.zeros((4,), dtype=torch.int64),
        command_count=torch.zeros((1,), dtype=torch.int32),
        **{"cache.layer2.latent_page": torch.zeros((4, 16), dtype=torch.uint8)},
    )
    pool = SimpleNamespace(
        pages={"layer2.latent_page": buffers["cache.layer2.latent_page"]},
        geometry=SimpleNamespace(layers={2: SimpleNamespace(ratio=2)}),
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda name: SimpleNamespace(offset=0, nbytes=8),
            regions=(),
        ),
    )
    packed_inputs = tuple(f for f in forward_inputs if f != "query_lengths") + ("speculative_prefix_limits",)
    signatures = {
        "prefill256": GraphSignature("prefill", 1, 256, forward_inputs, speculation_enabled=True),
        "terminal_prefill256": GraphSignature("terminal_prefill", 1, 256, forward_inputs, speculation_enabled=True),
        "decode4": GraphSignature("decode", 4, 1, forward_inputs, speculation_enabled=False),
        "packed_spec4x4": GraphSignature(
            "speculative", 4, 4, packed_inputs, speculation_enabled=True, packed_token_capacity=8, draft_tokens=3, confidence_width=3
        ),
        "resume4": GraphSignature("resume", 4, 1, resume_inputs, speculation_enabled=True),
        "snapshot4": GraphSignature(
            "snapshot", 4, 1, (*row_inputs, "page_tables", "command_kind", "command_source", "command_destination", "command_count"),
            speculation_enabled=True,
        ),
    }
    model_contract = ds_contract.prepare(
        signatures, buffers, pool, image_slots=0, page_tokens=128, draft_lag=0, rows=1, steering=True,
    )
    assert model_contract["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_name = {graph["graph"]: graph for graph in model_contract["graphs"]}
    for name in ("prefill256", "terminal_prefill256", "decode4", "packed_spec4x4", "resume4"):
        input_buffers = {inp["buffer"] for inp in by_name[name]["inputs"]}
        assert "steering_scales" in input_buffers
    assert "steering_scales" not in {inp["buffer"] for inp in by_name["snapshot4"]["inputs"]}
