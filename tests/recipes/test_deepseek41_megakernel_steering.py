# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU contract suite and SM120 CUDA parity test for inline steering in DS41 W4A8 megakernels.

Covers:
1. Runtime ``inspect.signature`` capability probing (``w4a8_{layer,ffn}_megakernel_supports_steering``)
   and ``_accepts_explicit_kwarg`` memoization (including monkeypatch and unhashable-callable safety).
2. Decoder megakernel selection gating across steered/unsteered layers and TrellisMX fail-closed.
3. Fail-closed ``token_scale`` and bound steering tensor validation (never accepting Python floats).
4. FFN-only inline steering (eliminating the dead-code external ``steer_shared_expert`` bug on
   combined ``routed + shared`` outputs).
5. Custom-op schema, ``register_fake`` / ``FakeTensorMode`` / ``torch.compile`` tensor-only
   ``alpha_tensor`` rebinding, and mixed ``L=3 -> L=4`` / ``L=36 -> L=37`` ``post_norm`` linking.
6. ``FLARE_RUN_CUDA_TESTS=1`` SM120 real-kernel parity for ``PreparedDS41Mxfp4Megakernel`` and
   ``PreparedDS41FullLayerMegakernel`` (``run_full_layer`` and ``run_post_norm``).
"""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import ds41_mxfp4_megakernel as mega
from hyperflare_recipes.components import ds41_trellismx_megakernel as tmx_mega
from hyperflare_recipes.components import weights as weights_comp
from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41 import staged as ds_staged
from hyperflare_recipes.recipes.deepseek41.steering import (
    LayerSteering,
    steer_attention,
    steer_shared_expert,
)


def _make_steering(
    *,
    hidden: int = 5120,
    alpha: float = 3.26,
    device: torch.device | str = "cpu",
) -> LayerSteering:
    direction = torch.zeros((hidden,), dtype=torch.float32, device=device)
    direction[0] = 1.0
    gain_delta = torch.zeros((hidden,), dtype=torch.float32, device=device)
    gain_delta[0] = 0.5
    return LayerSteering(
        alpha_tensor=torch.full((1,), alpha, dtype=torch.float32, device=device),
        direction=direction,
        attention_gain_delta=gain_delta,
    )


def _legacy_compile_layer(
    *,
    mode="full_tail",
    num_experts=384,
    top_k=6,
    hidden=5120,
    intermediate=768,
    oa=3072,
    max_rows=96,
    ctas_per_sm=2,
    use_pdl=True,
    score_func="sqrtsoftplus",
    csf_inline=False,
    world_size=1,
    fuse_post_mhc=False,
    inbox_max_rows=None,
    device=None,
):
    return ("legacy_layer", fuse_post_mhc)


def _legacy_launch_layer(
    *,
    mode="full_tail",
    w_router,
    correction_bias,
    w13_rp,
    w13_sfb,
    w2_rp,
    w2_sfb,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    ws,
    combined_out,
    o_attn=None,
    cos_sin=None,
    wo_a_vals=None,
    wo_a_scale_mma=None,
    wo_b_vals=None,
    wo_b_scale_mma=None,
    resid0=None,
    attn_post=None,
    attn_comb=None,
    attn_pre=None,
    fn=None,
    hc_scale=None,
    hc_base=None,
    ffn_norm=None,
    resid1=None,
    ffn_pre=None,
    ffn_post=None,
    ffn_comb=None,
    vision_correction_bias=None,
    image_mask=None,
    num_valid_tokens=None,
    positions=None,
    pm_next_norm=None,
    pm_next_resid=None,
    pm_next_norm_out=None,
    pm_next_a_vals=None,
    pm_next_a_smma=None,
    pm_norm_eps=None,
    pm_min_amax=0.0,
    num_experts=None,
    top_k=None,
    intermediate=None,
    oa=None,
    max_rows=None,
    routed_scaling_factor=1.0,
    swiglu_limit=7.0,
    norm_eps=1e-6,
    hc_eps=1e-6,
    ctas_per_sm=2,
    use_pdl=True,
    score_func="sqrtsoftplus",
    csf_inline=False,
    allreduce_peer_ptrs=None,
    rank=0,
    world_size=1,
    inbox_max_rows=None,
    compiled=None,
):
    return combined_out


def _legacy_compile_ffn(
    device,
    *,
    num_experts,
    top_k,
    hidden=5120,
    intermediate=768,
    max_rows=8,
    ctas_per_sm=2,
    use_pdl=True,
    score_func="sqrtsoftplus",
    csf_inline=False,
):
    return ("legacy_ffn", max_rows)


def _legacy_launch_ffn(
    *,
    y_norm,
    w_router,
    correction_bias,
    vision_correction_bias=None,
    image_mask=None,
    num_valid_tokens=None,
    positions=None,
    w13_rp,
    w13_sfb,
    w2_rp,
    w2_sfb,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    out,
    top_k,
    routed_scaling_factor,
    swiglu_limit=7.0,
    intermediate=None,
    max_rows=None,
    sh_dn_k_stride=None,
    ctas_per_sm=None,
    use_pdl=True,
    score_func="sqrtsoftplus",
    csf_inline=False,
):
    return out


def _make_steered_backend(*, launch_accepts_steer_enabled: bool = False):
    compile_calls: list[tuple[str, dict]] = []
    launch_calls: list[tuple[str, dict]] = []

    def compile_layer(
        *,
        mode="full_tail",
        num_experts=384,
        top_k=6,
        hidden=5120,
        intermediate=768,
        oa=3072,
        max_rows=96,
        ctas_per_sm=2,
        use_pdl=True,
        score_func="sqrtsoftplus",
        csf_inline=False,
        world_size=1,
        fuse_post_mhc=False,
        inbox_max_rows=None,
        device=None,
        steer_enabled: bool = False,
    ):
        captured = locals().copy()
        compile_calls.append(("layer", captured))
        return ("compiled_layer", fuse_post_mhc, steer_enabled)

    def compile_ffn(
        device,
        *,
        num_experts,
        top_k,
        hidden=5120,
        intermediate=768,
        max_rows=8,
        ctas_per_sm=2,
        use_pdl=True,
        score_func="sqrtsoftplus",
        csf_inline=False,
        steer_enabled: bool = False,
    ):
        captured = locals().copy()
        compile_calls.append(("ffn", captured))
        return ("compiled_ffn", max_rows, steer_enabled)

    if launch_accepts_steer_enabled:

        def launch_layer(
            *,
            mode="full_tail",
            w_router,
            correction_bias,
            w13_rp,
            w13_sfb,
            w2_rp,
            w2_sfb,
            sh_gu_vals,
            sh_gu_scale_mma,
            sh_dn_vals,
            sh_dn_scale_mma,
            ws,
            combined_out,
            o_attn=None,
            cos_sin=None,
            wo_a_vals=None,
            wo_a_scale_mma=None,
            wo_b_vals=None,
            wo_b_scale_mma=None,
            resid0=None,
            attn_post=None,
            attn_comb=None,
            attn_pre=None,
            fn=None,
            hc_scale=None,
            hc_base=None,
            ffn_norm=None,
            resid1=None,
            ffn_pre=None,
            ffn_post=None,
            ffn_comb=None,
            vision_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            positions=None,
            pm_next_norm=None,
            pm_next_resid=None,
            pm_next_norm_out=None,
            pm_next_a_vals=None,
            pm_next_a_smma=None,
            pm_norm_eps=None,
            pm_min_amax=0.0,
            num_experts=None,
            top_k=None,
            intermediate=None,
            oa=None,
            max_rows=None,
            routed_scaling_factor=1.0,
            swiglu_limit=7.0,
            norm_eps=1e-6,
            hc_eps=1e-6,
            ctas_per_sm=2,
            use_pdl=True,
            score_func="sqrtsoftplus",
            csf_inline=False,
            allreduce_peer_ptrs=None,
            rank=0,
            world_size=1,
            inbox_max_rows=None,
            compiled=None,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
            steer_gain_delta=None,
            steer_enabled: bool = False,
        ):
            launch_calls.append(("layer", locals().copy()))
            return combined_out

        def launch_ffn(
            *,
            y_norm,
            w_router,
            correction_bias,
            vision_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            positions=None,
            w13_rp,
            w13_sfb,
            w2_rp,
            w2_sfb,
            sh_gu_vals,
            sh_gu_scale_mma,
            sh_dn_vals,
            sh_dn_scale_mma,
            workspace,
            out,
            top_k,
            routed_scaling_factor,
            swiglu_limit=7.0,
            intermediate=None,
            max_rows=None,
            sh_dn_k_stride=None,
            ctas_per_sm=None,
            use_pdl=True,
            score_func="sqrtsoftplus",
            csf_inline=False,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
            steer_enabled: bool = False,
        ):
            launch_calls.append(("ffn", locals().copy()))
            return out

    else:

        def launch_layer(
            *,
            mode="full_tail",
            w_router,
            correction_bias,
            w13_rp,
            w13_sfb,
            w2_rp,
            w2_sfb,
            sh_gu_vals,
            sh_gu_scale_mma,
            sh_dn_vals,
            sh_dn_scale_mma,
            ws,
            combined_out,
            o_attn=None,
            cos_sin=None,
            wo_a_vals=None,
            wo_a_scale_mma=None,
            wo_b_vals=None,
            wo_b_scale_mma=None,
            resid0=None,
            attn_post=None,
            attn_comb=None,
            attn_pre=None,
            fn=None,
            hc_scale=None,
            hc_base=None,
            ffn_norm=None,
            resid1=None,
            ffn_pre=None,
            ffn_post=None,
            ffn_comb=None,
            vision_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            positions=None,
            pm_next_norm=None,
            pm_next_resid=None,
            pm_next_norm_out=None,
            pm_next_a_vals=None,
            pm_next_a_smma=None,
            pm_norm_eps=None,
            pm_min_amax=0.0,
            num_experts=None,
            top_k=None,
            intermediate=None,
            oa=None,
            max_rows=None,
            routed_scaling_factor=1.0,
            swiglu_limit=7.0,
            norm_eps=1e-6,
            hc_eps=1e-6,
            ctas_per_sm=2,
            use_pdl=True,
            score_func="sqrtsoftplus",
            csf_inline=False,
            allreduce_peer_ptrs=None,
            rank=0,
            world_size=1,
            inbox_max_rows=None,
            compiled=None,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
            steer_gain_delta=None,
        ):
            launch_calls.append(("layer", locals().copy()))
            return combined_out

        def launch_ffn(
            *,
            y_norm,
            w_router,
            correction_bias,
            vision_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            positions=None,
            w13_rp,
            w13_sfb,
            w2_rp,
            w2_sfb,
            sh_gu_vals,
            sh_gu_scale_mma,
            sh_dn_vals,
            sh_dn_scale_mma,
            workspace,
            out,
            top_k,
            routed_scaling_factor,
            swiglu_limit=7.0,
            intermediate=None,
            max_rows=None,
            sh_dn_k_stride=None,
            ctas_per_sm=None,
            use_pdl=True,
            score_func="sqrtsoftplus",
            csf_inline=False,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
        ):
            launch_calls.append(("ffn", locals().copy()))
            return out

    return compile_layer, launch_layer, compile_ffn, launch_ffn, compile_calls, launch_calls


def _make_stub_ffn_owner(*, steering: LayerSteering | None, hidden: int = 5120, tokens: int = 4):
    owner = object.__new__(mega.PreparedDS41Mxfp4Megakernel)
    owner.device = torch.device("cpu")
    owner.tokens = tokens
    owner.hidden = hidden
    owner.max_rows = 8
    owner.experts = 384
    owner.top_k = 6
    owner.score_func = "sqrtsoftplus"
    owner.routed_scaling_factor = 1.0
    owner.swiglu_limit = 7.0
    owner.has_image_mask = False
    owner.has_valid_tokens = False
    owner.use_pdl = True
    owner.intermediate = 768
    owner.csf_inline = False
    owner.cps = 2
    owner.sh_dn_k_stride = 768
    owner.w_router = torch.zeros((4, hidden), dtype=torch.bfloat16)
    owner.correction_bias = torch.zeros((4,), dtype=torch.float32)
    owner.vision_correction_bias = None
    owner.w13_rp = torch.zeros((8,), dtype=torch.uint8)
    owner.w13_sfb = torch.zeros((8,), dtype=torch.uint8)
    owner.w2_rp = torch.zeros((8,), dtype=torch.uint8)
    owner.w2_sfb = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_gu_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_gu_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_dn_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_dn_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.workspace = torch.zeros((64,), dtype=torch.uint8)
    owner.weight_pack = "standard"
    owner.steer_enabled = steering is not None
    owner.steer_alpha = None if steering is None else steering.alpha_tensor
    owner.steer_dir = None if steering is None else steering.direction
    owner._compiled = None
    owner.handle = next(mega._HANDLES)
    mega._OWNERS[owner.handle] = owner
    return owner


def _make_stub_layer_owner(*, steering: LayerSteering | None, hidden: int = 5120, tokens: int = 4):
    owner = object.__new__(mega.PreparedDS41FullLayerMegakernel)
    owner.device = torch.device("cpu")
    owner.tokens = tokens
    owner.hidden = hidden
    owner.max_rows = 8
    owner.rank = 0
    owner.world_size = 1
    owner.norm_eps = 1e-6
    owner.hc_eps = 1e-6
    owner.score_func = "sqrtsoftplus"
    owner.routed_scaling_factor = 1.0
    owner.swiglu_limit = 7.0
    owner.has_image_mask = False
    owner.has_valid_tokens = False
    owner.use_pdl = True
    owner.experts = 384
    owner.top_k = 6
    owner.intermediate = 768
    owner.oa = 3072
    owner.csf_inline = False
    owner.cps = 2
    owner.fuse_post_mhc = False
    owner.allreduce_peer_ptrs = None
    owner.wo_a_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.wo_a_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.wo_b_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.wo_b_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.fn = torch.zeros((8,), dtype=torch.bfloat16)
    owner.hc_scale = torch.zeros((4,), dtype=torch.float32)
    owner.hc_base = torch.zeros((4,), dtype=torch.float32)
    owner.ffn_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    owner.w_router = torch.zeros((4, hidden), dtype=torch.bfloat16)
    owner.correction_bias = torch.zeros((4,), dtype=torch.float32)
    owner.vision_correction_bias = None
    owner.w13_rp = torch.zeros((8,), dtype=torch.uint8)
    owner.w13_sfb = torch.zeros((8,), dtype=torch.uint8)
    owner.w2_rp = torch.zeros((8,), dtype=torch.uint8)
    owner.w2_sfb = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_gu_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_gu_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_dn_vals = torch.zeros((8,), dtype=torch.uint8)
    owner.sh_dn_scale_mma = torch.zeros((8,), dtype=torch.uint8)
    owner.workspace = torch.zeros((64,), dtype=torch.uint8)
    owner.weight_pack = "standard"
    owner.steer_enabled = steering is not None
    owner.steer_alpha = None if steering is None else steering.alpha_tensor
    owner.steer_dir = None if steering is None else steering.direction
    owner.steer_gain_delta = None if steering is None else steering.attention_gain_delta
    owner._compiled = None
    owner.handle = next(mega._HANDLES)
    mega._OWNERS[owner.handle] = owner
    return owner


# ---------------------------------------------------------------------------
# 1. Runtime capability probe
# ---------------------------------------------------------------------------


def test_w4a8_megakernel_steering_capability_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Probe returns False on legacy flashinfer signatures and True on steer_enabled signatures."""
    monkeypatch.setattr(mega, "_HAS_PERSISTENT_MOE", True)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_layer", _legacy_compile_layer)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", _legacy_launch_layer)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_ffn", _legacy_compile_ffn)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_ffn", _legacy_launch_ffn)
    assert mega.w4a8_layer_megakernel_supports_steering() is False
    assert mega.w4a8_ffn_megakernel_supports_steering() is False

    # A **kwargs-only wrapper must NOT falsely satisfy the explicit parameter probe.
    monkeypatch.setattr(mega, "compile_w4a8_persistent_layer", lambda **kw: None)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", lambda **kw: None)
    assert mega.w4a8_layer_megakernel_supports_steering() is False

    # Full inline-steering contract enabled on both full-layer and FFN-only megakernels.
    c_layer, l_layer, c_ffn, l_ffn, _, _ = _make_steered_backend()
    monkeypatch.setattr(mega, "compile_w4a8_persistent_layer", c_layer)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", l_layer)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_ffn", c_ffn)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_ffn", l_ffn)
    assert mega.w4a8_layer_megakernel_supports_steering() is True
    assert mega.w4a8_ffn_megakernel_supports_steering() is True

    # Half-upgraded layer launch missing steer_gain_delta must fail closed for layer.
    def _launch_layer_missing_gain(*, steer_scale=None, steer_alpha=None, steer_dir=None):
        return None

    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", _launch_layer_missing_gain)
    assert mega.w4a8_layer_megakernel_supports_steering() is False
    assert mega.w4a8_ffn_megakernel_supports_steering() is True

    # Missing persistent MoE module always reports False.
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", l_layer)
    monkeypatch.setattr(mega, "_HAS_PERSISTENT_MOE", False)
    assert mega.w4a8_layer_megakernel_supports_steering() is False
    assert mega.w4a8_ffn_megakernel_supports_steering() is False


def test_w4a8_megakernel_steering_probe_matches_installed_b12x() -> None:
    """Verify steering probes match the real unpatched ``b12x.moe.persistent`` callables."""
    persistent = pytest.importorskip("b12x.moe.persistent")
    assert mega._HAS_PERSISTENT_MOE is True

    explicit_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )

    def _has_explicit(fn, name: str) -> bool:
        param = inspect.signature(fn).parameters.get(name)
        return param is not None and param.kind in explicit_kinds

    compile_layer = persistent.compile_w4a8_persistent_layer
    launch_layer = persistent.launch_w4a8_persistent_layer
    compile_ffn = persistent.compile_w4a8_persistent_ffn
    launch_ffn = persistent.launch_w4a8_persistent_ffn

    assert mega.compile_w4a8_persistent_layer is compile_layer
    assert mega.launch_w4a8_persistent_layer is launch_layer
    assert mega.compile_w4a8_persistent_ffn is compile_ffn
    assert mega.launch_w4a8_persistent_ffn is launch_ffn

    expected_layer = _has_explicit(compile_layer, "steer_enabled") and all(
        _has_explicit(launch_layer, name)
        for name in ("steer_scale", "steer_alpha", "steer_dir", "steer_gain_delta")
    )
    expected_ffn = _has_explicit(compile_ffn, "steer_enabled") and all(
        _has_explicit(launch_ffn, name)
        for name in ("steer_scale", "steer_alpha", "steer_dir")
    )

    assert mega.w4a8_layer_megakernel_supports_steering() is expected_layer
    assert mega.w4a8_ffn_megakernel_supports_steering() is expected_ffn
    assert not _has_explicit(launch_ffn, "steer_gain_delta")


def test_accepts_explicit_kwarg_memoizes_and_handles_monkeypatch_and_unhashable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_accepts_explicit_kwarg caches repeated lookups, respects monkeypatched callables, and handles unhashable ones."""
    orig_signature = inspect.signature
    sig_calls: list[object] = []

    def _counting_signature(obj, *args, **kwargs):
        sig_calls.append(obj)
        return orig_signature(obj, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", _counting_signature)

    def _fn_with_steer(*, steer_enabled: bool = False):
        return steer_enabled

    def _fn_var_kw(**kwargs):
        return kwargs

    def _fn_without_steer(*, other: int = 0):
        return other

    # None short-circuits without calling inspect.signature.
    assert weights_comp._accepts_explicit_kwarg(None, "steer_enabled") is False
    assert sig_calls == []

    # Repeated calls for the same (fn, name) invoke inspect.signature only once.
    assert weights_comp._accepts_explicit_kwarg(_fn_with_steer, "steer_enabled") is True
    assert weights_comp._accepts_explicit_kwarg(_fn_with_steer, "steer_enabled") is True
    assert weights_comp._accepts_explicit_kwarg(_fn_with_steer, "steer_enabled") is True
    assert sig_calls == [_fn_with_steer]

    # Different parameter name on same callable parses once and memoizes.
    assert weights_comp._accepts_explicit_kwarg(_fn_with_steer, "steer_gain_delta") is False
    assert weights_comp._accepts_explicit_kwarg(_fn_with_steer, "steer_gain_delta") is False
    assert sig_calls == [_fn_with_steer, _fn_with_steer]

    # Swapping a module attribute via monkeypatch uses the distinct callable without stale hits.
    holder = SimpleNamespace(target=_fn_with_steer)
    assert weights_comp._accepts_explicit_kwarg(holder.target, "steer_enabled") is True
    assert len(sig_calls) == 2

    monkeypatch.setattr(holder, "target", _fn_var_kw)
    assert weights_comp._accepts_explicit_kwarg(holder.target, "steer_enabled") is False
    assert weights_comp._accepts_explicit_kwarg(holder.target, "steer_enabled") is False
    assert len(sig_calls) == 3

    monkeypatch.setattr(holder, "target", _fn_without_steer)
    assert weights_comp._accepts_explicit_kwarg(holder.target, "steer_enabled") is False
    assert weights_comp._accepts_explicit_kwarg(holder.target, "steer_enabled") is False
    assert len(sig_calls) == 4

    # Unhashable callables fall back cleanly without raising TypeError.
    class _UnhashableExplicit:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, *, steer_enabled: bool = False):
            return steer_enabled

    class _UnhashableVarKw:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, **kwargs):
            return kwargs

    unhashable_yes = _UnhashableExplicit()
    unhashable_kw = _UnhashableVarKw()
    with pytest.raises(TypeError):
        hash(unhashable_yes)
    assert weights_comp._accepts_explicit_kwarg(unhashable_yes, "steer_enabled") is True
    assert weights_comp._accepts_explicit_kwarg(unhashable_yes, "missing") is False
    assert weights_comp._accepts_explicit_kwarg(unhashable_kw, "steer_enabled") is False


# ---------------------------------------------------------------------------
# 2. _mega_enabled / _resolve_cute_megakernel_selection gating
# ---------------------------------------------------------------------------


def test_resolve_cute_megakernel_selection_gating_and_trellismx_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unsteered, steered (legacy vs supported), draft, and TrellisMX fail-closed gating."""
    source = torch.zeros((4, 5120), dtype=torch.bfloat16)
    weights = SimpleNamespace(experts=SimpleNamespace())
    layer_steering = _make_steering(hidden=5120, alpha=2.5)
    decode_pol = SimpleNamespace(
        use_cute_megakernel=True,
        cute_megakernel_max_rows=96,
        cute_megakernel_draft=True,
        cute_megakernel_full_layer=True,
    )

    seen_calls: list[tuple[str, object]] = []
    fit_flags = {"full": True, "trellis": True, "ffn": True}

    def _fake_trellis_fits(*args, **kwargs):
        seen_calls.append(("trellis", None))
        return fit_flags["trellis"]

    monkeypatch.setattr(decoder.PreparedDS41TrellisMXLayerMegakernel, "fits", staticmethod(_fake_trellis_fits))

    def _select(*, mode="decode", tokens=4, steering=None, pol=decode_pol):
        seen_calls.clear()
        return decoder._resolve_cute_megakernel_selection(
            decode_pol=pol,
            mode=mode,
            tokens=tokens,
            boundary=None,
            row_shard_dma=False,
            row_shard_roce=False,
            pipelined_ffn=False,
            steering=steering,
            source=source,
            weights=weights,
            top_k=6,
            score_func="sqrtsoftplus",
            renormalize=True,
            swiglu_limit=7.0,
            world_size=3,
            push_v2_peer_ptrs=object(),
        )

    # Real fits() probe path: without inline steering support, each W4A8 fits() probes
    # its capability once and rejects steered layers before weight validation or TrellisMX.
    probe_calls: list[str] = []
    probe_flags = {"layer": False, "ffn": False}
    weight_checks = 0

    def _probe_layer() -> bool:
        probe_calls.append("layer")
        return probe_flags["layer"]

    def _probe_ffn() -> bool:
        probe_calls.append("ffn")
        return probe_flags["ffn"]

    def _stub_validate_ffn_weights(*args, **kwargs):
        nonlocal weight_checks
        weight_checks += 1
        return True, 768

    with monkeypatch.context() as mp:
        mp.setattr(mega, "_HAS_PERSISTENT_MOE", True)
        mp.setattr(mega, "_LOGGED_REJECTIONS", set())
        mp.setattr(mega, "w4a8_layer_megakernel_supports_steering", _probe_layer)
        mp.setattr(mega, "w4a8_ffn_megakernel_supports_steering", _probe_ffn)
        mp.setattr(mega, "_validate_ffn_weights", _stub_validate_ffn_weights)

        assert _select(mode="decode", steering=layer_steering) == (False, False, False)
        assert probe_calls == ["layer", "ffn"]
        assert seen_calls == []
        assert weight_checks == 0

        # When only FFN-only steering is supported, real fits() skips TrellisMX and admits FFN-only.
        probe_calls.clear()
        probe_flags["ffn"] = True
        assert _select(mode="decode", steering=layer_steering) == (False, False, True)
        assert probe_calls == ["layer", "ffn"]
        assert seen_calls == []
        assert weight_checks == 1

    # Selection dispatch & TrellisMX fail-closed gating when fits() delegates are stubbed.
    def _fake_full_fits(*args, steering=None, **kwargs):
        seen_calls.append(("full", steering))
        return fit_flags["full"]

    def _fake_ffn_fits(*args, steering=None, **kwargs):
        seen_calls.append(("ffn", steering))
        return fit_flags["ffn"]

    monkeypatch.setattr(decoder.PreparedDS41FullLayerMegakernel, "fits", staticmethod(_fake_full_fits))
    monkeypatch.setattr(decoder.PreparedDS41Mxfp4Megakernel, "fits", staticmethod(_fake_ffn_fits))

    assert _select(mode="decode", steering=None) == (True, False, False)
    assert seen_calls == [("full", None)]
    assert _select(mode="draft", steering=None) == (True, False, False)
    assert seen_calls == [("full", None)]

    assert _select(mode="decode", steering=layer_steering) == (True, False, False)
    assert seen_calls == [("full", layer_steering)]

    # When W4A8 full-layer does not fit (e.g. TrellisMX weights or FFN-only policy):
    # - unsteered selects TrellisMX
    # - steered MUST keep TrellisMX disabled (never even probing TrellisMX!) and try W4A8 FFN-only.
    fit_flags["full"] = False
    assert _select(mode="decode", steering=None) == (False, True, False)
    assert seen_calls == [("full", None), ("trellis", None)]

    fit_flags["ffn"] = False
    assert _select(mode="decode", steering=layer_steering) == (False, False, False)
    assert seen_calls == [("full", layer_steering), ("ffn", layer_steering)]

    fit_flags["ffn"] = True
    assert _select(mode="decode", steering=layer_steering) == (False, False, True)
    assert seen_calls == [("full", layer_steering), ("ffn", layer_steering)]

    # FFN-only policy (cute_megakernel_full_layer=False) works for both unsteered and steered.
    ffn_only_pol = SimpleNamespace(
        use_cute_megakernel=True,
        cute_megakernel_max_rows=96,
        cute_megakernel_draft=True,
        cute_megakernel_full_layer=False,
    )
    assert _select(mode="decode", steering=None, pol=ffn_only_pol) == (False, False, True)
    assert seen_calls == [("ffn", None)]
    assert _select(mode="decode", steering=layer_steering, pol=ffn_only_pol) == (False, False, True)
    assert seen_calls == [("ffn", layer_steering)]


# ---------------------------------------------------------------------------
# 3. Fail-closed validation (steering tensors, token_scale, FFN-only dead-code fix)
# ---------------------------------------------------------------------------


def test_steering_tensor_validation_rejects_python_float_and_bad_shapes() -> None:
    """Steering tensors must be contiguous FP32 tensors on target device; alpha_tensor is FP32[1]."""
    dev = torch.device("cpu")
    good = _make_steering(hidden=5120, alpha=3.26, device=dev)
    assert mega._validate_steering_tensors(good, hidden=5120, device=dev, require_gain_delta=True) == (True, "")
    assert mega._validate_steering_tensors(good, hidden=5120, device=dev, require_gain_delta=False) == (True, "")

    # Python float alpha is strictly forbidden (breaks staged-compile AOT tensor rebinding).
    float_alpha = SimpleNamespace(
        alpha_tensor=3.26,
        direction=good.direction,
        attention_gain_delta=good.attention_gain_delta,
    )
    ok, reason = mega._validate_steering_tensors(float_alpha, hidden=5120, device=dev, require_gain_delta=True)
    assert not ok and "FP32[1]" in reason

    # 0-D scalar tensor alpha is rejected (must be FP32[1]).
    scalar_alpha = SimpleNamespace(
        alpha_tensor=torch.tensor(3.26, dtype=torch.float32),
        direction=good.direction,
        attention_gain_delta=good.attention_gain_delta,
    )
    ok, _ = mega._validate_steering_tensors(scalar_alpha, hidden=5120, device=dev, require_gain_delta=False)
    assert not ok

    # Missing attention_gain_delta is allowed for FFN-only, rejected for full_tail.
    no_gain = SimpleNamespace(alpha_tensor=good.alpha_tensor, direction=good.direction, attention_gain_delta=None)
    assert mega._validate_steering_tensors(no_gain, hidden=5120, device=dev, require_gain_delta=False) == (True, "")
    ok, reason = mega._validate_steering_tensors(no_gain, hidden=5120, device=dev, require_gain_delta=True)
    assert not ok and "attention_gain_delta" in reason

    # Pointer alignment: direction requires 16-byte alignment (128-bit loads), while
    # attention_gain_delta requires 4-byte alignment (32-bit scalar loads).
    padded = torch.zeros((5124,), dtype=torch.float32, device=dev)
    offset = 1 if (padded.data_ptr() % 16) == 0 else (4 - ((padded.data_ptr() // 4) % 4)) % 4 + 1
    aligned_4_only = padded[offset : offset + 5120]
    assert (aligned_4_only.data_ptr() % 4) == 0 and (aligned_4_only.data_ptr() % 16) != 0
    bad_dir_align = SimpleNamespace(
        alpha_tensor=good.alpha_tensor,
        direction=aligned_4_only,
        attention_gain_delta=good.attention_gain_delta,
    )
    ok, reason = mega._validate_steering_tensors(bad_dir_align, hidden=5120, device=dev, require_gain_delta=False)
    assert not ok and "16-byte aligned" in reason
    ok_gain_4_align = SimpleNamespace(
        alpha_tensor=good.alpha_tensor,
        direction=good.direction,
        attention_gain_delta=aligned_4_only,
    )
    assert mega._validate_steering_tensors(ok_gain_4_align, hidden=5120, device=dev, require_gain_delta=True) == (
        True,
        "",
    )
    # 1-byte misaligned float32 view (data_ptr % 4 != 0) rejected for alpha_tensor and attention_gain_delta.
    class _MisalignedTensor(torch.Tensor):
        def data_ptr(self) -> int:
            return super().data_ptr() + 1

    unaligned_alpha = good.alpha_tensor.as_subclass(_MisalignedTensor)
    unaligned_gain = good.attention_gain_delta.as_subclass(_MisalignedTensor)
    assert (unaligned_alpha.data_ptr() % 4) != 0 and (unaligned_gain.data_ptr() % 4) != 0
    ok, reason = mega._validate_steering_tensors(
        SimpleNamespace(alpha_tensor=unaligned_alpha, direction=good.direction, attention_gain_delta=good.attention_gain_delta),
        hidden=5120,
        device=dev,
        require_gain_delta=False,
    )
    assert not ok and "4-byte aligned" in reason
    ok, reason = mega._validate_steering_tensors(
        SimpleNamespace(alpha_tensor=good.alpha_tensor, direction=good.direction, attention_gain_delta=unaligned_gain),
        hidden=5120,
        device=dev,
        require_gain_delta=True,
    )
    assert not ok and "4-byte aligned" in reason

    # Cross-device tensor rejected.
    meta_dir = SimpleNamespace(
        alpha_tensor=good.alpha_tensor,
        direction=torch.empty((5120,), dtype=torch.float32, device="meta"),
        attention_gain_delta=good.attention_gain_delta,
    )
    ok, _ = mega._validate_steering_tensors(meta_dir, hidden=5120, device=dev, require_gain_delta=False)
    assert not ok

    # fits() rejects steering cleanly when capability is absent or steering tensors are invalid.
    x = torch.zeros((4, 5120), dtype=torch.bfloat16)
    assert (
        mega.PreparedDS41Mxfp4Megakernel.fits(
            x, SimpleNamespace(), top_k=6, score_func="sqrtsoftplus", renormalize=True, swiglu_limit=7.0, steering=good
        )
        is False
    )
    assert (
        mega.PreparedDS41FullLayerMegakernel.fits(
            x,
            SimpleNamespace(experts=SimpleNamespace()),
            top_k=6,
            score_func="sqrtsoftplus",
            renormalize=True,
            swiglu_limit=7.0,
            steering=good,
        )
        is False
    )


def test_fail_closed_token_scale_and_launch_guards() -> None:
    """Verify steer_enabled=False rejects token_scale and steer_enabled=True rejects missing inputs."""
    dummy = torch.zeros((4, 8), dtype=torch.bfloat16)
    scale_2d = torch.ones((4, 1), dtype=torch.float32)

    # Unsteered (including bare object.__new__) rejects non-None token_scale.
    bare_layer = object.__new__(mega.PreparedDS41FullLayerMegakernel)
    bare_ffn = object.__new__(mega.PreparedDS41Mxfp4Megakernel)
    bare_tmx = object.__new__(tmx_mega.PreparedDS41TrellisMXLayerMegakernel)
    assert bare_layer.steer_enabled is False
    assert bare_ffn.steer_enabled is False
    for obj in (bare_layer, bare_tmx):
        with pytest.raises(ValueError, match="token_scale"):
            obj.run_full_layer(dummy, dummy, dummy, dummy, dummy, None, angles=dummy, token_scale=scale_2d)
        with pytest.raises(ValueError, match="token_scale"):
            obj.run_post_norm(dummy, dummy, dummy, dummy, dummy, None, dummy, angles=dummy, token_scale=scale_2d)
    with pytest.raises(ValueError, match="token_scale"):
        bare_ffn(dummy, token_scale=scale_2d)

    # Steered instances reject token_scale=None, wrong shapes/dtypes, and missing bound tensors.
    steering = _make_steering(hidden=5120)
    steered_layer = _make_stub_layer_owner(steering=steering, tokens=4)
    steered_ffn = _make_stub_ffn_owner(steering=steering, tokens=4)

    with pytest.raises(ValueError, match="token_scale"):
        steered_layer.run_full_layer(dummy, dummy, dummy, dummy, dummy, None, angles=dummy, token_scale=None)
    with pytest.raises(ValueError, match="token_scale"):
        steered_layer.run_post_norm(dummy, dummy, dummy, dummy, dummy, None, dummy, angles=dummy, token_scale=None)
    with pytest.raises(ValueError, match="token_scale"):
        steered_ffn(dummy, token_scale=None)

    # Wrong dtype / wrong shape / wrong device token_scale fails closed.
    for bad_scale in (
        torch.ones((4, 1), dtype=torch.bfloat16),
        torch.ones((4, 2), dtype=torch.float32),
        torch.ones((3, 1), dtype=torch.float32),
        torch.empty((4, 1), dtype=torch.float32, device="meta"),
    ):
        with pytest.raises(ValueError, match="token_scale"):
            steered_ffn(dummy, token_scale=bad_scale)

    # Missing bound steering tensors on steer_enabled=True fails closed.
    steered_layer.steer_gain_delta = None
    with pytest.raises(ValueError, match="missing bound steering tensors"):
        steered_layer.run_full_layer(dummy, dummy, dummy, dummy, dummy, None, angles=dummy, token_scale=scale_2d)
    steered_ffn.steer_dir = None
    with pytest.raises(ValueError, match="missing bound steering tensors"):
        steered_ffn(dummy, token_scale=scale_2d)

    # Direct _launch fail-closed check in both directions.
    unsteered_layer = _make_stub_layer_owner(steering=None, tokens=4)
    with pytest.raises(ValueError, match="does not accept steering tensors"):
        unsteered_layer._launch(steer_scale=torch.ones(4))
    with pytest.raises(ValueError, match="requires steer_scale"):
        steered_layer._launch(steer_scale=None, steer_alpha=steering.alpha_tensor, steer_dir=steering.direction, steer_gain_delta=steering.attention_gain_delta)


def test_decoder_run_ffn_megakernel_never_steers_combined_output_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FFN-only megakernel receives token_scale inline and NEVER applies external steer_shared_expert."""
    tokens, hidden = 4, 16
    steering = _make_steering(hidden=hidden, alpha=2.0)
    scales = torch.tensor([[0.0], [0.5], [1.0], [0.25]], dtype=torch.float32)

    raw_attn = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    mega_combined = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    res_in = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    norm_in = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    post_t = torch.zeros((tokens, 4), dtype=torch.float32)
    comb_t = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    mix_t = torch.zeros((tokens, 4), dtype=torch.float32)

    def _forbid_external_shared_steer(*args, **kwargs):
        raise AssertionError("steer_shared_expert must NEVER run on FFN megakernel combined output")

    monkeypatch.setattr(decoder, "steer_shared_expert", _forbid_external_shared_steer)

    seen_mega_calls: list[dict] = []
    seen_mlp_reduce: list[torch.Tensor] = []

    class _SteeredFakeFFNMega:
        steer_enabled = True

        def __call__(self, y_norm, *, image_mask=None, num_valid_tokens=None, positions=None, token_scale=None):
            seen_mega_calls.append({"y_norm": y_norm, "token_scale": token_scale})
            return mega_combined

    layer = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        pipelined_ffn=False,
        split_mhc=False,
        has_image_mask=False,
        has_valid_tokens=False,
        tokens=tokens,
        full_pad_tokens=tokens,
        steering=steering,
        cute_megakernel=_SteeredFakeFFNMega(),
        cute_megakernel_full_layer=False,
        post=None,
        attention_hc=lambda *inc, pre_mix, pre_out: (res_in, post_t, comb_t, norm_in),
        attention=lambda norm, meta, sel, **kw: (raw_attn, (), sel),
        attention_reduce=lambda x, **kw: x,
        ffn_hc=lambda att, r, p, c, *, pre_mix, pre_out: (r, p, c, norm_in),
        mlp_reduce=lambda x, **kw: (seen_mlp_reduce.append(x) or x),
    )
    meta = SimpleNamespace(steering_scale=scales, token_ids=torch.zeros(tokens, dtype=torch.int64))
    indices = SimpleNamespace(position=None, angles=None)

    incoming, _, _, _ = decoder.PreparedLayer.__call__(layer, (res_in,), mix_t, meta, indices, None)
    assert len(seen_mega_calls) == 1
    assert seen_mega_calls[0]["token_scale"] is scales
    assert len(seen_mlp_reduce) == 1
    assert torch.equal(seen_mlp_reduce[0], mega_combined)
    assert incoming[0] is mega_combined

    # Fail closed if steering is active on a layer whose FFN megakernel has steer_enabled=False.
    layer.cute_megakernel = SimpleNamespace(steer_enabled=False)
    with pytest.raises(ValueError, match=r"FFN-only persistent megakernel.*steer_enabled"):
        decoder.PreparedLayer.__call__(layer, (res_in,), mix_t, meta, indices, None)

    # Fail closed if steering is active on a layer whose full-layer megakernel has steer_enabled=False.
    layer.cute_megakernel_full_layer = True
    layer.cute_megakernel = SimpleNamespace(steer_enabled=False)
    with pytest.raises(ValueError, match=r"full-layer persistent megakernel.*steer_enabled"):
        decoder.PreparedLayer.__call__(layer, (res_in,), mix_t, meta, indices, None)


# ---------------------------------------------------------------------------
# 4. Custom-op dispatch, compile/launch contract, FakeTensor & AOT alpha rebind
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("launch_accepts_steer_enabled", [False, True])
def test_custom_op_dispatch_and_compile_launch_contract(
    monkeypatch: pytest.MonkeyPatch,
    launch_accepts_steer_enabled: bool,
) -> None:
    """Verify exact inline-steering compile/launch kwargs and tensor shapes across all 4 custom ops."""
    c_layer, l_layer, c_ffn, l_ffn, compile_calls, launch_calls = _make_steered_backend(
        launch_accepts_steer_enabled=launch_accepts_steer_enabled,
    )
    monkeypatch.setattr(mega, "_HAS_PERSISTENT_MOE", True)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_layer", c_layer)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", l_layer)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_ffn", c_ffn)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_ffn", l_ffn)

    tokens, hidden = 4, 5120
    steering = _make_steering(hidden=hidden, alpha=3.26)
    y_norm = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    o_attn = torch.zeros((tokens, 3072), dtype=torch.bfloat16)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    resid = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    next_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    # Non-contiguous 2D slice of shape [M, 1] to verify contiguous 1D FP32[M] canonicalization.
    scale_buf = torch.tensor([[0.0, 9.0], [0.5, 9.0], [1.0, 9.0], [0.25, 9.0]], dtype=torch.float32)
    scale_2d_strided = scale_buf[:, :1]
    assert not scale_2d_strided.is_contiguous()

    # Unsteered owners compile with default steer_enabled=False and omit steering kwargs on launch.
    unsteered_ffn = _make_stub_ffn_owner(steering=None, hidden=hidden, tokens=tokens)
    unsteered_layer = _make_stub_layer_owner(steering=None, hidden=hidden, tokens=tokens)
    assert unsteered_ffn._compile() == ("compiled_ffn", 8, False)
    assert unsteered_layer._compile() == ("compiled_layer", False, False)
    unsteered_ffn(y_norm, token_scale=None)
    unsteered_layer.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=None)
    assert all(call[1]["steer_scale"] is None for call in launch_calls)
    if launch_accepts_steer_enabled:
        assert all(call[1]["steer_enabled"] is False for call in launch_calls)

    compile_calls.clear()
    launch_calls.clear()

    # Steered FFN-only owner.
    steered_ffn = _make_stub_ffn_owner(steering=steering, hidden=hidden, tokens=tokens)
    assert steered_ffn._compile() == ("compiled_ffn", 8, True)
    steered_ffn(y_norm, token_scale=scale_2d_strided)
    assert len(launch_calls) == 1
    kind, kw = launch_calls[-1]
    assert kind == "ffn"
    assert isinstance(kw["steer_scale"], torch.Tensor)
    assert kw["steer_scale"].dtype == torch.float32
    assert tuple(kw["steer_scale"].shape) == (tokens,)
    assert kw["steer_scale"].is_contiguous()
    torch.testing.assert_close(kw["steer_scale"], torch.tensor([0.0, 0.5, 1.0, 0.25]))
    assert kw["steer_alpha"] is steering.alpha_tensor
    assert tuple(kw["steer_alpha"].shape) == (1,)
    assert kw["steer_dir"] is steering.direction
    assert "steer_gain_delta" not in kw
    if launch_accepts_steer_enabled:
        assert kw["steer_enabled"] is True

    # Steered full-layer owner across all 3 layer custom ops: full_layer, post_norm, post_norm_mxfp8.
    steered_layer = _make_stub_layer_owner(steering=steering, hidden=hidden, tokens=tokens)
    assert steered_layer._compile() == ("compiled_layer", False, True)
    steered_layer.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale_2d_strided)
    steered_layer.run_post_norm(
        o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, token_scale=torch.ones(tokens)
    )
    qkv_bases = (
        torch.zeros((tokens, hidden), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
    )
    steered_layer.run_post_norm(
        o_attn,
        resid,
        post,
        comb,
        attn_mix,
        None,
        next_norm,
        angles=angles,
        out_qkv_bases=qkv_bases,
        token_scale=scale_2d_strided,
    )
    layer_launches = [kw for kind, kw in launch_calls if kind == "layer"]
    assert len(layer_launches) == 3
    for kw in layer_launches:
        assert kw["steer_scale"].dtype == torch.float32
        assert tuple(kw["steer_scale"].shape) == (tokens,)
        assert kw["steer_scale"].is_contiguous()
        assert kw["steer_alpha"] is steering.alpha_tensor
        assert kw["steer_dir"] is steering.direction
        assert kw["steer_gain_delta"] is steering.attention_gain_delta
        if launch_accepts_steer_enabled:
            assert kw["steer_enabled"] is True


def test_fake_tensor_tracing_and_alpha_rebind_across_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    """FakeTensorMode and torch.compile trace all 4 ops and rebind FP32[1] alpha_tensor cleanly."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    c_layer, l_layer, c_ffn, l_ffn, _, launch_calls = _make_steered_backend()
    monkeypatch.setattr(mega, "_HAS_PERSISTENT_MOE", True)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_layer", c_layer)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", l_layer)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_ffn", c_ffn)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_ffn", l_ffn)

    tokens, hidden = 4, 5120
    s_l4 = _make_steering(hidden=hidden, alpha=3.26)
    s_l5 = _make_steering(hidden=hidden, alpha=1.75)

    ffn_steered = _make_stub_ffn_owner(steering=s_l4, hidden=hidden, tokens=tokens)
    layer_steered = _make_stub_layer_owner(steering=s_l4, hidden=hidden, tokens=tokens)
    layer_unsteered = _make_stub_layer_owner(steering=None, hidden=hidden, tokens=tokens)

    y_norm = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    o_attn = torch.zeros((tokens, 3072), dtype=torch.bfloat16)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    resid = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    next_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    scale = torch.tensor([[1.0], [0.5], [0.0], [0.25]], dtype=torch.float32)
    qkv_bases = (
        torch.zeros((tokens, hidden), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
        torch.zeros((tokens, hidden // 32), dtype=torch.uint8),
    )

    # 1. FakeTensorMode exercises all 4 @register_fake schemas (steered + unsteered).
    with FakeTensorMode(allow_non_fake_inputs=True):
        out_ffn = ffn_steered(y_norm, token_scale=scale)
        assert tuple(out_ffn.shape) == (tokens, hidden)
        out_l, _, _ = layer_steered.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale)
        assert tuple(out_l.shape) == (tokens, hidden)
        (nr1, nn1, pq1), _ = layer_steered.run_post_norm(
            o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, token_scale=scale
        )
        assert tuple(nr1.shape) == (tokens, 4, hidden) and tuple(nn1.shape) == (tokens, hidden) and pq1 is None
        (nr2, nn2, pq2), _ = layer_steered.run_post_norm(
            o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, out_qkv_bases=qkv_bases, token_scale=scale
        )
        assert tuple(nr2.shape) == (tokens, 4, hidden) and tuple(nn2.shape) == (tokens, hidden) and pq2 is not None
        out_u, _, _ = layer_unsteered.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=None)
        assert tuple(out_u.shape) == (tokens, hidden)

    # 2. torch.compile(fullgraph=True) rebinds alpha_tensor (FP32[1]) across layers with zero value guards.
    compile_count = 0

    def _counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return gm.forward

    def _run_compiled_step(
        y_in: torch.Tensor,
        s_scale: torch.Tensor,
        s_alpha: torch.Tensor,
        s_dir: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty_like(y_in)
        mega._run_ds41_mxfp4_ffn_megakernel(
            y_in,
            ffn_steered.w_router,
            ffn_steered.correction_bias,
            None,
            None,
            None,
            None,
            ffn_steered.w13_rp,
            ffn_steered.w2_rp,
            ffn_steered.sh_gu_vals,
            ffn_steered.sh_gu_scale_mma,
            ffn_steered.sh_dn_vals,
            ffn_steered.sh_dn_scale_mma,
            s_scale.contiguous().view(tokens),
            s_alpha,
            s_dir,
            ffn_steered.workspace,
            out,
            ffn_steered.handle,
        )
        return out

    compiled_step = torch.compile(_run_compiled_step, backend=_counting_backend, fullgraph=True)
    compiled_step(y_norm, scale, s_l4.alpha_tensor, s_l4.direction)
    compiled_step(y_norm, scale, s_l5.alpha_tensor, s_l5.direction)
    assert compile_count == 1
    assert len(launch_calls) == 2
    assert float(launch_calls[0][1]["steer_alpha"].item()) == pytest.approx(3.26)
    assert float(launch_calls[1][1]["steer_alpha"].item()) == pytest.approx(1.75)
    assert launch_calls[0][1]["steer_alpha"] is s_l4.alpha_tensor
    assert launch_calls[1][1]["steer_alpha"] is s_l5.alpha_tensor

    # 3. Same tensor-only alpha rebind verification for full-layer, post_norm, and post_norm_mxfp8.
    layer_compile_count = 0

    def _layer_counting_backend(gm, example_inputs):
        nonlocal layer_compile_count
        layer_compile_count += 1
        return gm.forward

    def _run_compiled_layer_suite(
        s_scale: torch.Tensor,
        s_alpha: torch.Tensor,
        s_dir: torch.Tensor,
        s_gain: torch.Tensor,
    ):
        s_1d = s_scale.contiguous().view(tokens)
        c_out = torch.empty((tokens, hidden), dtype=torch.bfloat16)
        r1 = torch.empty_like(resid)
        fp = torch.empty((tokens, 4), dtype=torch.float32)
        fpost = torch.empty((tokens, 4), dtype=torch.float32)
        fcomb = torch.empty((tokens, 4, 4), dtype=torch.float32)
        nr = torch.empty_like(resid)
        nn = torch.empty((tokens, hidden), dtype=torch.bfloat16)
        mega._run_ds41_mxfp4_layer_megakernel(
            o_attn, angles, layer_steered.wo_a_vals, layer_steered.wo_a_scale_mma,
            layer_steered.wo_b_vals, layer_steered.wo_b_scale_mma, resid, post, comb, attn_mix,
            layer_steered.fn, layer_steered.hc_scale, layer_steered.hc_base, layer_steered.ffn_norm,
            layer_steered.w_router, layer_steered.correction_bias, None, None, None, None,
            layer_steered.w13_rp, layer_steered.w2_rp, layer_steered.sh_gu_vals,
            layer_steered.sh_gu_scale_mma, layer_steered.sh_dn_vals, layer_steered.sh_dn_scale_mma,
            s_1d, s_alpha, s_dir, s_gain, layer_steered.workspace, c_out, r1, fp, fpost, fcomb,
            layer_steered.handle,
        )
        mega._run_ds41_mxfp4_layer_post_norm(
            o_attn, angles, layer_steered.wo_a_vals, layer_steered.wo_a_scale_mma,
            layer_steered.wo_b_vals, layer_steered.wo_b_scale_mma, resid, post, comb, attn_mix,
            layer_steered.fn, layer_steered.hc_scale, layer_steered.hc_base, layer_steered.ffn_norm,
            layer_steered.w_router, layer_steered.correction_bias, None, None, None, None,
            layer_steered.w13_rp, layer_steered.w2_rp, layer_steered.sh_gu_vals,
            layer_steered.sh_gu_scale_mma, layer_steered.sh_dn_vals, layer_steered.sh_dn_scale_mma,
            s_1d, s_alpha, s_dir, s_gain, layer_steered.workspace, next_norm, c_out, r1, fp, fpost,
            fcomb, nr, nn, 1e-6, 0.0, layer_steered.handle,
        )
        mega._run_ds41_mxfp4_layer_post_norm_mxfp8(
            o_attn, angles, layer_steered.wo_a_vals, layer_steered.wo_a_scale_mma,
            layer_steered.wo_b_vals, layer_steered.wo_b_scale_mma, resid, post, comb, attn_mix,
            layer_steered.fn, layer_steered.hc_scale, layer_steered.hc_base, layer_steered.ffn_norm,
            layer_steered.w_router, layer_steered.correction_bias, None, None, None, None,
            layer_steered.w13_rp, layer_steered.w2_rp, layer_steered.sh_gu_vals,
            layer_steered.sh_gu_scale_mma, layer_steered.sh_dn_vals, layer_steered.sh_dn_scale_mma,
            s_1d, s_alpha, s_dir, s_gain, layer_steered.workspace, next_norm, c_out, r1, fp, fpost,
            fcomb, nr, nn, qkv_bases[0], qkv_bases[2], 1e-6, 0.0, layer_steered.handle,
        )
        return c_out

    launch_calls.clear()
    compiled_layer_suite = torch.compile(_run_compiled_layer_suite, backend=_layer_counting_backend, fullgraph=True)
    compiled_layer_suite(scale, s_l4.alpha_tensor, s_l4.direction, s_l4.attention_gain_delta)
    compiled_layer_suite(scale, s_l5.alpha_tensor, s_l5.direction, s_l5.attention_gain_delta)
    assert layer_compile_count == 1
    assert len(launch_calls) == 6
    assert all(launch_calls[i][1]["steer_alpha"] is s_l4.alpha_tensor for i in range(3))
    assert all(launch_calls[i][1]["steer_alpha"] is s_l5.alpha_tensor for i in range(3, 6))


# ---------------------------------------------------------------------------
# 5. Mixed steered / unsteered post_norm linking (L=3 -> L=4, L=36 -> L=37)
# ---------------------------------------------------------------------------


def test_link_cute_megakernel_post_norm_mixed_steered_unsteered_boundaries() -> None:
    """Adjacent unsteered<->steered layers link post_norm cleanly and dispatch exact token_scale."""
    tokens, hidden = 4, 16
    scales = torch.tensor([[0.0], [0.5], [1.0], [0.25]], dtype=torch.float32)
    s_l4 = _make_steering(hidden=hidden, alpha=3.26)
    s_l36 = _make_steering(hidden=hidden, alpha=1.75)
    res_in = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    norm_in = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    post_t = torch.zeros((tokens, 4), dtype=torch.float32)
    comb_t = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    mix_t = torch.zeros((tokens, 4), dtype=torch.float32)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)

    events: list[tuple[int, str, bool, object]] = []

    class _MockFullMega:
        def __init__(self, layer_idx: int, steer_enabled: bool):
            self.layer_idx = layer_idx
            self.steer_enabled = steer_enabled
            self.fuse_post_mhc = False

        def run_post_norm(self, attended, residual, post, comb, attn_mix, pos, next_norm, *, token_scale=None, **kw):
            if self.steer_enabled and token_scale is None:
                raise ValueError("missing token_scale")
            if not self.steer_enabled and token_scale is not None:
                raise ValueError("unexpected token_scale")
            events.append((self.layer_idx, "post_norm", self.steer_enabled, token_scale))
            return (res_in, norm_in, None), mix_t

        def run_full_layer(self, attended, residual, post, comb, attn_mix, pos, *, token_scale=None, **kw):
            if self.steer_enabled and token_scale is None:
                raise ValueError("missing token_scale")
            if not self.steer_enabled and token_scale is not None:
                raise ValueError("unexpected token_scale")
            events.append((self.layer_idx, "full_layer", self.steer_enabled, token_scale))
            return norm_in, (res_in, post_t, comb_t), mix_t

    def _make_split_hc(layer_idx: int):
        hc = object.__new__(SplitLaggedMHC)
        hc.pre_only = False
        hc.experts = None
        hc.compile_post_y = True
        hc.norm_eps = 1e-6
        hc.emit_mxfp8_dense = False
        hc.weights = SimpleNamespace(norm=torch.ones((hidden,), dtype=torch.bfloat16))
        hc.post_y_norm = lambda *inc, pre_mix, **kw: (res_in, norm_in, None, None)
        hc.start_sinkhorn = lambda r, dep, *, anchors=(): f"sinkhorn_{layer_idx}"
        hc.finish_sinkhorn = lambda tok, dep: (post_t, comb_t, mix_t)
        return hc

    def _make_layer(layer_idx: int, *, steering: LayerSteering | None, carry: bool, has_post: bool, full_mega: bool):
        return SimpleNamespace(
            row_shard_dma=False,
            row_shard_roce=False,
            engram=None,
            boundary=None,
            carry=carry,
            pipelined_attn=None,
            pipelined_attn_hc=False,
            pipelined_ffn=False,
            split_mhc=True,
            attn_fused_mhc=None,
            ffn_fused_mhc=None,
            has_image_mask=False,
            has_valid_tokens=False,
            steering=steering,
            cute_megakernel=_MockFullMega(layer_idx, steering is not None) if full_mega else None,
            cute_megakernel_full_layer=full_mega,
            mega_post_norm_hc=None,
            mega_post_norm_fused=False,
            post=(lambda out, r, p, c: r) if has_post else None,
            attention_hc=_make_split_hc(layer_idx),
            attention=SimpleNamespace(
                ratio=0,
                __call__=lambda norm, meta, sel, **kw: (norm_in, (), sel),
            ),
        )

    # Chain: L=3 (unsteered) -> L=4 (steered) -> L=36 (steered) -> L=37 (unsteered, last).
    l3 = _make_layer(3, steering=None, carry=False, has_post=False, full_mega=True)
    l4 = _make_layer(4, steering=s_l4, carry=True, has_post=False, full_mega=True)
    l36 = _make_layer(36, steering=s_l36, carry=True, has_post=False, full_mega=True)
    l37 = _make_layer(37, steering=None, carry=True, has_post=True, full_mega=True)
    for lyr in (l3, l4, l36, l37):
        lyr.attention = lambda norm, meta, sel, **kw: (norm_in, (), sel)
        lyr.attention.ratio = 0

    linked = mega.link_cute_megakernel_post_norm_layers([l3, l4, l36, l37])
    assert linked == 3
    assert l3.mega_post_norm_hc is l4.attention_hc and l4.mega_post_norm_fused is True and l3.cute_megakernel.fuse_post_mhc is True
    assert l4.mega_post_norm_hc is l36.attention_hc and l36.mega_post_norm_fused is True and l4.cute_megakernel.fuse_post_mhc is True
    assert l36.mega_post_norm_hc is l37.attention_hc and l37.mega_post_norm_fused is True and l36.cute_megakernel.fuse_post_mhc is True
    assert l37.mega_post_norm_hc is None and l37.cute_megakernel.fuse_post_mhc is False

    meta = SimpleNamespace(steering_scale=scales, token_ids=torch.zeros(tokens, dtype=torch.int64))
    indices = SimpleNamespace(position=None, angles={(False, 0): angles})

    incoming = (res_in,)
    pre_mix = mix_t
    for lyr in (l3, l4, l36, l37):
        incoming, pre_mix, _, _ = decoder.PreparedLayer.__call__(
            lyr, incoming, pre_mix, meta, indices, None, token_scale=scales
        )

    assert events == [
        (3, "post_norm", False, None),
        (4, "post_norm", True, scales),
        (36, "post_norm", True, scales),
        (37, "full_layer", False, None),
    ]

    # Unsteered full-layer followed by steered unfused fallback (when inline steering is unavailable).
    l3_legacy = _make_layer(3, steering=None, carry=False, has_post=False, full_mega=True)
    l4_legacy = _make_layer(4, steering=s_l4, carry=True, has_post=False, full_mega=False)
    assert mega.link_cute_megakernel_post_norm_layers([l3_legacy, l4_legacy]) == 1
    assert l3_legacy.mega_post_norm_hc is l4_legacy.attention_hc
    assert l4_legacy.mega_post_norm_fused is True


def test_pool_workspace_canonical_presplit_and_staged_sig_with_steering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline steering composes with pool workspace, canonical_presplit, and staged layer signatures."""
    compile_calls: list[tuple[str, dict]] = []
    launch_calls: list[tuple[str, dict]] = []

    def _compile_layer(*, weight_pack="standard", steer_enabled=False, **kw):
        compile_calls.append(("layer", {"weight_pack": weight_pack, "steer_enabled": steer_enabled, **kw}))
        return ("compiled_layer", weight_pack, steer_enabled)

    def _launch_layer(
        *,
        ws,
        combined_out,
        weight_pack="standard",
        steer_scale=None,
        steer_alpha=None,
        steer_dir=None,
        steer_gain_delta=None,
        steer_enabled=False,
        **kw,
    ):
        launch_calls.append(
            (
                "layer",
                {
                    "ws": ws,
                    "weight_pack": weight_pack,
                    "steer_scale": steer_scale,
                    "steer_alpha": steer_alpha,
                    "steer_dir": steer_dir,
                    "steer_gain_delta": steer_gain_delta,
                    "steer_enabled": steer_enabled,
                },
            )
        )
        return combined_out

    def _compile_ffn(device, *, weight_pack="standard", steer_enabled=False, **kw):
        compile_calls.append(("ffn", {"weight_pack": weight_pack, "steer_enabled": steer_enabled, **kw}))
        return ("compiled_ffn", weight_pack, steer_enabled)

    def _launch_ffn(
        *,
        out,
        weight_pack="standard",
        steer_scale=None,
        steer_alpha=None,
        steer_dir=None,
        steer_enabled=False,
        **kw,
    ):
        launch_calls.append(
            (
                "ffn",
                {
                    "weight_pack": weight_pack,
                    "steer_scale": steer_scale,
                    "steer_alpha": steer_alpha,
                    "steer_dir": steer_dir,
                    "steer_enabled": steer_enabled,
                },
            )
        )
        return out

    monkeypatch.setattr(mega, "_HAS_PERSISTENT_MOE", True)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_layer", _compile_layer)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_layer", _launch_layer)
    monkeypatch.setattr(mega, "compile_w4a8_persistent_ffn", _compile_ffn)
    monkeypatch.setattr(mega, "launch_w4a8_persistent_ffn", _launch_ffn)

    tokens, hidden = 4, 5120
    steering = _make_steering(hidden=hidden, alpha=2.25)
    scale = torch.ones((tokens, 1), dtype=torch.float32)

    ffn = _make_stub_ffn_owner(steering=steering, hidden=hidden, tokens=tokens)
    ffn.weight_pack = "canonical_presplit"
    assert ffn._compile() == ("compiled_ffn", "canonical_presplit", True)
    ffn(torch.zeros((tokens, hidden), dtype=torch.bfloat16), token_scale=scale)
    assert launch_calls[-1] == (
        "ffn",
        {
            "weight_pack": "canonical_presplit",
            "steer_scale": launch_calls[-1][1]["steer_scale"],
            "steer_alpha": steering.alpha_tensor,
            "steer_dir": steering.direction,
            "steer_enabled": True,
        },
    )

    layer = _make_stub_layer_owner(steering=steering, hidden=hidden, tokens=tokens)
    layer.weight_pack = "canonical_presplit"
    layer.workspace = None
    layer.uses_pool_workspace = True
    layer.workspace_nbytes = 64
    alloc_count = 0
    orig_alloc = layer.allocate_pool_workspace

    def _counting_alloc(dev: torch.device) -> torch.Tensor:
        nonlocal alloc_count
        alloc_count += 1
        return orig_alloc(dev)

    layer.allocate_pool_workspace = _counting_alloc
    assert layer._compile() == ("compiled_layer", "canonical_presplit", True)

    o_attn = torch.zeros((tokens, 3072), dtype=torch.bfloat16)
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    resid = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    next_norm = torch.ones((hidden,), dtype=torch.bfloat16)

    # Validation rejects missing token_scale before allocating a forward-local pool workspace.
    with pytest.raises(ValueError, match="token_scale"):
        layer.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=None)
    with pytest.raises(ValueError, match="token_scale"):
        layer.run_post_norm(o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, token_scale=None)
    assert alloc_count == 0

    # Explicit workspace overrides lazy allocation.
    shared_ws = torch.zeros((64,), dtype=torch.uint8)
    layer.run_full_layer(o_attn, resid, post, comb, attn_mix, None, angles=angles, token_scale=scale, workspace=shared_ws)
    assert alloc_count == 0
    assert launch_calls[-1][1]["ws"] is shared_ws
    assert launch_calls[-1][1]["weight_pack"] == "canonical_presplit"
    assert launch_calls[-1][1]["steer_enabled"] is True

    # Missing explicit workspace with self.workspace=None allocates and zeroes a pool workspace.
    layer.run_post_norm(o_attn, resid, post, comb, attn_mix, None, next_norm, angles=angles, token_scale=scale)
    assert alloc_count == 1
    assert launch_calls[-1][1]["ws"].shape == (64,)
    assert int(launch_calls[-1][1]["ws"].sum().item()) == 0

    # Staged megakernel structural signature distinguishes steer_enabled=False vs True.
    sig_off = ds_staged._cute_megakernel_sig(
        SimpleNamespace(cute_megakernel=SimpleNamespace(steer_enabled=False), cute_megakernel_full_layer=True)
    )
    sig_on = ds_staged._cute_megakernel_sig(
        SimpleNamespace(cute_megakernel=SimpleNamespace(steer_enabled=True), cute_megakernel_full_layer=True)
    )
    assert sig_off != sig_on


# ---------------------------------------------------------------------------
# 6. SM120 CUDA real-kernel steering parity (FLARE_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Signed-magnitude ordered BF16 ULP distance between two BF16 tensors."""
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    ua = a.view(torch.uint16).to(torch.int32)
    ub = b.view(torch.uint16).to(torch.int32)
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
    return (oa - ob).abs()


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(1, -1), b.float().reshape(1, -1)
        ).item()
    )


def _combine_shared_and_route_slot_order(
    shared_bf16: torch.Tensor, route_bf16: torch.Tensor
) -> torch.Tensor:
    """Sum shared_out + route_out in deterministic kernel slot order (0..top_k-1)."""
    acc = shared_bf16.to(torch.float32)
    for k_i in range(route_bf16.shape[1]):
        acc = acc + route_bf16[:, k_i, :].to(torch.float32)
    return acc.to(torch.bfloat16)


def _sim_kernel_chunked_dot(x_bf16: torch.Tensor, d_f32: torch.Tensor) -> torch.Tensor:
    """Bit-accurate simulation of the kernel's 40x128 deterministic FP32 dot reduction."""
    m = x_bf16.shape[0]
    chunks = x_bf16.shape[1] // 128
    xf = x_bf16.to(torch.float32).reshape(m, chunks, 16, 8)
    df = d_f32.to(torch.float32).reshape(1, chunks, 16, 8)
    p = xf * df
    lane_sum = ((p[..., 0] + p[..., 1]) + (p[..., 2] + p[..., 3])) + (
        (p[..., 4] + p[..., 5]) + (p[..., 6] + p[..., 7])
    )
    s = lane_sum
    for step in (1, 2, 4, 8):
        idx = torch.arange(16, device=s.device) ^ step
        s = s + s[:, :, idx]
    chunk_dots = s[:, :, 0]
    v = chunk_dots[:, :16] + chunk_dots[:, 16:32]
    v = v.clone()
    v[:, :8] = v[:, :8] + chunk_dots[:, 32:40]
    for step in (1, 2, 4, 8):
        idx = torch.arange(16, device=v.device) ^ step
        v = v + v[:, idx]
    return v[:, 0]


def _ref_steer_shared_chunked(
    shared_bf16: torch.Tensor,
    scale_1d: torch.Tensor,
    alpha_1: torch.Tensor,
    d_f32: torch.Tensor,
) -> torch.Tensor:
    """Exact Point-2 shared-only reference matching the kernel's 40x128 FP32 reduction."""
    out = shared_bf16.clone()
    active = scale_1d != 0.0
    if not bool(active.any().item()):
        return out
    sh_act = shared_bf16[active]
    s_act = scale_1d[active]
    coeff = (s_act * alpha_1.reshape(()).float()) * _sim_kernel_chunked_dot(sh_act, d_f32)
    out[active] = (sh_act.float() - coeff.unsqueeze(-1) * d_f32.unsqueeze(0)).to(torch.bfloat16)
    return out


def _post_mhc_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return (
        post.unsqueeze(-1) * x.unsqueeze(1).float()
        + (comb.unsqueeze(-1) * residual.unsqueeze(2).float()).sum(dim=1)
    ).to(x.dtype)


def _require_sm120_steering_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM120 megakernel steering parity")
    device = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 0):
        pytest.skip(f"W4A8 persistent megakernels require SM120, got {cap}")
    if not (
        mega.w4a8_ffn_megakernel_supports_steering()
        and mega.w4a8_layer_megakernel_supports_steering()
    ):
        pytest.skip("installed b12x W4A8 persistent megakernels do not support inline steering")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    if sm_count * 2 < 120:
        pytest.skip(f"requires >= 60 SMs (grid_ctas >= 120 at cps=2), got {sm_count}")
    return device


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_sm120_w4a8_megakernel_steering_parity_cuda() -> None:
    """Verify SM120 real-kernel parity for PreparedDS41Mxfp4Megakernel and PreparedDS41FullLayerMegakernel.

    Checks:
    - FFN-only: shared-partial-only steering isolation (routed expert output untouched),
      bit-exact ``0 ULP`` identity on ``token_scale == 0`` (``+0.0`` and ``-0.0``),
      ``<= 1`` BF16 ULP parity against the unfused reference, ``attention_gain_delta``
      non-interference, and in-place ``alpha_tensor`` mutation without recompilation.
    - Full-layer (``run_full_layer`` and ``run_post_norm``): attention-only
      ``attention_gain_delta`` (affects Point-1 attention output and does NOT perturb
      Point-2 FFN shared output) and in-place ``alpha_tensor`` mutation without recompilation.
    """
    device = _require_sm120_steering_cuda()

    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.blockscaled import pack_weight
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.kernels.persistent_layer import (
        LAYER_HC,
        LAYER_MIX,
        LAYER_OAK,
        LAYER_ROPE_HALF,
        default_oa_for_intermediate,
        persistent_layer_workspace_layout,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
        persistent_ffn_workspace_layout,
    )

    tokens = 12
    hidden = 5120
    inter = 768
    num_experts = 128
    top_k = 3
    swiglu_limit = 10.0
    routed_scale = 1.0

    g = torch.Generator(device=device).manual_seed(48501)

    # Balanced synthetic W4A8 routed + MXFP8 shared weights so both partials are O(1) in BF16.
    w13_raw = torch.randint(
        0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=g
    )
    w2_raw = torch.randint(
        0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device, generator=g
    )
    w13_sf = torch.randint(
        119, 122, (num_experts, 2 * inter, hidden // 32), dtype=torch.uint8, device=device, generator=g
    )
    w2_sf = torch.randint(
        123, 126, (num_experts, hidden, inter // 32), dtype=torch.uint8, device=device, generator=g
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=swiglu_limit,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    prepared_moe = moe.prepare_weights(
        plan=plan,
        weights=moe.PackedWeights(
            w13=w13_raw,
            w2=w2_raw,
            w13_block_scales=w13_sf.view(torch.float8_e8m0fnu),
            w2_block_scales=w2_sf.view(torch.float8_e8m0fnu),
            w13_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
        ),
    )

    sh_gu_q = (
        torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device, generator=g) * 0.06
    ).to(torch.float8_e4m3fn)
    sh_gu_s = torch.full((2 * inter, hidden // 32), 127, dtype=torch.uint8, device=device)
    sh_gu_w = pack_weight(sh_gu_q, sh_gu_s, recipe="mxfp8")

    sh_dn_q = (
        torch.randn((hidden, inter), dtype=torch.bfloat16, device=device, generator=g) * 0.06
    ).to(torch.float8_e4m3fn)
    sh_dn_s = torch.full((hidden, inter // 32), 127, dtype=torch.uint8, device=device)
    sh_dn_w = pack_weight(sh_dn_q, sh_dn_s, recipe="mxfp8")

    w_router = (
        torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device, generator=g) * 0.05
    ).contiguous()
    cb = (torch.randn((num_experts,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    expert_weights = SimpleNamespace(
        router=w_router,
        correction=cb,
        vision_correction=None,
        experts=prepared_moe,
        shared=SimpleNamespace(gate_up=sh_gu_w, down=sh_dn_w),
    )

    scale_zero_2d = torch.tensor(
        [[0.0], [-0.0]] * (tokens // 2), dtype=torch.float32, device=device
    )
    scale_mix_vals = [0.0, -0.0, 0.0, -0.0, 1.0, 0.5, 1.0, 0.25, 0.0, 1.0, -0.0, 0.75]
    scale_mix_2d = torch.tensor(scale_mix_vals, dtype=torch.float32, device=device).unsqueeze(1)
    scale_mix_1d = scale_mix_2d.squeeze(1).contiguous()
    zero_mask = scale_mix_1d == 0.0
    nz_mask = ~zero_mask

    # -----------------------------------------------------------------------
    # A. PreparedDS41Mxfp4Megakernel (FFN-only): shared-partial-only isolation
    # -----------------------------------------------------------------------
    y_norm = (
        torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=g) * 0.4
    ).contiguous()
    assert mega.PreparedDS41Mxfp4Megakernel.fits(
        y_norm,
        expert_weights,
        top_k=top_k,
        score_func="sqrtsoftplus",
        renormalize=True,
        swiglu_limit=swiglu_limit,
        steering=None,
    )
    ffn_unsteered = mega.PreparedDS41Mxfp4Megakernel(
        y_norm,
        expert_weights,
        session=None,
        top_k=top_k,
        routed_scaling_factor=routed_scale,
        swiglu_limit=swiglu_limit,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=None,
    )
    out_base = ffn_unsteered(y_norm)
    torch.cuda.synchronize(device)

    ffn_ws_layout = persistent_ffn_workspace_layout(inter, max_rows=ffn_unsteered.max_rows)
    sh_off, sh_sz = ffn_ws_layout["shared_out"]
    shared_base = (
        ffn_unsteered.workspace[sh_off : sh_off + sh_sz]
        .view(torch.bfloat16)
        .reshape(ffn_unsteered.max_rows, hidden)[:tokens]
        .clone()
    )
    ro_off, _ = ffn_ws_layout["route_out"]
    route_base = (
        ffn_unsteered.workspace[ro_off : ro_off + tokens * top_k * hidden * 2]
        .view(torch.bfloat16)
        .reshape(tokens, top_k, hidden)
        .clone()
    )
    assert torch.equal(
        out_base.view(torch.uint16),
        _combine_shared_and_route_slot_order(shared_base, route_base).view(torch.uint16),
    )

    # Align d_ffn 50/50 with shared and routed partials so steering combined output diverges sharply.
    sh_unit = shared_base[4].float() / shared_base[4].float().norm().clamp_min(1e-6)
    rt_sum_4 = route_base[4].float().sum(dim=0)
    rt_unit = rt_sum_4 / rt_sum_4.norm().clamp_min(1e-6)
    d_ffn = sh_unit + rt_unit
    d_ffn = (d_ffn / d_ffn.norm().clamp_min(1e-6)).contiguous()
    gain_ffn = (torch.randn((hidden,), dtype=torch.float32, device=device, generator=g) * 0.25).contiguous()
    ffn_steering = LayerSteering(
        alpha_tensor=torch.tensor([0.85], dtype=torch.float32, device=device),
        direction=d_ffn,
        attention_gain_delta=gain_ffn,
    )
    assert mega.PreparedDS41Mxfp4Megakernel.fits(
        y_norm,
        expert_weights,
        top_k=top_k,
        score_func="sqrtsoftplus",
        renormalize=True,
        swiglu_limit=swiglu_limit,
        steering=ffn_steering,
    )
    ffn_steered = mega.PreparedDS41Mxfp4Megakernel(
        y_norm,
        expert_weights,
        session=None,
        top_k=top_k,
        routed_scaling_factor=routed_scale,
        swiglu_limit=swiglu_limit,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=ffn_steering,
    )

    # All-zero (+0.0 / -0.0) token_scale reproduces unsteered output bit-for-bit.
    out_zero = ffn_steered(y_norm, token_scale=scale_zero_2d)
    torch.cuda.synchronize(device)
    assert torch.equal(out_zero.view(torch.uint16), out_base.view(torch.uint16))

    # Mixed zero/nonzero batch: 0 ULP on zero rows, <= 1 BF16 ULP against shared-only reference,
    # and routed expert output stays completely unsteered.
    out_mix = ffn_steered(y_norm, token_scale=scale_mix_2d)
    torch.cuda.synchronize(device)
    assert torch.equal(out_mix[zero_mask].view(torch.uint16), out_base[zero_mask].view(torch.uint16))
    assert not torch.equal(out_mix[nz_mask].view(torch.uint16), out_base[nz_mask].view(torch.uint16))

    sh_chunked = _ref_steer_shared_chunked(
        shared_base, scale_mix_1d, ffn_steering.alpha_tensor, ffn_steering.direction
    )
    out_ref_chunked = _combine_shared_and_route_slot_order(sh_chunked, route_base)
    assert int(_bf16_ulp_diff(out_mix[nz_mask], out_ref_chunked[nz_mask]).max().item()) <= 1

    sh_triton = steer_shared_expert(shared_base, ffn_steering, scale_mix_2d)
    out_ref_triton = _combine_shared_and_route_slot_order(sh_triton, route_base)
    assert _cos_sim(out_mix[nz_mask], out_ref_triton[nz_mask]) > 0.9999
    assert torch.allclose(
        out_mix[nz_mask].float(), out_ref_triton[nz_mask].float(), atol=1e-2, rtol=2 * (2**-7)
    )

    out_wrong_combined = steer_shared_expert(out_base, ffn_steering, scale_mix_2d)
    err_ref = (out_mix[nz_mask].float() - out_ref_triton[nz_mask].float()).abs().max().item()
    err_wrong = (out_mix[nz_mask].float() - out_wrong_combined[nz_mask].float()).abs().max().item()
    assert err_wrong > max(1e-2, 10.0 * err_ref)

    # FFN-only ignores attention_gain_delta and accepts 1D FP32[M] identically without recompiling.
    with kernel_resolution_guard("FFN 1D scale and gain mutation must not recompile"):
        ffn_steering.attention_gain_delta.fill_(5.0)
        out_1d = ffn_steered(y_norm, token_scale=scale_mix_1d)
        torch.cuda.synchronize(device)
    assert torch.equal(out_1d.view(torch.uint16), out_mix.view(torch.uint16))
    ffn_steering.attention_gain_delta.copy_(gain_ffn)

    # In-place alpha_tensor mutation takes effect immediately with zero recompilation.
    with kernel_resolution_guard("FFN in-place alpha_tensor mutation must not recompile"):
        ffn_steering.alpha_tensor.fill_(0.25)
        out_mut = ffn_steered(y_norm, token_scale=scale_mix_2d)
        torch.cuda.synchronize(device)
    assert torch.equal(out_mut[zero_mask].view(torch.uint16), out_base[zero_mask].view(torch.uint16))
    assert not torch.equal(out_mut[nz_mask].view(torch.uint16), out_mix[nz_mask].view(torch.uint16))
    sh_mut_chunked = _ref_steer_shared_chunked(
        shared_base, scale_mix_1d, ffn_steering.alpha_tensor, ffn_steering.direction
    )
    out_mut_ref = _combine_shared_and_route_slot_order(sh_mut_chunked, route_base)
    assert int(_bf16_ulp_diff(out_mut[nz_mask], out_mut_ref[nz_mask]).max().item()) <= 1
    sh_mut_triton = steer_shared_expert(shared_base, ffn_steering, scale_mix_2d)
    assert (
        _cos_sim(
            out_mut[nz_mask],
            _combine_shared_and_route_slot_order(sh_mut_triton, route_base)[nz_mask],
        )
        > 0.9999
    )

    # -----------------------------------------------------------------------
    # B. PreparedDS41FullLayerMegakernel (run_full_layer + run_post_norm)
    # -----------------------------------------------------------------------
    oa = default_oa_for_intermediate(inter)
    num_o_groups = oa // 1024
    wo_a_q = (
        torch.randn((oa, LAYER_OAK), dtype=torch.bfloat16, device=device, generator=g) * 0.08
    ).to(torch.float8_e4m3fn)
    wo_a_s = torch.randint(
        125, 130, (oa, LAYER_OAK // 32), dtype=torch.uint8, device=device, generator=g
    )
    wo_a_w = pack_weight(wo_a_q, wo_a_s, recipe="mxfp8")

    wo_b_q = (
        torch.randn((hidden, oa), dtype=torch.bfloat16, device=device, generator=g) * 0.08
    ).to(torch.float8_e4m3fn)
    wo_b_s = torch.randint(
        125, 130, (hidden, oa // 32), dtype=torch.uint8, device=device, generator=g
    )
    wo_b_w = pack_weight(wo_b_q, wo_b_s, recipe="mxfp8")

    fn = (
        torch.randn((LAYER_MIX, LAYER_HC * hidden), dtype=torch.float32, device=device, generator=g)
        / 64.0
    ).contiguous()
    hc_scale = (torch.randn((3,), dtype=torch.float32, device=device, generator=g) / 3.0).contiguous()
    hc_base = (torch.randn((LAYER_MIX,), dtype=torch.float32, device=device, generator=g) / 5.0).contiguous()
    ffn_norm = (
        torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()
    next_norm = (
        torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()

    layer_weights = SimpleNamespace(
        experts=expert_weights,
        attention={"output": SimpleNamespace(wo_a=wo_a_w, wo_b=wo_b_w)},
        residual={
            "hc_ffn_fn": fn,
            "hc_ffn_scale": hc_scale,
            "hc_ffn_base": hc_base,
            "ffn_norm.weight": ffn_norm,
        },
    )

    o_attn = (
        torch.randn((tokens, num_o_groups * LAYER_OAK), dtype=torch.bfloat16, device=device, generator=g)
        * 0.4
    ).contiguous()
    angles_raw = (
        torch.randn((tokens, LAYER_ROPE_HALF), dtype=torch.float32, device=device, generator=g) * 2.0
    )
    angles = torch.cat((torch.cos(angles_raw), torch.sin(angles_raw)), dim=-1).contiguous()
    resid0 = (
        torch.randn((tokens, LAYER_HC, hidden), dtype=torch.bfloat16, device=device, generator=g) * 0.3
    ).contiguous()
    attn_post = (
        torch.rand((tokens, LAYER_HC), dtype=torch.float32, device=device, generator=g) * 1.4 + 0.2
    ).contiguous()
    attn_comb = torch.softmax(
        torch.randn((tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device, generator=g),
        dim=-1,
    ).contiguous()
    attn_pre = (
        torch.rand((tokens, LAYER_HC), dtype=torch.float32, device=device, generator=g) * 0.8 + 0.1
    ).contiguous()

    assert mega.PreparedDS41FullLayerMegakernel.fits(
        y_norm,
        layer_weights,
        top_k=top_k,
        score_func="sqrtsoftplus",
        renormalize=True,
        swiglu_limit=swiglu_limit,
        world_size=1,
        steering=None,
    )
    layer_unsteered = mega.PreparedDS41FullLayerMegakernel(
        y_norm,
        layer_weights,
        session=None,
        top_k=top_k,
        routed_scaling_factor=routed_scale,
        swiglu_limit=swiglu_limit,
        has_image_mask=False,
        has_valid_tokens=False,
        world_size=1,
        steering=None,
    )
    out_l_base, (r1_base, _, _), _ = layer_unsteered.run_full_layer(
        o_attn, resid0, attn_post, attn_comb, attn_pre, None, angles=angles, token_scale=None
    )
    torch.cuda.synchronize(device)

    layer_ws_layout = persistent_layer_workspace_layout(
        intermediate=inter, max_rows=layer_unsteered.max_rows, oa=oa, full_tail=True
    )
    ya_off, ya_sz = layer_ws_layout["y_attn"]
    lsh_off, lsh_sz = layer_ws_layout["shared_out"]
    y_attn_base = (
        layer_unsteered.workspace[ya_off : ya_off + ya_sz]
        .view(torch.bfloat16)
        .reshape(layer_unsteered.max_rows, hidden)[:tokens]
        .clone()
    )
    shared_l_base = (
        layer_unsteered.workspace[lsh_off : lsh_off + lsh_sz]
        .view(torch.bfloat16)
        .reshape(layer_unsteered.max_rows, hidden)[:tokens]
        .clone()
    )
    (nr_base, nn_base, pq_base), _ = layer_unsteered.run_post_norm(
        o_attn, resid0, attn_post, attn_comb, attn_pre, None, next_norm, angles=angles, token_scale=None
    )
    torch.cuda.synchronize(device)
    assert pq_base is None

    # Align d_layer 50/50 with Point-1 y_attn and Point-2 shared_out so alpha mutations strongly affect both.
    ya_unit = y_attn_base[4].float() / y_attn_base[4].float().norm().clamp_min(1e-6)
    lsh_unit = shared_l_base[4].float() / shared_l_base[4].float().norm().clamp_min(1e-6)
    d_layer = ya_unit + lsh_unit
    d_layer = (d_layer / d_layer.norm().clamp_min(1e-6)).contiguous()
    gain_layer = (
        torch.randn((hidden,), dtype=torch.float32, device=device, generator=g) * 0.25
    ).contiguous()
    layer_steering = LayerSteering(
        alpha_tensor=torch.tensor([0.85], dtype=torch.float32, device=device),
        direction=d_layer,
        attention_gain_delta=gain_layer,
    )

    assert mega.PreparedDS41FullLayerMegakernel.fits(
        y_norm,
        layer_weights,
        top_k=top_k,
        score_func="sqrtsoftplus",
        renormalize=True,
        swiglu_limit=swiglu_limit,
        world_size=1,
        steering=layer_steering,
    )
    layer_steered = mega.PreparedDS41FullLayerMegakernel(
        y_norm,
        layer_weights,
        session=None,
        top_k=top_k,
        routed_scaling_factor=routed_scale,
        swiglu_limit=swiglu_limit,
        has_image_mask=False,
        has_valid_tokens=False,
        world_size=1,
        steering=layer_steering,
    )
    layer_sh_only = mega.PreparedDS41FullLayerMegakernel(
        y_norm,
        layer_weights,
        session=None,
        top_k=top_k,
        routed_scaling_factor=0.0,
        swiglu_limit=swiglu_limit,
        has_image_mask=False,
        has_valid_tokens=False,
        world_size=1,
        steering=layer_steering,
    )

    # 1. run_full_layer: Point-1 attention path applies attention_gain_delta; zero rows stay unsteered.
    out_l_mix, (r1_mix, fpo_mix, fc_mix), fp_mix = layer_steered.run_full_layer(
        o_attn, resid0, attn_post, attn_comb, attn_pre, None, angles=angles, token_scale=scale_mix_2d
    )
    torch.cuda.synchronize(device)
    y_attn_mix = (
        layer_steered.workspace[ya_off : ya_off + ya_sz]
        .view(torch.bfloat16)
        .reshape(layer_steered.max_rows, hidden)[:tokens]
        .clone()
    )
    r1_ref = _post_mhc_ref(
        steer_attention(y_attn_mix, layer_steering, scale_mix_2d), resid0, attn_post, attn_comb
    )
    r1_no_gain = _post_mhc_ref(
        steer_shared_expert(y_attn_mix, layer_steering, scale_mix_2d), resid0, attn_post, attn_comb
    )
    assert _cos_sim(r1_mix[zero_mask], r1_base[zero_mask]) > 0.99999
    assert _cos_sim(out_l_mix[zero_mask], out_l_base[zero_mask]) > 0.999
    assert _cos_sim(r1_mix[nz_mask], r1_ref[nz_mask]) > 0.9998
    assert not torch.equal(r1_mix[nz_mask].view(torch.uint16), r1_base[nz_mask].view(torch.uint16))
    err_gain_ok = (r1_mix[nz_mask].float() - r1_ref[nz_mask].float()).abs().max().item()
    err_gain_missing = (r1_mix[nz_mask].float() - r1_no_gain[nz_mask].float()).abs().max().item()
    assert err_gain_missing > max(1e-2, 10.0 * err_gain_ok)

    # 2. Point-2 gain isolation on full-layer (routed_scaling_factor=0.0): gain_delta does NOT perturb FFN.
    out_sh_mix, *_ = layer_sh_only.run_full_layer(
        o_attn, resid0, attn_post, attn_comb, attn_pre, None, angles=angles, token_scale=scale_mix_2d
    )
    torch.cuda.synchronize(device)
    shared_sh_mix = (
        layer_sh_only.workspace[lsh_off : lsh_off + lsh_sz]
        .view(torch.bfloat16)
        .reshape(layer_sh_only.max_rows, hidden)[:tokens]
        .clone()
    )
    assert torch.equal(out_sh_mix[zero_mask].view(torch.uint16), shared_sh_mix[zero_mask].view(torch.uint16))
    sh_ok_chunked = _ref_steer_shared_chunked(
        shared_sh_mix, scale_mix_1d, layer_steering.alpha_tensor, layer_steering.direction
    )
    assert int(_bf16_ulp_diff(out_sh_mix[nz_mask], sh_ok_chunked[nz_mask]).max().item()) <= 1
    sh_ok_triton = steer_shared_expert(shared_sh_mix, layer_steering, scale_mix_2d)
    sh_wrong_gain = steer_attention(shared_sh_mix, layer_steering, scale_mix_2d)
    assert _cos_sim(out_sh_mix[nz_mask], sh_ok_triton[nz_mask]) > 0.9999
    err_ffn_ok = (out_sh_mix[nz_mask].float() - sh_ok_triton[nz_mask].float()).abs().max().item()
    err_ffn_wrong = (out_sh_mix[nz_mask].float() - sh_wrong_gain[nz_mask].float()).abs().max().item()
    assert err_ffn_wrong > max(1e-2, 10.0 * err_ffn_ok)

    # 3. run_post_norm parity with fused Post-FFN mHC + next-layer Pre-Attn RMSNorm.
    (nr_mix, nn_mix, pq_mix), fp_pn_mix = layer_steered.run_post_norm(
        o_attn, resid0, attn_post, attn_comb, attn_pre, None, next_norm, angles=angles, token_scale=scale_mix_2d
    )
    torch.cuda.synchronize(device)
    assert pq_mix is None
    ref_nr_mix = _post_mhc_ref(out_l_mix, r1_mix, fpo_mix, fc_mix)
    ref_y_mix = (fp_mix.unsqueeze(-1) * ref_nr_mix.float()).sum(dim=1).to(torch.bfloat16)
    ref_nn_mix = (
        next_norm.float()
        * (
            ref_y_mix.float()
            * torch.rsqrt(ref_y_mix.float().square().mean(dim=-1, keepdim=True) + layer_steered.norm_eps)
        )
    ).to(torch.bfloat16)
    assert _cos_sim(nr_mix, ref_nr_mix) > 0.999
    assert _cos_sim(nn_mix, ref_nn_mix) > 0.999
    assert _cos_sim(nr_mix[zero_mask], nr_base[zero_mask]) > 0.999
    assert _cos_sim(nn_mix[zero_mask], nn_base[zero_mask]) > 0.999
    assert not torch.equal(nr_mix[nz_mask].view(torch.uint16), nr_base[nz_mask].view(torch.uint16))
    assert not torch.equal(nn_mix[nz_mask].view(torch.uint16), nn_base[nz_mask].view(torch.uint16))
    assert (fp_pn_mix - fp_mix).abs().max().item() < 2e-3

    # 4. In-place alpha_tensor mutation takes effect on both run_full_layer and run_post_norm without recompiling.
    with kernel_resolution_guard("full-layer in-place alpha_tensor mutation must not recompile"):
        layer_steering.alpha_tensor.fill_(0.20)
        out_l_mut, (r1_mut, fpo_mut, fc_mut), fp_mut = layer_steered.run_full_layer(
            o_attn, resid0, attn_post, attn_comb, attn_pre, None, angles=angles, token_scale=scale_mix_2d
        )
        torch.cuda.synchronize(device)
        y_attn_mut = (
            layer_steered.workspace[ya_off : ya_off + ya_sz]
            .view(torch.bfloat16)
            .reshape(layer_steered.max_rows, hidden)[:tokens]
            .clone()
        )
        (nr_mut, nn_mut, _), _ = layer_steered.run_post_norm(
            o_attn, resid0, attn_post, attn_comb, attn_pre, None, next_norm, angles=angles, token_scale=scale_mix_2d
        )
        torch.cuda.synchronize(device)

    r1_mut_ref = _post_mhc_ref(
        steer_attention(y_attn_mut, layer_steering, scale_mix_2d), resid0, attn_post, attn_comb
    )
    assert _cos_sim(r1_mut[zero_mask], r1_base[zero_mask]) > 0.99999
    assert _cos_sim(r1_mut[nz_mask], r1_mut_ref[nz_mask]) > 0.9998
    assert not torch.equal(r1_mut[nz_mask].view(torch.uint16), r1_mix[nz_mask].view(torch.uint16))

    ref_nr_mut = _post_mhc_ref(out_l_mut, r1_mut, fpo_mut, fc_mut)
    ref_y_mut = (fp_mut.unsqueeze(-1) * ref_nr_mut.float()).sum(dim=1).to(torch.bfloat16)
    ref_nn_mut = (
        next_norm.float()
        * (
            ref_y_mut.float()
            * torch.rsqrt(ref_y_mut.float().square().mean(dim=-1, keepdim=True) + layer_steered.norm_eps)
        )
    ).to(torch.bfloat16)
    assert _cos_sim(nr_mut, ref_nr_mut) > 0.999
    assert _cos_sim(nn_mut, ref_nn_mut) > 0.999
    assert not torch.equal(nr_mut[nz_mask].view(torch.uint16), nr_mix[nz_mask].view(torch.uint16))
    assert not torch.equal(nn_mut[nz_mask].view(torch.uint16), nn_mix[nz_mask].view(torch.uint16))
