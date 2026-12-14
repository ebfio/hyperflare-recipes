# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU verification suite for inline steering in DS41 W4A8 persistent megakernels.

Covers:
1. Runtime ``inspect.signature`` capability probing (``w4a8_{layer,ffn}_megakernel_supports_steering``).
2. Decoder megakernel selection gating across steered/unsteered layers and TrellisMX fail-closed.
3. Fail-closed ``token_scale`` and bound steering tensor validation (never accepting Python floats).
4. FFN-only inline steering (eliminating the dead-code external ``steer_shared_expert`` bug on
   combined ``routed + shared`` outputs).
5. Custom-op schema, ``register_fake`` / ``FakeTensorMode`` / ``torch.compile`` tensor-only
   ``alpha_tensor`` rebinding, and mixed ``L=3 -> L=4`` / ``L=36 -> L=37`` ``post_norm`` linking.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import ds41_mxfp4_megakernel as mega
from hyperflare_recipes.components import ds41_trellismx_megakernel as tmx_mega
from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41 import staged as ds_staged
from hyperflare_recipes.recipes.deepseek41.steering import LayerSteering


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
