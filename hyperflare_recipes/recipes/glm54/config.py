# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration, GlmLoop 78->106 virtual topology, and ModelOpt quantization resolution for GLM-5.4."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re

from hyperflare_recipes.components.fp8_indexer import (
    GLM_DSA_INDEX_RECORD_BYTES,
    GLM_DSA_MLA_RECORD_BYTES,
    GLM_DSA_PAGE_TOKENS,
    GlmDsaIndexerSchedule,
    build_glm_dsa_indexer_schedule,
)
from ignition.preparation.quantization import quantized_layers

ARCHITECTURE = "GlmLoopForConditionalGeneration"
MODEL_TYPE = "glm_loop"
TEXT_MODEL_TYPE = "glm_loop_text"
PAGE_TOKENS = GLM_DSA_PAGE_TOKENS
MLA_RECORD_BYTES = GLM_DSA_MLA_RECORD_BYTES
INDEX_RECORD_BYTES = GLM_DSA_INDEX_RECORD_BYTES
DAMP_GATE_RMS_NORM_EPS = 1e-6
DEFAULT_LOOP_SWA_WINDOW = 128

_ALWAYS_UNQUANTIZED_PATTERNS = (
    "lm_head",
    "loop_region_gate_*",
    "model.language_model.embed_tokens",
    "model.language_model.norm",
    "model.embed_tokens",
    "model.norm",
    "*visual*",
    "*layernorm*",
    "*.k_norm",
    "*.mlp.gate",
    "*.eh_proj",
    "*.enorm",
    "*.hnorm",
    "*.shared_head.norm",
    "*.shared_head.head",
)


def matches_modelopt_ignore(prefix: str, ignore_patterns: Iterable[str]) -> bool:
    """Return True if ``prefix`` matches any ModelOpt ignore rule."""
    weight_name = f"{prefix}.weight"
    for raw in ignore_patterns:
        if not isinstance(raw, str) or not raw:
            continue
        pat = raw.strip()
        if pat.startswith("re:"):
            regex = pat[3:]
            if re.search(regex, prefix) or re.search(regex, weight_name):
                return True
            continue
        if pat == prefix or pat == weight_name:
            return True
        if pat.endswith(".weight") and pat[:-7] == prefix:
            return True
        if fnmatchcase(prefix, pat) or fnmatchcase(weight_name, pat):
            return True
        if "*" not in pat and "?" not in pat and "[" not in pat:
            if prefix.endswith("." + pat) or f".{pat}." in f".{prefix}.":
                return True
    return False


class SingleFormatQuantizedLayers(Mapping[str, dict]):
    """Mapping adapter for single-format ModelOpt NVFP4 + ignore configs."""

    def __init__(
        self,
        *,
        quant_algo: str = "NVFP4",
        group_size: int = 16,
        ignore: Iterable[str] = (),
        known_prefixes: Iterable[str] | None = None,
    ):
        if quant_algo not in ("NVFP4", "W4A16_NVFP4"):
            raise ValueError(f"unsupported single-format ModelOpt quant_algo: {quant_algo!r}")
        if int(group_size) != 16:
            raise ValueError(f"NVFP4 requires group_size == 16, got {group_size!r}")
        self.quant_algo = quant_algo
        self.group_size = 16
        self.ignore = tuple(dict.fromkeys((*_ALWAYS_UNQUANTIZED_PATTERNS, *(str(p) for p in ignore))))
        self._entry = {"quant_algo": self.quant_algo, "group_size": self.group_size}
        self._known = (
            None
            if known_prefixes is None
            else frozenset(p for p in known_prefixes if not matches_modelopt_ignore(p, self.ignore))
        )

    def is_quantized(self, prefix: str) -> bool:
        if not isinstance(prefix, str) or not prefix:
            return False
        if matches_modelopt_ignore(prefix, self.ignore):
            return False
        if self._known is not None:
            return prefix in self._known
        return True

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.is_quantized(key)

    def __getitem__(self, key: str) -> dict:
        if not self.is_quantized(key):
            raise KeyError(key)
        return dict(self._entry)

    def get(self, key: str, default=None):
        return dict(self._entry) if self.is_quantized(key) else default

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._known or ()))

    def __len__(self) -> int:
        return len(self._known or ())


def resolve_glm54_quantization(
    config: Mapping[str, object],
    *,
    tensor_names: Iterable[str] | None = None,
) -> Mapping[str, dict]:
    """Resolve ``modelopt_mixed`` ``quantized_layers`` or single-format NVFP4 + ``ignore``."""
    quant = config.get("quantization_config")
    if not isinstance(quant, Mapping):
        raise ValueError("missing quantization_config in GlmLoop config.json")
    if quant.get("kv_cache_quant_algo") is not None:
        raise ValueError(f"expected unquantized KV in quantization_config, got {quant.get('kv_cache_quant_algo')!r}")

    algo = quant.get("quant_algo")
    if algo == "MIXED_PRECISION" and isinstance(quant.get("quantized_layers"), Mapping):
        return quantized_layers(config)

    method = quant.get("quant_method", "modelopt")
    if method not in ("modelopt", "modelopt_mixed", "nvfp4") or algo not in ("NVFP4", "W4A16_NVFP4"):
        raise ValueError(f"unsupported GlmLoop quantization_config: method={method!r}, quant_algo={algo!r}")

    group_size = int(quant.get("group_size", 16))
    ignore = list(quant.get("ignore") or quant.get("exclude_modules") or ())

    known_prefixes: set[str] | None = None
    if tensor_names is not None:
        names = set(tensor_names)
        known_prefixes = set()
        for name in names:
            for sfx in (".weight_scale", ".weight_scale_2"):
                if name.endswith(sfx):
                    prefix = name[: -len(sfx)]
                    known_prefixes.add(prefix)
                    if ".mlp.experts." in prefix:
                        known_prefixes.add(prefix.split(".mlp.experts.", 1)[0] + ".mlp.experts")
                    break
    return SingleFormatQuantizedLayers(
        quant_algo=str(algo),
        group_size=group_size,
        ignore=ignore,
        known_prefixes=known_prefixes,
    )


@dataclass(frozen=True)
class GlmLoopLayout:
    """Exact GlmLoop physical (78) -> virtual (106) layer layout, region boundaries, and indexer schedule."""

    num_physical_layers: int
    loop_start_layer: int
    loop_end_layer: int
    loop_cycles: int
    loop_swa_window: int
    indexer_schedule: GlmDsaIndexerSchedule

    def __post_init__(self) -> None:
        if self.num_physical_layers < 1:
            raise ValueError("num_physical_layers must be positive")
        if not (0 <= self.loop_start_layer < self.loop_end_layer <= self.num_physical_layers):
            raise ValueError(
                f"invalid loop bounds [{self.loop_start_layer}, {self.loop_end_layer}) "
                f"for {self.num_physical_layers} physical layers"
            )
        if self.loop_cycles < 2:
            raise ValueError(f"GlmLoop requires loop_cycles >= 2, got {self.loop_cycles}")
        if self.loop_swa_window < 1:
            raise ValueError(f"GlmLoop requires positive loop_swa_window, got {self.loop_swa_window}")
        if len(self.indexer_schedule.target_types) != self.num_physical_layers:
            raise ValueError("indexer_schedule length must match num_physical_layers")
        if self.indexer_schedule.target_types[self.loop_start_layer] != "full":
            raise ValueError(
                f"GlmLoop loop_start_layer {self.loop_start_layer} must be a full-indexer anchor layer"
            )
        if self.loop_end_layer < self.num_physical_layers and self.indexer_schedule.target_types[self.loop_end_layer] != "full":
            raise ValueError(
                f"GlmLoop coda start physical layer {self.loop_end_layer} must be a full-indexer anchor layer"
            )

    @property
    def prelude_layers(self) -> int:
        return self.loop_start_layer

    @property
    def loop_body_layers(self) -> int:
        return self.loop_end_layer - self.loop_start_layer

    @property
    def coda_layers(self) -> int:
        return self.num_physical_layers - self.loop_end_layer

    @property
    def effective_layers(self) -> int:
        return self.num_physical_layers + (self.loop_cycles - 1) * self.loop_body_layers

    @property
    def num_virtual_layers(self) -> int:
        return self.effective_layers

    @property
    def num_swa_layers(self) -> int:
        return (self.loop_cycles - 1) * self.loop_body_layers

    @property
    def num_damp_gates(self) -> int:
        return self.loop_cycles

    @property
    def region_boundaries(self) -> tuple[int, ...]:
        """Virtual slot indices immediately preceded by ``_enter_region(region=r)`` (``(26, 54, 82)``)."""
        return tuple(self.loop_start_layer + r * self.loop_body_layers for r in range(self.loop_cycles + 1))

    @property
    def cycle0_anchor_slots(self) -> tuple[int, ...]:
        """Full-indexer virtual slots in Cycle 0 (``(26, 30, 34, 38, 42, 46, 50)``)."""
        return tuple(
            p
            for p in range(self.loop_start_layer, self.loop_end_layer)
            if self.indexer_schedule.target_types[p] == "full"
        )

    @property
    def full_indexer_physical_layers(self) -> tuple[int, ...]:
        return tuple(
            p for p, kind in enumerate(self.indexer_schedule.target_types) if kind == "full"
        )

    @property
    def full_indexer_virtual_slots(self) -> tuple[int, ...]:
        return tuple(s for s in range(self.effective_layers) if self.slot_runs_full_indexer(s))

    def _check_slot(self, slot: int) -> int:
        s = int(slot)
        if not 0 <= s < self.effective_layers:
            raise IndexError(f"virtual slot {s} out of range [0, {self.effective_layers})")
        return s

    def region_index_before_slot(self, slot: int) -> int | None:
        s = self._check_slot(slot)
        boundaries = self.region_boundaries
        for r, b in enumerate(boundaries):
            if s == b:
                return r
        return None

    def slot_to_physical(self, slot: int) -> int:
        s = self._check_slot(slot)
        loop_total = self.loop_cycles * self.loop_body_layers
        if s < self.loop_start_layer:
            return s
        if s < self.loop_start_layer + loop_total:
            return self.loop_start_layer + (s - self.loop_start_layer) % self.loop_body_layers
        return self.loop_end_layer + (s - (self.loop_start_layer + loop_total))

    def slot_cycle(self, slot: int) -> int:
        s = self._check_slot(slot)
        loop_total = self.loop_cycles * self.loop_body_layers
        if self.loop_start_layer <= s < self.loop_start_layer + loop_total:
            return (s - self.loop_start_layer) // self.loop_body_layers
        return 0

    def is_later_cycle(self, slot: int) -> bool:
        return self.slot_cycle(slot) > 0

    def slot_loop_idx(self, slot: int) -> int | None:
        """Return ``0..num_swa_layers-1`` SWA ring plane index for later loop cycles, else ``None``."""
        s = self._check_slot(slot)
        cycle = self.slot_cycle(s)
        if cycle <= 0:
            return None
        offset_in_body = (s - self.loop_start_layer) % self.loop_body_layers
        return (cycle - 1) * self.loop_body_layers + offset_in_body

    def slot_region_name(self, slot: int) -> str:
        s = self._check_slot(slot)
        if s < self.loop_start_layer:
            return "prelude"
        loop_total = self.loop_cycles * self.loop_body_layers
        if s < self.loop_start_layer + loop_total:
            return f"loop_cycle_{self.slot_cycle(s)}"
        return "coda"

    def slot_runs_full_indexer(self, slot: int) -> bool:
        s = self._check_slot(slot)
        if self.is_later_cycle(s):
            return False
        return self.indexer_schedule.target_types[self.slot_to_physical(s)] == "full"

    def slot_anchor_slot(self, slot: int) -> int:
        """Return the virtual slot whose full-indexer selection governs ``slot``.

        For Cycle-1 slots ``54..81``, returns the retained Cycle-0 anchor slot in
        ``(26, 30, 34, 38, 42, 46, 50)`` corresponding to ``phys = slot_to_physical(slot)``.
        """
        s = self._check_slot(slot)
        if self.is_later_cycle(s):
            phys = self.slot_to_physical(s)
            for p in range(phys, self.loop_start_layer - 1, -1):
                if self.indexer_schedule.target_types[p] == "full":
                    return p
            raise RuntimeError(f"no Cycle-0 full-indexer anchor for physical layer {phys}")
        for cur in range(s, -1, -1):
            if self.slot_runs_full_indexer(cur):
                return cur
        raise RuntimeError(f"no full-indexer anchor at or before virtual slot {s}")


@dataclass(frozen=True)
class Glm54Config:
    """Validated ``GlmLoopForConditionalGeneration`` text configuration for GLM-5.4."""

    raw: dict
    text_raw: dict
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_nextn_predict_layers: int
    first_k_dense_replace: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    rms_norm_eps: float
    damp_norm_eps: float
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    index_norm_eps: float
    rope_theta: float
    rope_interleave: bool
    mrope_section: tuple[int, ...]
    attention_scaling: float
    softmax_scale: float
    max_position_embeddings: int
    eos_token_ids: tuple[int, ...]
    mlp_layer_types: tuple[str, ...]
    indexer_schedule: GlmDsaIndexerSchedule
    layout: GlmLoopLayout
    vision_config: dict | None = None
    language_model_only: bool = False
    draft: object | None = None

    @property
    def vision_enabled(self) -> bool:
        return not self.language_model_only

    @property
    def text(self) -> dict:
        """Unwrapped text_config dict required by shared DFlash2 components."""
        return self.text_raw

    @property
    def effective_layers(self) -> int:
        return self.layout.effective_layers

    @property
    def target_moe_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.mlp_layer_types) if kind == "sparse")

    @property
    def mtp_layer_index(self) -> int:
        return self.num_hidden_layers

    @classmethod
    def load(cls, snapshot: str | Path, *, language_model_only: bool = False) -> Glm54Config:
        return cls.from_dict(
            json.loads((Path(snapshot) / "config.json").read_text()),
            language_model_only=language_model_only,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, object], *, language_model_only: bool = False) -> Glm54Config:
        raw = dict(data)
        if raw.get("model_type") != MODEL_TYPE or raw.get("architectures") != [ARCHITECTURE]:
            raise ValueError(
                f"GLM-5.4 recipe requires model_type={MODEL_TYPE!r} and architectures=[{ARCHITECTURE!r}]"
            )
        tc_obj = raw.get("text_config")
        if not isinstance(tc_obj, Mapping):
            raise ValueError("GlmLoopForConditionalGeneration config.json requires a text_config mapping")
        tc = dict(tc_obj)
        tc_model_type = tc.get("model_type")
        if tc_model_type is not None and tc_model_type not in (TEXT_MODEL_TYPE, MODEL_TYPE):
            raise ValueError(f"unsupported GlmLoop text_config.model_type {tc_model_type!r}")

        vocab_size = int(tc.get("vocab_size", 154880))
        hidden_size = int(tc.get("hidden_size", 6144))
        intermediate_size = int(tc.get("intermediate_size", 12288))
        moe_intermediate_size = int(tc.get("moe_intermediate_size", 2048))
        num_hidden_layers = int(tc.get("num_hidden_layers", 78))
        num_nextn_predict_layers = int(tc.get("num_nextn_predict_layers", 1))
        first_k_dense_replace = int(tc.get("first_k_dense_replace", 3))
        num_attention_heads = int(tc.get("num_attention_heads", 64))
        q_lora_rank = int(tc.get("q_lora_rank", 2048))
        kv_lora_rank = int(tc.get("kv_lora_rank", 512))
        qk_nope_head_dim = int(tc.get("qk_nope_head_dim", 192))
        qk_rope_head_dim = int(tc.get("qk_rope_head_dim", 64))
        v_head_dim = int(tc.get("v_head_dim", 256))
        if (
            num_attention_heads != 64
            or kv_lora_rank != 512
            or qk_nope_head_dim != 192
            or qk_rope_head_dim != 64
            or v_head_dim != 256
        ):
            raise ValueError(
                "GlmLoop MLA geometry must be 64 heads, kv_lora_rank=512, "
                "qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256"
            )

        n_routed_experts = int(tc.get("n_routed_experts", tc.get("num_experts", 256)))
        n_shared_experts = int(tc.get("n_shared_experts", 1))
        num_experts_per_tok = int(tc.get("num_experts_per_tok", 8))
        if (
            hidden_size != 6144
            or moe_intermediate_size != 2048
            or n_routed_experts != 256
            or num_experts_per_tok != 8
        ):
            raise ValueError(
                "GlmLoop SM103 Parallax geometry requires hidden_size=6144, "
                "moe_intermediate_size=2048, n_routed_experts=256, num_experts_per_tok=8; "
                f"got ({hidden_size}, {moe_intermediate_size}, {n_routed_experts}, {num_experts_per_tok})"
            )
        routed_scaling_factor = float(tc.get("routed_scaling_factor", 2.5))
        rms_norm_eps = float(tc.get("rms_norm_eps", 1e-5))

        index_n_heads = int(tc.get("index_n_heads", 32))
        index_head_dim = int(tc.get("index_head_dim", 128))
        index_topk = int(tc.get("index_topk", 2048))
        if (index_n_heads, index_head_dim, index_topk) != (32, 128, 2048):
            raise ValueError("GlmLoop indexer requires 32 heads, 128 dim, topk=2048")

        rope_params = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 8_000_000.0)))
        rope_interleave = bool(tc.get("rope_interleave", rope_params.get("rope_interleave", True)))
        if not rope_interleave:
            raise ValueError("GlmLoop requires interleaved RoPE (rope_interleave=True)")
        rope_type = rope_params.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"unsupported GlmLoop rope_type {rope_type!r}; only 'default' rotary embeddings are implemented"
            )
        raw_mrope = rope_params.get("mrope_section", (8, 12, 12))
        mrope_section = tuple(int(x) for x in raw_mrope) if isinstance(raw_mrope, (list, tuple)) else (8, 12, 12)
        if len(mrope_section) != 3 or any(x < 0 for x in mrope_section) or sum(mrope_section) != qk_rope_head_dim // 2:
            raise ValueError(
                f"GlmLoop mrope_section must be 3 non-negative ints summing to {qk_rope_head_dim // 2}, "
                f"got {mrope_section!r}"
            )

        base_scale = (qk_nope_head_dim + qk_rope_head_dim) ** (-0.5)
        max_pos = int(tc.get("max_position_embeddings", 1_048_576))
        raw_eos = raw.get("eos_token_id", tc.get("eos_token_id", 154820))
        eos_ids = tuple(int(x) for x in raw_eos) if isinstance(raw_eos, list) else (int(raw_eos),)

        raw_mlp_types = tc.get("mlp_layer_types")
        if raw_mlp_types is None:
            n_dense = min(first_k_dense_replace, num_hidden_layers)
            mlp_types = ("dense",) * n_dense + ("sparse",) * (num_hidden_layers - n_dense)
        else:
            mlp_types = tuple(str(x) for x in raw_mlp_types)
        if len(mlp_types) != num_hidden_layers:
            raise ValueError("mlp_layer_types length must match num_hidden_layers")

        # Support both official RadixArk/GLM-5.4-NVFP4 (loop_prelude_layers / loop_layers / loop_coda_layers)
        # and explicit (loop_start_layer / loop_end_layer) fields.
        if "loop_prelude_layers" in tc or "loop_layers" in tc:
            prelude = int(tc.get("loop_prelude_layers", 26))
            loop_len = int(tc.get("loop_layers", 28))
            coda = int(tc.get("loop_coda_layers", num_hidden_layers - prelude - loop_len))
            if prelude + loop_len + coda != num_hidden_layers:
                raise ValueError(
                    f"GlmLoop prelude ({prelude}) + loop ({loop_len}) + coda ({coda}) "
                    f"!= num_hidden_layers ({num_hidden_layers})"
                )
            loop_start = prelude
            loop_end = prelude + loop_len
        else:
            loop_start = int(tc.get("loop_start_layer", 26))
            loop_end = int(tc.get("loop_end_layer", 54))
        loop_cycles = int(tc.get("loop_cycles", 2))
        loop_swa_window = int(tc.get("loop_swa_window", DEFAULT_LOOP_SWA_WINDOW))

        tc_sched = dict(tc)
        if "indexer_types" not in tc_sched and "index_topk_pattern" not in tc_sched and "index_skip_topk_offset" not in tc_sched:
            tc_sched["indexer_types"] = [
                "full" if (i < 3 or (i - 2) % 4 == 0) else "shared"
                for i in range(num_hidden_layers)
            ]
        schedule = build_glm_dsa_indexer_schedule(
            tc_sched,
            include_mtp=False,
            index_share_for_mtp_iteration=True,
        )
        layout = GlmLoopLayout(
            num_physical_layers=num_hidden_layers,
            loop_start_layer=loop_start,
            loop_end_layer=loop_end,
            loop_cycles=loop_cycles,
            loop_swa_window=loop_swa_window,
            indexer_schedule=schedule,
        )

        vc_obj = raw.get("vision_config")
        vision_config: dict | None = None
        if vc_obj is not None:
            if not isinstance(vc_obj, Mapping):
                raise ValueError("GlmLoopForConditionalGeneration vision_config must be a mapping")
            vc = dict(vc_obj)
            if not language_model_only:
                if int(vc.get("out_hidden_size", hidden_size)) != hidden_size:
                    raise ValueError(
                        f"GlmLoop vision_config.out_hidden_size ({vc.get('out_hidden_size')}) "
                        f"must match text hidden_size ({hidden_size})"
                    )
                if (
                    int(vc.get("depth", 24)) != 24
                    or int(vc.get("hidden_size", 1024)) != 1024
                    or int(vc.get("num_heads", 16)) != 16
                    or int(vc.get("intermediate_size", 4096)) != 4096
                    or int(vc.get("projection_intermediate_size", 10240)) != 10240
                    or int(vc.get("patch_size", 14)) != 14
                    or int(vc.get("temporal_patch_size", 2)) != 2
                    or int(vc.get("spatial_merge_size", 2)) != 2
                    or int(vc.get("in_channels", 3)) != 3
                ):
                    raise ValueError("GlmLoop vision_config geometry differs from the GLM-5.4 contract")
            vision_config = vc

        return cls(
            raw=raw,
            text_raw=tc,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_nextn_predict_layers=num_nextn_predict_layers,
            first_k_dense_replace=first_k_dense_replace,
            num_attention_heads=num_attention_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            n_routed_experts=n_routed_experts,
            n_shared_experts=n_shared_experts,
            num_experts_per_tok=num_experts_per_tok,
            routed_scaling_factor=routed_scaling_factor,
            rms_norm_eps=rms_norm_eps,
            damp_norm_eps=DAMP_GATE_RMS_NORM_EPS,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            index_norm_eps=1e-6,
            rope_theta=rope_theta,
            rope_interleave=rope_interleave,
            mrope_section=mrope_section,
            attention_scaling=1.0,
            softmax_scale=float(base_scale),
            max_position_embeddings=max_pos,
            eos_token_ids=eos_ids,
            mlp_layer_types=mlp_types,
            indexer_schedule=schedule,
            layout=layout,
            vision_config=vision_config,
            language_model_only=bool(language_model_only),
        )

    def kv_bytes_per_token(self) -> int:
        return self.indexer_schedule.kv_bytes_per_token

    def kv_page_bytes(self) -> int:
        return self.kv_bytes_per_token() * PAGE_TOKENS
