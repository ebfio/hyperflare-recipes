# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, CLI parameters, and SM103 Parallax memory costs for GLM-5.4 (GlmLoop)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    OptionArity,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
)

# Keep declaration imports lightweight: config.py and dflash.py import torch-backed components.
ARCHITECTURE = "GlmLoopForConditionalGeneration"
MODEL_TYPE = "glm_loop"
PAGE_TOKENS = 64
MLA_RECORD_BYTES = 656
INDEX_RECORD_BYTES = 132
DEFAULT_DFLASH2_PATH = "Inferact/GLM-5.4-DFlash2"

_HIDDEN_SIZE = 6144
_MOE_INTERMEDIATE_SIZE = 2048
_EXPERT_NVFP4_BYTES = 21_233_664

# Target physical layers = 78 (26 prelude + 28 loop body + 24 coda), effective virtual slots = 106.
_RANK0_TARGET_BASE_BF16_BYTES = 35_140_000_000
_RANK0_TARGET_BASE_MXFP8_BYTES = 19_620_000_000
# 5-layer Inferact/GLM-5.4-DFlash2 HBM weights: BF16 (~3.58 GiB) vs online MXFP8 (~1.91 GiB).
_DFLASH2_BF16_HBM_BYTES = 3_840_000_000
_DFLASH2_MXFP8_HBM_BYTES = 2_050_000_000
# Cycle-1 SWA latent continuation ring: 28 loop layers * 128 tokens * 656 B = 2,351,104 B (2.242 MiB/row).
_SWA_LAYERS = 28
_SWA_WINDOW = 128
_SWA_LATENT_ROW_BYTES = _SWA_LAYERS * _SWA_WINDOW * MLA_RECORD_BYTES
# GLM-5.4-DFlash2 continuation rings: 5 layers * 2 (K+V) * (2048 * 12 * 64 FP8 bytes = 1.5 MiB) = 15.0 MiB/row.
_DFLASH2_RING_PLANES = 10
_DFLASH2_RING_PLANE_BYTES = 2048 * 12 * 64
_PARALLAX_GRAPH_BYTES = 3584 << 20
_MEGA_MOE_SCRATCH_BYTES = 46 << 20
_FALLBACK_TRTLLM_DECODE_SCRATCH_BYTES = 256 << 20
# GLM-5.4 BF16 vision tower (347 tensors), upload buffers (VisionInputs + PrefillVisionInputs + RotaryBatchInputs),
# and per-image-slot feature arena (8192 x 6144 BF16 = 96 MiB/slot; VisionScratch freed before capture).
_VISION_WEIGHTS_BYTES = 1_311_815_680
_VISION_INPUT_BYTES = 154_779_680
_VISION_SLOT_BYTES = 8192 * _HIDDEN_SIZE * 2
PARALLAX_SPECULATIVE_TOKEN_CAPACITY = 16

DEFAULT_GLM54_PARALLAX_COUNTS = (134, 0, 122)
DEFAULT_GLM54_BF16_DFLASH2_COUNTS = (128, 0, 128)

_TARGET_LAYERS = 78
_FULL_INDEXER_TARGET_LAYERS = 21
_TARGET_MOE_LAYERS = tuple(range(3, 78))

_MLA_PAGE_BYTES = PAGE_TOKENS * MLA_RECORD_BYTES      # 41,984 B
_INDEX_PAGE_BYTES = PAGE_TOKENS * INDEX_RECORD_BYTES  # 8,448 B


def _align256(n: int) -> int:
    return (n + 255) // 256 * 256


def _exact_page_bytes() -> int:
    """78 physical MLA planes + 21 full indexers = 3,452,160 B/page (53,940 B/tok)."""
    return _TARGET_LAYERS * _MLA_PAGE_BYTES + _FULL_INDEXER_TARGET_LAYERS * _INDEX_PAGE_BYTES


def _exact_state_row_bytes(*, dflash2: bool = False, vision: bool = True) -> int:
    """Exact byte width of one GLM-5.4 ContinuationPool row matching StateLayout.from_specs (256B aligned)."""
    offset = 0
    for _ in range(_TARGET_LAYERS):
        offset = _align256(offset) + _MLA_PAGE_BYTES
    for _ in range(_FULL_INDEXER_TARGET_LAYERS):
        offset = _align256(offset) + _INDEX_PAGE_BYTES
    # swa_latent: [28, 128, 656] uint8
    offset = _align256(offset) + _SWA_LATENT_ROW_BYTES
    if dflash2:
        for _ in range(_DFLASH2_RING_PLANES):
            offset = _align256(offset) + _DFLASH2_RING_PLANE_BYTES
    offset = _align256(offset) + _HIDDEN_SIZE * 2  # last_hidden bfloat16[6144]
    offset = _align256(offset) + 8                 # consumed_tokens int64[1]
    if vision:
        offset = _align256(offset) + 8             # rotary_offset int64[1]
    return _align256(offset)


def _costs(*, dflash2: bool = False) -> RankCosts:
    return RankCosts(
        state_row_bytes=_exact_state_row_bytes(dflash2=dflash2, vision=False),
        page_bytes=_exact_page_bytes(),
        graph_bytes=_PARALLAX_GRAPH_BYTES,
        page_tokens=PAGE_TOKENS,
        vision_bytes=_VISION_INPUT_BYTES,
        vision_slot_bytes=_VISION_SLOT_BYTES,
        image_state_row_bytes=_exact_state_row_bytes(dflash2=dflash2, vision=True),
    )


@dataclass(frozen=True)
class Glm54Parameters(RecipeParameters):
    """Preparation parameters for single-GPU SM103 GB300 + Grace C2C Parallax serving of GLM-5.4 (GlmLoop)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    vision: VisionParameters | None = VisionParameters(separable_encoder=True)
    tier_placement_json: str | None = param(
        None,
        flag="--tier-placement-json",
        group="capacity and compression",
        metavar="JSON_OR_PATH",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="134 HBM / 122 Grace with --online-mxfp8 (128/128 BF16 + DFlash2)",
        help="JSON object or file path partitioning 256 routed experts per physical MoE layer across"
             " Tier 1 (GB300 HBM) and Tier 3 (Grace LPDDR5X C2C) with optional dynamic_mover config",
        status_label=lambda v: "custom MoE placement" if v else "TP1 Parallax (134 HBM / 122 Grace)",
    )
    mega_moe: bool = param(
        True,
        negated_flag="--no-mega-moe",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="disable the fused SM103 NVFP4 MegaMoE decode kernel and fall back to TRT-LLM tier runners",
        status_label=lambda v: None if v else "MegaMoE disabled",
    )
    mega_lane_clusters: int = param(
        4,
        flag="--mega-lane-clusters",
        group="advanced options",
        metavar="N",
        value_type=int,
        scope=ParameterScope.DEPLOYMENT,
        default_label="4",
        help="number of 2-CTA SM103 MegaMoE clusters dedicated to the Grace C2C TMA lane",
        status_label=lambda v: f"MegaMoE lane clusters {v}" if v != 4 else None,
    )
    mega_steal: bool = param(
        False,
        flag="--mega-steal",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="allow idle HBM SM103 MegaMoE clusters to steal remaining Grace C2C tiles",
        status_label=lambda v: "MegaMoE work-stealing" if v else None,
    )
    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        group="speculative decoding",
        metavar="PATH",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label=DEFAULT_DFLASH2_PATH,
        help="local directory containing a GLM-5.4 DFlash2 draft checkpoint (Inferact/GLM-5.4-DFlash2);"
             " used with --speculative-method dflash2",
        status_label=lambda v: f"draft {Path(v).name}" if v else None,
    )
    tap_82_post_damp: bool = param(
        False,
        flag="--tap-82-post-damp",
        group="speculative decoding",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off (pre-damp post-slot-81)",
        help="capture DFlash-2 tap 82 (0-based virtual slot 81) AFTER _enter_region(region=2) damp blend"
             " instead of immediately after virtual slot 81 (acceptance comparison toggle)",
        status_label=lambda v: "tap-82 post-damp" if v else None,
    )

    @property
    def mtp_enabled(self) -> bool:
        return bool(self.speculation is not None and self.speculation.draft_tokens > 0)

    @property
    def is_dflash2(self) -> bool:
        return bool(self.mtp_enabled and self.speculation is not None and self.speculation.method == "dflash2")

    @property
    def vision_enabled(self) -> bool:
        return bool(self.vision is not None and not self.vision.language_model_only)

    @staticmethod
    def _is_hub_repo_id(spec: str) -> bool:
        if not spec or spec.startswith(("/", ".", "~")) or "\\" in spec:
            return False
        parts = spec.split("/")
        return len(parts) == 2 and all(parts) and not Path(spec).expanduser().exists()

    def resolved_draft_spec(self) -> str | None:
        if not self.is_dflash2:
            return None
        return self.draft_checkpoint or DEFAULT_DFLASH2_PATH

    def resolved_draft_path(self) -> Path | None:
        raw = self.resolved_draft_spec()
        if raw is None or self._is_hub_repo_id(raw):
            return None
        return Path(raw).expanduser().resolve()

    def _default_counts(self) -> tuple[int, int, int]:
        if self.is_dflash2 and not self.online_mxfp8.enabled:
            return DEFAULT_GLM54_BF16_DFLASH2_COUNTS
        return DEFAULT_GLM54_PARALLAX_COUNTS

    def _cli_speculation_view(self) -> Glm54Parameters:
        spec = self.speculation
        if spec is not None and not spec.packed_verification and "dflash2" in spec.supported_methods:
            budget = spec.graph_budget if spec.graph_budget is not None else (64 if spec.draft_tokens >= 1 else None)
            return replace(
                self,
                speculation=replace(spec, packed_verification=True, graph_budget=budget),
            )
        return self

    def add_arguments(self, parser, context: ParameterContext, *, include_multi_host: bool = True) -> None:
        super(Glm54Parameters, self._cli_speculation_view()).add_arguments(
            parser, context, include_multi_host=include_multi_host
        )
        if self.vision is not None and self.vision.separable_encoder:
            parser.add_argument(
                "--no-vision",
                dest="no_vision",
                action="store_true",
                default=False,
                help="alias for --language-model-only: prepare no vision encoder and disable 3D mRoPE",
            )

    def option_arities(self, context: ParameterContext, *, include_multi_host: bool = True):
        arities = dict(
            super(Glm54Parameters, self._cli_speculation_view()).option_arities(
                context, include_multi_host=include_multi_host
            )
        )
        if self.vision is not None and self.vision.separable_encoder:
            arities["--no-vision"] = OptionArity(0, 0)
        return arities

    def explicit_speculation_flags(self, args: Any, context: ParameterContext) -> list[str]:
        return super(Glm54Parameters, self._cli_speculation_view()).explicit_speculation_flags(args, context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if self.tier_placement_json is None and self._default_counts() == DEFAULT_GLM54_BF16_DFLASH2_COUNTS:
            parts = [
                "TP1 Parallax (128 HBM / 128 Grace)" if part == "TP1 Parallax (134 HBM / 122 Grace)" else part
                for part in parts
            ]
        return parts

    def resolve(self, args: Any, configuration: Any, alias: str, context: ParameterContext) -> Glm54Parameters:
        no_mtp = bool(getattr(args, "no_mtp", False))
        base = self
        if not no_mtp and self.speculation is not None:
            requested_method = getattr(args, "speculative_method", None)
            effective_method = self.speculation.method if requested_method is None else requested_method
            if effective_method == "dflash2":
                base = self._cli_speculation_view()
        resolved = super(Glm54Parameters, base).resolve(args, configuration, alias, context)
        if resolved.speculation is not None and resolved.speculation.draft_tokens == 0:
            resolved = resolved.without_speculation()
        elif resolved.speculation is not None and resolved.speculation.method == "dflash2":
            if (
                getattr(args, "speculative_token_capacity", None) is None
                and resolved.speculation.token_capacity is not None
                and resolved.speculation.token_capacity > PARALLAX_SPECULATIVE_TOKEN_CAPACITY
            ):
                resolved = replace(
                    resolved,
                    speculation=replace(resolved.speculation, token_capacity=PARALLAX_SPECULATIVE_TOKEN_CAPACITY),
                )
        if getattr(args, "no_vision", False) and resolved.vision is not None:
            resolved = replace(
                resolved,
                vision=replace(resolved.vision, language_model_only=True),
            )
        return resolved

    def _resolved_placement(self):
        from hyperflare_recipes.components.three_tier_moe import (
            DEFAULT_TP1_PARALLAX_MOVER,
            resolve_tier_placement,
        )

        return resolve_tier_placement(
            self.tier_placement_json,
            moe_layer_indices=_TARGET_MOE_LAYERS,
            num_experts=256,
            default_counts=self._default_counts(),
            default_dynamic_mover=DEFAULT_TP1_PARALLAX_MOVER,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.roce_ring or self.roce_chain or self.multi_host:
            raise UsageError("GLM-5.4 SM103 Parallax is a single-host architecture; multi-host RoCE is not supported")
        if context.world_size is not None and context.world_size != 1:
            raise UsageError("GLM-5.4 SM103 Parallax supports single-GPU TP1 (world_size=1) only")
        if not 1 <= self.mega_lane_clusters <= 32:
            raise UsageError("--mega-lane-clusters must be between 1 and 32")
        if self.mtp_enabled and not self.is_dflash2:
            raise UsageError("GLM-5.4 SM103 Parallax supports --speculative-method dflash2 (or --no-mtp) only")
        if self.draft_checkpoint is not None and not self.is_dflash2:
            raise UsageError("--draft-checkpoint requires --speculative-method dflash2 with positive draft depth")
        if self.is_dflash2:
            draft_spec = self.resolved_draft_spec()
            if draft_spec is None:
                raise UsageError("--speculative-method dflash2 requires a draft checkpoint directory or Hub repo ID")
            if not self._is_hub_repo_id(draft_spec):
                draft_path = Path(draft_spec).expanduser().resolve()
                if not (draft_path / "config.json").is_file():
                    raise UsageError(
                        "--speculative-method dflash2 requires a valid draft checkpoint directory with config.json"
                        f" (checked {draft_path})"
                    )
        try:
            placement = self._resolved_placement()
        except Exception as error:
            raise UsageError(f"invalid --tier-placement-json: {error}") from error
        if placement.max_tier2_experts > 0:
            raise UsageError(
                "single-GPU GLM-5.4 Parallax requires 0 Tier-2 experts in --tier-placement-json"
            )
        if any(len(layer.tier1_hbm) == 0 for layer in placement.layers.values()):
            raise UsageError(
                "GLM-5.4 SM103 Parallax requires at least 1 Tier-1 HBM expert per MoE layer in --tier-placement-json"
            )

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.tap_82_post_damp:
            entries.append(("glm54.tap_82_post_damp", ParameterScope.DEPLOYMENT, True))
        return entries

    def _estimate_hbm_bytes(
        self,
        placement,
        *,
        online_mxfp8: bool,
        is_dflash2: bool,
        mega_moe: bool,
        vision_enabled: bool = False,
    ) -> int:
        from hyperflare_recipes.components.three_tier_moe import (
            PARALLAX_BODY_ARENA_BYTES,
            parallax_prefill_stager_bytes,
            parallax_prefill_stager_rows,
        )

        base_hbm = _RANK0_TARGET_BASE_MXFP8_BYTES if online_mxfp8 else _RANK0_TARGET_BASE_BF16_BYTES
        if is_dflash2:
            base_hbm += _DFLASH2_MXFP8_HBM_BYTES if online_mxfp8 else _DFLASH2_BF16_HBM_BYTES
        if vision_enabled:
            base_hbm += _VISION_WEIGHTS_BYTES
        spare_experts = (
            len(placement.layers) * placement.dynamic_mover.spare_slots
            if placement.dynamic_mover.enabled
            else 0
        )
        tier1_hbm = (placement.total_tier1_experts + spare_experts) * _EXPERT_NVFP4_BYTES
        stager_rows = parallax_prefill_stager_rows(
            placement.max_tier3_experts,
            placement.max_host_experts,
            spare_slots=placement.dynamic_mover.spare_slots if placement.dynamic_mover.enabled else 0,
        )
        decode_moe_scratch = (
            (_MEGA_MOE_SCRATCH_BYTES if mega_moe else _FALLBACK_TRTLLM_DECODE_SCRATCH_BYTES)
            if placement.dynamic_mover.enabled
            else 0
        )
        stager_hbm = (
            parallax_prefill_stager_bytes(
                stager_rows,
                hidden_size=_HIDDEN_SIZE,
                intermediate_size=_MOE_INTERMEDIATE_SIZE,
            )
            + PARALLAX_BODY_ARENA_BYTES
            + decode_moe_scratch
        )
        return base_hbm + tier1_hbm + stager_hbm

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        del context
        from hyperflare_recipes.components.three_tier_moe import (
            DEFAULT_TP1_PARALLAX_MOVER,
            resolve_tier_placement,
        )

        placement = self._resolved_placement()
        baseline_placement = resolve_tier_placement(
            None,
            moe_layer_indices=_TARGET_MOE_LAYERS,
            num_experts=256,
            default_counts=DEFAULT_GLM54_PARALLAX_COUNTS,
            default_dynamic_mover=DEFAULT_TP1_PARALLAX_MOVER,
        )
        baseline_hbm = self._estimate_hbm_bytes(
            baseline_placement,
            online_mxfp8=True,
            is_dflash2=True,
            mega_moe=True,
            vision_enabled=False,
        )
        target_hbm = self._estimate_hbm_bytes(
            placement,
            online_mxfp8=self.online_mxfp8.enabled,
            is_dflash2=self.is_dflash2,
            mega_moe=self.mega_moe,
            vision_enabled=self.vision_enabled,
        )
        return max(0, int(weights_bytes) + (target_hbm - baseline_hbm))

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del costs, context
        base = _costs(dflash2=self.is_dflash2)
        if self.vision is None:
            return base
        return base.with_image_slots(self.vision.effective_image_concurrency(self.max_concurrency))


def inspect_replacement(metadata_dir: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate arbitrary local or Hub GlmLoopForConditionalGeneration checkpoints (e.g. RadixArk/GLM-5.4-NVFP4)."""
    config_path = Path(metadata_dir) / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if raw.get("model_type") != MODEL_TYPE or raw.get("architectures") != [ARCHITECTURE]:
        return None
    tc = raw.get("text_config")
    if not isinstance(tc, dict):
        return None
    max_pos = int(tc.get("max_position_embeddings", replacement.context or 202752))
    aligned_ctx = max(256, min(1_048_576, (max_pos // 256) * 256))
    return replace(replacement, context=aligned_ctx)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    del compile_forwards
    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    if ranks is not None or plan.world_size != 1:
        raise UsageError("GLM-5.4 SM103 Parallax supports single-GPU TP1 (world_size=1) only")

    resolved_snapshot = Path(snapshot).resolve()
    draft_snapshot: Path | None = None
    if plan.parameters.is_dflash2:
        draft_spec = plan.parameters.resolved_draft_spec()
        assert draft_spec is not None
        if not Glm54Parameters._is_hub_repo_id(draft_spec):
            draft_snapshot = Path(draft_spec).expanduser().resolve()
            if not (draft_snapshot / "config.json").is_file():
                raise UsageError(
                    "--speculative-method dflash2 requires a valid draft checkpoint directory with config.json"
                    f" (checked {draft_snapshot})"
                )
        elif (resolved_snapshot / "dflash2" / "config.json").is_file():
            draft_snapshot = resolved_snapshot / "dflash2"
        else:
            from huggingface_hub import snapshot_download

            draft_snapshot = Path(snapshot_download(draft_spec, cache_dir=plan.hub_cache)).resolve()
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=False,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
        minimum_pages=plan.minimum_pages,
        draft_snapshot=draft_snapshot,
    )
    config = replace(config, chat_template=chat_template_asset(resolved_snapshot, cache_dir=plan.hub_cache))
    return prepare_rank(resolved_snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm54",
    served_model_name="GLM-5.4",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    mapped_host_name="Grace LPDDR5X C2C",
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        ranges={"temperature": SamplingRange(0.7, 1.0), "top_p": SamplingRange(0.95, 1.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.4-nvfp4",
            repository="RadixArk/GLM-5.4-NVFP4",
            revision="846b0582a7c70ddbfc435c6f4a974833139c2c97",
            architecture=ARCHITECTURE,
            # Exact sum of the 282 safetensors shards at revision 846b0582a7c70ddbfc435c6f4a974833139c2c97.
            stored_bytes=466_138_055_300,
            # Default TP1 Parallax HBM footprint (--online-mxfp8 + DFlash2, 134 HBM + 1 spare across 75 MoE layers).
            device_bytes=245_220_000_000,
            # Non-HBM initially cold Grace C2C experts (75 * 122 * 21,233,664 B) + Grace-relocated embed_tokens.
            mapped_host_bytes=196_191_191_040,
            draft_bytes=_DFLASH2_MXFP8_HBM_BYTES,
            served_model_name="GLM-5.4",
        ),
    ),
    context=202752,
    page_tokens=PAGE_TOKENS,
    parameters=Glm54Parameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=15,
            token_capacity=16,
            packed_verification=True,
            graph_budget=64,
            method="dflash2",
            supported_methods=("dflash2",),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    ranks=MappingProxyType({
        1: _costs(dflash2=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(dflash2=False),
    }),
)
