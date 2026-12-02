# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, CLI parameters, and 3-tier Kuiper memory costs for GLM-5 / GLM-5.3."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
)

# Keep declaration imports lightweight: config.py and dflash.py import torch-backed components.
ARCHITECTURE = "GlmMoeDsaForCausalLM"
MODEL_TYPE = "glm_moe_dsa"
PAGE_TOKENS = 64
MLA_RECORD_BYTES = 656
INDEX_RECORD_BYTES = 132
DEFAULT_DFLASH2_PATH = "incoai/GLM-5.3-DFlash2"

# Exact NVFP4 expert footprint for GlmMoeDsa (hidden_size=6144, moe_intermediate_size=2048):
# w13 (12 MiB) + w13_scale (1.5 MiB) + w2 (6 MiB) + w2_scale (0.75 MiB) = 21,233,664 bytes (20.25 MiB).
_EXPERT_NVFP4_BYTES = 21_233_664
# Rank-0 non-routed target HBM weights (3 dense MLPs + 75 shared experts
# + 78 MLA layers with BF16 absorbed kv_b_proj + 21 full DSA indexers + shared lm_head;
# embed_tokens is relocated to Grace MappedHost [-1.77 GiB] and lm_head quantizes to MXFP8 [-0.86 GiB]):
# ~32.7 GiB in raw BF16, ~18.27 GiB with online_mxfp8.
_RANK0_TARGET_BASE_BF16_BYTES = 35_140_000_000
_RANK0_TARGET_BASE_MXFP8_BYTES = 19_620_000_000
_RANK0_TARGET_BASE_HBM_BYTES = _RANK0_TARGET_BASE_BF16_BYTES
# Rank-0 L=78 MTP non-routed HBM weights (eh_proj + MLA + shared expert).
_RANK0_MTP_BASE_HBM_BYTES = 296_484_864
# Rank-0 DFlash2 (incoai/GLM-5.3-DFlash2) HBM weights: BF16 (~4.58 GiB) vs online MXFP8 (~2.42 GiB).
_DFLASH2_BF16_HBM_BYTES = 4_922_000_000
_DFLASH2_MXFP8_HBM_BYTES = 2_600_000_000
# DFlash2 continuation rings: 6 layers * (key + value) * (2048 * 8 * 128 FP8 bytes = 2 MiB) = 24 MiB/row.
_DFLASH2_RING_PLANES = 12
_DFLASH2_RING_PLANE_BYTES = 2048 * 8 * 128
# Estimated Rank-0 operator scratch, CUDA context, and captured graph pool.
_GRAPH_BYTES = 6656 << 20
# 1-GPU TP1 Parallax disables TorchInductor (compile_decoder=False), reclaiming ~8-10 GiB pool0 scratch.
_PARALLAX_GRAPH_BYTES = 3584 << 20
# Depth-matched packed DFlash2 token capacity default for TP1 Parallax (M <= 16 saturates 374 GB/s C2C).
PARALLAX_SPECULATIVE_TOKEN_CAPACITY = 16

_TARGET_LAYERS = 78
_FULL_INDEXER_TARGET_LAYERS = 21
_TARGET_MOE_LAYERS = tuple(range(3, 78))
_MTP_LAYER = 78

_MLA_PAGE_BYTES = PAGE_TOKENS * MLA_RECORD_BYTES      # 41,984 B
_INDEX_PAGE_BYTES = PAGE_TOKENS * INDEX_RECORD_BYTES  # 8,448 B


def _align256(n: int) -> int:
    return (n + 255) // 256 * 256


def _exact_page_bytes(*, mtp: bool, index_share_mtp: bool, dflash2: bool = False) -> int:
    legacy_mtp = bool(mtp and not dflash2)
    mla_count = _TARGET_LAYERS + (1 if legacy_mtp else 0)
    idx_count = _FULL_INDEXER_TARGET_LAYERS + (1 if (legacy_mtp and not index_share_mtp) else 0)
    return mla_count * _MLA_PAGE_BYTES + idx_count * _INDEX_PAGE_BYTES


def _exact_state_row_bytes(*, mtp: bool, index_share_mtp: bool, dflash2: bool = False) -> int:
    """Exact byte width of one ContinuationPool row matching StateLayout.from_specs (256B aligned)."""
    offset = 0
    for _ in range(_TARGET_LAYERS):
        offset = _align256(offset) + _MLA_PAGE_BYTES
    for _ in range(_FULL_INDEXER_TARGET_LAYERS):
        offset = _align256(offset) + _INDEX_PAGE_BYTES
    if dflash2:
        for _ in range(_DFLASH2_RING_PLANES):
            offset = _align256(offset) + _DFLASH2_RING_PLANE_BYTES
    elif mtp:
        offset = _align256(offset) + 2 * _MLA_PAGE_BYTES
        if not index_share_mtp:
            offset = _align256(offset) + 2 * _INDEX_PAGE_BYTES
        else:
            offset = _align256(offset) + 2048 * 4  # draft_topk_positions int32[2048]
            offset = _align256(offset) + 4         # draft_topk_lengths int32[1]
    offset = _align256(offset) + 6144 * 2          # last_hidden bfloat16[6144]
    offset = _align256(offset) + 8                 # consumed_tokens int64[1]
    return _align256(offset)


def _costs(*, mtp: bool, index_share_mtp: bool = True, dflash2: bool = False, parallax: bool = False) -> RankCosts:
    return RankCosts(
        state_row_bytes=_exact_state_row_bytes(mtp=mtp, index_share_mtp=index_share_mtp, dflash2=dflash2),
        page_bytes=_exact_page_bytes(mtp=mtp, index_share_mtp=index_share_mtp, dflash2=dflash2),
        graph_bytes=_PARALLAX_GRAPH_BYTES if parallax else _GRAPH_BYTES,
        page_tokens=PAGE_TOKENS,
    )


@dataclass(frozen=True)
class Glm5Parameters(RecipeParameters):
    """Preparation parameters for GlmMoeDsa 3-tier Kuiper serving (GB300 SM103 + RTX SM120 + Grace C2C)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    tier_placement_json: str | None = param(
        None,
        flag="--tier-placement-json",
        group="capacity and compression",
        metavar="JSON_OR_PATH",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="106 HBM / 52 RTX / 98 Grace",
        help="JSON object or file path partitioning 256 routed experts per MoE layer across"
             " Tier 1 (GB300 HBM), Tier 2 (RTX SM120 PCIe), and Tier 3 (Grace LPDDR5X C2C)",
        status_label=lambda v: "custom 3-tier MoE placement" if v else "3-tier MoE (106/52/98)",
    )
    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        group="speculative decoding",
        metavar="PATH",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label=DEFAULT_DFLASH2_PATH,
        help="local directory containing a DFlash2 draft checkpoint (e.g. incoai/GLM-5.3-DFlash2);"
             " used with --speculative-method dflash2",
        status_label=lambda v: f"draft {Path(v).name}" if v else None,
    )
    no_mtp_index_share: bool = param(
        False,
        flag="--no-mtp-index-share",
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label="share target top-k",
        help="allocate a dedicated L=78 FP8 DSA index cache (54,728 B/tok) instead of reusing"
             " the target's top-k positions (54,596 B/tok)",
        status_label=lambda v: "dedicated MTP indexer" if v else None,
    )
    peer_exl3_checkpoint: str | None = param(
        None,
        flag="--peer-exl3-checkpoint",
        group="capacity and compression",
        metavar="PATH",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="NVFP4 (same checkpoint)",
        help="local directory containing Rank-1 3.0 bpw EXL3 per-layer safetensors (layer_003..077.safetensors)",
        status_label=lambda v: f"Rank-1 EXL3 ({Path(v).name})" if v else None,
    )
    # Kuiper primary-rank planning flag (never a CLI flag or manifest entry).
    asymmetric_primary: bool = True

    @property
    def mtp_enabled(self) -> bool:
        return bool(self.speculation is not None and self.speculation.draft_tokens > 0)

    @property
    def is_dflash2(self) -> bool:
        return bool(self.mtp_enabled and self.speculation is not None and self.speculation.method == "dflash2")

    @property
    def is_legacy_mtp(self) -> bool:
        return bool(self.mtp_enabled and not self.is_dflash2)

    @property
    def index_share_for_mtp_iteration(self) -> bool:
        return not self.no_mtp_index_share

    def resolved_draft_path(self) -> Path | None:
        if not self.is_dflash2:
            return None
        raw = self.draft_checkpoint or DEFAULT_DFLASH2_PATH
        return Path(raw).expanduser().resolve()


    def resolve(self, args: Any, configuration: Any, alias: str, context: ParameterContext) -> Glm5Parameters:
        resolved = super().resolve(args, configuration, alias, context)
        # Normalize `--mtp-draft-tokens 0` to clean target-only mode for incremental bring-up.
        if resolved.speculation is not None and resolved.speculation.draft_tokens == 0:
            resolved = resolved.without_speculation()
        elif resolved.speculation is not None and resolved.speculation.method != "dflash2":
            # Legacy L=78 MTP uses unpacked speculative{b}x{w} graphs, not packed verification.
            resolved = replace(
                resolved,
                speculation=replace(resolved.speculation, packed_verification=False, graph_budget=None),
            )
        elif (
            context.world_size == 1
            and resolved.speculation is not None
            and resolved.speculation.method == "dflash2"
            and getattr(args, "speculative_token_capacity", None) is None
            and resolved.speculation.token_capacity > PARALLAX_SPECULATIVE_TOKEN_CAPACITY
        ):
            # TP1 Parallax defaults to depth-matched M <= 16 packed DFlash2 (explicit flag still overrides).
            resolved = replace(
                resolved,
                speculation=replace(
                    resolved.speculation,
                    token_capacity=PARALLAX_SPECULATIVE_TOKEN_CAPACITY,
                ),
            )
        return resolved

    def _resolved_placement(self):
        from hyperflare_recipes.components.three_tier_moe import resolve_tier_placement

        moe_layers = (*_TARGET_MOE_LAYERS, _MTP_LAYER) if self.is_legacy_mtp else _TARGET_MOE_LAYERS
        return resolve_tier_placement(self.tier_placement_json, moe_layer_indices=moe_layers, num_experts=256)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.roce_ring or self.roce_chain or self.multi_host:
            raise UsageError("Kuiper 3-tier GLM-5 is a single-host architecture; multi-host RoCE is not supported")
        if self.is_legacy_mtp and self.speculation is not None and self.speculation.draft_tokens > 3:
            raise UsageError(
                "legacy L=78 MTP supports at most 3 draft tokens; use --speculative-method dflash2 for deeper blocks"
            )
        if self.draft_checkpoint is not None and not self.is_dflash2:
            raise UsageError("--draft-checkpoint requires --speculative-method dflash2 with positive draft depth")
        if self.is_dflash2:
            draft_path = self.resolved_draft_path()
            if draft_path is None or not (draft_path / "config.json").is_file():
                raise UsageError(
                    f"--speculative-method dflash2 requires a valid draft checkpoint directory with config.json"
                    f" (checked {draft_path})"
                )
        try:
            placement = self._resolved_placement()
        except Exception as error:
            raise UsageError(f"invalid --tier-placement-json: {error}") from error
        if context.world_size == 1 and placement.max_tier2_experts > 0:
            raise UsageError(
                "single-GPU GLM-5 preparation requires 0 Tier-2 RTX experts in --tier-placement-json"
                " (or select 2 GPUs for Kuiper GB300 + RTX SM120 split-MoE)"
            )
        if context.world_size == 2 and placement.max_tier2_experts == 0:
            raise UsageError("2-GPU Kuiper GLM-5 preparation requires >= 1 Tier-2 RTX expert in --tier-placement-json")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        from hyperflare_recipes.components.three_tier_moe import (
            PARALLAX_BODY_ARENA_BYTES,
            parallax_prefill_stager_bytes,
            parallax_prefill_stager_rows,
        )

        del weights_bytes
        placement = self._resolved_placement()
        base_hbm = _RANK0_TARGET_BASE_MXFP8_BYTES if self.online_mxfp8.enabled else _RANK0_TARGET_BASE_BF16_BYTES
        if self.is_dflash2:
            base_hbm += _DFLASH2_MXFP8_HBM_BYTES if self.online_mxfp8.enabled else _DFLASH2_BF16_HBM_BYTES
        elif self.is_legacy_mtp:
            base_hbm += _RANK0_MTP_BASE_HBM_BYTES
        spare_experts = (
            len(placement.layers) * placement.dynamic_mover.spare_slots
            if placement.dynamic_mover.enabled
            else 0
        )
        tier1_hbm = (placement.total_tier1_experts + spare_experts) * _EXPERT_NVFP4_BYTES
        is_tp1_parallax = context.world_size == 1 or placement.max_tier2_experts == 0
        if is_tp1_parallax:
            stager_rows = parallax_prefill_stager_rows(
                placement.max_tier3_experts,
                placement.max_host_experts,
                spare_slots=placement.dynamic_mover.spare_slots if placement.dynamic_mover.enabled else 0,
            )
            # 1-buffer selective TMA stager + 128 MiB shared FlashInfer body_arena + 46 MiB MegaMoE scratch
            stage_ring_hbm = parallax_prefill_stager_bytes(stager_rows) + PARALLAX_BODY_ARENA_BYTES + (46 << 20)
        else:
            stage_ring_hbm = 2 * placement.max_tier3_experts * _EXPERT_NVFP4_BYTES
        return base_hbm + tier1_hbm + stage_ring_hbm

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del costs
        return _costs(
            mtp=self.mtp_enabled,
            index_share_mtp=self.index_share_for_mtp_iteration,
            dflash2=self.is_dflash2,
            parallax=(context.world_size == 1),
        )


def inspect_replacement(metadata_dir: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate arbitrary local or Hub GlmMoeDsa NVFP4 checkpoints (e.g. GLM-5.3-NVFP4)."""
    config_path = Path(metadata_dir) / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if raw.get("model_type") != MODEL_TYPE or raw.get("architectures") != [ARCHITECTURE]:
        return None
    max_pos = int(raw.get("max_position_embeddings", replacement.context or 202752))
    aligned_ctx = (max_pos // PAGE_TOKENS) * PAGE_TOKENS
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
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    if ranks is not None:
        raise UsageError("Kuiper 3-tier GLM-5 requires single-host local GPUs")

    resolved_snapshot = Path(snapshot).resolve()
    draft_snapshot = plan.parameters.resolved_draft_path()
    # 1-GPU TP1 GB300 Parallax runs eager CUDA graph capture (compile_decoder=False), reclaiming ~8-10 GiB HBM.
    effective_compile = False if plan.world_size == 1 else compile_forwards
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=effective_compile,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)),
        minimum_pages=plan.minimum_pages,
        chat_template=chat_template_asset(resolved_snapshot, cache_dir=plan.hub_cache),
        draft_snapshot=draft_snapshot,
    )
    if plan.world_size == 1:
        return prepare_rank(resolved_snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(
        resolved_snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=None,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm5",
    served_model_name="GLM-5.3",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    mapped_host_name="Grace LPDDR5X C2C",
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        ranges={"temperature": SamplingRange(0.6, 1.0), "top_p": SamplingRange(0.9, 1.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.3-nvfp4",
            repository="AxionML/GLM-5.3-NVFP4",
            revision="0000000000000000000000000000000000000000",
            architecture=ARCHITECTURE,
            stored_bytes=428_527_747_072,
            device_bytes=265_014_583_296,
            mapped_host_bytes=151_693_296_640,
            draft_bytes=5_732_229_120,
            served_model_name="GLM-5.3",
        ),
        Checkpoint(
            alias="glm-5",
            repository="zai-org/GLM-5",
            revision="0000000000000000000000000000000000000000",
            architecture=ARCHITECTURE,
            stored_bytes=428_527_747_072,
            device_bytes=265_014_583_296,
            mapped_host_bytes=151_693_296_640,
            draft_bytes=5_732_229_120,
            served_model_name="GLM-5",
        ),
    ),
    context=202752,
    page_tokens=PAGE_TOKENS,
    parameters=Glm5Parameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=2,
            max_draft_tokens=15,
            token_capacity=64,
            packed_verification=True,
            graph_budget=64,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    b12x_environment=MappingProxyType({"B12X_W4A16_A4_PREFILL": "1"}),
    ranks=MappingProxyType({
        1: _costs(mtp=True, index_share_mtp=True, parallax=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(mtp=False, parallax=True),
    }),
)
