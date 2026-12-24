# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare single-GPU SM103 GB300 + Grace C2C Parallax for GLM-5.4 (GlmLoopForConditionalGeneration)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.image_specs import GLM54_IMAGE_SPEC, GLM54_VIDEO_SPEC
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata,
    RotaryBatchInputs,
    prepare_batch,
)
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from ignition.preparation import runtime_core_pb2 as contract_proto
from hyperflare_recipes.components.sm103_dflash2 import Sm103PreparedContext
from hyperflare_recipes.components.sm103_expert_mover import (
    PredictorConfig,
    SM103ExpertMoverRuntime,
    attach_worker_metrics_to_export_manifest,
    query_green_context_compute_sms,
)
from hyperflare_recipes.components.three_tier_moe import (
    DEFAULT_TP1_PARALLAX_MOVER,
    DECODE_DIRECT_C2C_MAX_TOKENS,
    PARALLAX_BODY_ARENA_BYTES,
    ParallaxPrefillStager,
    create_kuiper_mega_runtime,
    kuiper_mega_enabled,
    kuiper_mega_zero_ranges,
    parallax_prefill_stager_rows,
    resolve_tier_placement,
)
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.errors import UsageError
from ignition.components.capacity import (
    batch_capacities,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .attention import build_mrope_axes, build_rotary_inv_freq
from .config import PAGE_TOKENS, Glm54Config
from .contract import prepare as prepare_contract
from .decoder import Glm54Scratch, PreparedGlm54Decoder
from .dflash import Glm54DFlash2Preparation, load_glm54_dflash2_config
from .frontend import chat_template_asset
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import (
    DEFAULT_GLM54_BF16_DFLASH2_COUNTS,
    DEFAULT_GLM54_PARALLAX_COUNTS,
    RECIPE,
    Glm54Parameters,
)
from .vision import GlmLoopVisionConfig, GlmLoopVisionModel, PreparedVision, VisionMetadata, VisionScratch
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import ThreeTierMoEWeights, load_rank0_weights

WORKLOAD_SCHEMA = "glm54-parallax-v1"
REBUILD_COMPONENTS = {
    "embedding": "embedding",
    "norm": "norm",
    "head": "head",
    "loop_damp_gates": "loop_damp_gates",
    "draft": "draft",
    "vision": "vision",
}


def _supports_video_frontend() -> bool:
    return GLM54_VIDEO_SPEC is not None and "video_spec" in inspect.signature(prepare_frontend).parameters

_COMPILED_KINDS = ("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative")
_KV_ALLOCATION_MARGIN = 64 << 20
_MAX_STATE_ROW_VA_BYTES = 64 << 30
_MAX_KV_PAGE_VA_BYTES = 160 << 30


def _dynamic_va_limits(
    total_mem: int,
    *,
    pages: int,
    pbytes: int,
    state_rows: int,
    row_bytes: int,
) -> tuple[int, int]:
    max_row_bytes = min(total_mem, _MAX_STATE_ROW_VA_BYTES)
    max_page_bytes = min(total_mem, _MAX_KV_PAGE_VA_BYTES)
    max_cache_pages = max(pages, max_page_bytes // pbytes)
    max_state_rows = max(state_rows + 1, max_row_bytes // row_bytes)
    return max_cache_pages, max_state_rows


def _validate_explicit_kv_pages(requested_pages: int, *, total_mem: int, pbytes: int) -> None:
    max_page_bytes = min(int(total_mem), _MAX_KV_PAGE_VA_BYTES)
    max_va_pages = max_page_bytes // int(pbytes)
    if int(requested_pages) > max_va_pages:
        raise UsageError(
            f"requested --pages {int(requested_pages)} exceeds the GLM-5.4 CoreStorage KV-page VA ceiling "
            f"({max_va_pages} pages / {max_page_bytes / (1 << 30):.0f} GiB at {int(pbytes):,} B/page)"
        )


def _default_parameters() -> Glm54Parameters:
    return replace(RECIPE.parameters, max_concurrency=4, speculation=None)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Glm54Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    minimum_pages: int | None = None
    chat_template: dict | None = None
    draft_snapshot: Path | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def mtp(self) -> bool:
        return self.parameters.mtp_enabled

    @property
    def is_dflash2(self) -> bool:
        return self.parameters.is_dflash2

    @property
    def tap_82_post_damp(self) -> bool:
        return self.parameters.tap_82_post_damp

    @property
    def tier_placement_json(self) -> str | None:
        return self.parameters.tier_placement_json

    @property
    def mega_moe(self) -> bool:
        return self.parameters.mega_moe

    @property
    def mega_lane_clusters(self) -> int:
        return self.parameters.mega_lane_clusters

    @property
    def mega_steal(self) -> bool:
        return self.parameters.mega_steal

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS

    @property
    def verification_width(self) -> int:
        return max(self.speculative_widths) if self.mtp else 1

    @property
    def speculative_round_shapes(self):
        if not self.mtp:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def speculative_shapes(self):
        if not self.mtp:
            return ()
        return tuple(sorted({(b, w) for b, w, _ in self.speculative_round_shapes}))

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def prefill_capacities(self):
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def token_capacity(self):
        return max(
            self.prefill_chunk_size,
            self.request_capacity,
            max((p for _, _, p in self.speculative_round_shapes), default=0) if self.mtp else 0,
        )

    @property
    def page_capacity(self):
        if self.pages is not None:
            return self.pages
        return self.minimum_pages or (self.context // self.page_tokens) * self.max_active

    @property
    def preparation_pages(self):
        return max(
            (self.prefill_chunk_size + self.page_tokens - 1) // self.page_tokens + 2 * self.request_capacity,
            min(self.page_capacity, 2 * self.request_capacity),
        )

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1) if self.mtp else 1

    def __post_init__(self):
        if not isinstance(self.parameters, Glm54Parameters):
            raise TypeError("GLM-5.4 PreparationConfig requires Glm54Parameters")
        if self.hosts is not None:
            raise ValueError("GLM-5.4 SM103 Parallax preparation supports single-host local GPUs only")
        if not isinstance(self.devices, tuple) or len(self.devices) != 1:
            raise ValueError("GLM-5.4 SM103 Parallax preparation requires exactly 1 local CUDA device")
        if self.mtp_only and (not self.mtp or max(self.speculative_widths, default=1) <= 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.is_dflash2:
            if self.draft_snapshot is None:
                raise ValueError("GLM-5.4 DFlash2 preparation requires draft_snapshot")
            if self.speculative_widths and max(self.speculative_widths) > 16:
                raise ValueError("GLM-5.4 DFlash2 supports at most fifteen draft tokens")
            parallel_speculative_shapes(
                self.max_active,
                self.speculative_widths,
                self.speculative_token_capacity,
                self.speculative_graph_budget or 64,
                fixed_width=self.speculative_fixed_width,
            )
        context_align = max(256, self.page_tokens)
        if not context_align <= self.context <= 1048576 or self.context % context_align:
            raise ValueError(f"GLM-5.4 context must be {context_align}-aligned in [{context_align}, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64, context]")
        request_capacity(self.max_active)


@with_autotune_effort
@torch.no_grad()
def prepare_rank(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group=None,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare single-GPU SM103 GB300 + Grace C2C Parallax for GLM-5.4 (GlmLoop)."""
    snapshot = Path(snapshot).resolve()
    world_size = len(config.devices)
    if rank != 0 or world_size != 1 or group is not None:
        raise ValueError("GLM-5.4 SM103 Parallax supports single-GPU TP1 (world_size=1) only")

    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress if rank == 0 else None, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        model_cfg = Glm54Config.load(manifest.metadata_path, language_model_only=config.language_model_only)
        if not config.language_model_only and model_cfg.vision_config is None:
            raise ValueError("GLM-5.4 vision mode requires vision_config in config.json (or pass --language-model-only)")
        draft_snapshot = None
        draft_headers: list[str] = []
        if config.is_dflash2:
            draft_snapshot = Path(config.draft_snapshot).resolve()
            draft_manifest = inspect_indexed_checkpoint(draft_snapshot)
            draft_headers = [s.header_sha256 for s in draft_manifest.shards]
            draft_cfg = load_glm54_dflash2_config(
                draft_snapshot,
                model_cfg,
                strict_target_layers=(model_cfg.effective_layers == 106),
            )
            model_cfg = replace(model_cfg, draft=draft_cfg)
        default_counts = (
            DEFAULT_GLM54_BF16_DFLASH2_COUNTS
            if (config.is_dflash2 and not config.online_mxfp8)
            else DEFAULT_GLM54_PARALLAX_COUNTS
        )
        placement = resolve_tier_placement(
            config.tier_placement_json,
            moe_layer_indices=model_cfg.target_moe_layers,
            num_experts=model_cfg.n_routed_experts,
            default_counts=default_counts,
            default_dynamic_mover=DEFAULT_TP1_PARALLAX_MOVER,
        )

    if placement.max_tier2_experts > 0:
        raise ValueError("GLM-5.4 SM103 Parallax requires 0 Tier-2 experts")

    dm_cfg = placement.dynamic_mover
    max_score_multiplier = dm_cfg.resolved_max_score_multiplier(is_tp1_parallax=True)
    effective_compile = False

    identity_payload = {
        "config": model_cfg.raw,
        "headers": [s.header_sha256 for s in manifest.shards],
        "world_size": world_size,
        "mtp": config.mtp,
        "vision": not config.language_model_only,
        "speculative_method": config.parameters.speculation.method if config.mtp else None,
        "tap_82_post_damp": config.tap_82_post_damp,
        "online_mxfp8": config.online_mxfp8,
        "mega_moe": config.mega_moe,
        "mega_lane_clusters": config.mega_lane_clusters,
        "mega_steal": config.mega_steal,
        "placement": {
            str(k): {
                "t1": list(v.tier1_hbm),
                "t2": list(v.tier2_rtx),
                "t3": list(v.tier3_grace),
            }
            for k, v in sorted(placement.layers.items())
        },
        "contract": "glm54.parallax.tp1.v1",
    }
    if model_cfg.draft is not None:
        identity_payload["draft"] = model_cfg.draft.text
        identity_payload["draft_headers"] = draft_headers
        identity_payload["draft_block_size"] = config.verification_width
    if dm_cfg.enabled:
        identity_payload["dynamic_mover"] = {
            "worker_sm_count": dm_cfg.worker_sm_count,
            "movable_slots": dm_cfg.movable_slots,
            "spare_slots": dm_cfg.spare_slots,
            "queue_capacity": dm_cfg.queue_capacity,
            "decay_shift": dm_cfg.decay_shift,
            "promote_threshold": dm_cfg.promote_threshold,
            "min_age_steps": dm_cfg.min_age_steps,
            "interval_steps": dm_cfg.interval_steps,
            "cooldown_steps": dm_cfg.cooldown_steps,
            "max_enqueues": dm_cfg.max_enqueues,
            "max_predict_rows": dm_cfg.max_predict_rows,
            "max_score_multiplier": max_score_multiplier,
        }

    if core_storage is None and (dm_cfg.enabled or placement.total_tier3_experts > 0):
        raise UsageError(
            "GLM-5.4 TP1 Parallax Tier-3 Grace C2C weights and dynamic_mover require exported CoreStorage "
            "(MappedHost backing); run `ignition export` instead of `ignition debug-serve`"
        )

    compute_sms: int | None = None
    if dm_cfg.enabled:
        _, compute_sms = query_green_context_compute_sms(config.devices[0], dm_cfg.worker_sm_count)

    template = config.chat_template or chat_template_asset(snapshot)
    local_shard = TensorParallelShard(0, 1)

    host_alloc = None if core_storage is None else core_storage.host_allocate
    with transient_storage_context(core_storage):
        weights = load_rank0_weights(
            manifest,
            device,
            config=model_cfg,
            placement=placement,
            shard=local_shard,
            draft_snapshot=draft_snapshot,
            online_mxfp8=config.online_mxfp8,
            grace_preformatted_trtllm=True,
            host_allocator=host_alloc,
            progress=progress,
        )
        release_unused()
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    parallax_stager = None
    body_arena = None
    mega_runtime = None
    mover = None
    trtllm_runner_cache: dict[tuple, object] = {}
    if placement.max_tier3_experts > 0:
        with phase(progress, "Allocate TP1 Parallax prefill stager, 8-SM mover, and MegaMoE runtime"):
            # Register ONCE per physical MoE layer (3..77 -> mover 0..74); Cycle 1 shares the same physical layers.
            dynamic_layers = [
                (lw.mlp.dynamic_tier, lw.mlp.tier1_hbm)
                for lw in weights.layers
                if isinstance(lw.mlp, ThreeTierMoEWeights) and lw.mlp.dynamic_tier is not None
            ]
            body_arena = torch.zeros((PARALLAX_BODY_ARENA_BYTES,), dtype=torch.uint8, device=device)
            stager_rows = parallax_prefill_stager_rows(
                placement.max_tier3_experts,
                placement.max_host_experts,
                spare_slots=dm_cfg.spare_slots if dm_cfg.enabled else 0,
            )
            if dynamic_layers:
                parallax_stager = ParallaxPrefillStager(
                    max_staged_rows=stager_rows,
                    hidden_size=model_cfg.hidden_size,
                    intermediate_size=model_cfg.moe_intermediate_size,
                    max_r0_experts=placement.max_r0_experts,
                    max_host_experts=placement.max_host_experts,
                    device=device,
                    body_arena=body_arena,
                )
                mover = SM103ExpertMoverRuntime(
                    dynamic_layers,
                    storage=core_storage,
                    kernel_cache=config.kernel_cache,
                    worker_sm_count=dm_cfg.worker_sm_count,
                    queue_capacity=dm_cfg.queue_capacity,
                )
                mover.attach_predictors(
                    PredictorConfig(
                        decay_shift=dm_cfg.decay_shift,
                        promote_threshold=dm_cfg.promote_threshold,
                        min_age_steps=dm_cfg.min_age_steps,
                        interval_steps=dm_cfg.interval_steps,
                        cooldown_steps=dm_cfg.cooldown_steps,
                        max_enqueues=dm_cfg.max_enqueues,
                        max_predict_rows=dm_cfg.max_predict_rows,
                        max_score_multiplier=max_score_multiplier,
                    )
                )
                for phys_idx, lw in enumerate(weights.layers):
                    if (
                        isinstance(lw.mlp, ThreeTierMoEWeights)
                        and lw.mlp.tier3_grace is not None
                        and lw.mlp.dynamic_tier is not None
                    ):
                        parallax_stager.register_layer(phys_idx, lw.mlp.tier3_grace, lw.mlp.dynamic_tier)
            if kuiper_mega_enabled(world_size, enabled=config.mega_moe) and dynamic_layers:
                mega_runtime = create_kuiper_mega_runtime(
                    device,
                    compute_sms=compute_sms,
                    worker_sm_count=dm_cfg.worker_sm_count,
                    max_tokens=DECODE_DIRECT_C2C_MAX_TOKENS,
                    build_dir=config.kernel_cache / "kuiper-megamoe",
                )

    has_vision = weights.vision is not None
    with phase(progress, "Allocate model state"):
        layout = continuation_layout(model_cfg, draft_config=model_cfg.draft, vision_enabled=has_vision)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("GLM-5.4 snapshot budget must hold at least one continuation row")
        pages = config.preparation_pages
        blocks = config.context // config.page_tokens
        slots = config.request_capacity
        state_rows = snapshots + slots
        pbytes = page_bytes(model_cfg)
        total_mem = torch.cuda.mem_get_info(device)[1]
        if core_storage is not None and config.pages is not None:
            _validate_explicit_kv_pages(config.pages, total_mem=total_mem, pbytes=pbytes)
        max_cache_pages, max_state_rows = _dynamic_va_limits(
            total_mem,
            pages=pages,
            pbytes=pbytes,
            state_rows=state_rows,
            row_bytes=layout.row_bytes,
        )
        virtual_pages = None
        if core_storage is None:
            from ignition.preparation.virtual_storage import VirtualStorage

            virtual_pages = VirtualStorage(device)
        pool = ContinuationPool.allocate(
            model_cfg,
            state_rows + 1,
            pages,
            device,
            draft_config=model_cfg.draft,
            storage=core_storage,
            virtual=virtual_pages,
            maximum_pages=max_cache_pages,
            maximum_rows=max_state_rows,
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
            vision_enabled=has_vision,
        )

        requests = DeviceRequestState.allocate(device, vocab_size=model_cfg.vocab_size, capacity=slots)
        batch_inputs_cls = RotaryBatchInputs if has_vision else BatchInputs
        inputs = batch_inputs_cls.allocate(
            max(config.prefill_chunk_size, slots),
            blocks,
            device,
            capacity=slots,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=model_cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )

        inv_freq = build_rotary_inv_freq(model_cfg, device)
        mrope_axes = build_mrope_axes(model_cfg, device) if has_vision else None
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema=WORKLOAD_SCHEMA,
            numerical_policy="default",
            coordinator=None,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)

        buffers = {
            "frame_index": frame,
            "submission_sequence": sequence,
            **inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            "state_pool": pool.backing,
            "memory_capacity": pool.memory_capacity,
            "sampling_grammar_mask": requests.grammar_mask,
            **completion.buffers(),
        }
        if mover is not None:
            buffers[mover.control_buffer_name] = mover.control_region.device_view
        vision_state = vision_inputs = vision_prefill = vision_storage = None
        vision_owners: list[object] = []
        if has_vision:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state_kwargs: dict[str, object] = {
                "image_token": 154854,
                "features": FEATURES,
                "hidden": model_cfg.hidden_size,
                "image_slots": config.image_concurrency,
            }
            if _supports_video_frontend() and "video_token" in inspect.signature(VisionState.__init__).parameters:
                vision_state_kwargs["video_token"] = 154855
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                **vision_state_kwargs,
            )
            vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device)
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")

        examples: dict[object, torch.Tensor] = {}
        target_logits_dtype = torch.float32 if isinstance(weights.head, torch.Tensor) else torch.bfloat16
        head_activation_mode = "a16" if isinstance(weights.head, torch.Tensor) else "auto"
        shared_mlp_overlap = bool(config.stream_overlap)
        speculation = None
        decode_scratch = None
        if config.is_dflash2:
            decode_scratch = Glm54Scratch.allocate(
                config.decode_samples,
                model_cfg.vocab_size,
                device,
                logits_dtype=target_logits_dtype,
            )
            speculation = Glm54DFlash2Preparation(
                weights,
                pool,
                requests,
                inputs,
                decode_scratch,
                inv_freq,
                parallax_stager=parallax_stager,
                mega_runtime=mega_runtime,
                mega_lane_clusters=config.mega_lane_clusters,
                mega_steal=config.mega_steal,
                body_arena=body_arena,
                trtllm_runner_cache=trtllm_runner_cache,
                tap_82_post_damp=config.tap_82_post_damp,
                mrope_axes=mrope_axes,
                compute_sms=compute_sms,
                shared_mlp_overlap=shared_mlp_overlap,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                verification_width=config.verification_width,
                examples=examples,
            )

    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=None,
        ipc=None,
        runtime=None,
        coordinator=None,
    )

    graph_modes = serving_modes(config.mtp, config.mtp_only)
    terminal_capacities = set(
        terminal_prefill_capacities(
            config.prefill_capacities,
            has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
        )
    )
    spec_graph_count = len(config.speculative_round_shapes)
    mode_prefill_count = sum(
        prefill_graph_count(config.prefill_capacities, scoring, terminal=terminal_capacities)
        for _ in graph_modes
    )
    graph_count = (
        mode_prefill_count
        + len(graph_modes) * 4 * len(config.batch_capacities)
        + (len(config.batch_capacities) if False in graph_modes else 0)
        + (spec_graph_count if config.mtp else 0)
        + (len(PATCH_CAPACITIES) if vision_state is not None else 0)
    )

    forwards: dict[str, object] = {}
    signatures: dict[str, GraphSignature] = {}
    decoders: dict[str, PreparedGlm54Decoder] = {}

    with phase(progress, "Construct graph catalog", total=graph_count) as stage:

        def add(name: str, fn: object, kind: str, rows: int, tokens: int, fields, *, enabled=None, packed: int = 0):
            if kind == "scored_prefill":
                variant = getattr(fn, "compilation_variant", None)
                fn = PreparedScoredPrefill(fn, requests, inputs)
                if variant is not None:
                    fn.compilation_variant = f"{variant}_scored"
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = fn
            signatures[name] = GraphSignature(
                kind, rows, tokens, tuple(fields), speculation_enabled=enabled, packed_token_capacity=packed
            )
            stage.update(advance=1)

        if vision_state is not None:
            assert vision_storage is not None and vision_inputs is not None and weights.vision is not None
            vcfg = GlmLoopVisionConfig.from_dict(model_cfg.vision_config)
            for capacity in reversed(PATCH_CAPACITIES):
                vname = f"vision{capacity}"
                vstorage = vision_storage.rows(capacity)
                vmeta = VisionMetadata.allocate(capacity, 1, device)
                with torch.device("meta"):
                    vmod = GlmLoopVisionModel(vcfg)
                vmod.eval().requires_grad_(False)
                encoder = PreparedVision(
                    vmod,
                    vstorage,
                    vmeta,
                    weights.vision,
                    session=session,
                    name=vname,
                    projection_workspace=arena,
                    attention_workspace=arena,
                    compute_sms=compute_sms,
                )
                encoder.functional(session=session)
                vforward = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(vname, vforward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
                vision_owners.extend((vmeta, encoder, vforward))

        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if (enabled or weights.draft is None) else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                config.prefill_capacities,
                () if enabled else config.batch_capacities,
                scoring,
            ):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample_flag in prefill_variants(kind, capacity, terminal_capacities):
                        effective_sample = bool(sample_flag and graph_kind != "scored_prefill")
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        meta = Metadata.allocate(capacity, rows, blocks, device)
                        scr = Glm54Scratch.allocate(rows, model_cfg.vocab_size, device, logits_dtype=target_logits_dtype)
                        decoder = PreparedGlm54Decoder(
                            mode_weights,
                            scr,
                            pool,
                            meta,
                            inv_freq,
                            mode=mode,
                            parallax_stager=parallax_stager,
                            mega_runtime=mega_runtime,
                            mega_lane_clusters=config.mega_lane_clusters,
                            mega_steal=config.mega_steal,
                            body_arena=body_arena,
                            trtllm_runner_cache=trtllm_runner_cache,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            sample=effective_sample,
                            tap_82_post_damp=config.tap_82_post_damp,
                            mrope_axes=mrope_axes,
                            vision=vision_state if mode == "prefill" else None,
                            compute_sms=compute_sms,
                            shared_mlp_overlap=shared_mlp_overlap,
                            session=session,
                            name=name,
                            workspace=arena,
                            examples=examples,
                        )
                        decoders[name] = decoder
                        batch = prepare_batch(
                            inputs,
                            requests,
                            meta,
                            mode=mode,
                            shard=local_shard,
                            pool=pool,
                            page_tokens=config.page_tokens,
                            validate_prefill=(
                                vision_state.validate_prefill
                                if (vision_state is not None and mode == "prefill")
                                else None
                            ),
                        )
                        context_factory = (
                            partial(
                                Sm103PreparedContext,
                                runtime=None,
                                coordinator=None,
                                compact_prefill=(mode == "prefill"),
                                examples=examples,
                                **({"compute_sms": compute_sms} if compute_sms is not None else {}),
                            )
                            if (enabled and config.is_dflash2)
                            else None
                        )
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=None,
                            coordinator=None,
                            session=session,
                            name=f"{name}.generation",
                            workspace=arena,
                            context_factory=context_factory,
                            sample=effective_sample,
                            absorb_context=bool(enabled and config.is_dflash2),
                        )
                        forward.compilation_variant = f"primary_sm103_{graph_kind}_{capacity}"
                        fields = forward_inputs
                        if mode == "prefill" and vision_state is not None:
                            fields = (*fields, "vision_token_indices", "vision_feature_slot")
                        elif mode == "decode":
                            fields = tuple(
                                f for f in fields if f not in ("token_ids", "query_lengths", "prefill_positions")
                            )
                        add(
                            name,
                            forward,
                            graph_kind,
                            rows,
                            capacity if mode == "prefill" else 1,
                            fields,
                            enabled=enabled,
                        )

        if speculation is not None:
            spec_fields = tuple(f for f in forward_inputs if f != "prefill_positions")
            for batch_sz, width, packed in sorted(
                config.speculative_round_shapes,
                key=lambda shape: (shape[2], shape[0]),
                reverse=True,
            ):
                name = f"speculative{batch_sz}x{width}p{packed}"
                round_op = speculation.round(batch_sz, width, name, target_token_capacity=packed)
                add(name, round_op, "speculative", batch_sz, width, spec_fields, enabled=True, packed=packed)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if (enabled or weights.draft is None) else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                rname = f"resume{capacity}{suffix}"
                resume = PreparedResume(
                    mode_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=None,
                    vocabulary_runtime=None,
                    coordinator=None,
                    session=session,
                    name=rname,
                    activation_mode=head_activation_mode,
                    logits_dtype=target_logits_dtype,
                    workspace=arena,
                )
                resume.compilation_variant = f"primary_sm103_resume_{capacity}"
                resume_fields = (
                    *row_inputs,
                    "sampling_grammar_mask",
                )
                add(rname, resume, "resume", capacity, 1, resume_fields, enabled=enabled)

                for mode in ("init", "restore", "snapshot"):
                    mname = f"{mode}{capacity}{suffix}"
                    maint = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=mname,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=config.page_tokens,
                        trailing_pages=(),
                        trailing_tables=None,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(mname, maint, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    if speculation is not None and hasattr(speculation, "release_examples"):
        speculation.release_examples()
    del decode_scratch
    release_unused()
    torch.cuda.empty_cache()

    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    # Release 1.634 GiB VisionScratch after tuning finalizers detach projection references, BEFORE graph capture & KV alloc!
    del vision_storage
    examples.clear()
    arena.release_preparation()
    release_unused()
    torch.cuda.empty_cache()

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    trials: dict[str, object] = {}
    if core_storage is None:
        trials, _ = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=None,
            coordinator=None,
            compile_decoder=False,
            progress=progress,
            label="Measure graph memory",
            warmup_storage=core_storage,
        )
        from ignition.preparation.host_memory import device_memory_info

        free = device_memory_info(device)[0]
        if virtual_pages is not None:
            free += virtual_pages.nbytes - len(virtual_pages.dynamic_regions) * virtual_pages.granularity
        available = free - config.headroom_bytes - _KV_ALLOCATION_MARGIN
        pages = min(available // pbytes, max_cache_pages) if config.pages is None else config.pages
        if pages < (config.minimum_pages or config.preparation_pages) or pages * pbytes > available:
            raise MemoryError("prepared GLM-5.4 graph catalog leaves insufficient HBM for requested KV pages")
        if pages > max_cache_pages:
            raise MemoryError(
                f"requested {pages} GLM-5.4 KV pages exceeds reserved virtual extent ({max_cache_pages})"
            )

    def materialize_cache():
        with phase(progress, "Allocate KV cache") as stage:
            if core_storage is not None:
                core_storage.grow("KV_PAGES", pages)
            elif virtual_pages is not None:
                virtual_pages.grow("KV_PAGES", pages)
            pool.memory_capacity[1] = pages
            pool.clear_for_preparation()
            stage.update(f"{pages * pbytes / (1 << 30):.2f} GiB on Rank 0 · {pages * config.page_tokens:,} tokens")
            for g in trials.values():
                g.reset()
            trials.clear()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=None,
        coordinator=None,
        compile_decoder=effective_compile,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize_cache,
        warmup_storage=core_storage,
        compile_kinds=_COMPILED_KINDS,
        retain_forwards=(core_storage is None),
    )

    persistent_workers = ()
    if mover is not None and core_storage is not None:
        persistent_workers = (
            mover.capture_worker_graph(
                name="sm103_expert_mover",
                retain_graphs=config.retain_graphs,
                stream=stream,
            ),
        )

    session.freeze()
    pool.clear_for_preparation()
    if mover is not None:
        mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = torch.cuda.mem_get_info(device)
    kv_bytes = pages * pbytes

    memory_report = {
        "rank": 0,
        "world_size": world_size,
        "device": config.devices[0],
        "weights_bytes": weights.allocated_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "pages": pages,
        "page_bytes": pbytes,
        "kv_bytes": kv_bytes,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "page_tokens": config.page_tokens,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning,
        "compiled_decoder": effective_compile,
        "state_row_bytes": layout.row_bytes,
        "dynamic_mover": dm_cfg.enabled,
        "tp1_parallax": True,
        "kuiper_mega": mega_runtime is not None,
        "mega_moe": config.mega_moe,
        "mega_lane_clusters": config.mega_lane_clusters,
        "mega_steal": config.mega_steal,
        "compute_sms": compute_sms,
        "max_score_multiplier": max_score_multiplier,
        "speculative_method": config.parameters.speculation.method if config.mtp else None,
        "tap_82_post_damp": config.tap_82_post_damp,
        "virtual_layers": model_cfg.effective_layers,
        "physical_layers": model_cfg.num_hidden_layers,
        "vision_enabled": vision_state is not None,
        "image_slots": config.image_concurrency if vision_state is not None else 0,
    }
    if scoring is not None:
        memory_report.update(scoring.memory_report())
    if config.mtp:
        memory_report.update(
            speculative_shapes=config.speculative_shapes,
            speculative_round_shapes=config.speculative_round_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
        )

    assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
    if template is not None:
        assets["chat_template"] = template

    eos_ids = list(model_cfg.eos_token_ids)
    gen_cfg_path = snapshot / "generation_config.json"
    if gen_cfg_path.is_file():
        gen_cfg = json.loads(gen_cfg_path.read_text())
        if "eos_token_id" in gen_cfg:
            raw_eos = gen_cfg["eos_token_id"]
            eos_ids = [int(x) for x in raw_eos] if isinstance(raw_eos, list) else [int(raw_eos)]

    buffers["request_pending_token"] = requests.pending_token
    draft_lag = 0 if config.is_dflash2 else None
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": config.page_tokens,
        "frontend": prepare_frontend(
            snapshot,
            eos_token_ids=eos_ids,
            image_spec=GLM54_IMAGE_SPEC if vision_state is not None else None,
            preprocessor=snapshot / "processor_config.json" if vision_state is not None else None,
            **(
                {"video_spec": GLM54_VIDEO_SPEC}
                if (vision_state is not None and _supports_video_frontend())
                else {}
            ),
        ),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            page_tokens=config.page_tokens,
            draft_lag=draft_lag,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            video_enabled=bool(vision_state is not None and _supports_video_frontend()),
        ),
    }
    if config.mtp:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    runner_zero_ranges: list[tuple[int, int]] = []
    for runner in trtllm_runner_cache.values():
        if hasattr(runner, "export_zero_ranges"):
            runner_zero_ranges.extend(runner.export_zero_ranges())
    zero_ranges = [
        *(() if scoring is None else scoring.zero_ranges()),
        *completion.zero_ranges(),
        *(() if parallax_stager is None else parallax_stager.export_zero_ranges()),
        *(() if body_arena is None else ((int(body_arena.data_ptr()), int(body_arena.nbytes)),)),
        *kuiper_mega_zero_ranges(mega_runtime),
        *runner_zero_ranges,
        *(() if speculation is None else speculation.zero_ranges()),
    ]
    resources = (
        scoring,
        weights,
        pool,
        requests,
        inputs,
        admission,
        commands,
        parallax_stager,
        body_arena,
        mega_runtime,
        trtllm_runner_cache,
        mover,
        inv_freq,
        mrope_axes,
        arena,
        forwards,
        decoders,
        compiled,
        stream,
        graph_pool,
        session,
        speculation,
        virtual_pages,
        vision_state,
        vision_inputs,
        vision_prefill,
        vision_owners,
    )
    prepared = PreparedModel(
        rebuild_weights=declare_weights(weights, components=REBUILD_COMPONENTS),
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        resources=resources,
        session=session,
        forwards=None if core_storage is not None else {name: compiled.get(name, fn) for name, fn in forwards.items()},
        export_zero_ranges=tuple(zero_ranges),
        close_resources=(
            *((scoring,) if scoring is not None else ()),
            *((mover,) if mover is not None else ()),
            *((virtual_pages,) if virtual_pages is not None else ()),
        ),
        persistent_workers=persistent_workers,
        server_config=server_config,
        memory_report=memory_report,
    )
    if mover is not None and core_storage is not None:
        attach_worker_metrics_to_export_manifest(
            prepared,
            core_storage,
            control_buffer_name=mover.control_buffer_name,
            metrics_offset=mover.METRICS_OFFSET,
            metrics_count=mover.METRICS_COUNT,
        )
    return prepared
