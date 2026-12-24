# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 (GlmLoop) DFlash2 parallel block-diffusion drafter preparation (SM103-native)."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace

from hyperflare_recipes.components.dflash2 import PreparedDraft
from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.sm103_dflash2 import Sm103DraftAttention, Sm103PreparedContext

from .config import PAGE_TOKENS, Glm54Config
from .decoder import Glm54Scratch, PreparedGlm54Decoder

DEFAULT_DFLASH2_REPOSITORY = "Inferact/GLM-5.4-DFlash2"
DEFAULT_DFLASH2_PATH = "Inferact/GLM-5.4-DFlash2"

GLM54_DFLASH2_EXPECTED = {
    "num_hidden_layers": 5,
    "num_attention_heads": 96,
    "num_key_value_heads": 12,
    "head_dim": 64,
    "intermediate_size": 12288,
    "sliding_window": 2048,
    "is_causal": False,
    "dflash_config": {
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 154856,
        "selector_rank": 256,
        "selector_top_k": 16,
    },
}


def load_glm54_dflash2_config(
    draft_snapshot: str | Path,
    target_config: Glm54Config,
    *,
    strict_target_layers: bool = True,
) -> DFlash2Config:
    """Load and validate ``Inferact/GLM-5.4-DFlash2`` (speculators v0.10.0a21) against 106-virtual-slot GlmLoop."""
    expected = dict(GLM54_DFLASH2_EXPECTED)
    if not strict_target_layers:
        expected = {
            "num_attention_heads": 96,
            "num_key_value_heads": 12,
            "head_dim": 64,
            "is_causal": False,
            "dflash_config": {
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "selector_rank": 256,
                "selector_top_k": 16,
            },
        }
    return DFlash2Config.from_snapshot(
        Path(draft_snapshot),
        target_hidden=target_config.hidden_size,
        target_vocabulary=target_config.vocab_size,
        target_layers=target_config.effective_layers,
        expected=expected,
    )


class Glm54DFlash2Preparation(DFlash2Preparation):
    """Rank-0 SM103-native DFlash2 preparation owner for GLM-5.4 (GlmLoop + deferred SWA verify commit)."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch: Glm54Scratch,
        inv_freq,
        *,
        parallax_stager=None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        body_arena=None,
        trtllm_runner_cache=None,
        tap_82_post_damp: bool = False,
        mrope_axes=None,
        compute_sms: int | None = None,
        shared_mlp_overlap: bool | None = None,
        completion,
        frame,
        sequence,
        session,
        workspace,
        verification_width: int = 8,
        block_size: int | None = None,
        examples=None,
    ):
        self.inv_freq = inv_freq
        self.parallax_stager = parallax_stager
        self.mega_runtime = mega_runtime
        self.mega_lane_clusters = int(mega_lane_clusters)
        self.mega_steal = bool(mega_steal)
        self.body_arena = body_arena
        self.trtllm_runner_cache = trtllm_runner_cache
        self.tap_82_post_damp = bool(tap_82_post_damp)
        self.mrope_axes = mrope_axes
        self.compute_sms = compute_sms
        self.shared_mlp_overlap = shared_mlp_overlap
        draft_block = weights.config.draft.block_size if block_size is None else block_size

        def decoder(w, tables, scr, metadata, p, *, mode="decode", runtime=None, vocabulary_runtime=None, coordinator=None, session=None, name="", workspace=None):
            del tables, runtime, vocabulary_runtime, coordinator
            return PreparedGlm54Decoder(
                w,
                scr,
                p,
                metadata,
                self.inv_freq,
                mode=mode,
                parallax_stager=self.parallax_stager,
                mega_runtime=self.mega_runtime,
                mega_lane_clusters=self.mega_lane_clusters,
                mega_steal=self.mega_steal,
                body_arena=self.body_arena,
                trtllm_runner_cache=self.trtllm_runner_cache,
                moe_step_offset=0,
                tap_82_post_damp=self.tap_82_post_damp,
                mrope_axes=self.mrope_axes,
                compute_sms=self.compute_sms,
                shared_mlp_overlap=self.shared_mlp_overlap,
                session=session,
                name=name,
                workspace=workspace,
                examples=self.examples,
            )

        super().__init__(
            weights,
            pool,
            requests,
            inputs,
            scratch,
            decoder=decoder,
            embedding=weights.embedding,
            head=weights.head,
            page_tokens=PAGE_TOKENS,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=workspace,
            verification_width=verification_width,
            block_size=draft_block,
            examples=examples,
            block_proposal_broadcast=True,
            shortlist_only=True,
        )
        # Override upstream SM120-dependent context writer and draft attention with SM103-native Triton ops.
        # PreparedParallelDraftRound.verify() automatically invokes self.decoder.commit(counts, records, metadata)
        # when w > 1 so rejected speculative tokens never overwrite pool.swa_latent!
        draft_attn_factory = (
            partial(Sm103DraftAttention, compute_sms=self.compute_sms)
            if self.compute_sms is not None
            else Sm103DraftAttention
        )
        self.forwards = SimpleNamespace(
            decoder=decoder,
            context=partial(
                Sm103PreparedContext,
                runtime=None,
                coordinator=None,
                examples=self.examples,
                **({"compute_sms": self.compute_sms} if self.compute_sms is not None else {}),
            ),
            draft=partial(
                PreparedDraft,
                embedding=weights.embedding,
                head=weights.head,
                output_multiplier=1.0,
                final_logit_softcapping=None,
                embedding_runtime=None,
                examples=self.examples,
                attention_factory=draft_attn_factory,
                shortlist_only=True,
                shortlist_runtime=None,
                **({"compute_sms": self.compute_sms} if self.compute_sms is not None else {}),
            ),
            markov=None,
        )

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (t.data_ptr(), t.numel() * t.element_size())
            for t in (self.rng.generation, self.rng.target_offset, self.generation, self.offset)
        )
