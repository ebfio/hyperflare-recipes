# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract tests for GLM-5 / GLM-5.3 1-GPU GB300 SM103 Parallax."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from hyperflare_recipes.components.fp8_indexer import GlmDsaIndexerSchedule
from hyperflare_recipes.components.sm103_expert_mover import (
    LAYER_DESC_BYTES,
    PREDICTOR_STATE_BYTES,
    QUEUE_HEADER_BYTES,
    SCALAR_SWAP_DESC_BYTES,
    PredictorConfig,
    pack_layer_mover_desc,
    pack_predictor_layer_state,
    pack_scalar_swap_desc,
)
from hyperflare_recipes.components.three_tier_moe import (
    PARALLAX_BODY_ARENA_BYTES,
    kuiper_mega_enabled,
    parallax_prefill_stager_bytes,
    parallax_prefill_stager_rows,
    resolve_tier_placement,
)
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.glm5.recipe import RECIPE as GLM5_RECIPE


def test_glm5_recipe_registered_tp1_parallax():
    names = {r.name for r in recipes()}
    assert "glm5" in names
    assert 1 in GLM5_RECIPE.ranks
    assert 1 in GLM5_RECIPE.plain_ranks
    assert GLM5_RECIPE.served_model_name == "GLM-5.3"
    assert kuiper_mega_enabled(1) is True


def test_glm5_dsa_indexer_schedule_kv_accounting():
    types = tuple("full" if i % 4 == 0 else "shared" for i in range(78))
    sched = GlmDsaIndexerSchedule(target_types=types, mtp_type="shared", index_share_for_mtp_iteration=True)
    assert sched.num_target_layers == 78
    assert sched.num_mla_caches == 79
    assert sched.num_index_caches == len(sched.full_target_layers)
    assert sched.kv_bytes_per_token == 79 * 656 + sched.num_index_caches * 132


def test_sm103_mover_layer_desc_and_scalar_swap_abi():
    assert LAYER_DESC_BYTES == 192
    assert QUEUE_HEADER_BYTES == 270784
    assert PREDICTOR_STATE_BYTES == 128
    assert SCALAR_SWAP_DESC_BYTES == 48

    sdesc = pack_scalar_swap_desc(
        host_scalars_ptr=0x1000,
        hbm_output1_scale_ptr=0x2000,
        hbm_output1_gate_scale_ptr=0x3000,
        hbm_output2_scale_ptr=0x4000,
        hbm_gate_alpha_ptr=0x5000,
    )
    assert len(sdesc) == SCALAR_SWAP_DESC_BYTES

    ldesc = pack_layer_mover_desc(
        host_plane_ptrs=(0x10, 0x20, 0x30, 0x40),
        hbm_plane_ptrs=(0x50, 0x60, 0x70, 0x80),
        plane_row_bytes=(16, 16, 16, 16),
        live_slot_map_ptr=0x90,
        slot_owner_ptr=0xA0,
        layer_epoch_ptr=0xB0,
        num_experts=256,
        num_hbm_slots=135,
        num_host_experts=154,
        scalar_swap_desc_ptr=0xDEAD0000,
    )
    assert len(ldesc) == LAYER_DESC_BYTES
    assert struct.unpack_from("<Q", ldesc, 184)[0] == 0xDEAD0000

    pstate = pack_predictor_layer_state(
        scores_ptr=0x100,
        last_seen_ptr=0x200,
        born_ptr=0x300,
        cooldown_ptr=0x400,
        init_clock=64,
        layer_idx=0,
        config=PredictorConfig(max_score_multiplier=0),
        num_host_experts=154,
    )
    assert len(pstate) == PREDICTOR_STATE_BYTES
    assert struct.unpack_from("<I", pstate, 76)[0] == 0


def test_parallax_placement_and_prefill_stager_budget(tmp_path: Path):
    placement_file = tmp_path / "parallax_134_0_122.json"
    placement_file.write_text(json.dumps({
        "default": {"counts": [134, 0, 122]},
        "dynamic_mover": {"enabled": True, "movable_slots": 32, "spare_slots": 1, "max_score_multiplier": 0},
    }))
    placement = resolve_tier_placement(placement_file, moe_layer_indices=tuple(range(3, 78)), num_experts=256)
    assert placement.max_tier2_experts == 0
    assert placement.max_tier3_experts == 122
    assert placement.max_host_experts == 154
    rows = parallax_prefill_stager_rows(122, 154, spare_slots=1)
    assert rows == 126
    assert parallax_prefill_stager_bytes(rows) < (3 << 30)
    assert PARALLAX_BODY_ARENA_BYTES > 0
