# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, 656-byte / 132-byte paged KV + SWA continuation contract, and GLM-5.4 frontend syntax."""

from __future__ import annotations

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .recipe import PAGE_TOKENS

VOCABULARY = 154880
INPUT_VOCABULARY = 154880
VISION = dict(
    features_per_request=8192,
    max_images=4,
    patches_per_feature=4,
    patch_capacities=[64, 256, 1024, 4096, 16384, 32768],
)

FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    rejected_tokens=[*range(154830, 154836), 154854, 154855],
    message_end_markers=["<|user|>", "<|system|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(
        ["system"],
        append_role="user",
        minimum_messages=0,
        required_start="[gMASK]<sop><|system|>",
        required_end="<|user|>",
    ),
)


def checkpoint_encoding(name: str, dtype: object, shape: tuple[int, ...]) -> int:
    """Lossless KV codec encoding for one contiguous GLM-5.4 checkpoint field."""
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8" and base.endswith((".index", ".index_page")):
        nbytes = math.prod(dims)
        if nbytes > 0 and nbytes % c.CodecEncoding.INDEX_132.block_bytes == 0:
            return c.CodecEncoding.INDEX_132
    if dtype_name == "torch.float8_e4m3fn" and base.startswith("draft") and base.endswith((".key", ".value")):
        nbytes = math.prod(dims)
        if nbytes > 0 and nbytes % c.CodecEncoding.FP8_PAGE_512.block_bytes == 0:
            return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int = PAGE_TOKENS,
    draft_lag: int | None = None,
    rows: int = 1,
    regions=(),
    image_slots: int = 4,
    video_enabled: bool = False,
):
    cache_regions = list(regions)
    for name, tensor in pool.pages.items():
        cache_regions.append(
            c.history_region(
                buffers,
                f"cache.{name}",
                tensor,
                p.PAGED_LATENT,
                tokens_per_record=1,
            )
        )
    kinds = {s.kind for s in signatures.values()}
    has_vision = "vision" in kinds
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    vision = None
    frontend = FRONTEND
    if has_vision:
        if type(image_slots) is not int or image_slots <= 0:
            raise ValueError("vision graphs require positive image_slots")
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
        vision = {**VISION, "feature_slots": image_slots}
        if video_enabled:
            rejected_tokens = [154834, 154835]
            image_tokens = dict(feature_token=154854, video_feature_token=154855, span=None)
        else:
            rejected_tokens = [*range(154832, 154836), 154855]
            image_tokens = dict(feature_token=154854, span=None)
        frontend = {
            **FRONTEND,
            "rejected_tokens": rejected_tokens,
            "image_preparation": p.GLM_IMAGE_PREPARATION,
            "image_layout": p.GLM_IMAGE_LAYOUT,
            "position_dimensions": 3,
            "image_tokens": image_tokens,
        }
    else:
        for values in inputs.values():
            for field in (
                "prefill_positions",
                "vision_token_indices",
                "vision_feature_slot",
                "vision_left",
                "vision_right",
            ):
                values.pop(field, None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
        rows=rows,
    )
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    return c.model_contract(
        vocabulary=VOCABULARY,
        input_vocabulary=INPUT_VOCABULARY,
        page_tokens=page_tokens,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, cache_regions, buffers, field_encoding=checkpoint_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *cache_regions,
        ],
        graphs=graphs,
        vision=vision,
        frontend=frontend,
    )
