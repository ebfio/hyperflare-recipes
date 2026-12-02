# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, 656-byte / 132-byte paged KV contract, and GLM frontend syntax."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import INDEX_RECORD_BYTES, PAGE_TOKENS

VOCABULARY = 154880
INPUT_VOCABULARY = 154880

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
    """Lossless KV codec encoding for one contiguous checkpoint field (0 stores raw bytes)."""
    if str(dtype) == "torch.bfloat16":
        return 2
    if str(dtype) == "torch.uint8" and name.endswith((".index", ".index_page")):
        if tuple(shape[-2:]) == (PAGE_TOKENS, INDEX_RECORD_BYTES) or tuple(shape[-1:]) == (
            PAGE_TOKENS * INDEX_RECORD_BYTES,
        ):
            return 41
    return 0


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int = PAGE_TOKENS,
    draft_lag: int | None = None,
    rows: int = 1,
    regions=(),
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
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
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
    page_tables = [
        dict(buffer="page_tables", page_offset=0),
        *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else []),
    ]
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
        vision=None,
        frontend=FRONTEND,
    )
