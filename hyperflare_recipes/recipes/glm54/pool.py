# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged 78-layer 656B GLM_NSA latent caches, 21 FP8 index caches, and Cycle-1 SWA continuation rings."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout, StateStorage

from .config import INDEX_RECORD_BYTES, MLA_RECORD_BYTES, PAGE_TOKENS, Glm54Config

MLA_PAGE_BYTES = PAGE_TOKENS * MLA_RECORD_BYTES      # 64 * 656 = 41,984 B
INDEX_PAGE_BYTES = PAGE_TOKENS * INDEX_RECORD_BYTES  # 64 * 132 = 8,448 B


def target_page_specs(config: Glm54Config):
    """Yield 2D-compatible ``(page_bytes,)`` specs for all 78 physical target layers on Rank 0."""
    schedule = config.indexer_schedule
    for layer in range(config.num_hidden_layers):
        yield f"layer{layer}.latent_page", (MLA_PAGE_BYTES,)
        if schedule.allocates_index_cache(layer):
            yield f"layer{layer}.index_page", (INDEX_PAGE_BYTES,)


def page_specs(config: Glm54Config):
    """Yield all Rank-0 KV page tensor specs (78 physical MLA + 21 full indexers = 53,940 B/tok)."""
    yield from target_page_specs(config)


def page_bytes(config: Glm54Config) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(
    config: Glm54Config,
    *,
    draft_config=None,
    vision_enabled: bool | None = None,
) -> StateLayout:
    """Continuation row layout: 78 target partial pages, 21 index partial pages, 28x128x656 SWA ring, DFlash2 rings."""
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        (name, shape, torch.uint8) for name, shape in target_page_specs(config)
    ]
    # Cycle-1 Bank B SWA latent ring: [28, 128, 656] uint8 = 2,351,104 B (2.242 MiB/row).
    # Storing SWA state inside StateLayout guarantees prefix-cache snapshot/restore copies it automatically.
    regions.append(
        (
            "swa_latent",
            (config.layout.num_swa_layers, config.layout.loop_swa_window, MLA_RECORD_BYTES),
            torch.uint8,
        )
    )
    if draft_config is not None:
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
        from hyperflare_recipes.components.parallel import TensorParallelShard

        regions.extend(draft_context_specs(draft_config, TensorParallelShard(0, 1)))
    regions.extend(
        (
            ("last_hidden", (config.hidden_size,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    use_rotary = (not config.language_model_only) if vision_enabled is None else bool(vision_enabled)
    if use_rotary:
        regions.append(("rotary_offset", (1,), torch.int64))
        return StateLayout.from_specs(regions, rotary_region="rotary_offset")
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    """Single-GPU KV page pools (78 physical layers) and prefix-snapshot continuation storage (incl. SWA)."""

    config: Glm54Config
    is_dflash2: bool = False

    @classmethod
    def allocate(
        cls,
        config: Glm54Config,
        slots: int,
        pages: int,
        device,
        *,
        draft_config=None,
        storage=None,
        virtual=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        vision_enabled: bool | None = None,
    ) -> ContinuationPool:
        specs = tuple(page_specs(config))
        layout = continuation_layout(config, draft_config=draft_config, vision_enabled=vision_enabled)
        if storage is None and virtual is not None:
            if type(pages) is not int or pages <= 0:
                raise ValueError("cache requires positive logical page capacity")
            if type(maximum_pages) is not int or maximum_pages < pages:
                raise ValueError("virtual cache extent must cover prepared physical pages")
            state = StateStorage.allocate(layout, slots, device, storage=None)
            regions = {
                name: virtual.device_allocate(
                    name,
                    (maximum_pages, *shape),
                    torch.uint8,
                    group="KV_PAGES",
                    maximum=maximum_pages,
                    units=pages,
                )
                for name, shape in specs
            }
            state.memory_capacity[1] = pages
            return cls(
                state.backing,
                state.layout,
                state.memory_capacity,
                regions,
                state.backing,
                config,
                draft_config is not None,
            )
        backing = PagedStateStorage.allocate(
            layout,
            specs,
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
            draft_config is not None,
        )

    @property
    def swa_latent(self) -> torch.Tensor:
        """Cycle-1 Bank B SWA latent rings ``[max_state_rows, 28, 128, 656]`` uint8 inside continuation storage.

        Exposes the full ``CoreStorage`` reserved ``STATE_ROWS`` extent via ``self.reserved_region`` so
        Helios dynamic continuation-row growth scales seamlessly without fixed slot limits.
        """
        return self.reserved_region("swa_latent")

    def swa_latent_layer(self, loop_idx: int) -> torch.Tensor:
        """Return ``[rows, 128, 656]`` uint8 view for Cycle-1 loop layer ``loop_idx`` (``0..27``)."""
        if not 0 <= int(loop_idx) < self.config.layout.num_swa_layers:
            raise IndexError(f"SWA loop_idx {loop_idx} out of range [0, {self.config.layout.num_swa_layers})")
        return self.swa_latent[:, int(loop_idx)]

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def consumed_tokens(self) -> torch.Tensor:
        return self.region("consumed_tokens")

    @property
    def rotary_offset(self) -> torch.Tensor | None:
        if self.layout.rotary_region == "rotary_offset":
            return self.region("rotary_offset")
        return None

    def partial_pages(self):
        return tuple(self.pages.items())

    def trailing_pages(self):
        return ()

    def latent_cache(self, phys_layer_idx: int) -> torch.Tensor:
        key = f"layer{int(phys_layer_idx)}.latent_page"
        return self.pages[key].view(-1, PAGE_TOKENS, MLA_RECORD_BYTES)

    def index_cache(self, phys_layer_idx: int) -> torch.Tensor | None:
        key = f"layer{int(phys_layer_idx)}.index_page"
        if key in self.pages:
            return self.pages[key].view(-1, PAGE_TOKENS, INDEX_RECORD_BYTES)
        return None
