# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Continuation state pool (63 KDA + 9 CSA pending buffers) and paged CSA KV+indexer storage."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import (
    INDEX_COMPRESS_RATIO,
    INDEX_HEAD_DIM,
    KDA_HEAD_DIM,
    KDA_SHORT_CONV_KERNEL,
    Ling33Config,
    QK_ROPE_HEAD_DIM,
)
from .dcp import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LATENT_SUBPAGE_RECORDS,
    PAGE_COMPRESSED_BLOCKS,
    PAGE_RECORDS,
)
from .indexer import CSAPendingBlockState


def page_specs(config: Ling33Config):
    """Per-rank CSA latent (64 x 656 B) and 4x-compressed indexer (16 x 132 B) page regions."""
    for layer_idx in config.csa_layers:
        yield f"layer{layer_idx}.latent", (PAGE_RECORDS * LATENT_RECORD_BYTES,)
        yield f"layer{layer_idx}.indexer", (PAGE_COMPRESSED_BLOCKS * INDEX_RECORD_BYTES,)


def page_bytes(config: Ling33Config) -> int:
    """Bytes per rank per logical page across all 9 CSA layers (396,864 B at FP8 KV)."""
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(
    config: Ling33Config,
    world_size: int,
    *,
    speculative_tokens: int = 0,
    draft_layers: int = 0,
    draft_window: int = 2048,
) -> StateLayout:
    """One continuation row preserves all 63 KDA recurrent+conv states, 9 CSA pending tail buffers,
    optional 3L DSpark SWA-2048 BF16 KV rings, and per-layer partial pages."""
    local_heads = config.num_attention_heads // world_size
    # b12x plan_kda_fused_verify requires conv_state.shape[-1] >= 10 (max_speculative_tokens >= 7)
    conv_hist = (KDA_SHORT_CONV_KERNEL - 1) + (
        max(int(speculative_tokens), 7) if int(speculative_tokens) > 0 else 0
    )
    tail = INDEX_COMPRESS_RATIO - 1
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for layer_idx in config.kda_layers:
        regions.append((f"layer{layer_idx}.convolution", (3 * local_heads * KDA_HEAD_DIM, conv_hist), torch.bfloat16))
        regions.append((f"layer{layer_idx}.recurrent", (local_heads, KDA_HEAD_DIM, KDA_HEAD_DIM), torch.float32))
    for layer_idx in config.csa_layers:
        regions.append((f"layer{layer_idx}.pending_raw_k", (tail, INDEX_HEAD_DIM), torch.bfloat16))
        regions.append((f"layer{layer_idx}.pending_gate_k", (tail, INDEX_HEAD_DIM), torch.bfloat16))
        regions.append((f"layer{layer_idx}.pending_cos_sin0", (2, QK_ROPE_HEAD_DIM), torch.bfloat16))
    for layer_idx in range(int(draft_layers)):
        regions.append((f"draft{layer_idx}.kv", (int(draft_window), 576), torch.bfloat16))
    for name, shape in page_specs(config):
        regions.append((name, shape, torch.uint8))
    regions.append(("last_hidden", (config.hidden_size,), torch.bfloat16))
    regions.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(regions)


def continuation_row_bytes(
    config: Ling33Config,
    world_size: int,
    *,
    speculative_tokens: int = 0,
    draft_layers: int = 0,
    draft_window: int = 2048,
) -> int:
    return continuation_layout(
        config,
        world_size,
        speculative_tokens=speculative_tokens,
        draft_layers=draft_layers,
        draft_window=draft_window,
    ).row_bytes


class ContinuationPool(PagedStateStorage):
    """Typed ``PagedStateStorage`` subclass for Ling-3.3-flash (63 KDA + 9 CSA + pending tail + DSpark SWA)."""

    @classmethod
    def for_model(
        cls,
        config: Ling33Config,
        world_size: int,
        slots: int,
        pages: int,
        device,
        *,
        speculative_tokens: int = 0,
        draft_layers: int = 0,
        draft_window: int = 2048,
        **kwargs,
    ) -> ContinuationPool:
        specs = tuple(page_specs(config))
        layout = continuation_layout(
            config,
            world_size,
            speculative_tokens=speculative_tokens,
            draft_layers=draft_layers,
            draft_window=draft_window,
        )
        return cls.allocate(
            layout,
            specs,
            slots,
            pages,
            device,
            pinned_pages=(name for name, _ in specs if name.endswith(".indexer")),
            **kwargs,
        )

    def draft_swa(self, layer_idx: int) -> torch.Tensor:
        return self.reserved_region(f"draft{layer_idx}.kv")

    def recurrent(self, layer_idx: int):
        from hyperflare_recipes.components.recurrent import DeltaState

        return DeltaState(
            self.reserved_region(f"layer{layer_idx}.convolution"),
            self.reserved_region(f"layer{layer_idx}.recurrent"),
        )

    def pending_indexer(self, layer_idx: int) -> CSAPendingBlockState:
        return CSAPendingBlockState(
            raw_k=self.reserved_region(f"layer{layer_idx}.pending_raw_k"),
            gate_k=self.reserved_region(f"layer{layer_idx}.pending_gate_k"),
            cos_sin0=self.reserved_region(f"layer{layer_idx}.pending_cos_sin0"),
        )

    def latent_pages(self, layer_idx: int) -> torch.Tensor:
        return self.pages[f"layer{layer_idx}.latent"].view(-1, LATENT_SUBPAGE_RECORDS, LATENT_RECORD_BYTES)

    def indexer_pages(self, layer_idx: int) -> torch.Tensor:
        return self.pages[f"layer{layer_idx}.indexer"].view(-1, PAGE_COMPRESSED_BLOCKS * INDEX_RECORD_BYTES)

    def share_pages(self, storage, group):
        """Share each CSA layer's paged latent pool across intra-switch DCP ranks via CUDA IPC."""
        names = [name for name in self.pages if name.startswith("layer") and name.endswith(".latent")]
        regions = {region.address: region for region in storage.dynamic_regions}
        addresses = storage.peer_storage.share_regions(group, [regions[self.pages[name].data_ptr()] for name in names])
        return {
            int(name.split(".")[0].removeprefix("layer")): torch.tensor(
                pointers, dtype=torch.int64, device=self.backing.device
            )
            for name, pointers in zip(names, addresses, strict=True)
        }


__all__ = [
    "ContinuationPool",
    "continuation_layout",
    "continuation_row_bytes",
    "page_bytes",
    "page_specs",
]
