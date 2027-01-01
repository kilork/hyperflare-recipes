# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured vision upload inputs and slot feature pool for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import HIDDEN_SIZE


@dataclass(frozen=True)
class VisionInputs:
    """Host-uploaded vision patch tensors for one captured VISION graph invocation."""

    patches: torch.Tensor                 # [P_max, 1536] float32 (3 * 2 * 16 * 16)
    interpolation_indices: torch.Tensor   # [P_max, 4] int64
    interpolation_weights: torch.Tensor   # [P_max, 4] float32
    position_ids: torch.Tensor            # [P_max, 2] int64
    cu_seqlens: torch.Tensor              # [max_images + 1] int32
    num_patches: torch.Tensor             # [1] int32
    feature_slot: torch.Tensor            # [1] int32
    feature_offset: torch.Tensor          # [1] int32

    @classmethod
    def allocate(cls, max_patches: int, max_images: int, device: torch.device | str) -> VisionInputs:
        if max_patches <= 0 or max_patches % 4 != 0 or max_images <= 0:
            raise ValueError("VisionInputs requires positive max_images and max_patches divisible by 4")
        return cls(
            patches=torch.zeros((max_patches, 1536), dtype=torch.float32, device=device),
            interpolation_indices=torch.zeros((max_patches, 4), dtype=torch.int64, device=device),
            interpolation_weights=torch.zeros((max_patches, 4), dtype=torch.float32, device=device),
            position_ids=torch.zeros((max_patches, 2), dtype=torch.int64, device=device),
            cu_seqlens=torch.zeros((max_images + 1,), dtype=torch.int32, device=device),
            num_patches=torch.zeros((1,), dtype=torch.int32, device=device),
            feature_slot=torch.zeros((1,), dtype=torch.int32, device=device),
            feature_offset=torch.zeros((1,), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class VisionFeaturePool:
    """Per-request BF16 projected vision feature arena ``[slots, features_per_request, 4096]``."""

    features: torch.Tensor

    @classmethod
    def allocate(
        cls,
        slots: int,
        features_per_request: int,
        device: torch.device | str,
        *,
        hidden_size: int = HIDDEN_SIZE,
    ) -> VisionFeaturePool:
        return cls(torch.zeros((slots, features_per_request, hidden_size), dtype=torch.bfloat16, device=device))


__all__ = ["VisionFeaturePool", "VisionInputs"]
