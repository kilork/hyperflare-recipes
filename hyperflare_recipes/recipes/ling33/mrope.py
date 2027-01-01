# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3 3D interleaved MRoPE matching BailingMoeV3VLRotaryEmbedding exactly."""

from __future__ import annotations

import torch

from .config import MROPE_SECTION, QK_ROPE_HEAD_DIM, ROPE_THETA


def compute_bailing_inv_freq(
    rotary_dim: int = QK_ROPE_HEAD_DIM,
    rope_theta: float = ROPE_THETA,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return FP32 inverse frequencies of shape ``[rotary_dim // 2]``."""
    return 1.0 / (
        float(rope_theta) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / float(rotary_dim))
    )


def build_mrope_axis_map(
    mrope_section: tuple[int, int, int] = MROPE_SECTION,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return axis index tensor of shape ``[rotary_dim]`` in ``{0 (T), 1 (H), 2 (W)}``.

    Reproduces ``BailingMoeV3VLRotaryEmbedding.apply_video_rope``:
      ``section = [s0, s1 + s2] * 2`` reversed -> ``[s1 + s2, s0, s1 + s2, s0]``.
      Even segments alternate ``H (1), W (2)``; odd segments use ``T (0)``.
    For ``mrope_section = (8, 12, 12)`` (rotary_dim = 64):
      Each 32-dim half has 24 alternating (H, W) channels followed by 8 T channels.
    """
    s0, s1, s2 = (int(x) for x in mrope_section)
    section = [s0, s1 + s2, s0, s1 + s2][::-1]
    axes: list[int] = []
    for i, sec in enumerate(section):
        if i % 2 == 0:
            for j in range(sec):
                axes.append(1 if (j % 2 == 0) else 2)
        else:
            axes.extend([0] * sec)
    return torch.tensor(axes, dtype=torch.long, device=device)


def compute_bailing_mrope_cos_sin(
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    axis_map: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute interleaved 3D MRoPE ``(cos, sin)`` of shape ``[N, rotary_dim]``.

    Args:
        positions_3d: ``[3, N]`` (or ``[N]`` expanded to all 3 axes) integer positions.
        inv_freq: ``[rotary_dim // 2]`` FP32 inverse frequencies.
        axis_map: ``[rotary_dim]`` axis indices from :func:`build_mrope_axis_map`.
    """
    if positions_3d.ndim == 1:
        pos = positions_3d.unsqueeze(0).expand(3, -1).float()
    elif positions_3d.ndim == 2 and positions_3d.shape[0] == 3:
        pos = positions_3d.float()
    else:
        raise ValueError(f"positions_3d must have shape [N] or [3, N], got {tuple(positions_3d.shape)}")
    half = inv_freq.shape[0]
    # freqs: [3, N, rotary_dim // 2] -> emb: [3, N, rotary_dim]
    freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, half)
    emb = torch.cat((freqs, freqs), dim=-1)
    idx = axis_map.view(1, -1).expand(pos.shape[1], -1)
    # Gather per-channel from axis 0/1/2: emb is [3, N, D] -> transpose to [N, D, 3]
    selected = emb.permute(1, 2, 0).gather(2, idx.unsqueeze(-1)).squeeze(-1)
    return selected.cos().to(dtype), selected.sin().to(dtype)


def apply_rotary_interleave(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply interleaved RoPE matching ``apply_rotary_pos_emb_interleave`` in ``modeling_bailing_moe_v3_3.py``.

    ``x`` has shape ``[..., rotary_dim]`` and ``cos``/``sin`` broadcast over leading axes
    to ``[..., rotary_dim]``.
    """
    orig_dtype = x.dtype
    d = x.shape[-1]
    # Interleave reorder: [x0, x1, x2, x3, ...] -> [x0, x2, ..., x1, x3, ...]
    x_f = x.float()
    x_reordered = x_f.view(*x.shape[:-1], d // 2, 2).transpose(-1, -2).reshape(x.shape)
    x1 = x_reordered[..., : d // 2]
    x2 = x_reordered[..., d // 2 :]
    rot_half = torch.cat((-x2, x1), dim=-1)
    out = x_reordered * cos.float() + rot_half * sin.float()
    return out.to(orig_dtype)
