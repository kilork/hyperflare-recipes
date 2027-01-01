# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""27-layer Qwen3-MoE ViT + 2-layer GELU linear_proj vision encoder for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    HIDDEN_SIZE,
    VISION_DEPTH,
    VISION_HIDDEN_SIZE,
    VISION_INTERMEDIATE_SIZE,
    VISION_NUM_HEADS,
    VISION_OUT_HIDDEN_SIZE,
    VISION_PATCH_SIZE,
    VISION_SPATIAL_MERGE_SIZE,
    VISION_TEMPORAL_PATCH_SIZE,
)


def vision_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 vision 2D RoPE matching ``_bailing_vision_apply_rotary_pos_emb``."""
    orig_q, orig_k = q.dtype, k.dtype
    if cos.size(-1) * 2 == q.shape[-1]:
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
    qf, kf = q.float(), k.float()
    cf, sf = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    h = q.shape[-1] // 2
    q_rot = torch.cat((-qf[..., h:], qf[..., :h]), dim=-1)
    k_rot = torch.cat((-kf[..., h:], kf[..., :h]), dim=-1)
    return (qf * cf + q_rot * sf).to(orig_q), (kf * cf + k_rot * sf).to(orig_k)


@weight_container((
    "patch_weight",
    "patch_bias",
    "pos_embed",
    "blocks",
    "merger_norm_weight",
    "merger_norm_bias",
    "proj0_weight",
    "proj0_bias",
    "proj2_weight",
    "proj2_bias",
))
@dataclass(frozen=True)
class Ling33VisionWeights:
    """Loaded BF16 weights for ``model.visual`` (27 blocks) + ``linear_proj`` (4608->4096->4096)."""

    patch_weight: torch.Tensor        # [1152, 1536] flattened from [1152, 3, 2, 16, 16]
    patch_bias: torch.Tensor          # [1152]
    pos_embed: torch.Tensor           # [2304, 1152]
    blocks: tuple[dict[str, torch.Tensor], ...]  # 27 blocks
    merger_norm_weight: torch.Tensor  # [1152]
    merger_norm_bias: torch.Tensor    # [1152]
    proj0_weight: torch.Tensor        # [4096, 4608]
    proj0_bias: torch.Tensor          # [4096]
    proj2_weight: torch.Tensor        # [4096, 4096]
    proj2_bias: torch.Tensor          # [4096]


def reference_vision_forward(
    pixel_values: torch.Tensor,
    interpolation_indices: torch.Tensor,
    interpolation_weights: torch.Tensor,
    position_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    weights: Ling33VisionWeights,
) -> torch.Tensor:
    """Exact BF16 forward for Ling-3.3 ``model.visual`` + 2-layer GELU ``linear_proj``.

    Args:
        pixel_values: ``[P, 1536]`` packed patch vectors (3 * 2 * 16 * 16) in spatial-merge order.
        interpolation_indices: ``[P, 4]`` int64 bilinear indices into ``48x48`` ``pos_embed``.
        interpolation_weights: ``[P, 4]`` float32 bilinear weights.
        position_ids: ``[P, 2]`` int64 ``(row, col)`` spatial patch coordinates.
        cu_seqlens: ``[N+1]`` int32 cumulative patch lengths per image/frame.
    Returns:
        ``[P // 4, 4096]`` projected visual embeddings ready for multimodal scatter.
    """
    dtype = weights.patch_weight.dtype
    device = pixel_values.device
    p = pixel_values.shape[0]
    head_dim = VISION_HIDDEN_SIZE // VISION_NUM_HEADS  # 72
    rotary_dim = head_dim // 2  # 36

    # 1. Conv3d patch embed as linear (preserving exact BF16 rounding per modeling_bailing_moe_v3_3.py:574)
    x = F.linear(pixel_values.to(dtype), weights.patch_weight, weights.patch_bias)

    # 2. Bilinear 48x48 learned position interpolation
    pos_emb = (weights.pos_embed[interpolation_indices] * interpolation_weights.to(dtype).unsqueeze(-1)).sum(dim=1)
    x = x + pos_emb

    # 3. 2D spatial RoPE (theta=10000, rotary_dim=36 -> cos/sin [P, 36])
    max_pos = int(position_ids.max().item()) + 1 if p > 0 else 1
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[position_ids].flatten(1)
    sin = freqs.sin()[position_ids].flatten(1)

    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    scale = head_dim ** -0.5

    # 4. 27 ViT blocks
    for blk in weights.blocks:
        h1 = F.layer_norm(x, (VISION_HIDDEN_SIZE,), blk["norm1.weight"], blk["norm1.bias"], eps=1e-6)
        qkv = F.linear(h1, blk["attn.qkv.weight"], blk["attn.qkv.bias"])
        q, k, v = qkv.split(VISION_HIDDEN_SIZE, dim=-1)
        q = q.view(p, VISION_NUM_HEADS, head_dim)
        k = k.view(p, VISION_NUM_HEADS, head_dim)
        v = v.view(p, VISION_NUM_HEADS, head_dim)
        q, k = vision_apply_rotary_pos_emb(q, k, cos, sin)

        outs = []
        for qs, ks, vs in zip(torch.split(q, lengths, dim=0), torch.split(k, lengths, dim=0), torch.split(v, lengths, dim=0)):
            if qs.shape[0] == 0:
                continue
            o = F.scaled_dot_product_attention(
                qs.transpose(0, 1).unsqueeze(0),
                ks.transpose(0, 1).unsqueeze(0),
                vs.transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
            outs.append(o.squeeze(0).transpose(0, 1))
        attn_out = torch.cat(outs, dim=0).reshape(p, VISION_HIDDEN_SIZE)
        x = x + F.linear(attn_out, blk["attn.proj.weight"], blk["attn.proj.bias"])

        h2 = F.layer_norm(x, (VISION_HIDDEN_SIZE,), blk["norm2.weight"], blk["norm2.bias"], eps=1e-6)
        mlp = F.linear(
            F.gelu(F.linear(h2, blk["mlp.linear_fc1.weight"], blk["mlp.linear_fc1.bias"]), approximate="tanh"),
            blk["mlp.linear_fc2.weight"],
            blk["mlp.linear_fc2.bias"],
        )
        x = x + mlp

    # 5. Pre-merge LayerNorm (use_postshuffle_norm=False) -> 2x2 merge [P//4, 4608] -> 2-layer exact GELU linear_proj
    merged = F.layer_norm(x, (VISION_HIDDEN_SIZE,), weights.merger_norm_weight, weights.merger_norm_bias, eps=1e-6)
    merged = merged.view(p // (VISION_SPATIAL_MERGE_SIZE ** 2), VISION_OUT_HIDDEN_SIZE)
    proj = F.gelu(F.linear(merged, weights.proj0_weight, weights.proj0_bias), approximate="none")
    return F.linear(proj, weights.proj2_weight, weights.proj2_bias)


class PreparedLing33Vision:
    """CUDA-graph-safe 27-layer Qwen3-MoE ViT + 2-layer GELU linear_proj using b12x ``PreparedVarlenAttention``.

    Eliminates all host ``.item()`` / ``.tolist()`` syncs by precomputing a persistent
    ``[max_grid_side, 18]`` 2D spatial RoPE table and executing all 27 blocks via native
    ``head_dim=72`` ``PreparedVarlenAttention`` + ``UnquantizedProjection``.
    """

    def __init__(
        self,
        weights: Ling33VisionWeights,
        capacity: int,
        *,
        max_images: int = 8,
        max_grid_side: int = 512,
        session,
        workspace,
        name: str = "ling33.vision",
    ) -> None:
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
        from ignition.preparation.persistent import active_core_storage, persistent_copy

        self.weights = weights
        self.capacity = int(capacity)
        self.head_dim = VISION_HIDDEN_SIZE // VISION_NUM_HEADS  # 72
        rotary_dim = self.head_dim // 2  # 36
        device = weights.patch_weight.device
        dtype = weights.patch_weight.dtype

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
        )
        t = torch.arange(max_grid_side, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos_tbl = freqs.cos().contiguous()
        sin_tbl = freqs.sin().contiguous()
        if active_core_storage() is not None and device.type == "cuda":
            cos_tbl = persistent_copy(cos_tbl)
            sin_tbl = persistent_copy(sin_tbl)
        self.cos_table = cos_tbl
        self.sin_table = sin_tbl
        self.max_grid_side = int(max_grid_side)

        # Shared declaration tensors across the 27 identical blocks
        p = self.capacity
        f_cap = p // (VISION_SPATIAL_MERGE_SIZE ** 2)
        patches_decl = torch.zeros((p, weights.patch_weight.shape[1]), dtype=dtype, device=device)
        hidden_decl = torch.zeros((p, VISION_HIDDEN_SIZE), dtype=dtype, device=device)
        qkv_decl = torch.zeros((p, 3 * VISION_HIDDEN_SIZE), dtype=dtype, device=device)
        q_decl = torch.zeros((p, VISION_NUM_HEADS, self.head_dim), dtype=dtype, device=device)
        k_decl = torch.zeros((p, VISION_NUM_HEADS, self.head_dim), dtype=dtype, device=device)
        v_decl = torch.zeros((p, VISION_NUM_HEADS, self.head_dim), dtype=dtype, device=device)
        attn_decl = torch.zeros((p, VISION_NUM_HEADS, self.head_dim), dtype=dtype, device=device)
        cu_decl = torch.zeros((max_images + 1,), dtype=torch.int32, device=device)
        fc1_decl = torch.zeros((p, VISION_INTERMEDIATE_SIZE), dtype=dtype, device=device)
        merged_decl = torch.zeros((f_cap, VISION_OUT_HIDDEN_SIZE), dtype=dtype, device=device)
        proj_decl = torch.zeros((f_cap, HIDDEN_SIZE), dtype=dtype, device=device)

        self.patch_proj = UnquantizedProjection(
            patches_decl, weights.patch_weight, hidden_decl, session=session, name=f"{name}.patch"
        ).functional(session=session)
        self.attention = PreparedVarlenAttention(
            q_decl,
            k_decl,
            v_decl,
            cu_decl,
            attn_decl,
            session=session,
            workspace=workspace,
            name=f"{name}.varlen",
            max_seqlen=p,
        ).functional(session=session)

        block_ops = []
        for idx, blk in enumerate(weights.blocks):
            qkv_p = UnquantizedProjection(
                hidden_decl, blk["attn.qkv.weight"], qkv_decl, session=session, name=f"{name}.b{idx}.qkv"
            ).functional(session=session)
            out_p = UnquantizedProjection(
                hidden_decl, blk["attn.proj.weight"], hidden_decl, session=session, name=f"{name}.b{idx}.proj"
            ).functional(session=session)
            fc1_p = UnquantizedProjection(
                hidden_decl, blk["mlp.linear_fc1.weight"], fc1_decl, session=session, name=f"{name}.b{idx}.fc1"
            ).functional(session=session)
            fc2_p = UnquantizedProjection(
                fc1_decl, blk["mlp.linear_fc2.weight"], hidden_decl, session=session, name=f"{name}.b{idx}.fc2"
            ).functional(session=session)
            block_ops.append((blk, qkv_p, out_p, fc1_p, fc2_p))
        self.block_ops = tuple(block_ops)

        self.proj0 = UnquantizedProjection(
            merged_decl, weights.proj0_weight, proj_decl, session=session, name=f"{name}.proj0"
        ).functional(session=session)
        self.proj2 = UnquantizedProjection(
            proj_decl, weights.proj2_weight, proj_decl, session=session, name=f"{name}.proj2"
        ).functional(session=session)

    def __call__(
        self,
        pixel_values: torch.Tensor,
        interpolation_indices: torch.Tensor,
        interpolation_weights: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        w = self.weights
        dtype = w.patch_weight.dtype
        p = self.capacity

        x = self.patch_proj(pixel_values.to(dtype)) + w.patch_bias
        safe_idx = interpolation_indices.clamp(0, w.pos_embed.shape[0] - 1)
        pos_emb = (w.pos_embed[safe_idx] * interpolation_weights.to(dtype).unsqueeze(-1)).sum(dim=1)
        x = x + pos_emb

        safe_pos = position_ids.clamp(0, self.max_grid_side - 1)
        cos = self.cos_table[safe_pos].flatten(1)  # [P, 36]
        sin = self.sin_table[safe_pos].flatten(1)  # [P, 36]

        for blk, qkv_p, out_p, fc1_p, fc2_p in self.block_ops:
            h1 = F.layer_norm(x, (VISION_HIDDEN_SIZE,), blk["norm1.weight"], blk["norm1.bias"], eps=1e-6)
            qkv = qkv_p(h1) + blk["attn.qkv.bias"]
            q, k, v = qkv.split(VISION_HIDDEN_SIZE, dim=-1)
            q = q.view(p, VISION_NUM_HEADS, self.head_dim)
            k = k.view(p, VISION_NUM_HEADS, self.head_dim)
            v = v.view(p, VISION_NUM_HEADS, self.head_dim).contiguous()
            q, k = vision_apply_rotary_pos_emb(q, k, cos, sin)
            attn_out = self.attention(q.contiguous(), k.contiguous(), v, cu_seqlens).reshape(p, VISION_HIDDEN_SIZE)
            x = x + (out_p(attn_out) + blk["attn.proj.bias"])

            h2 = F.layer_norm(x, (VISION_HIDDEN_SIZE,), blk["norm2.weight"], blk["norm2.bias"], eps=1e-6)
            mlp_mid = F.gelu(fc1_p(h2) + blk["mlp.linear_fc1.bias"], approximate="tanh")
            x = x + (fc2_p(mlp_mid) + blk["mlp.linear_fc2.bias"])

        merged = F.layer_norm(x, (VISION_HIDDEN_SIZE,), w.merger_norm_weight, w.merger_norm_bias, eps=1e-6)
        merged = merged.view(p // (VISION_SPATIAL_MERGE_SIZE ** 2), VISION_OUT_HIDDEN_SIZE)
        proj = F.gelu(self.proj0(merged) + w.proj0_bias, approximate="none")
        return self.proj2(proj) + w.proj2_bias


__all__ = [
    "HIDDEN_SIZE",
    "Ling33VisionWeights",
    "PreparedLing33Vision",
    "VISION_DEPTH",
    "VISION_HIDDEN_SIZE",
    "VISION_INTERMEDIATE_SIZE",
    "VISION_NUM_HEADS",
    "VISION_OUT_HIDDEN_SIZE",
    "VISION_PATCH_SIZE",
    "VISION_SPATIAL_MERGE_SIZE",
    "VISION_TEMPORAL_PATCH_SIZE",
    "reference_vision_forward",
    "vision_apply_rotary_pos_emb",
]
