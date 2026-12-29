# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure PyTorch reference arithmetic for the DSpine2-b8 draft model."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MHC_POST_MULT = 2.0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    value = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (weight.float() * value).to(x.dtype)


def precompute_cos_sin(
    dim: int,
    seqlen: int,
    *,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SGLang ``precompute_freqs_cis`` converted to ``(cos, sin)`` [seqlen, dim/2]."""
    def correction_dim(num_rotations: float, max_seq_len: float) -> float:
        return (
            dim * math.log(max_seq_len / (num_rotations * 2 * math.pi))
            / (2 * math.log(base))
        )

    def correction_range(low_rot: float, high_rot: float) -> tuple[int, int]:
        low = math.floor(correction_dim(low_rot, original_seq_len))
        high = math.ceil(correction_dim(high_rot, original_seq_len))
        return max(low, 0), min(high, dim - 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = correction_range(beta_fast, beta_slow)
        ramp = torch.clamp(
            (torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3),
            0.0,
            1.0,
        )
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    positions = torch.arange(seqlen, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    cos, sin = angles.cos(), angles.sin()
    if device is not None:
        cos, sin = cos.to(device), sin.to(device)
    return cos, sin


def _apply_rope_tail(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply complex RoPE to the trailing ``2 * cos.shape[-1]`` channels."""
    rd = cos.shape[-1] * 2
    head = x[..., :-rd]
    tail = x[..., -rd:].float().unflatten(-1, (-1, 2))
    a, b = tail[..., 0], tail[..., 1]
    cos = cos.to(x.device)
    sin = sin.to(x.device)
    if x.ndim >= 3 and cos.ndim == x.ndim - 1 and cos.shape[:-1] == x.shape[:-2]:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    c, s = cos, sin
    if inverse:
        s = -s
    rot = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
    return torch.cat((head, rot.to(x.dtype)), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _apply_rope_tail(x, cos, sin, inverse=False)


def apply_rope_inverse(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _apply_rope_tail(x, cos, sin, inverse=True)


def quantize_cache_fp8(values: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Bit-exact block-32 E4M3 cache quantization with ceiling UE8M0 power-of-two scale."""
    channels = values.shape[-1]
    pad = -channels % block_size
    src = F.pad(values, (0, pad)) if pad else values
    grouped = src.float().unflatten(-1, (-1, block_size))
    maximum = grouped.abs().amax(-1, keepdim=True)
    val = maximum.clamp_min(1e-4) * (1.0 / 448.0)
    bits = val.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    increment = (bits & ((1 << 23) - 1)) != 0
    scale = ((exponent + increment.to(torch.int32)) << 23).view(torch.float32)
    rounded = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    out = (rounded * scale).flatten(-2).to(values.dtype)
    return out[..., :channels] if pad else out


def position_cos_sin(
    positions: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    safe = positions.to(torch.long).clamp(0, cos_table.shape[0] - 1)
    return cos_table.index_select(0, safe.reshape(-1)).view(*positions.shape, -1), \
        sin_table.index_select(0, safe.reshape(-1)).view(*positions.shape, -1)


def mhc_mixes(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    hc_mult: int = 4,
    rms_eps: float = 1e-20,
    eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(pre, post, comb)`` from residual streams ``[..., hc, H]``."""
    shape = streams.shape
    x = streams.reshape(-1, hc_mult * shape[-1]).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    mixes = F.linear(x, fn.float()) * rsqrt
    pre_raw = mixes[:, :hc_mult]
    post_raw = mixes[:, hc_mult : 2 * hc_mult]
    comb_raw = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult)
    base_f = base.float()
    scale_f = scale.float()
    pre = torch.sigmoid(pre_raw * scale_f[0] + base_f[:hc_mult]) + eps
    post = MHC_POST_MULT * torch.sigmoid(
        post_raw * scale_f[1] + base_f[hc_mult : 2 * hc_mult]
    )
    comb = comb_raw * scale_f[2] + base_f[2 * hc_mult :].view(hc_mult, hc_mult)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def mhc_combine(streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    hc = streams.shape[-2]
    return (streams.float() * pre.float().unsqueeze(-1)).sum(dim=-2).to(streams.dtype)


def mhc_post(
    sub_out: torch.Tensor,
    streams: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    lead, hc, hidden = streams.shape[:-2], streams.shape[-2], streams.shape[-1]
    s = streams.reshape(-1, hc, hidden).float()
    c = comb.reshape(-1, hc, hc).float()
    mixed = torch.einsum("njh,nji->nih", s, c)
    out = post.reshape(-1, hc).float().unsqueeze(-1) * sub_out.reshape(-1, 1, hidden).float()
    out = out + mixed
    return out.reshape(*lead, hc, hidden).to(streams.dtype)


def hc_head_collapse(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    hc_mult: int = 4,
    norm_eps: float = 1e-20,
    eps: float = 1e-6,
) -> torch.Tensor:
    shape, dtype = streams.shape, streams.dtype
    x = streams.reshape(shape[0], hc_mult * shape[-1]).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, fn.float()) * rsqrt
    pre = torch.sigmoid(mixes * scale.float() + base.float()) + eps
    y = (pre.unsqueeze(-1) * x.view(shape)).sum(dim=-2)
    return y.to(dtype)


def sqrtsoftplus_topk(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    *,
    top_k: int,
    routed_scaling_factor: float = 1.5,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1 routing: sqrt(softplus(logits)), bias only for selection."""
    logits = F.linear(x.float(), gate_weight.float())
    scores = F.softplus(logits).sqrt()
    choice = scores if correction_bias is None else scores + correction_bias.float()
    ids = torch.topk(choice, top_k, dim=-1, sorted=False)[1]
    vals = scores.gather(-1, ids)
    if renormalize:
        vals = vals / (vals.sum(dim=-1, keepdim=True) + 1e-20)
    return (vals * routed_scaling_factor).to(x.dtype), ids


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def shared_kv_attention(
    query: torch.Tensor,
    win_kv: torch.Tensor,
    win_visible: torch.Tensor,
    glob_kv: torch.Tensor,
    glob_visible: torch.Tensor,
    draft_kv: torch.Tensor,
    sinks: torch.Tensor,
    *,
    causal_block: bool = True,
) -> torch.Tensor:
    """Reference MQA over ``[Win | Global | Block | Sink]``; query ``[bs,B,heads,D]``."""
    bs, block, heads, channels = query.shape
    win_w, glob_w = win_kv.shape[1], glob_kv.shape[1]
    keys = torch.cat(
        (win_kv.to(query.dtype), glob_kv.to(query.dtype), draft_kv.to(query.dtype)), dim=1
    )
    q_flat = query.reshape(bs, block * heads, channels)
    scores = torch.bmm(q_flat, keys.transpose(1, 2)).float()
    scores = scores.view(bs, block, heads, win_w + glob_w + block).transpose(1, 2)
    scores = scores * (channels**-0.5)
    scores[..., :win_w] = scores[..., :win_w].masked_fill(
        ~win_visible.view(bs, 1, 1, win_w), float("-inf")
    )
    if glob_visible is not None:
        scores[..., win_w : win_w + glob_w] = scores[..., win_w : win_w + glob_w].masked_fill(
            ~glob_visible.view(bs, 1, 1, glob_w), float("-inf")
        )
    block_scores = scores[..., win_w + glob_w :]
    if causal_block:
        mask = torch.triu(
            torch.ones((block, block), dtype=torch.bool, device=query.device), diagonal=1
        )
        block_scores = block_scores.masked_fill(mask.view(1, 1, block, block), float("-inf"))
    sink_scores = sinks[:heads].float().view(1, heads, 1, 1).expand(
        bs, heads, block, 1
    )
    probs = torch.cat((scores[..., :win_w], scores[..., win_w : win_w + glob_w],
                       block_scores, sink_scores), dim=-1).softmax(dim=-1)
    p_flat = probs[..., :-1].transpose(1, 2).reshape(bs, block * heads, win_w + glob_w + block)
    out = torch.bmm(p_flat.to(keys.dtype), keys).view(bs * block, heads, channels)
    return out.to(query.dtype)


def slot0_fusion(
    slot0_embed: torch.Tensor,
    anchor_prev_hidden: torch.Tensor,
    *,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eh_proj_weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-20,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    e = rms_norm(slot0_embed, enorm_weight, eps)
    h = rms_norm(anchor_prev_hidden.to(slot0_embed.dtype), hnorm_weight, eps)
    eh = torch.cat((e, h), dim=-1).to(eh_proj_weight.dtype)
    delta = F.linear(eh, eh_proj_weight).float() * gate.float()
    if valid_mask is not None:
        delta = delta * valid_mask.unsqueeze(-1).float()
    return (slot0_embed.float() + delta).to(slot0_embed.dtype)


def slot_embed_blocks(blocks: torch.Tensor, slot_embed: torch.Tensor) -> torch.Tensor:
    anchor_rms = blocks[:, :1, :].float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
    delta = anchor_rms * slot_embed.transpose(0, 1).float().unsqueeze(0)
    return torch.cat(
        (blocks[:, :1, :], (blocks[:, 1:, :].float() + delta).to(blocks.dtype)), dim=1
    )


def context_slot_init(
    blocks: torch.Tensor,
    raw_slot0_embed: torch.Tensor,
    anchor_prev_hidden: torch.Tensor,
    *,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weights: torch.Tensor,
    eps: float = 1e-20,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    bs, block, _ = blocks.shape
    rank = up_weights.shape[-2]
    anchor_rms = (
        raw_slot0_embed.float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
    )
    w_dtype = down_weight.dtype
    e = rms_norm(raw_slot0_embed.to(w_dtype), enorm_weight.to(w_dtype), eps)
    h = rms_norm(anchor_prev_hidden.to(w_dtype), hnorm_weight.to(w_dtype), eps)
    if valid_mask is not None:
        h = h * valid_mask.unsqueeze(-1).to(h.dtype)
    eh = torch.cat((e, h), dim=-1)
    latents = F.silu(F.linear(eh, down_weight).float()).to(w_dtype).view(bs, block - 1, rank)
    up_weights = up_weights.to(device=latents.device, dtype=w_dtype)
    deltas = torch.einsum("bnr,nrh->bnh", latents, up_weights)
    prior = anchor_rms.unsqueeze(1) * deltas.float()
    return torch.cat(
        (blocks[:, :1, :], (blocks[:, 1:, :].float() + prior).to(blocks.dtype)), dim=1
    )


def lift_delta_to_streams(
    streams: torch.Tensor, pre_mix: torch.Tensor, delta_full: torch.Tensor
) -> torch.Tensor:
    delta_flat = delta_full.reshape(-1, streams.shape[-1]).float()
    denom = pre_mix.float().sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return (streams.float() + (delta_flat / denom).unsqueeze(1)).to(streams.dtype)


def union_l36_l32_indices(l36: torch.Tensor, l32: torch.Tensor, target_k: int) -> torch.Tensor:
    """Order-preserving union of L36 slots followed by novel L32 slots up to target_k."""
    base_k = l36.shape[-1]
    out_k = int(target_k)
    if out_k <= base_k:
        return l36[:, :out_k].to(torch.int32)
    extra = out_k - base_k
    sorted36 = torch.sort(l36, dim=-1).values
    pos = torch.searchsorted(sorted36, l32).clamp(0, max(base_k - 1, 0))
    in36 = (sorted36.gather(1, pos) == l32) & (l32 >= 0)
    novel = torch.where(in36 | (l32 < 0), torch.full_like(l32, -1), l32)
    order = (novel < 0).to(torch.int8).argsort(dim=-1, stable=True)
    novel = novel.gather(1, order)
    if extra <= novel.shape[-1]:
        take = novel[:, :extra]
    else:
        pad = torch.full((l36.shape[0], extra - novel.shape[-1]), -1,
                         dtype=l36.dtype, device=l36.device)
        take = torch.cat((novel, pad), dim=-1)
    return torch.cat((l36, take), dim=-1).to(torch.int32)
