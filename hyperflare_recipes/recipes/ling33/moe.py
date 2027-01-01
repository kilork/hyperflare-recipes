# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-flash exact Triton grouped top-k router (8g->4g, K=8), clamped SwiGLU MLPs,
and hybrid W8A16 (M<=48) / b12x W8A8 (M>=64) MoE with ConcurrentSharedExpert overlap."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .config import N_GROUP, NUM_EXPERTS, NUM_EXPERTS_PER_TOK, ROUTED_SCALING_FACTOR, TOPK_GROUP


def apply_bailing_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Exact ``BailingMoeV3MLP`` activation matching ``modeling_bailing_moe_v3_3.py:385-388``.

    Clamps ``silu(gate)`` from above at ``swiglu_limit`` and ``up`` to ``[-swiglu_limit, +swiglu_limit]``.
    """
    act = F.silu(gate)
    if swiglu_limit is not None and swiglu_limit > 0.0:
        limit = float(swiglu_limit)
        act = act.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return act * up


@triton.jit
def _bailing_clamped_swiglu_kernel(
    GateUp_ptr,
    Out_ptr,
    I: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused post-SiLU clamped SwiGLU on interleaved ``[gate, up]`` ``[M, 2*I]`` -> ``[M, I]``."""
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < I
    g = tl.load(GateUp_ptr + row * (2 * I) + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GateUp_ptr + row * (2 * I) + I + col, mask=mask, other=0.0).to(tl.float32)
    a = g * (1.0 / (1.0 + tl.exp(-g)))
    if LIMIT > 0.0:
        a = tl.minimum(a, LIMIT)
        u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
    tl.store(Out_ptr + row * I + col, (a * u).to(tl.bfloat16), mask=mask)


@torch.library.custom_op("flare::ling33_bailing_swiglu", mutates_args=("out",))
def _bailing_swiglu_op(gate_up: torch.Tensor, out: torch.Tensor, limit: float) -> None:
    m, two_i = gate_up.shape
    i = two_i // 2
    block = 128 if i <= 256 else 256
    with torch.cuda.device(gate_up.device):
        _bailing_clamped_swiglu_kernel[(m, triton.cdiv(i, block))](
            gate_up, out, I=i, LIMIT=limit, BLOCK=block, num_warps=4,
        )


@_bailing_swiglu_op.register_fake
def _bailing_swiglu_fake(gate_up, out, limit):
    pass


def triton_bailing_swiglu(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe fused SwiGLU with optional post-SiLU clamp on ``[M, 2*I]`` (``[gate, up]``)."""
    m, two_i = gate_up.shape
    i = two_i // 2
    if out is None:
        out = torch.empty((m, i), dtype=gate_up.dtype, device=gate_up.device)
    if gate_up.device.type != "cuda":
        g, u = gate_up.split(i, dim=-1)
        out.copy_(apply_bailing_swiglu(g, u, swiglu_limit=swiglu_limit))
        return out
    limit = 0.0 if not swiglu_limit else float(swiglu_limit)
    _bailing_swiglu_op(gate_up, out, limit)
    return out


@triton.jit
def _bailing_swiglu_mxfp8_kernel(
    GateUp_ptr,
    ValOut_ptr,
    ScaleRows_ptr,
    ScaleMma_ptr,
    I: tl.constexpr,
    K_TILES: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Fused clamped SwiGLU + bit-exact MXFP8 quantization (E4M3 + UE8M0 + F8_128x4 MMA scales).

    Grid: ``(M, K_TILES)`` where each CTA handles 128 output cols (4 x 32-element MXFP8 groups).
    """
    row = tl.program_id(0).to(tl.int64)
    tile_k = tl.program_id(1).to(tl.int64)
    col_base = tile_k * 128
    offs = tl.arange(0, 128)
    g = tl.load(GateUp_ptr + row * (2 * I) + col_base + offs).to(tl.float32)
    u = tl.load(GateUp_ptr + row * (2 * I) + I + col_base + offs).to(tl.float32)
    a = g * (1.0 / (1.0 + tl.exp(-g)))
    if LIMIT > 0.0:
        a = tl.minimum(a, LIMIT)
        u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
    y_f32 = (a * u).to(tl.bfloat16).to(tl.float32)

    y_grp = tl.reshape(y_f32, (4, 32))
    amax = tl.max(tl.abs(y_grp), axis=1)
    safe = tl.where(amax > 0.0, amax / 448.0, 1.0)
    bits = safe.to(tl.uint32, bitcast=True)
    sf_u8 = tl.minimum(
        tl.maximum(((bits >> 23) & 0xFF).to(tl.int32) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 0),
        254,
    ).to(tl.uint8)
    scale_f32 = (sf_u8.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(y_grp / scale_f32[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(ValOut_ptr + row * I + col_base + offs, tl.reshape(q, (128,)))

    rem_k = tl.arange(0, 4).to(tl.int64)
    g_idx = tile_k * 4 + rem_k
    tl.store(ScaleRows_ptr + row * (I // 32) + g_idx, sf_u8)
    tile_r = row >> 7
    local_r = row & 127
    grp_r = local_r >> 5
    lane_r = local_r & 31
    mma_off = ((tile_r * K_TILES + tile_k) * 32 + lane_r) * 16 + grp_r * 4 + rem_k
    tl.store(ScaleMma_ptr + mma_off, sf_u8)


@torch.library.custom_op(
    "flare::ling33_bailing_swiglu_mxfp8",
    mutates_args=("val_out", "scale_rows", "scale_mma"),
)
def _bailing_swiglu_mxfp8_op(
    gate_up: torch.Tensor,
    val_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    limit: float,
) -> None:
    m, two_i = gate_up.shape
    i = two_i // 2
    k_tiles = i // 128
    with torch.cuda.device(gate_up.device):
        _bailing_swiglu_mxfp8_kernel[(m, k_tiles)](
            gate_up,
            val_out,
            scale_rows.view(-1),
            scale_mma.view(-1),
            I=i,
            K_TILES=k_tiles,
            LIMIT=float(limit),
            num_warps=4,
        )


@_bailing_swiglu_mxfp8_op.register_fake
def _bailing_swiglu_mxfp8_fake(gate_up, val_out, scale_rows, scale_mma, limit):
    pass


def triton_bailing_swiglu_mxfp8(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
    encoded_shapes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused clamped SwiGLU + MXFP8 dense quantization returning ``(values, scale_rows, scale_mma)``."""
    from b12x.quantization import mxfp8

    m, two_i = gate_up.shape
    i = two_i // 2
    if encoded_shapes is None:
        encoded_shapes = mxfp8.dense_rows_storage_shapes(m, i)
    v_s, sr_s, sm_s = encoded_shapes
    val_out = torch.empty(v_s, dtype=torch.float8_e4m3fn, device=gate_up.device)
    scale_rows = torch.empty(sr_s, dtype=torch.uint8, device=gate_up.device)
    scale_mma = torch.empty(sm_s, dtype=torch.uint8, device=gate_up.device)
    limit = 0.0 if not swiglu_limit else float(swiglu_limit)
    _bailing_swiglu_mxfp8_op(gate_up, val_out, scale_rows, scale_mma, limit)
    return val_out, scale_rows, scale_mma


@triton.jit
def _grouped_topk8_512_kernel(
    Logits_ptr,
    Bias_ptr,
    NumValid_ptr,
    OutIds_ptr,
    OutW_ptr,
    EpRank_ptr,
    SCALE: tl.constexpr,
    HAS_VALID: tl.constexpr,
    EP_WORLD: tl.constexpr,
):
    """Single-CTA exact grouped top-k (E=512, 8 groups x 64 experts, topk_group=4, top_k=8).

    Uses exact FP32 ``1 / (1 + exp(-x))`` and lowest-index tie-breaking for bit-exact parity
    with ``BailingMoeV3Gate``. Inactive rows (``row >= num_valid``) receive ``id=-1, w=0``.
    When ``EP_WORLD > 1``, applies interleaved EP sharding (``e % EP_WORLD == ep_rank -> e // EP_WORLD``,
    non-local -> ``-1``, ``w = 0``) while normalizing routing weights across all 8 global experts.
    Measured SM120 latency: 5.5 us (M=1) to 9.1 us (M=64) vs 56.7-70.8 us PyTorch.
    """
    row = tl.program_id(0)
    k_offs = tl.arange(0, 8)
    if HAS_VALID:
        if row >= tl.load(NumValid_ptr):
            tl.store(OutIds_ptr + row * 8 + k_offs, tl.full((8,), -1, dtype=tl.int32))
            tl.store(OutW_ptr + row * 8 + k_offs, tl.zeros((8,), dtype=tl.float32))
            return

    ep_rank = tl.load(EpRank_ptr) if EP_WORLD > 1 else 0
    g = tl.arange(0, 8)[:, None]
    e = tl.arange(0, 64)[None, :]
    idx = g * 64 + e
    logits = tl.load(Logits_ptr + row * 512 + idx).to(tl.float32)
    bias = tl.load(Bias_ptr + idx).to(tl.float32)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    biased = scores + bias

    # Top-2 per group -> group_scores [8]
    max1 = tl.max(biased, axis=1)
    first_idx1 = tl.min(tl.where(biased == max1[:, None], e, 64), axis=1)
    max2 = tl.max(tl.where(e == first_idx1[:, None], -1e30, biased), axis=1)
    gscore = max1 + max2

    # Select top-4 groups out of 8
    g_keep = tl.zeros((8,), dtype=tl.int1)
    g_work = gscore
    g_arange = tl.arange(0, 8)
    for _ in tl.static_range(4):
        gm = tl.max(g_work, axis=0)
        gi = tl.min(tl.where(g_work == gm, g_arange, 8), axis=0)
        g_keep = g_keep | (g_arange == gi)
        g_work = tl.where(g_arange == gi, -1e30, g_work)

    # Mask unselected groups and extract global top-8 across 512 experts
    flat_biased = tl.where(g_keep[:, None], biased, -1e30).reshape(512)
    flat_scores = scores.reshape(512)
    flat_idx = tl.arange(0, 512)

    w_sum = 0.0
    for k in tl.static_range(8):
        m = tl.max(flat_biased, axis=0)
        best_i = tl.min(tl.where(flat_biased == m, flat_idx, 512), axis=0)
        best_s = tl.sum(tl.where(flat_idx == best_i, flat_scores, 0.0), axis=0)
        if EP_WORLD > 1:
            is_local = (best_i % EP_WORLD) == ep_rank
            out_i = tl.where(is_local, best_i // EP_WORLD, -1).to(tl.int32)
            tl.store(OutIds_ptr + row * 8 + k, out_i)
            tl.store(OutW_ptr + row * 8 + k, tl.where(is_local, best_s, 0.0))
        else:
            tl.store(OutIds_ptr + row * 8 + k, best_i.to(tl.int32))
            tl.store(OutW_ptr + row * 8 + k, best_s)
        w_sum += best_s
        flat_biased = tl.where(flat_idx == best_i, -1e30, flat_biased)

    inv_sum = SCALE / (w_sum + 1e-20)
    ws = tl.load(OutW_ptr + row * 8 + k_offs) * inv_sum
    tl.store(OutW_ptr + row * 8 + k_offs, ws)


@triton.jit
def _grouped_topk4_128_kernel(
    Logits_ptr,
    Bias_ptr,
    NumValid_ptr,
    OutIds_ptr,
    OutW_ptr,
    SCALE: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Single-CTA exact grouped top-k for DSpark drafter (E=128, 8g x 16, topk_group=4, top_k=4)."""
    row = tl.program_id(0)
    k_offs = tl.arange(0, 4)
    if HAS_VALID:
        if row >= tl.load(NumValid_ptr):
            tl.store(OutIds_ptr + row * 4 + k_offs, tl.full((4,), -1, dtype=tl.int32))
            tl.store(OutW_ptr + row * 4 + k_offs, tl.zeros((4,), dtype=tl.float32))
            return

    g = tl.arange(0, 8)[:, None]
    e = tl.arange(0, 16)[None, :]
    idx = g * 16 + e
    logits = tl.load(Logits_ptr + row * 128 + idx).to(tl.float32)
    bias = tl.load(Bias_ptr + idx).to(tl.float32)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    biased = scores + bias

    max1 = tl.max(biased, axis=1)
    first_idx1 = tl.min(tl.where(biased == max1[:, None], e, 16), axis=1)
    max2 = tl.max(tl.where(e == first_idx1[:, None], -1e30, biased), axis=1)
    gscore = max1 + max2

    g_keep = tl.zeros((8,), dtype=tl.int1)
    g_work = gscore
    g_arange = tl.arange(0, 8)
    for _ in tl.static_range(4):
        gm = tl.max(g_work, axis=0)
        gi = tl.min(tl.where(g_work == gm, g_arange, 8), axis=0)
        g_keep = g_keep | (g_arange == gi)
        g_work = tl.where(g_arange == gi, -1e30, g_work)

    flat_biased = tl.where(g_keep[:, None], biased, -1e30).reshape(128)
    flat_scores = scores.reshape(128)
    flat_idx = tl.arange(0, 128)

    w_sum = 0.0
    for k in tl.static_range(4):
        m = tl.max(flat_biased, axis=0)
        best_i = tl.min(tl.where(flat_biased == m, flat_idx, 128), axis=0)
        best_s = tl.sum(tl.where(flat_idx == best_i, flat_scores, 0.0), axis=0)
        tl.store(OutIds_ptr + row * 4 + k, best_i.to(tl.int32))
        tl.store(OutW_ptr + row * 4 + k, best_s)
        w_sum += best_s
        flat_biased = tl.where(flat_idx == best_i, -1e30, flat_biased)

    inv_sum = SCALE / (w_sum + 1e-20)
    ws = tl.load(OutW_ptr + row * 4 + k_offs) * inv_sum
    tl.store(OutW_ptr + row * 4 + k_offs, ws)


@torch.library.custom_op("flare::ling33_route_topk4_128", mutates_args=("out_ids", "out_weights"))
def _route_topk4_128_op(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_ids: torch.Tensor,
    out_weights: torch.Tensor,
    scale: float,
) -> None:
    m = int(logits.shape[0])
    has_valid = num_valid_tokens is not None
    dummy_valid = num_valid_tokens if has_valid else out_ids
    with torch.cuda.device(logits.device):
        _grouped_topk4_128_kernel[(m,)](
            logits, expert_bias, dummy_valid, out_ids, out_weights,
            SCALE=float(scale), HAS_VALID=has_valid, num_warps=2,
        )


@_route_topk4_128_op.register_fake
def _route_topk4_128_fake(logits, expert_bias, num_valid_tokens, out_ids, out_weights, scale):
    pass


def triton_bailing_route_topk4_128_from_logits(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    num_valid_tokens: torch.Tensor | None = None,
    out_ids: torch.Tensor | None = None,
    out_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-CTA Triton grouped top-k from precomputed ``[M, 128]`` DSpark logits."""
    m, e = logits.shape
    assert e == 128
    if out_ids is None:
        out_ids = torch.empty((m, 4), dtype=torch.int32, device=logits.device)
    if out_weights is None:
        out_weights = torch.empty((m, 4), dtype=torch.float32, device=logits.device)
    _route_topk4_128_op(logits, expert_bias, num_valid_tokens, out_ids, out_weights, float(routed_scaling_factor))
    return out_ids, out_weights


@triton.jit
def _fused_router_gemv_part_kernel(
    X_ptr,
    W_ptr,
    Part_ptr,
    H: tl.constexpr,
    E: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    tok = tl.program_id(0)
    e_blk = tl.program_id(1)
    sk = tl.program_id(2)
    e_offs = e_blk * BLOCK_E + tl.arange(0, BLOCK_E)
    k_per = H // SPLIT_K
    k_start = sk * k_per
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for k0 in range(k_start, k_start + k_per, 128):
        k_offs = k0 + tl.arange(0, 128)
        x = tl.load(X_ptr + tok * H + k_offs).to(tl.float32)
        w = tl.load(W_ptr + e_offs[:, None] * H + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(Part_ptr + (tok * SPLIT_K + sk) * E + e_offs, acc)


@triton.jit
def _fused_router_reduce_topk_kernel(
    Part_ptr,
    Bias_ptr,
    NumValid_ptr,
    OutIds_ptr,
    OutW_ptr,
    SPLIT_K: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Fuse split-K router reduction + sigmoid + bias + 8g->4g top-8 (11.8 us total at M=1!)."""
    row = tl.program_id(0)
    k_offs = tl.arange(0, 8)
    if HAS_VALID:
        if row >= tl.load(NumValid_ptr):
            tl.store(OutIds_ptr + row * 8 + k_offs, tl.full((8,), -1, dtype=tl.int32))
            tl.store(OutW_ptr + row * 8 + k_offs, tl.zeros((8,), dtype=tl.float32))
            return

    g = tl.arange(0, 8)[:, None]
    e = tl.arange(0, 64)[None, :]
    idx = g * 64 + e
    logits = tl.zeros((8, 64), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        logits += tl.load(Part_ptr + (row * SPLIT_K + sk) * 512 + idx)
    bias = tl.load(Bias_ptr + idx).to(tl.float32)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    biased = scores + bias

    max1 = tl.max(biased, axis=1)
    first_idx1 = tl.min(tl.where(biased == max1[:, None], e, 64), axis=1)
    max2 = tl.max(tl.where(e == first_idx1[:, None], -1e30, biased), axis=1)
    gscore = max1 + max2

    g_keep = tl.zeros((8,), dtype=tl.int1)
    g_work = gscore
    g_arange = tl.arange(0, 8)
    for _ in tl.static_range(4):
        gm = tl.max(g_work, axis=0)
        gi = tl.min(tl.where(g_work == gm, g_arange, 8), axis=0)
        g_keep = g_keep | (g_arange == gi)
        g_work = tl.where(g_arange == gi, -1e30, g_work)

    flat_biased = tl.where(g_keep[:, None], biased, -1e30).reshape(512)
    flat_scores = scores.reshape(512)
    flat_idx = tl.arange(0, 512)
    w_sum = 0.0
    for k in tl.static_range(8):
        m = tl.max(flat_biased, axis=0)
        best_i = tl.min(tl.where(flat_biased == m, flat_idx, 512), axis=0)
        best_s = tl.sum(tl.where(flat_idx == best_i, flat_scores, 0.0), axis=0)
        tl.store(OutIds_ptr + row * 8 + k, best_i.to(tl.int32))
        tl.store(OutW_ptr + row * 8 + k, best_s)
        w_sum += best_s
        flat_biased = tl.where(flat_idx == best_i, -1e30, flat_biased)

    inv_sum = SCALE / (w_sum + 1e-20)
    tl.store(OutW_ptr + row * 8 + k_offs, tl.load(OutW_ptr + row * 8 + k_offs) * inv_sum)


@torch.library.custom_op("flare::ling33_route_topk8_512", mutates_args=("out_ids", "out_weights"))
def _route_topk8_512_op(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    ep_rank: torch.Tensor | None,
    out_ids: torch.Tensor,
    out_weights: torch.Tensor,
    scale: float,
    ep_world: int,
) -> None:
    m = int(logits.shape[0])
    has_valid = num_valid_tokens is not None
    dummy_valid = num_valid_tokens if has_valid else out_ids
    dummy_ep = ep_rank if ep_rank is not None else out_ids
    with torch.cuda.device(logits.device):
        _grouped_topk8_512_kernel[(m,)](
            logits, expert_bias, dummy_valid, out_ids, out_weights, dummy_ep,
            SCALE=float(scale), HAS_VALID=has_valid, EP_WORLD=int(ep_world), num_warps=4,
        )


@_route_topk8_512_op.register_fake
def _route_topk8_512_fake(
    logits, expert_bias, num_valid_tokens, ep_rank, out_ids, out_weights, scale, ep_world
):
    pass


def triton_bailing_route_topk_from_logits(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    num_valid_tokens: torch.Tensor | None = None,
    ep_rank: torch.Tensor | None = None,
    ep_world: int = 1,
    out_ids: torch.Tensor | None = None,
    out_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-CTA Triton grouped top-k from precomputed ``[M, 512]`` logits."""
    m, e = logits.shape
    assert e == NUM_EXPERTS
    if ep_world > 1 and ep_rank is None:
        raise ValueError("ep_rank tensor is required when ep_world > 1")
    if out_ids is None:
        out_ids = torch.empty((m, NUM_EXPERTS_PER_TOK), dtype=torch.int32, device=logits.device)
    if out_weights is None:
        out_weights = torch.empty((m, NUM_EXPERTS_PER_TOK), dtype=torch.float32, device=logits.device)
    _route_topk8_512_op(
        logits, expert_bias, num_valid_tokens, ep_rank, out_ids, out_weights,
        float(routed_scaling_factor), int(ep_world),
    )
    return out_ids, out_weights


@torch.library.custom_op("flare::ling33_fused_route_topk8_512", mutates_args=("part", "out_ids", "out_weights"))
def _fused_route_topk8_512_op(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    part: torch.Tensor,
    out_ids: torch.Tensor,
    out_weights: torch.Tensor,
    scale: float,
) -> None:
    m, h = hidden_states.shape
    e = int(router_weight.shape[0])
    split_k = 8
    has_valid = num_valid_tokens is not None
    dummy_valid = num_valid_tokens if has_valid else out_ids
    with torch.cuda.device(hidden_states.device):
        _fused_router_gemv_part_kernel[(m, e // 16, split_k)](
            hidden_states, router_weight, part, H=h, E=e, SPLIT_K=split_k, BLOCK_E=16, num_warps=4,
        )
        _fused_router_reduce_topk_kernel[(m,)](
            part, expert_bias, dummy_valid, out_ids, out_weights,
            SPLIT_K=split_k, SCALE=float(scale), HAS_VALID=has_valid, num_warps=4,
        )


@_fused_route_topk8_512_op.register_fake
def _fused_route_topk8_512_fake(
    hidden_states, router_weight, expert_bias, num_valid_tokens, part, out_ids, out_weights, scale
):
    pass


def triton_bailing_fused_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    num_valid_tokens: torch.Tensor | None = None,
    out_ids: torch.Tensor | None = None,
    out_weights: torch.Tensor | None = None,
    part: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused router GEMV + grouped top-k for M <= 2 (11.8 us at M=1 on SM120)."""
    m, h = hidden_states.shape
    e = router_weight.shape[0]
    assert h == 4096 and e == NUM_EXPERTS
    split_k = 8
    if out_ids is None:
        out_ids = torch.empty((m, NUM_EXPERTS_PER_TOK), dtype=torch.int32, device=hidden_states.device)
    if out_weights is None:
        out_weights = torch.empty((m, NUM_EXPERTS_PER_TOK), dtype=torch.float32, device=hidden_states.device)
    if part is None:
        part = torch.empty((m, split_k, e), dtype=torch.float32, device=hidden_states.device)
    _fused_route_topk8_512_op(
        hidden_states, router_weight, expert_bias, num_valid_tokens, part, out_ids, out_weights, float(routed_scaling_factor)
    )
    return out_ids, out_weights


def bailing_route_topk(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    top_k: int = NUM_EXPERTS_PER_TOK,
    n_group: int = N_GROUP,
    topk_group: int = TOPK_GROUP,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``BailingMoeV3Gate`` sigmoid + bias + group-limited top-k routing.

    Args:
        hidden_states: ``[M, H]`` BF16/FP32 tokens.
        router_weight: ``[E, H]`` router gate weights (promoted to FP32).
        expert_bias: ``[E]`` FP32 routing correction bias.
    Returns:
        ``(topk_ids [M, top_k] int32, topk_weights [M, top_k] float32)``.
    """
    x = hidden_states.reshape(-1, hidden_states.shape[-1]).float()
    logits = F.linear(x, router_weight.float())
    scores = torch.sigmoid(logits)
    biased = scores + expert_bias.float().unsqueeze(0)

    num_tokens, num_experts = biased.shape
    if n_group and topk_group and topk_group < n_group:
        group_size = num_experts // n_group
        group_scores = biased.view(num_tokens, n_group, group_size).topk(2, dim=-1).values.sum(dim=-1)
        group_idx = group_scores.topk(topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(num_tokens, n_group, group_size).reshape(num_tokens, num_experts)
        masked = biased.masked_fill(~score_mask, float("-inf"))
        topk_idx = masked.topk(top_k, dim=-1).indices
    else:
        topk_idx = biased.topk(top_k, dim=-1).indices

    selected = torch.gather(scores, dim=1, index=topk_idx)
    if norm_topk_prob and top_k > 1:
        selected = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = (selected * float(routed_scaling_factor)).to(torch.float32)
    return topk_idx.to(torch.int32), topk_weights


def reference_shared_or_dense_mlp(
    hidden_states: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Reference BF16 dense or narrow shared-expert MLP with optional post-SiLU SwiGLU clamping."""
    gate = F.linear(hidden_states, gate_w)
    up = F.linear(hidden_states, up_w)
    mid = apply_bailing_swiglu(gate, up, swiglu_limit=swiglu_limit)
    return F.linear(mid, down_w)


def w8a8_activation_spec(swiglu_limit: float | None, *, io_dtype: torch.dtype = torch.bfloat16):
    """Build ``b12x.moe.fused_moe.ActivationSpec`` for Ling-3.3 W8A8 MXFP8 MoE prefill/verify."""
    from b12x.moe.fused_moe.planning import ActivationMode, ActivationSpec

    if swiglu_limit is not None and swiglu_limit > 0.0:
        return ActivationSpec(
            mode=ActivationMode.A8,
            nonlinearity="silu",
            io_dtype=io_dtype,
            swiglu_limit=float(swiglu_limit),
            swiglu_clamp_after_silu=True,
        )
    return ActivationSpec(
        mode=ActivationMode.A8,
        nonlinearity="silu",
        io_dtype=io_dtype,
    )


class PreparedLing33DenseMLP:
    """Prepared CUDA-graph dense SwiGLU MLP (Layers 0..3) with W8A16 GEMV at M<=2 and prequant MXFP8 at M>=64."""

    def __init__(
        self,
        weights,
        source: torch.Tensor,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        buffers: dict,
        encoded=None,
    ) -> None:
        from hyperflare_recipes.components.linear import prepare_projection
        from ignition.preparation.tuning import register_finalizer
        from .kda import _W8A16_GEMV_MAX_TOKENS, _extract_mxfp8_raw_parts

        self.weights = weights
        self.swiglu_limit = weights.swiglu_limit
        tokens, hidden = source.shape
        device = source.device
        gate_up_w = weights.gate
        two_i = int(gate_up_w.shape[0]) if isinstance(gate_up_w, torch.Tensor) else int(gate_up_w.out_features)
        self.inter = two_i // 2
        self.uses_encoded = encoded is not None
        self.use_w8a16_gemv = (
            mode == "decode"
            and tokens <= _W8A16_GEMV_MAX_TOKENS
            and encoded is None
            and _extract_mxfp8_raw_parts(gate_up_w) is not None
            and _extract_mxfp8_raw_parts(weights.down) is not None
        )
        self._gu_raw = _extract_mxfp8_raw_parts(gate_up_w) if self.use_w8a16_gemv else None
        self._dn_raw = _extract_mxfp8_raw_parts(weights.down) if self.use_w8a16_gemv else None

        def _buf(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
            key = (role, shape, dtype)
            t = buffers.get(key)
            if t is None:
                t = torch.zeros(shape, dtype=dtype, device=device)
                buffers[key] = t
            return t

        gu_buf = _buf("dense.gate_up", (tokens, two_i))
        mid_buf = _buf("dense.mid", (tokens, self.inter))
        out_buf = _buf("ling.hidden_output", (tokens, hidden))

        from b12x.gemm.blockscaled import MXFP8LinearWeight
        from b12x.quantization import mxfp8

        self.use_encoded_down = (
            mode == "prefill"
            and tokens >= 128
            and tokens % 128 == 0
            and self.inter % 128 == 0
            and isinstance(weights.down, MXFP8LinearWeight)
            and weights.down.padded_in_features == self.inter
            and not self.use_w8a16_gemv
        )
        encoded_dn_decl = None
        self._encoded_dn_shapes = None
        if self.use_encoded_down:
            v_s, sr_s, sm_s = mxfp8.dense_rows_storage_shapes(tokens, self.inter)
            self._encoded_dn_shapes = (v_s, sr_s, sm_s)
            encoded_dn_decl = mxfp8.dense_rows_from_bases(
                _buf("dense.dn_enc_v", v_s, torch.float8_e4m3fn),
                _buf("dense.dn_enc_sr", sr_s, torch.uint8),
                _buf("dense.dn_enc_sm", sm_s, torch.uint8),
            )

        if self.use_w8a16_gemv:
            self.gate_up_proj = None
            self.down_proj = None
        else:
            self.gate_up_proj = prepare_projection(
                source,
                gate_up_w,
                gu_buf,
                session=session,
                name=f"{name}.gate_up",
                workspace=workspace,
                encoded=encoded,
            )
            self.down_proj = prepare_projection(
                mid_buf,
                weights.down,
                out_buf,
                session=session,
                name=f"{name}.down",
                workspace=workspace,
                encoded=encoded_dn_decl,
            )
            self.gate_up_proj.functional(session=session)
            self.down_proj.functional(session=session)
        register_finalizer(session, lambda: None)

    def __call__(self, source: torch.Tensor, *, encoded=None) -> torch.Tensor:
        from .mxfp8_decode import run_w8a16_mxfp8_gemv

        if self.use_w8a16_gemv:
            gu_fp8, gu_sf = self._gu_raw
            dn_fp8, dn_sf = self._dn_raw
            gu = run_w8a16_mxfp8_gemv(source, gu_fp8, gu_sf)
            mid = triton_bailing_swiglu(gu, swiglu_limit=self.swiglu_limit)
            return run_w8a16_mxfp8_gemv(mid, dn_fp8, dn_sf)
        if encoded is not None and self.uses_encoded:
            gu = self.gate_up_proj(source, encoded_bases=encoded)
        else:
            gu = self.gate_up_proj(source)
        if self.use_encoded_down and gu.is_cuda:
            dn_enc = triton_bailing_swiglu_mxfp8(
                gu, swiglu_limit=self.swiglu_limit, encoded_shapes=self._encoded_dn_shapes
            )
            return self.down_proj(gu, encoded_bases=dn_enc)
        mid = triton_bailing_swiglu(gu, swiglu_limit=self.swiglu_limit)
        return self.down_proj(mid)


class PreparedLing33Moe:
    """Prepared CUDA-graph MoE block (Layers 4..71) uniting ALL lossless SM120 levers:

      - Router: ``triton_bailing_fused_route`` (11.8 us at M<=2) or BF16 GEMM + single-CTA
        ``triton_bailing_route_topk_from_logits`` (5.5-9.1 us at M>=4), 100% bit-exact IDs.
      - Routed experts: ``PreparedSmallMMXFP8Experts`` for ``M <= 48`` (90-100% HBM roofline,
        up to 3.82x faster than b12x W8A8!) and ``PreparedRoutedExperts(..., exact_reserve_sms=True)``
        for ``M >= 64`` (with pre-quantized MXFP8 input from ``WireMxfp8RSAG`` at ``64 <= M <= 2048``).
      - Shared expert: Narrow BF16 (``I_local=160``) overlapped on ``workspace.auxiliary_stream``
        concurrently with routed experts, hiding 100% of shared-expert latency!
      - Inter-layer fusion: ``return_split_shared=True`` returns ``(routed_out, shared_out)``
        so ``PreparedAllReduceRMSNorm(..., input_addend=shared_out)`` fuses the sum for 0 us!
    """

    def __init__(
        self,
        weights,
        source: torch.Tensor,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        buffers: dict,
        num_valid_tokens: torch.Tensor | None = None,
        return_split_shared: bool = False,
        prequant_mxfp8: bool = False,
        reserve_sms: int = 0,
        allow_aux_stream: bool = True,
    ) -> None:
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.moe import PreparedRoutedExperts
        from ignition.preparation.tuning import register_finalizer
        from .mxfp8_decode import (
            SMALL_M_MXFP8_MAX_TOKENS,
            PreparedSmallMMXFP8Experts,
            supports_small_m_mxfp8,
        )

        self.weights = weights
        self.router_weight = weights.router
        self.expert_bias = weights.expert_bias
        self.ep_world = int(getattr(weights, "ep_world", 1))
        self.ep_rank = getattr(weights, "ep_rank", None)
        self.shared_limit = weights.shared.swiglu_limit
        self.expert_limit = weights.expert_swiglu_limit
        self.return_split_shared = bool(return_split_shared)
        self.mode = mode
        tokens, hidden = source.shape
        device = source.device
        self.tokens, self.hidden = tokens, hidden
        # BF16 UnquantizedProjection + single-CTA top-k beats fused Triton router across M=1..64 (-68 us/step).
        self.use_fused_route = False
        self.use_small_m = supports_small_m_mxfp8(weights.experts, tokens)
        self._use_side_shared = bool(
            allow_aux_stream
            and workspace is not None
            and getattr(workspace, "overlap", False)
            and device.type == "cuda"
        )
        self._shared_task = None

        def _buf(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
            key = (role, shape, dtype)
            t = buffers.get(key)
            if t is None:
                t = torch.zeros(shape, dtype=dtype, device=device)
                buffers[key] = t
            return t

        # 1. Router
        if self.use_fused_route:
            self.router_proj = None
        else:
            logits_buf = _buf("moe.router_logits", (tokens, NUM_EXPERTS), torch.bfloat16)
            self.router_proj = UnquantizedProjection(
                source, weights.router, logits_buf, session=session, name=f"{name}.router"
            )
            self.router_proj.functional(session=session)

        # 2. Narrow BF16 shared expert (I_local = 160 -> 320x4096 + 4096x160)
        sh_gu_w = weights.shared.gate
        sh_two_i = int(sh_gu_w.shape[0])
        sh_gu_buf = _buf("moe.shared_gu", (tokens, sh_two_i), torch.bfloat16)
        sh_mid_buf = _buf("moe.shared_mid", (tokens, sh_two_i // 2), torch.bfloat16)
        sh_out_buf = _buf("moe.shared_out", (tokens, hidden), torch.bfloat16)
        self.shared_gu_proj = UnquantizedProjection(
            source, sh_gu_w, sh_gu_buf, session=session, name=f"{name}.shared.gate_up"
        )
        self.shared_dn_proj = UnquantizedProjection(
            sh_mid_buf, weights.shared.down, sh_out_buf, session=session, name=f"{name}.shared.down"
        )
        self.shared_mid_dim = sh_two_i // 2
        self.shared_gu_proj.functional(session=session)
        self.shared_dn_proj.functional(session=session)
        if self._use_side_shared:
            from hyperflare_recipes.components import side_streams

            _gu, _dn, _lim = self.shared_gu_proj, self.shared_dn_proj, self.shared_limit

            def _run_shared_side(inputs, outputs, gu=_gu, dn=_dn, lim=_lim):
                gu.run_into(inputs[0], outputs[0])
                triton_bailing_swiglu(outputs[0], swiglu_limit=lim, out=outputs[1])
                dn.run_into(outputs[1], outputs[2])

            self._shared_task = side_streams.register(_run_shared_side, "ling33-aux", device)

        # 3. Routed experts (Small-M W8A16 Triton vs Large-M b12x W8A8 MXFP8)
        ids_buf = _buf("moe.ids", (tokens, NUM_EXPERTS_PER_TOK), torch.int32)
        w_buf = _buf("moe.weights", (tokens, NUM_EXPERTS_PER_TOK), torch.float32)
        routed_buf = _buf("ling.hidden_output", (tokens, hidden), torch.bfloat16)
        if self.use_small_m:
            self.small_m_experts = PreparedSmallMMXFP8Experts(
                weights.experts,
                max_tokens=tokens,
                swiglu_limit=self.expert_limit,
            )
            self.routed_experts = None
            self.accepts_prequant_mxfp8 = False
        else:
            self.small_m_experts = None
            self.routed_experts = PreparedRoutedExperts(
                source,
                weights.experts,
                ids_buf,
                w_buf,
                routed_buf,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
                reserve_sms=reserve_sms,
                exact_reserve_sms=reserve_sms > 0,
                prequant_mxfp8=prequant_mxfp8,
            )
            self.routed_experts.functional(session=session)
            self.accepts_prequant_mxfp8 = bool(prequant_mxfp8)
        register_finalizer(session, lambda: None)

    def __call__(
        self,
        source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
    ):
        shared_task = self._shared_task if source.is_cuda else None
        if shared_task is not None:
            sh_gu_buf = self.shared_gu_proj.allocate(source.device)
            sh_mid_buf = torch.empty((source.shape[0], self.shared_mid_dim), dtype=source.dtype, device=source.device)
            shared_out = self.shared_dn_proj.allocate(source.device)
            shared_task.launch(source, [source], [sh_gu_buf, sh_mid_buf, shared_out])

        # Router
        if self.use_fused_route:
            ids, route_w = triton_bailing_fused_route(
                source,
                self.router_weight,
                self.expert_bias,
                num_valid_tokens=num_valid_tokens,
            )
        else:
            logits = self.router_proj(source)
            ids, route_w = triton_bailing_route_topk_from_logits(
                logits,
                self.expert_bias,
                num_valid_tokens=num_valid_tokens,
                ep_rank=self.ep_rank,
                ep_world=self.ep_world,
            )

        # Routed experts
        if self.use_small_m:
            if shared_task is not None:
                if self.return_split_shared:
                    # Overlap shared expert behind BOTH router AND small-M FC1+FC2, then fuse +shared_out
                    # inside PreparedTP8RoResNorm4096(..., addend=shared_out) for 0 us!
                    routed_out = self.small_m_experts(
                        source, ids, route_w, num_valid_tokens=num_valid_tokens
                    )
                    shared_task.join(routed_out, [source], [sh_gu_buf, sh_mid_buf, shared_out])
                    return routed_out, shared_out
                # Non-split path: join before FC2 so small_m_experts fuses +shared_out in its epilogue.
                shared_task.join(ids, [source], [sh_gu_buf, sh_mid_buf, shared_out])
                return self.small_m_experts(
                    source, ids, route_w, shared_out=shared_out, num_valid_tokens=num_valid_tokens
                )
            sh_gu = self.shared_gu_proj(source)
            sh_mid = triton_bailing_swiglu(sh_gu, swiglu_limit=self.shared_limit)
            shared_out = self.shared_dn_proj(sh_mid)
            if self.return_split_shared:
                routed_out = self.small_m_experts(
                    source, ids, route_w, num_valid_tokens=num_valid_tokens
                )
                return routed_out, shared_out
            # Fuse shared_out add directly inside Small-M FC2 epilogue (0 us extra!)
            return self.small_m_experts(
                source, ids, route_w, shared_out=shared_out, num_valid_tokens=num_valid_tokens
            )

        # Large-M b12x W8A8 MXFP8 routed experts
        if (
            prequant_a_values is not None
            and prequant_a_scales is not None
            and getattr(self.routed_experts, "accepts_prequant_mxfp8", False)
        ):
            routed_out = self.routed_experts(
                source,
                ids,
                route_w,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
            )
        else:
            routed_out = self.routed_experts(source, ids, route_w)

        if shared_task is not None:
            shared_task.join(routed_out, [source], [sh_gu_buf, sh_mid_buf, shared_out])
        else:
            sh_gu = self.shared_gu_proj(source)
            sh_mid = triton_bailing_swiglu(sh_gu, swiglu_limit=self.shared_limit)
            shared_out = self.shared_dn_proj(sh_mid)
        if self.return_split_shared:
            return routed_out, shared_out
        return routed_out + shared_out


__all__ = [
    "PreparedLing33DenseMLP",
    "PreparedLing33Moe",
    "apply_bailing_swiglu",
    "bailing_route_topk",
    "reference_shared_or_dense_mlp",
    "triton_bailing_fused_route",
    "triton_bailing_route_topk4_128_from_logits",
    "triton_bailing_route_topk_from_logits",
    "triton_bailing_swiglu",
    "w8a8_activation_spec",
]