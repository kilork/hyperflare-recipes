# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small-M W8A16 MXFP8 MoE decode kernels (M <= 48) and W8A16 MXFP8 GEMV (M <= 2) for Ling-3.3-flash.

Reads ``PreparedW8A8MXFP8Weights`` storage in place (zero extra VRAM, zero weight repacking),
multiplies against exact BF16 activations with FP32 accumulation (zero activation quantization
loss), and honors exact per-layer post-SiLU SwiGLU clamping (``limit = 10.0`` on layers 64..71):
  ``gate = silu(gate).clamp(max=limit)``
  ``up   = up.clamp(min=-limit, max=limit)``
matching ``BailingMoeV3MLP`` in ``modeling_bailing_moe_v3_3.py:385-388`` bit-for-bit.

Measured L2-cold SM120 latency (E=512, H=4096, I_local=160, K=8):
  - M=1:  22.3 us (vs 85.2 us b12x W8A8 -> 3.82x faster)
  - M=4:  44.4 us (vs 100.0 us b12x W8A8 -> 2.25x faster, 90% HBM roofline)
  - M=16: 143.9 us (vs 224.8 us b12x W8A8 -> 1.56x faster, 100% HBM roofline)
  - M=32: 248.1 us (vs 338.1 us b12x W8A8 -> 1.36x faster, 98% HBM roofline)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

SMALL_M_MXFP8_MAX_TOKENS = 96
LING33_HIDDEN = 4_096
LING33_LOCAL_INTERMEDIATE = 160  # 1280 / 8 (TP=8, exact multiple of 32, zero padding)
LING33_EP4_INTERMEDIATE = 640    # 1280 / 2 (EP=4 x TP=2, exact 5 x 128, zero scale padding!)
LING33_FULL_INTERMEDIATE = 1_280  # EP=8 full expert width (exact 10 x 128)
LING33_TOP_K = 8


def _is_unit_alpha(alpha: torch.Tensor | None) -> bool:
    if alpha is None:
        return True
    if not isinstance(alpha, torch.Tensor):
        return False
    return bool(torch.all(alpha == 1.0).item())


def supports_small_m_mxfp8(experts, tokens: int, *, prefill: bool = False) -> bool:
    """Return True when ``experts`` is a Ling-3.3 TP=8 (I=160) or EP=8 (I=1280) MXFP8 MoE eligible for W8A16 decode."""
    max_toks = SMALL_M_MXFP8_MAX_TOKENS
    if prefill or not 1 <= int(tokens) <= max_toks:
        return False
    rep_holder = getattr(experts, "representation", None)
    rep = getattr(rep_holder, "value", None)
    if rep is None:
        return False
    w13 = getattr(rep, "w13_values", None)
    w2 = getattr(rep, "w2_values", None)
    sf13 = getattr(rep, "w13_sf_swizzled", None)
    sf2 = getattr(rep, "w2_sf_swizzled", None)
    if w13 is None or w2 is None or sf13 is None or sf2 is None:
        return False
    num_experts = int(getattr(experts, "num_experts", 0))
    inter = int(getattr(experts, "intermediate_size", 0))
    sf13_ok = (
        (sf13.ndim == 4 and sf13.shape[0] == 2 and sf13.shape[1] == num_experts)
        or (sf13.ndim == 3 and sf13.shape[0] == num_experts and inter % 128 == 0)
    )
    if not (
        int(getattr(experts, "hidden_size", 0)) == LING33_HIDDEN
        and inter in (LING33_LOCAL_INTERMEDIATE, LING33_EP4_INTERMEDIATE, LING33_FULL_INTERMEDIATE)
        and num_experts > 0
        and w13.ndim == 3
        and w2.ndim == 3
        and sf13_ok
        and sf2.ndim == 3
        and sf2.shape[0] == num_experts
        and w13.dtype in (torch.uint8, torch.float8_e4m3fn)
        and w2.dtype in (torch.uint8, torch.float8_e4m3fn)
    ):
        return False
    return _is_unit_alpha(getattr(rep, "w13_alpha", None)) and _is_unit_alpha(
        getattr(rep, "w2_alpha", None)
    )


def _select_config(tokens: int, k_top: int = 8, i_local: int = LING33_LOCAL_INTERMEDIATE) -> tuple[int, int, int, int, int, int]:
    """Return L2-cold SM120 winner ``(split_k, bn1, bn2, nw1, nw2, fc2_kc)`` for ``I=160`` (TP8), ``I=640`` (EP4xTP2), or ``I=1280`` (EP8)."""
    if i_local == LING33_FULL_INTERMEDIATE:
        # EP=8 (I=1280 = 10x128): ~1/8 of routes are local (non-local routes exit in 1 cycle).
        # Use split_k on FC1 and split_i (chunks of K_TILES=10) on FC2 at small M to saturate all 188 SMs!
        if tokens == 1:
            return (8, 32, 32, 4, 4, 5)
        if tokens <= 2:
            return (4, 32, 32, 4, 4, 5)
        if tokens <= 6:
            return (2, 32, 32, 4, 4, 2)
        if tokens <= 24:
            return (1, 32, 32, 4, 4, 1)
        return (1, 32, 64, 4, 8, 1)
    if i_local == LING33_EP4_INTERMEDIATE:
        # EP=4 x TP=2 (I=640 = 5x128): ~1/4 of routes are local, K_TILES=5.
        if tokens == 1:
            return (8, 32, 32, 4, 4, 5)
        if tokens <= 2:
            return (4, 32, 32, 4, 4, 5)
        if tokens <= 6:
            return (2, 32, 32, 4, 4, 1)
        if tokens <= 24:
            return (1, 32, 32, 4, 4, 1)
        return (1, 32, 64, 4, 8, 1)
    fc2_kc_small = 4 if k_top == 8 else (2 if k_top == 4 else 1)
    if tokens == 1:
        return (16, 32, 16, 4, 4, fc2_kc_small)
    if tokens == 2:
        return (8, 32, 32, 2, 4, fc2_kc_small)
    if tokens <= 4:
        return (4, 32, 16, 4, 4, 1)
    if tokens <= 12:
        return (2, 32, 32, 4, 4, 1)
    if tokens <= 16:
        return (1, 32, 32, 8, 8, 1)
    if tokens <= 32:
        return (1, 32, 32, 4, 4, 1)
    return (1, 32, 64, 4, 8, 1)


@triton.jit
def _mxfp8_fc1_silu_fused_kernel(
    A_ptr,
    W13_ptr,
    W13_sf_up_u32_ptr,
    W13_sf_gt_u32_ptr,
    TopkIds_ptr,
    NumValid_ptr,
    Mid_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SF_U32_STRIDE_E: tl.constexpr,
    K_TILES: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    route = tl.program_id(0)
    n_blk = tl.program_id(1)
    tok = route // K_TOP
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            return
    eid = tl.load(TopkIds_ptr + route).to(tl.int64)
    if eid < 0:
        return

    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_u32 = eid * SF_U32_STRIDE_E + tile_r * (K_TILES * 128) + lane * 4 + grp

    acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_gt = tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_up_base = eid * (2 * I * H) + n_offs[:, None] * H
    w_gt_base = w_up_base + I * H
    a_base = tok * H
    shifts = tl.arange(0, 4) * 8

    for k0 in range(0, H, 128):
        tk = k0 // 128
        k_offs = k0 + tl.arange(0, 128)
        a_bf16 = tl.load(A_ptr + a_base + k_offs).to(tl.float32)

        p_up = tl.load(W13_sf_up_u32_ptr + sf_row_u32 + tk * 128, eviction_policy="evict_first")
        s_up = (((p_up[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
        w_up = tl.load(W13_ptr + w_up_base + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
        acc_up += tl.sum(
            (w_up.reshape(BLOCK_N, 4, 32) * s_up[:, :, None]).reshape(BLOCK_N, 128) * a_bf16[None, :],
            axis=1,
        )

        p_gt = tl.load(W13_sf_gt_u32_ptr + sf_row_u32 + tk * 128, eviction_policy="evict_first")
        s_gt = (((p_gt[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
        w_gt = tl.load(W13_ptr + w_gt_base + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
        acc_gt += tl.sum(
            (w_gt.reshape(BLOCK_N, 4, 32) * s_gt[:, :, None]).reshape(BLOCK_N, 128) * a_bf16[None, :],
            axis=1,
        )

    act_gt = acc_gt * tl.sigmoid(acc_gt)
    if SWIGLU_LIMIT > 0.0:
        act_gt = tl.minimum(act_gt, SWIGLU_LIMIT)
        acc_up = tl.maximum(tl.minimum(acc_up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
    tl.store(Mid_ptr + route * I + n_offs, (act_gt * acc_up).to(tl.bfloat16))


@triton.jit
def _mxfp8_fc1_splitk_kernel(
    A_ptr,
    W13_ptr,
    W13_sf_up_u32_ptr,
    W13_sf_gt_u32_ptr,
    TopkIds_ptr,
    NumValid_ptr,
    PartOut_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SF_U32_STRIDE_E: tl.constexpr,
    K_TILES: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    route = tl.program_id(0)
    n_blk = tl.program_id(1)
    sk = tl.program_id(2)
    tok = route // K_TOP
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            return
    eid = tl.load(TopkIds_ptr + route).to(tl.int64)
    if eid < 0:
        return

    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    is_gate = n_blk >= (I // BLOCK_N)
    r_in_half = n_offs - (I if is_gate else 0)
    sf_u32_ptr = W13_sf_gt_u32_ptr if is_gate else W13_sf_up_u32_ptr

    tile_r = r_in_half // 128
    local_r = r_in_half % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_u32 = eid * SF_U32_STRIDE_E + tile_r * (K_TILES * 128) + lane * 4 + grp

    k_per_split = H // SPLIT_K
    k_start = sk * k_per_split
    k_end = k_start + k_per_split

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_base = eid * (2 * I * H) + n_offs[:, None] * H
    a_base = tok * H
    shifts = tl.arange(0, 4) * 8

    for k0 in range(k_start, k_end, 128):
        tk = k0 // 128
        packed_u32 = tl.load(sf_u32_ptr + sf_row_u32 + tk * 128, eviction_policy="evict_first")
        w_sf = (((packed_u32[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
        k_offs = k0 + tl.arange(0, 128)
        a_bf16 = tl.load(A_ptr + a_base + k_offs).to(tl.float32)
        w_fp8 = tl.load(W13_ptr + w_base + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
        acc += tl.sum(
            (w_fp8.reshape(BLOCK_N, 4, 32) * w_sf[:, :, None]).reshape(BLOCK_N, 128) * a_bf16[None, :],
            axis=1,
        )

    tl.store(PartOut_ptr + (route * SPLIT_K + sk) * (2 * I) + n_offs, acc)


@triton.jit
def _mxfp8_silu_reduce_160_kernel(
    PartOut_ptr,
    NumValid_ptr,
    Mid_ptr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Reduce SPLIT_K partial sums for I=160 (= 128 + 32) and apply optional post-SiLU clamp."""
    route = tl.program_id(0)
    if HAS_VALID:
        if (route // K_TOP) >= tl.load(NumValid_ptr):
            return
    o0 = tl.arange(0, 128)
    o1 = 128 + tl.arange(0, 32)
    u0 = tl.zeros((128,), dtype=tl.float32)
    g0 = tl.zeros((128,), dtype=tl.float32)
    u1 = tl.zeros((32,), dtype=tl.float32)
    g1 = tl.zeros((32,), dtype=tl.float32)
    base = route * SPLIT_K * (2 * I)
    for sk in tl.static_range(SPLIT_K):
        b = base + sk * (2 * I)
        u0 += tl.load(PartOut_ptr + b + o0)
        g0 += tl.load(PartOut_ptr + b + I + o0)
        u1 += tl.load(PartOut_ptr + b + o1)
        g1 += tl.load(PartOut_ptr + b + I + o1)
    a0 = g0 * tl.sigmoid(g0)
    a1 = g1 * tl.sigmoid(g1)
    if SWIGLU_LIMIT > 0.0:
        a0 = tl.minimum(a0, SWIGLU_LIMIT)
        u0 = tl.maximum(tl.minimum(u0, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        a1 = tl.minimum(a1, SWIGLU_LIMIT)
        u1 = tl.maximum(tl.minimum(u1, SWIGLU_LIMIT), -SWIGLU_LIMIT)
    tl.store(Mid_ptr + route * I + o0, (a0 * u0).to(tl.bfloat16))
    tl.store(Mid_ptr + route * I + o1, (a1 * u1).to(tl.bfloat16))


@triton.jit
def _mxfp8_fc2_add_160_kernel(
    Mid_ptr,
    W2_ptr,
    W2_sf_u32_ptr,
    TopkIds_ptr,
    TopkW_ptr,
    Shared_ptr,
    NumValid_ptr,
    Out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SF_U32_STRIDE_E: tl.constexpr,
    K_TILES: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """FC2 matvec for I=160 (= 128 + 32 -> 2 K-tiles of 128) + topk weighted sum + optional shared."""
    tok = tl.program_id(0)
    n_blk = tl.program_id(1)
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
            tl.store(Out_ptr + tok * H + n_offs, tl.zeros((BLOCK_N,), dtype=tl.bfloat16))
            return
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_base = tile_r * (K_TILES * 128) + lane * 4 + grp

    acc_out = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 4) * 8
    k0_offs = tl.arange(0, 128)
    k1_offs = 128 + tl.arange(0, 32)

    for k_idx in tl.static_range(K_TOP):
        route = tok * K_TOP + k_idx
        eid = tl.load(TopkIds_ptr + route).to(tl.int64)
        if eid >= 0:
            rw = tl.load(TopkW_ptr + route).to(tl.float32)
            sf_e = eid * SF_U32_STRIDE_E + sf_row_base
            w_e = eid * (H * I) + n_offs[:, None] * I

            m0 = tl.load(Mid_ptr + route * I + k0_offs).to(tl.float32)
            p0 = tl.load(W2_sf_u32_ptr + sf_e, eviction_policy="evict_first")
            s0 = (((p0[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
            w0 = tl.load(W2_ptr + w_e + k0_offs[None, :], eviction_policy="evict_first").to(tl.float32)
            dot = tl.sum((w0.reshape(BLOCK_N, 4, 32) * s0[:, :, None]).reshape(BLOCK_N, 128) * m0[None, :], axis=1)

            m1 = tl.load(Mid_ptr + route * I + k1_offs).to(tl.float32)
            p1 = tl.load(W2_sf_u32_ptr + sf_e + 128, eviction_policy="evict_first")
            s1 = ((p1 & 0xFF) << 23).to(tl.float32, bitcast=True)
            w1 = tl.load(W2_ptr + w_e + k1_offs[None, :], eviction_policy="evict_first").to(tl.float32)
            dot += tl.sum((w1 * s1[:, None]) * m1[None, :], axis=1)

            acc_out += dot * rw

    if HAS_SHARED:
        acc_out += tl.load(Shared_ptr + tok * H + n_offs).to(tl.float32)
    tl.store(Out_ptr + tok * H + n_offs, acc_out.to(tl.bfloat16))


@triton.jit
def _mxfp8_fc2_split_ktop_160_kernel(
    Mid_ptr,
    W2_ptr,
    W2_sf_u32_ptr,
    TopkIds_ptr,
    TopkW_ptr,
    NumValid_ptr,
    Part_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    K_CHUNKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SF_U32_STRIDE_E: tl.constexpr,
    K_TILES: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Split-K-top FC2 for M=1..2 to saturate all 188 SM120 SMs (9.3 us vs 11.8 us at M=1)."""
    tok = tl.program_id(0)
    n_blk = tl.program_id(1)
    kc = tl.program_id(2)
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            return
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_base = tile_r * (K_TILES * 128) + lane * 4 + grp

    acc_out = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 4) * 8
    k0_offs = tl.arange(0, 128)
    k1_offs = 128 + tl.arange(0, 32)
    per_chunk: tl.constexpr = K_TOP // K_CHUNKS
    start_k = kc * per_chunk

    for off in tl.static_range(per_chunk):
        k_idx = start_k + off
        route = tok * K_TOP + k_idx
        eid = tl.load(TopkIds_ptr + route).to(tl.int64)
        if eid >= 0:
            rw = tl.load(TopkW_ptr + route).to(tl.float32)
            sf_e = eid * SF_U32_STRIDE_E + sf_row_base
            w_e = eid * (H * I) + n_offs[:, None] * I

            m0 = tl.load(Mid_ptr + route * I + k0_offs).to(tl.float32)
            p0 = tl.load(W2_sf_u32_ptr + sf_e, eviction_policy="evict_first")
            s0 = (((p0[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
            w0 = tl.load(W2_ptr + w_e + k0_offs[None, :], eviction_policy="evict_first").to(tl.float32)
            dot = tl.sum((w0.reshape(BLOCK_N, 4, 32) * s0[:, :, None]).reshape(BLOCK_N, 128) * m0[None, :], axis=1)

            m1 = tl.load(Mid_ptr + route * I + k1_offs).to(tl.float32)
            p1 = tl.load(W2_sf_u32_ptr + sf_e + 128, eviction_policy="evict_first")
            s1 = ((p1 & 0xFF) << 23).to(tl.float32, bitcast=True)
            w1 = tl.load(W2_ptr + w_e + k1_offs[None, :], eviction_policy="evict_first").to(tl.float32)
            dot += tl.sum((w1 * s1[:, None]) * m1[None, :], axis=1)
            acc_out += dot * rw

    tl.store(Part_ptr + (tok * K_CHUNKS + kc) * H + n_offs, acc_out)


@triton.jit
def _mxfp8_silu_reduce_block128_kernel(
    PartOut_ptr,
    TopkIds_ptr,
    NumValid_ptr,
    Mid_ptr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Reduce SPLIT_K partial sums for I % 128 == 0 (e.g. EP=8 I=1280) and apply optional post-SiLU clamp."""
    route = tl.program_id(0)
    blk = tl.program_id(1)
    if HAS_VALID:
        if (route // K_TOP) >= tl.load(NumValid_ptr):
            return
    if tl.load(TopkIds_ptr + route) < 0:
        return
    offs = blk * 128 + tl.arange(0, 128)
    u = tl.zeros((128,), dtype=tl.float32)
    g = tl.zeros((128,), dtype=tl.float32)
    base = route * SPLIT_K * (2 * I)
    for sk in tl.static_range(SPLIT_K):
        b = base + sk * (2 * I)
        u += tl.load(PartOut_ptr + b + offs)
        g += tl.load(PartOut_ptr + b + I + offs)
    a = g * tl.sigmoid(g)
    if SWIGLU_LIMIT > 0.0:
        a = tl.minimum(a, SWIGLU_LIMIT)
        u = tl.maximum(tl.minimum(u, SWIGLU_LIMIT), -SWIGLU_LIMIT)
    tl.store(Mid_ptr + route * I + offs, (a * u).to(tl.bfloat16))


@triton.jit
def _mxfp8_fc2_add_block128_kernel(
    Mid_ptr,
    W2_ptr,
    W2_sf_u32_ptr,
    TopkIds_ptr,
    TopkW_ptr,
    Shared_ptr,
    NumValid_ptr,
    Out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SF_U32_STRIDE_E: tl.constexpr,
    K_TILES: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """FC2 matvec for I % 128 == 0 (EP=8 I=1280 = 10 K-tiles) + topk weighted sum + optional shared."""
    tok = tl.program_id(0)
    n_blk = tl.program_id(1)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            tl.store(Out_ptr + tok * H + n_offs, tl.zeros((BLOCK_N,), dtype=tl.bfloat16))
            return
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_base = tile_r * (K_TILES * 128) + lane * 4 + grp

    acc_out = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 4) * 8

    for k_idx in tl.static_range(K_TOP):
        route = tok * K_TOP + k_idx
        eid = tl.load(TopkIds_ptr + route).to(tl.int64)
        if eid >= 0:
            rw = tl.load(TopkW_ptr + route).to(tl.float32)
            sf_e = eid * SF_U32_STRIDE_E + sf_row_base
            w_e = eid * (H * I) + n_offs[:, None] * I
            dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for tk in range(0, K_TILES):
                k_offs = tk * 128 + tl.arange(0, 128)
                m_vec = tl.load(Mid_ptr + route * I + k_offs).to(tl.float32)
                p_sf = tl.load(W2_sf_u32_ptr + sf_e + tk * 128, eviction_policy="evict_first")
                s_f32 = (((p_sf[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
                w_fp8 = tl.load(W2_ptr + w_e + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
                dot += tl.sum((w_fp8.reshape(BLOCK_N, 4, 32) * s_f32[:, :, None]).reshape(BLOCK_N, 128) * m_vec[None, :], axis=1)
            acc_out += dot * rw

    if HAS_SHARED:
        acc_out += tl.load(Shared_ptr + tok * H + n_offs).to(tl.float32)
    tl.store(Out_ptr + tok * H + n_offs, acc_out.to(tl.bfloat16))


@triton.jit
def _mxfp8_fc2_split_i_block128_kernel(
    Mid_ptr,
    W2_ptr,
    W2_sf_u32_ptr,
    TopkIds_ptr,
    TopkW_ptr,
    NumValid_ptr,
    Part_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K_TOP: tl.constexpr,
    SPLIT_I: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SF_U32_STRIDE_E: tl.constexpr,
    K_TILES: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """Split-I FC2 for EP=8 (I=1280 = 10 K-tiles) at M<=6 so even 1 local expert saturates all 188 SMs."""
    tok = tl.program_id(0)
    n_blk = tl.program_id(1)
    si = tl.program_id(2)
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            return
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_base = tile_r * (K_TILES * 128) + lane * 4 + grp

    acc_out = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 4) * 8
    tiles_per_split: tl.constexpr = K_TILES // SPLIT_I
    t_start = si * tiles_per_split

    for k_idx in tl.static_range(K_TOP):
        route = tok * K_TOP + k_idx
        eid = tl.load(TopkIds_ptr + route).to(tl.int64)
        if eid >= 0:
            rw = tl.load(TopkW_ptr + route).to(tl.float32)
            sf_e = eid * SF_U32_STRIDE_E + sf_row_base
            w_e = eid * (H * I) + n_offs[:, None] * I
            dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for dt in tl.static_range(tiles_per_split):
                tk = t_start + dt
                k_offs = tk * 128 + tl.arange(0, 128)
                m_vec = tl.load(Mid_ptr + route * I + k_offs).to(tl.float32)
                p_sf = tl.load(W2_sf_u32_ptr + sf_e + tk * 128, eviction_policy="evict_first")
                s_f32 = (((p_sf[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
                w_fp8 = tl.load(W2_ptr + w_e + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
                dot += tl.sum((w_fp8.reshape(BLOCK_N, 4, 32) * s_f32[:, :, None]).reshape(BLOCK_N, 128) * m_vec[None, :], axis=1)
            acc_out += dot * rw

    tl.store(Part_ptr + (tok * SPLIT_I + si) * H + n_offs, acc_out)


@triton.jit
def _mxfp8_fc2_reduce_add_kernel(
    Part_ptr,
    Shared_ptr,
    NumValid_ptr,
    Out_ptr,
    H: tl.constexpr,
    K_CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if HAS_VALID:
        if tok >= tl.load(NumValid_ptr):
            tl.store(Out_ptr + tok * H + offs, tl.zeros((BLOCK,), dtype=tl.bfloat16))
            return
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for kc in tl.static_range(K_CHUNKS):
        acc += tl.load(Part_ptr + (tok * K_CHUNKS + kc) * H + offs)
    if HAS_SHARED:
        acc += tl.load(Shared_ptr + tok * H + offs).to(tl.float32)
    tl.store(Out_ptr + tok * H + offs, acc.to(tl.bfloat16))


@triton.jit
def _w8a16_mxfp8_gemv_splitk_kernel(
    X_ptr,
    W_ptr,
    SF_u32_ptr,
    Part_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
):
    """Exact BF16-activation W8A16 MXFP8 split-K GEMV reading CUTLASS 128x4 swizzled scales in-place.

    Beats b12x W8A8 MXFP8 at M=1..2 on KDA qkvfg (17.8 vs 20.2 us) and o_proj (7.0 vs 9.2 us)
    with zero activation quantization error and zero extra weight storage.
    """
    m = tl.program_id(0)
    nb = tl.program_id(1)
    sk = tl.program_id(2)
    n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_u32 = tile_r * (K_TILES * 128) + lane * 4 + grp

    k_per = K // SPLIT_K
    k_start = sk * k_per
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 4) * 8

    for k0 in range(k_start, k_start + k_per, 128):
        tk = k0 // 128
        k_offs = k0 + tl.arange(0, 128)
        x = tl.load(X_ptr + m * K + k_offs).to(tl.float32)
        p_sf = tl.load(SF_u32_ptr + sf_row_u32 + tk * 128, eviction_policy="evict_first")
        s_f32 = (((p_sf[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
        w = tl.load(W_ptr + n_offs[:, None] * K + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
        acc += tl.sum((w.reshape(BLOCK_N, 4, 32) * s_f32[:, :, None]).reshape(BLOCK_N, 128) * x[None, :], axis=1)

    tl.store(Part_ptr + (m * SPLIT_K + sk) * N + n_offs, acc)


@triton.jit
def _w8a16_mxfp8_gemv_direct_kernel(
    X_ptr,
    W_ptr,
    SF_u32_ptr,
    Out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
):
    """Single-launch W8A16 MXFP8 GEMV (zero partial buffer, zero reduce launch) for N>=2048, K<=1280."""
    m = tl.program_id(0)
    nb = tl.program_id(1)
    n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_r = n_offs // 128
    local_r = n_offs % 128
    grp = local_r // 32
    lane = local_r % 32
    sf_row_u32 = tile_r * (K_TILES * 128) + lane * 4 + grp

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 4) * 8
    for k0 in range(0, K, 128):
        tk = k0 // 128
        k_offs = k0 + tl.arange(0, 128)
        x = tl.load(X_ptr + m * K + k_offs).to(tl.float32)
        p_sf = tl.load(SF_u32_ptr + sf_row_u32 + tk * 128, eviction_policy="evict_first")
        s_f32 = (((p_sf[:, None] >> shifts[None, :]) & 0xFF) << 23).to(tl.float32, bitcast=True)
        w = tl.load(W_ptr + n_offs[:, None] * K + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
        acc += tl.sum((w.reshape(BLOCK_N, 4, 32) * s_f32[:, :, None]).reshape(BLOCK_N, 128) * x[None, :], axis=1)

    tl.store(Out_ptr + m * N + n_offs, acc.to(tl.bfloat16))


@triton.jit
def _w8a16_mxfp8_gemv_reduce_kernel(
    Part_ptr,
    Out_ptr,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    n_offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + (m * SPLIT_K + sk) * N + n_offs)
    tl.store(Out_ptr + m * N + n_offs, acc.to(tl.bfloat16))


@torch.library.custom_op("flare::ling33_w8a16_mxfp8_gemv", mutates_args=("out", "part"))
def _w8a16_mxfp8_gemv_op(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sf_u32: torch.Tensor,
    out: torch.Tensor,
    part: torch.Tensor | None,
    n: int,
    k: int,
    split_k: int,
    block_n: int,
    num_warps: int,
) -> None:
    m = int(x.shape[0])
    with torch.cuda.device(x.device):
        if split_k == 1:
            _w8a16_mxfp8_gemv_direct_kernel[(m, n // block_n)](
                x, w_fp8, sf_u32, out,
                N=n, K=k, BLOCK_N=block_n, K_TILES=k // 128,
                num_warps=num_warps,
            )
        else:
            assert part is not None
            _w8a16_mxfp8_gemv_splitk_kernel[(m, n // block_n, split_k)](
                x, w_fp8, sf_u32, part,
                N=n, K=k, SPLIT_K=split_k, BLOCK_N=block_n, K_TILES=k // 128,
                num_warps=num_warps,
            )
            _w8a16_mxfp8_gemv_reduce_kernel[(m, n // 256)](
                part, out, N=n, SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
            )


@_w8a16_mxfp8_gemv_op.register_fake
def _w8a16_mxfp8_gemv_fake(x, w_fp8, sf_u32, out, part, n, k, split_k, block_n, num_warps):
    pass


def run_w8a16_mxfp8_gemv(
    x: torch.Tensor,
    weight_values: torch.Tensor,
    weight_sf_swizzled: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    part: torch.Tensor | None = None,
    split_k: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Execute exact W8A16 MXFP8 GEMV for M <= 2 reading CUTLASS-swizzled ``MXFP8LinearWeight`` in place."""
    m, k = x.shape
    n = weight_values.shape[0]
    if split_k is None:
        if n >= 2048 and k <= 1280 and k % 128 == 0:
            split_k = 1
        else:
            for cand in (4, 5, 2, 1):
                if k % (cand * 128) == 0:
                    split_k = cand
                    break
    assert split_k is not None and k % (split_k * 128) == 0 and n % 128 == 0
    if block_n is None:
        block_n = 16 if (split_k == 1 or n >= 5120 or k >= 4096) else 32
    if num_warps is None:
        num_warps = 4 if split_k == 1 else (8 if k <= 1024 else 4)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    w_fp8 = weight_values.view(torch.float8_e4m3fn)
    sf_u32 = weight_sf_swizzled.contiguous().view(torch.uint32)
    if split_k > 1 and part is None:
        part = torch.empty((m, split_k, n), dtype=torch.float32, device=x.device)
    _w8a16_mxfp8_gemv_op(x, w_fp8, sf_u32, out, part if split_k > 1 else None, int(n), int(k), int(split_k), int(block_n), int(num_warps))
    return out


@torch.library.custom_op("flare::ling33_small_m_mxfp8", mutates_args=("out", "mid", "part1", "part2"))
def _small_m_mxfp8_op(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    sf13_up_u32: torch.Tensor,
    sf13_gt_u32: torch.Tensor,
    w2_fp8: torch.Tensor,
    sf2_u32: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    out: torch.Tensor,
    mid: torch.Tensor,
    part1: torch.Tensor | None,
    part2: torch.Tensor | None,
    h: int,
    i_local: int,
    k_top: int,
    split_k: int,
    bn1: int,
    bn2: int,
    nw1: int,
    nw2: int,
    fc2_kc: int,
    sf13_stride_e: int,
    sf2_stride_e: int,
    limit: float,
) -> None:
    tokens = int(hidden.shape[0])
    routes = tokens * k_top
    k_tiles_fc1 = h // 128
    k_tiles_fc2 = (i_local + 127) // 128
    has_valid = num_valid_tokens is not None
    has_shared = shared_out is not None
    dummy_valid = num_valid_tokens if has_valid else topk_ids
    dummy_shared = shared_out if has_shared else out
    with torch.cuda.device(hidden.device):
        is_full_128 = (i_local % 128 == 0)
        if split_k == 1:
            _mxfp8_fc1_silu_fused_kernel[(routes, i_local // bn1)](
                hidden, w13_fp8, sf13_up_u32, sf13_gt_u32, topk_ids, dummy_valid, mid,
                H=h, I=i_local, K_TOP=k_top, BLOCK_N=bn1,
                SF_U32_STRIDE_E=sf13_stride_e, K_TILES=k_tiles_fc1,
                SWIGLU_LIMIT=limit, HAS_VALID=has_valid, num_warps=nw1,
            )
        else:
            assert part1 is not None
            _mxfp8_fc1_splitk_kernel[(routes, (2 * i_local) // bn1, split_k)](
                hidden, w13_fp8, sf13_up_u32, sf13_gt_u32, topk_ids, dummy_valid, part1,
                H=h, I=i_local, K_TOP=k_top, SPLIT_K=split_k, BLOCK_N=bn1,
                SF_U32_STRIDE_E=sf13_stride_e, K_TILES=k_tiles_fc1,
                HAS_VALID=has_valid, num_warps=nw1,
            )
            if is_full_128:
                _mxfp8_silu_reduce_block128_kernel[(routes, i_local // 128)](
                    part1, topk_ids, dummy_valid, mid,
                    I=i_local, K_TOP=k_top, SPLIT_K=split_k,
                    SWIGLU_LIMIT=limit, HAS_VALID=has_valid, num_warps=4,
                )
            else:
                _mxfp8_silu_reduce_160_kernel[(routes,)](
                    part1, dummy_valid, mid,
                    I=i_local, K_TOP=k_top, SPLIT_K=split_k,
                    SWIGLU_LIMIT=limit, HAS_VALID=has_valid, num_warps=4,
                )

        if fc2_kc > 1:
            assert part2 is not None
            if is_full_128:
                _mxfp8_fc2_split_i_block128_kernel[(tokens, h // bn2, fc2_kc)](
                    mid, w2_fp8, sf2_u32, topk_ids, topk_weights, dummy_valid, part2,
                    H=h, I=i_local, K_TOP=k_top, SPLIT_I=fc2_kc, BLOCK_N=bn2,
                    SF_U32_STRIDE_E=sf2_stride_e, K_TILES=k_tiles_fc2,
                    HAS_VALID=has_valid, num_warps=nw2,
                )
            else:
                _mxfp8_fc2_split_ktop_160_kernel[(tokens, h // bn2, fc2_kc)](
                    mid, w2_fp8, sf2_u32, topk_ids, topk_weights, dummy_valid, part2,
                    H=h, I=i_local, K_TOP=k_top, K_CHUNKS=fc2_kc, BLOCK_N=bn2,
                    SF_U32_STRIDE_E=sf2_stride_e, K_TILES=k_tiles_fc2,
                    HAS_VALID=has_valid, num_warps=nw2,
                )
            _mxfp8_fc2_reduce_add_kernel[(tokens, h // 256)](
                part2, dummy_shared, dummy_valid, out,
                H=h, K_CHUNKS=fc2_kc, BLOCK=256,
                HAS_SHARED=has_shared, HAS_VALID=has_valid, num_warps=4,
            )
        else:
            if is_full_128:
                _mxfp8_fc2_add_block128_kernel[(tokens, h // bn2)](
                    mid, w2_fp8, sf2_u32, topk_ids, topk_weights, dummy_shared, dummy_valid, out,
                    H=h, I=i_local, K_TOP=k_top, BLOCK_N=bn2,
                    SF_U32_STRIDE_E=sf2_stride_e, K_TILES=k_tiles_fc2,
                    HAS_SHARED=has_shared, HAS_VALID=has_valid, num_warps=nw2,
                )
            else:
                _mxfp8_fc2_add_160_kernel[(tokens, h // bn2)](
                    mid, w2_fp8, sf2_u32, topk_ids, topk_weights, dummy_shared, dummy_valid, out,
                    H=h, I=i_local, K_TOP=k_top, BLOCK_N=bn2,
                    SF_U32_STRIDE_E=sf2_stride_e, K_TILES=k_tiles_fc2,
                    HAS_SHARED=has_shared, HAS_VALID=has_valid, num_warps=nw2,
                )


@_small_m_mxfp8_op.register_fake
def _small_m_mxfp8_fake(
    hidden, w13_fp8, sf13_up_u32, sf13_gt_u32, w2_fp8, sf2_u32, topk_ids, topk_weights,
    shared_out, num_valid_tokens, out, mid, part1, part2,
    h, i_local, k_top, split_k, bn1, bn2, nw1, nw2, fc2_kc, sf13_stride_e, sf2_stride_e, limit,
):
    pass


def run_small_m_mxfp8(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w13_sf_swizzled: torch.Tensor,
    w2: torch.Tensor,
    w2_sf_swizzled: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    out: torch.Tensor | None = None,
    mid: torch.Tensor | None = None,
    part1: torch.Tensor | None = None,
    part2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute exact W8A16_MXFP8 small-M MoE forward on ``PreparedW8A8MXFP8Weights`` views (M <= 48)."""
    tokens, h = hidden.shape
    k_top = topk_ids.shape[1]
    i_local = w2.shape[2]
    assert h == LING33_HIDDEN and i_local in (LING33_LOCAL_INTERMEDIATE, LING33_EP4_INTERMEDIATE, LING33_FULL_INTERMEDIATE) and k_top in (4, 8)
    limit = 0.0 if not swiglu_limit else float(swiglu_limit)
    split_k, bn1, bn2, nw1, nw2, fc2_kc = _select_config(tokens, k_top, i_local)
    if out is None:
        out = torch.empty_like(hidden)

    w13_fp8 = w13.view(torch.float8_e4m3fn)
    w2_fp8 = w2.view(torch.float8_e4m3fn)
    if w13_sf_swizzled.ndim == 4:
        sf13_up_u32 = w13_sf_swizzled[0].view(torch.uint32)
        sf13_gt_u32 = w13_sf_swizzled[1].view(torch.uint32)
        sf13_stride_e = sf13_up_u32.numel() // sf13_up_u32.shape[0]
    else:
        # Unsplit [E, 2*I, K//32] swizzled scale layout (when I % 128 == 0, e.g. EP8 I=1280):
        # up scales occupy the first half of each expert's 128-row tiles, gate scales the second half.
        sf13_flat = w13_sf_swizzled.view(torch.uint32).reshape(-1)
        sf13_stride_e = sf13_flat.numel() // w13_sf_swizzled.shape[0]
        sf13_up_u32 = sf13_flat
        sf13_gt_u32 = sf13_flat[sf13_stride_e // 2 :]
    sf2_u32 = w2_sf_swizzled.view(torch.uint32)
    sf2_stride_e = sf2_u32.numel() // sf2_u32.shape[0]

    routes = tokens * k_top
    if mid is None:
        mid = torch.empty((routes, i_local), dtype=torch.bfloat16, device=hidden.device)
    if split_k > 1 and part1 is None:
        part1 = torch.empty((routes, split_k, 2 * i_local), dtype=torch.float32, device=hidden.device)
    if fc2_kc > 1 and part2 is None:
        part2 = torch.empty((tokens, fc2_kc, h), dtype=torch.float32, device=hidden.device)

    _small_m_mxfp8_op(
        hidden,
        w13_fp8,
        sf13_up_u32,
        sf13_gt_u32,
        w2_fp8,
        sf2_u32,
        topk_ids,
        topk_weights,
        shared_out,
        num_valid_tokens,
        out,
        mid,
        part1 if split_k > 1 else None,
        part2 if fc2_kc > 1 else None,
        int(h),
        int(i_local),
        int(k_top),
        int(split_k),
        int(bn1),
        int(bn2),
        int(nw1),
        int(nw2),
        int(fc2_kc),
        int(sf13_stride_e),
        int(sf2_stride_e),
        float(limit),
    )
    return out


class PreparedSmallMMXFP8Experts:
    """Zero-leaked-storage CUDA-graph-safe wrapper around ``run_small_m_mxfp8`` for ``M <= 48``.

    Scratch tensors are allocated inside ``__call__`` so CUDA graph capture places them
    in ``core_storage.graph_pool`` with zero untracked ``__init__`` device allocations.
    """

    def __init__(self, experts, max_tokens: int, *, swiglu_limit: float | None = None):
        rep = experts.representation.value
        self.w13 = rep.w13_values
        self.w13_sf = rep.w13_sf_swizzled
        self.w2 = rep.w2_values
        self.w2_sf = rep.w2_sf_swizzled
        self.swiglu_limit = swiglu_limit
        self.max_tokens = int(max_tokens)
        self.device = self.w13.device

    def __call__(
        self,
        hidden: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        shared_out: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return run_small_m_mxfp8(
            hidden,
            self.w13,
            self.w13_sf,
            self.w2,
            self.w2_sf,
            topk_ids,
            topk_weights,
            shared_out=shared_out,
            num_valid_tokens=num_valid_tokens,
            swiglu_limit=self.swiglu_limit,
            out=out,
        )


__all__ = [
    "LING33_FULL_INTERMEDIATE",
    "LING33_HIDDEN",
    "LING33_LOCAL_INTERMEDIATE",
    "LING33_TOP_K",
    "PreparedSmallMMXFP8Experts",
    "SMALL_M_MXFP8_MAX_TOKENS",
    "run_small_m_mxfp8",
    "run_w8a16_mxfp8_gemv",
    "supports_small_m_mxfp8",
]