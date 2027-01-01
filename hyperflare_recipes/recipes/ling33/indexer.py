# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""4x-compressed weighted-pooling CSA Indexer for Ling-3.3-flash (9 layers, DCP=4).

Exact reference semantics from ``BailingCSAIndexer`` in ``modeling_bailing_moe_v3_3.py``:
  - ``index_compress_ratio = 4``, ``index_topk = 2048`` tokens -> ``512`` compressed blocks.
  - For each 4-token block ``[4b, 4b+1, 4b+2, 4b+3]``:
      ``raw    = wk(x)``                      ``[4, 128]``
      ``logits = wk_gate(x).float() + wk_gate_ape.float()``   ``[4, 128]``
      ``pooled = (raw.float() * softmax(logits, dim=0)).sum(dim=0)``
      ``key    = rotate_leading_64(LayerNorm(pooled.to(bf16)), cos[4b], sin[4b])``
  - Note: block key rotation uses **token 0's** ``(cos, sin)`` of the 4-token block.
  - Query: ``q = rotate_leading_64(wq_b(q_lora).view(N, 32, 128), cos, sin)``.
  - Score: ``score(q, blk) = sum_h ReLU(q_h . k_blk) * weights_proj(x)[q, h]``.
  - Incomplete trailing block (``total % 4`` tokens) is always retained outside top-512.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .config import (
    INDEX_COMPRESS_RATIO,
    INDEX_HEAD_DIM,
    INDEX_K_NORM_EPS,
    INDEX_N_HEADS,
    INDEX_TOPK_BLOCKS,
    QK_ROPE_HEAD_DIM,
)
from .dcp import (
    INDEX_RECORD_BYTES,
    PAGE_COMPRESSED_BLOCKS,
    Block4DCPShards,
    merge_expand_local_kv_slots,
    pack_block_candidates,
)
from .mrope import apply_rotary_interleave


def rotate_indexer_leading(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int = QK_ROPE_HEAD_DIM,
) -> torch.Tensor:
    """Apply interleaved MRoPE to the leading ``rotary_dim=64`` channels of indexer Q/K."""
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    rot = apply_rotary_interleave(rot, cos, sin)
    return torch.cat((rot, rest), dim=-1)


@triton.jit
def _rotate_indexer_q_leading64_kernel(
    Q_ptr,
    Cos_ptr,
    Sin_ptr,
    q_row_stride,
    q_head_stride,
    cs_row_stride,
    HEADS: tl.constexpr,
):
    """In-place interleaved MRoPE on leading 64 dims of indexer Q ``[M, 32, 128]``."""
    idx = tl.program_id(0).to(tl.int64)
    row = idx // HEADS
    head = idx - row * HEADS
    half = tl.arange(0, 32)
    even_col = half * 2
    odd_col = even_col + 1
    q_base = Q_ptr + row * q_row_stride + head * q_head_stride
    cs_base = row * cs_row_stride
    x_even = tl.load(q_base + even_col).to(tl.float32)
    x_odd = tl.load(q_base + odd_col).to(tl.float32)
    c0 = tl.load(Cos_ptr + cs_base + half).to(tl.float32)
    c1 = tl.load(Cos_ptr + cs_base + 32 + half).to(tl.float32)
    s0 = tl.load(Sin_ptr + cs_base + half).to(tl.float32)
    s1 = tl.load(Sin_ptr + cs_base + 32 + half).to(tl.float32)
    y0 = x_even * c0 - x_odd * s0
    y1 = x_odd * c1 + x_even * s1
    tl.store(q_base + half, y0.to(tl.bfloat16))
    tl.store(q_base + 32 + half, y1.to(tl.bfloat16))


@torch.library.custom_op("flare::ling33_rotate_indexer_q_leading64", mutates_args=("queries",))
def _rotate_indexer_q_leading64_op(queries: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    m, h, _ = queries.shape
    with torch.cuda.device(queries.device):
        _rotate_indexer_q_leading64_kernel[(m * h,)](
            queries,
            cos,
            sin,
            queries.stride(0),
            queries.stride(1),
            cos.stride(0),
            HEADS=h,
            num_warps=2,
        )


@_rotate_indexer_q_leading64_op.register_fake
def _rotate_indexer_q_leading64_fake(queries, cos, sin):
    pass


def triton_rotate_indexer_q_leading64(
    queries: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """In-place interleaved MRoPE on leading 64 channels of ``queries [M, 32, 128]``."""
    m, h, d = queries.shape
    assert h == INDEX_N_HEADS and d == INDEX_HEAD_DIM
    if queries.device.type != "cuda":
        queries.copy_(rotate_indexer_leading(queries, cos.unsqueeze(1), sin.unsqueeze(1)))
        return queries
    _rotate_indexer_q_leading64_op(queries, cos, sin)
    return queries


@triton.jit
def _rotate_and_quantize_indexer_q_kernel(
    Q_ptr,
    HeadW_ptr,
    Cos_ptr,
    Sin_ptr,
    QOut_ptr,
    SWOut_ptr,
    q_row_stride,
    q_head_stride,
    hw_row_stride,
    hw_head_stride,
    cs_row_stride,
    weight_norm,
    HEADS: tl.constexpr,
):
    """Single-kernel fused leading-64 interleaved MRoPE + FP8 E4M3 query quant + strided head-weight scale.

    Replaces ``rotate_indexer_q_leading64`` + ``head_weights.contiguous()`` + ``_quantize_queries_and_weights_kernel``
    (3 kernels -> 1 kernel across all 9 CSA layers, bitwise match to ``PreparedFP8Indexer``!).
    """
    idx = tl.program_id(0).to(tl.int64)
    row = idx // HEADS
    head = idx - row * HEADS
    half = tl.arange(0, 32)
    even_col = half * 2
    odd_col = even_col + 1
    q_base = Q_ptr + row * q_row_stride + head * q_head_stride
    cs_base = row * cs_row_stride

    x_even = tl.load(q_base + even_col).to(tl.float32)
    x_odd = tl.load(q_base + odd_col).to(tl.float32)
    c0 = tl.load(Cos_ptr + cs_base + half).to(tl.float32)
    c1 = tl.load(Cos_ptr + cs_base + 32 + half).to(tl.float32)
    s0 = tl.load(Sin_ptr + cs_base + half).to(tl.float32)
    s1 = tl.load(Sin_ptr + cs_base + 32 + half).to(tl.float32)
    # Match BF16 round of rotate_indexer_q_leading64 before FP8 quant
    y0 = (x_even * c0 - x_odd * s0).to(tl.bfloat16).to(tl.float32)
    y1 = (x_odd * c1 + x_even * s1).to(tl.bfloat16).to(tl.float32)
    tail = tl.load(q_base + 64 + tl.arange(0, 64)).to(tl.float32)

    amax0 = tl.max(tl.abs(y0), axis=0)
    amax1 = tl.max(tl.abs(y1), axis=0)
    amax2 = tl.max(tl.abs(tail), axis=0)
    absmax = tl.maximum(tl.maximum(tl.maximum(amax0, amax1), amax2), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(absmax / 448.0)))
    inv_scale = 1.0 / scale

    qo_base = QOut_ptr + idx * 128
    tl.store(qo_base + half, tl.minimum(tl.maximum(y0 * inv_scale, -448.0), 448.0).to(tl.float8e4nv))
    tl.store(qo_base + 32 + half, tl.minimum(tl.maximum(y1 * inv_scale, -448.0), 448.0).to(tl.float8e4nv))
    tl.store(qo_base + 64 + tl.arange(0, 64), tl.minimum(tl.maximum(tail * inv_scale, -448.0), 448.0).to(tl.float8e4nv))

    w = tl.load(HeadW_ptr + row * hw_row_stride + head * hw_head_stride).to(tl.float32)
    sw = w * weight_norm * scale * (1.0 / 64.0)
    tl.store(SWOut_ptr + idx, sw)


@torch.library.custom_op(
    "flare::ling33_rotate_and_quantize_indexer_q",
    mutates_args=("q_out", "sw_out"),
)
def _rotate_and_quantize_indexer_q_op(
    queries: torch.Tensor,
    head_weights: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    sw_out: torch.Tensor,
    weight_norm: float,
) -> None:
    m, h, _ = queries.shape
    with torch.cuda.device(queries.device):
        _rotate_and_quantize_indexer_q_kernel[(m * h,)](
            queries,
            head_weights,
            cos,
            sin,
            q_out.view(-1),
            sw_out.view(-1),
            queries.stride(0),
            queries.stride(1),
            head_weights.stride(0),
            head_weights.stride(1),
            cos.stride(0),
            float(weight_norm),
            HEADS=h,
            num_warps=2,
        )


@_rotate_and_quantize_indexer_q_op.register_fake
def _rotate_and_quantize_indexer_q_fake(queries, head_weights, cos, sin, q_out, sw_out, weight_norm):
    pass


def triton_rotate_and_quantize_indexer_q(
    queries: torch.Tensor,
    head_weights: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    weight_norm: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused leading-64 MRoPE + FP8 E4M3 quantization + strided head-weight scaling."""
    m, h, d = queries.shape
    assert h == INDEX_N_HEADS and d == INDEX_HEAD_DIM
    q_out = torch.empty((m, h, d), dtype=torch.float8_e4m3fn, device=queries.device)
    sw_out = torch.empty((m, h), dtype=torch.float32, device=queries.device)
    _rotate_and_quantize_indexer_q_op(queries, head_weights, cos, sin, q_out, sw_out, float(weight_norm))
    return q_out, sw_out


@triton.jit
def _csa_decode_pending_and_pack_kernel(
    RawK_ptr,
    GateK_ptr,
    Cos_ptr,
    Sin_ptr,
    Positions_ptr,
    StateSlots_ptr,
    BlockSlots_ptr,
    PendingRawK_ptr,
    PendingGateK_ptr,
    PendingCosSin0_ptr,
    Ape_ptr,
    KNormW_ptr,
    KNormB_ptr,
    IndexCache_ptr,
    raw_stride,
    gate_stride,
    cs_stride,
    pr_slot_stride,
    pg_slot_stride,
    pcs_slot_stride,
    eps,
    D: tl.constexpr,
    R: tl.constexpr,
):
    """Single-launch decode/step updater for 4-token CSA weighted pooling + LayerNorm + MRoPE + FP8 132B pack.

    For each token row ``t``:
      - If ``pos < 0`` or ``state_slot <= 0``: no-op.
      - ``lane = pos % 4``:
        - If ``lane < 3``: save ``(raw_k, gate_k)`` to ``pending[state_slot, lane]`` (and ``cos/sin`` when ``lane == 0``).
        - If ``lane == 3`` and ``block_slot >= 0``: load lanes ``0..2`` from pending + lane ``3`` from current token,
          compute exact FP32 ``softmax(gate + ape, dim=0)`` weighted pool, LayerNorm(128, eps=1e-6),
          leading-64 interleaved MRoPE using token-0's ``(cos0, sin0)``, quantize to E4M3 + FP32 scale,
          and store 132 bytes directly into ``IndexCache[block_slot]``.
    """
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions_ptr + t).to(tl.int64)
    slot = tl.load(StateSlots_ptr + t).to(tl.int64)
    if (pos < 0) | (slot <= 0):
        return
    lane = pos % 4
    d = tl.arange(0, D)
    rk3 = tl.load(RawK_ptr + t * raw_stride + d).to(tl.bfloat16)
    gk3 = tl.load(GateK_ptr + t * gate_stride + d).to(tl.bfloat16)

    if lane < 3:
        tl.store(PendingRawK_ptr + slot * pr_slot_stride + lane * D + d, rk3)
        tl.store(PendingGateK_ptr + slot * pg_slot_stride + lane * D + d, gk3)
        if lane == 0:
            r64 = tl.arange(0, R)
            c0 = tl.load(Cos_ptr + t * cs_stride + r64).to(tl.bfloat16)
            s0 = tl.load(Sin_ptr + t * cs_stride + r64).to(tl.bfloat16)
            tl.store(PendingCosSin0_ptr + slot * pcs_slot_stride + r64, c0)
            tl.store(PendingCosSin0_ptr + slot * pcs_slot_stride + R + r64, s0)
        return

    blk_slot = tl.load(BlockSlots_ptr + t).to(tl.int64)
    if blk_slot < 0:
        return

    # Load lanes 0, 1, 2 from pending buffer and combine with lane 3
    rk0 = tl.load(PendingRawK_ptr + slot * pr_slot_stride + 0 * D + d).to(tl.float32)
    rk1 = tl.load(PendingRawK_ptr + slot * pr_slot_stride + 1 * D + d).to(tl.float32)
    rk2 = tl.load(PendingRawK_ptr + slot * pr_slot_stride + 2 * D + d).to(tl.float32)
    rk3_f = rk3.to(tl.float32)

    g0 = tl.load(PendingGateK_ptr + slot * pg_slot_stride + 0 * D + d).to(tl.float32) + tl.load(Ape_ptr + 0 * D + d).to(tl.float32)
    g1 = tl.load(PendingGateK_ptr + slot * pg_slot_stride + 1 * D + d).to(tl.float32) + tl.load(Ape_ptr + 1 * D + d).to(tl.float32)
    g2 = tl.load(PendingGateK_ptr + slot * pg_slot_stride + 2 * D + d).to(tl.float32) + tl.load(Ape_ptr + 2 * D + d).to(tl.float32)
    g3 = gk3.to(tl.float32) + tl.load(Ape_ptr + 3 * D + d).to(tl.float32)

    gmax = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
    e0 = tl.exp(g0 - gmax)
    e1 = tl.exp(g1 - gmax)
    e2 = tl.exp(g2 - gmax)
    e3 = tl.exp(g3 - gmax)
    inv_esum = 1.0 / (e0 + e1 + e2 + e3)
    pooled_bf16 = ((rk0 * e0 + rk1 * e1 + rk2 * e2 + rk3_f * e3) * inv_esum).to(tl.bfloat16)
    pooled = pooled_bf16.to(tl.float32)

    # LayerNorm(128, eps=1e-6)
    mean = tl.sum(pooled, axis=0) / D
    diff = pooled - mean
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / D + eps)
    kn_w = tl.load(KNormW_ptr + d).to(tl.float32)
    kn_b = tl.load(KNormB_ptr + d).to(tl.float32)
    normed = ((diff * rstd) * kn_w + kn_b).to(tl.bfloat16).to(tl.float32)

    # Leading-64 interleaved MRoPE using token-0 cos/sin (matching apply_rotary_interleave:
    # evens -> [0..32), odds -> [32..64), tail [64..128) unchanged)
    n_pairs = tl.reshape(normed, (64, 2))
    col01 = tl.arange(0, 2)[None, :]
    x_even_all = tl.sum(tl.where(col01 == 0, n_pairs, 0.0), axis=1)  # [64], first 32 are leading evens
    x_odd_all = tl.sum(tl.where(col01 == 1, n_pairs, 0.0), axis=1)   # [64], first 32 are leading odds
    # Build [64] vector = [x_even[0..31], x_odd[0..31]] via [2, 32] reshape
    e_2x32 = tl.reshape(x_even_all, (2, 32))
    o_2x32 = tl.reshape(x_odd_all, (2, 32))
    row01 = tl.arange(0, 2)[:, None]
    e32 = tl.sum(tl.where(row01 == 0, e_2x32, 0.0), axis=0)  # [32]
    o32 = tl.sum(tl.where(row01 == 0, o_2x32, 0.0), axis=0)  # [32]
    half = tl.arange(0, 32)
    c0 = tl.load(PendingCosSin0_ptr + slot * pcs_slot_stride + half).to(tl.float32)
    c1 = tl.load(PendingCosSin0_ptr + slot * pcs_slot_stride + 32 + half).to(tl.float32)
    s0 = tl.load(PendingCosSin0_ptr + slot * pcs_slot_stride + R + half).to(tl.float32)
    s1 = tl.load(PendingCosSin0_ptr + slot * pcs_slot_stride + R + 32 + half).to(tl.float32)
    y0 = (e32 * c0 - o32 * s0).to(tl.bfloat16).to(tl.float32)  # [32]
    y1 = (o32 * c1 + e32 * s1).to(tl.bfloat16).to(tl.float32)  # [32]
    rot64 = tl.reshape(tl.where(row01 == 0, y0[None, :], y1[None, :]), (64,))
    # Reassemble [128] = [rot64, normed[64..128)]
    n_2x64 = tl.reshape(normed, (2, 64))
    tail64 = tl.sum(tl.where(row01 == 1, n_2x64, 0.0), axis=0)  # [64]
    final_k = tl.reshape(tl.where(row01 == 0, rot64[None, :], tail64[None, :]), (128,))

    # Quantize to 128 E4M3 + 4B FP32 scale -> planar 64-record page layout (64*128 E4M3 | 64*4 FP32 scales = 8448 B)
    # Matches b12x.attention.dsa_indexer.write_glm_pool bit-for-bit!
    amax = tl.maximum(tl.max(tl.abs(final_k), axis=0), 1e-12)
    scale = amax / 448.0
    q_fp8 = tl.minimum(tl.maximum(final_k / scale, -448.0), 448.0).to(tl.float8e4nv)
    page_id = blk_slot // 64
    page_off = blk_slot % 64
    page_base = IndexCache_ptr + page_id * (64 * 132)
    tl.store(page_base + page_off * 128 + d, q_fp8.to(tl.uint8, bitcast=True))
    scale_u32 = scale.to(tl.uint32, bitcast=True)
    sc_dst = page_base + (64 * 128) + page_off * 4
    tl.store(sc_dst + 0, (scale_u32 & 0xFF).to(tl.uint8))
    tl.store(sc_dst + 1, ((scale_u32 >> 8) & 0xFF).to(tl.uint8))
    tl.store(sc_dst + 2, ((scale_u32 >> 16) & 0xFF).to(tl.uint8))
    tl.store(sc_dst + 3, ((scale_u32 >> 24) & 0xFF).to(tl.uint8))


@torch.library.custom_op(
    "flare::ling33_csa_decode_update_pack_index",
    mutates_args=("pending_raw_k", "pending_gate_k", "pending_cos_sin0", "index_cache_flat"),
)
def _csa_decode_update_pack_index_op(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    state_slots: torch.Tensor,
    block_slots: torch.Tensor,
    pending_raw_k: torch.Tensor,
    pending_gate_k: torch.Tensor,
    pending_cos_sin0: torch.Tensor,
    wk_gate_ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    index_cache_flat: torch.Tensor,
    eps: float,
) -> None:
    m = int(raw_k.shape[0])
    with torch.cuda.device(raw_k.device):
        _csa_decode_pending_and_pack_kernel[(m,)](
            raw_k,
            gate_k,
            cos,
            sin,
            positions,
            state_slots,
            block_slots,
            pending_raw_k,
            pending_gate_k,
            pending_cos_sin0,
            wk_gate_ape,
            k_norm_weight,
            k_norm_bias,
            index_cache_flat,
            raw_k.stride(0),
            gate_k.stride(0),
            cos.stride(0),
            pending_raw_k.stride(0),
            pending_gate_k.stride(0),
            pending_cos_sin0.stride(0),
            float(eps),
            D=INDEX_HEAD_DIM,
            R=QK_ROPE_HEAD_DIM,
            num_warps=4,
        )


@_csa_decode_update_pack_index_op.register_fake
def _csa_decode_update_pack_index_fake(
    raw_k, gate_k, cos, sin, positions, state_slots, block_slots,
    pending_raw_k, pending_gate_k, pending_cos_sin0,
    wk_gate_ape, k_norm_weight, k_norm_bias, index_cache_flat, eps,
):
    pass


def triton_csa_decode_update_and_pack_index(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    state_slots: torch.Tensor,
    block_slots: torch.Tensor,
    pending: CSAPendingBlockState,
    *,
    wk_gate_ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    index_cache_flat: torch.Tensor,
    eps: float = INDEX_K_NORM_EPS,
) -> None:
    """Single-kernel decode/step pending updater + 4-token pool + LayerNorm + MRoPE + 132B FP8 scatter."""
    if raw_k.device.type != "cuda":
        raise RuntimeError("triton_csa_decode_update_and_pack_index requires CUDA tensors")
    _csa_decode_update_pack_index_op(
        raw_k,
        gate_k,
        cos,
        sin,
        positions,
        state_slots,
        block_slots,
        pending.raw_k,
        pending.gate_k,
        pending.cos_sin0,
        wk_gate_ape,
        k_norm_weight,
        k_norm_bias,
        index_cache_flat,
        float(eps),
    )


@triton.jit
def _csa_prefill_chunk_pool_and_pack_kernel(
    RawK_ptr,
    GateK_ptr,
    Cos_ptr,
    Sin_ptr,
    Positions_ptr,
    Requests_ptr,
    StateSlots_ptr,
    BlockSlots_ptr,
    PendingRawK_ptr,
    PendingGateK_ptr,
    PendingCosSin0_ptr,
    Ape_ptr,
    KNormW_ptr,
    KNormB_ptr,
    IndexCache_ptr,
    raw_stride,
    gate_stride,
    cs_stride,
    pr_slot_stride,
    pg_slot_stride,
    pcs_slot_stride,
    eps,
    M: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    """Race-free block-parallel 4-token CSA weighted pooling + LayerNorm + MRoPE + FP8 132B pack.

    Reads ``Pending`` read-only when a completed 4-token block (``pos % 4 == 3``) straddles a
    previous chunk/step boundary, and reads ``RawK/GateK/Cos/Sin`` directly for intra-chunk lanes.
    Safe under CUDA graph capture for arbitrary chunk alignments and speculative verify windows!
    """
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions_ptr + t).to(tl.int64)
    blk_slot = tl.load(BlockSlots_ptr + t).to(tl.int64)
    if (pos < 0) | ((pos & 3) != 3) | (blk_slot < 0):
        return
    req = tl.load(Requests_ptr + t).to(tl.int64)
    slot = tl.load(StateSlots_ptr + t).to(tl.int64)
    d = tl.arange(0, D)

    # Check whether lanes 0, 1, 2 exist in this chunk at t-3, t-2, t-1 for the same request
    t0 = t - 3
    in0 = (t0 >= 0) & (tl.load(Positions_ptr + tl.maximum(t0, 0)).to(tl.int64) == pos - 3) & (
        tl.load(Requests_ptr + tl.maximum(t0, 0)).to(tl.int64) == req
    )
    t1 = t - 2
    in1 = (t1 >= 0) & (tl.load(Positions_ptr + tl.maximum(t1, 0)).to(tl.int64) == pos - 2) & (
        tl.load(Requests_ptr + tl.maximum(t1, 0)).to(tl.int64) == req
    )
    t2 = t - 1
    in2 = (t2 >= 0) & (tl.load(Positions_ptr + tl.maximum(t2, 0)).to(tl.int64) == pos - 1) & (
        tl.load(Requests_ptr + tl.maximum(t2, 0)).to(tl.int64) == req
    )
    safe_slot = tl.maximum(slot, 0)
    rk0 = tl.where(
        in0,
        tl.load(RawK_ptr + tl.maximum(t0, 0) * raw_stride + d).to(tl.float32),
        tl.load(PendingRawK_ptr + safe_slot * pr_slot_stride + 0 * D + d).to(tl.float32),
    )
    rk1 = tl.where(
        in1,
        tl.load(RawK_ptr + tl.maximum(t1, 0) * raw_stride + d).to(tl.float32),
        tl.load(PendingRawK_ptr + safe_slot * pr_slot_stride + 1 * D + d).to(tl.float32),
    )
    rk2 = tl.where(
        in2,
        tl.load(RawK_ptr + tl.maximum(t2, 0) * raw_stride + d).to(tl.float32),
        tl.load(PendingRawK_ptr + safe_slot * pr_slot_stride + 2 * D + d).to(tl.float32),
    )
    rk3 = tl.load(RawK_ptr + t * raw_stride + d).to(tl.float32)

    g0 = tl.where(
        in0,
        tl.load(GateK_ptr + tl.maximum(t0, 0) * gate_stride + d).to(tl.float32),
        tl.load(PendingGateK_ptr + safe_slot * pg_slot_stride + 0 * D + d).to(tl.float32),
    ) + tl.load(Ape_ptr + 0 * D + d).to(tl.float32)
    g1 = tl.where(
        in1,
        tl.load(GateK_ptr + tl.maximum(t1, 0) * gate_stride + d).to(tl.float32),
        tl.load(PendingGateK_ptr + safe_slot * pg_slot_stride + 1 * D + d).to(tl.float32),
    ) + tl.load(Ape_ptr + 1 * D + d).to(tl.float32)
    g2 = tl.where(
        in2,
        tl.load(GateK_ptr + tl.maximum(t2, 0) * gate_stride + d).to(tl.float32),
        tl.load(PendingGateK_ptr + safe_slot * pg_slot_stride + 2 * D + d).to(tl.float32),
    ) + tl.load(Ape_ptr + 2 * D + d).to(tl.float32)
    g3 = tl.load(GateK_ptr + t * gate_stride + d).to(tl.float32) + tl.load(Ape_ptr + 3 * D + d).to(tl.float32)

    gmax = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
    e0 = tl.exp(g0 - gmax)
    e1 = tl.exp(g1 - gmax)
    e2 = tl.exp(g2 - gmax)
    e3 = tl.exp(g3 - gmax)
    inv_esum = 1.0 / (e0 + e1 + e2 + e3)
    pooled = ((rk0 * e0 + rk1 * e1 + rk2 * e2 + rk3 * e3) * inv_esum).to(tl.bfloat16).to(tl.float32)

    mean = tl.sum(pooled, axis=0) / D
    diff = pooled - mean
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / D + eps)
    kn_w = tl.load(KNormW_ptr + d).to(tl.float32)
    kn_b = tl.load(KNormB_ptr + d).to(tl.float32)
    normed = ((diff * rstd) * kn_w + kn_b).to(tl.bfloat16).to(tl.float32)

    n_pairs = tl.reshape(normed, (64, 2))
    col01 = tl.arange(0, 2)[None, :]
    x_even_all = tl.sum(tl.where(col01 == 0, n_pairs, 0.0), axis=1)
    x_odd_all = tl.sum(tl.where(col01 == 1, n_pairs, 0.0), axis=1)
    e_2x32 = tl.reshape(x_even_all, (2, 32))
    o_2x32 = tl.reshape(x_odd_all, (2, 32))
    row01 = tl.arange(0, 2)[:, None]
    e32 = tl.sum(tl.where(row01 == 0, e_2x32, 0.0), axis=0)
    o32 = tl.sum(tl.where(row01 == 0, o_2x32, 0.0), axis=0)
    half = tl.arange(0, 32)
    t0_s = tl.maximum(t0, 0)
    c0 = tl.where(
        in0,
        tl.load(Cos_ptr + t0_s * cs_stride + half).to(tl.float32),
        tl.load(PendingCosSin0_ptr + safe_slot * pcs_slot_stride + half).to(tl.float32),
    )
    c1 = tl.where(
        in0,
        tl.load(Cos_ptr + t0_s * cs_stride + 32 + half).to(tl.float32),
        tl.load(PendingCosSin0_ptr + safe_slot * pcs_slot_stride + 32 + half).to(tl.float32),
    )
    s0 = tl.where(
        in0,
        tl.load(Sin_ptr + t0_s * cs_stride + half).to(tl.float32),
        tl.load(PendingCosSin0_ptr + safe_slot * pcs_slot_stride + R + half).to(tl.float32),
    )
    s1 = tl.where(
        in0,
        tl.load(Sin_ptr + t0_s * cs_stride + 32 + half).to(tl.float32),
        tl.load(PendingCosSin0_ptr + safe_slot * pcs_slot_stride + R + 32 + half).to(tl.float32),
    )
    y0 = (e32 * c0 - o32 * s0).to(tl.bfloat16).to(tl.float32)
    y1 = (o32 * c1 + e32 * s1).to(tl.bfloat16).to(tl.float32)
    rot64 = tl.reshape(tl.where(row01 == 0, y0[None, :], y1[None, :]), (64,))
    n_2x64 = tl.reshape(normed, (2, 64))
    tail64 = tl.sum(tl.where(row01 == 1, n_2x64, 0.0), axis=0)
    final_k = tl.reshape(tl.where(row01 == 0, rot64[None, :], tail64[None, :]), (128,))

    amax = tl.maximum(tl.max(tl.abs(final_k), axis=0), 1e-12)
    scale = amax / 448.0
    q_fp8 = tl.minimum(tl.maximum(final_k / scale, -448.0), 448.0).to(tl.float8e4nv)
    page_id = blk_slot // 64
    page_off = blk_slot % 64
    page_base = IndexCache_ptr + page_id * (64 * 132)
    tl.store(page_base + page_off * 128 + d, q_fp8.to(tl.uint8, bitcast=True))
    scale_u32 = scale.to(tl.uint32, bitcast=True)
    sc_dst = page_base + (64 * 128) + page_off * 4
    tl.store(sc_dst + 0, (scale_u32 & 0xFF).to(tl.uint8))
    tl.store(sc_dst + 1, ((scale_u32 >> 8) & 0xFF).to(tl.uint8))
    tl.store(sc_dst + 2, ((scale_u32 >> 16) & 0xFF).to(tl.uint8))
    tl.store(sc_dst + 3, ((scale_u32 >> 24) & 0xFF).to(tl.uint8))


@triton.jit
def _csa_prefill_tail_pending_kernel(
    RawK_ptr,
    GateK_ptr,
    Cos_ptr,
    Sin_ptr,
    Positions_ptr,
    Requests_ptr,
    StateSlots_ptr,
    PendingRawK_ptr,
    PendingGateK_ptr,
    PendingCosSin0_ptr,
    raw_stride,
    gate_stride,
    cs_stride,
    pr_slot_stride,
    pg_slot_stride,
    pcs_slot_stride,
    M: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    """Race-free epilogue writing ONLY each request's trailing open partial block (<=3 tokens) into ``Pending``."""
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions_ptr + t).to(tl.int64)
    slot = tl.load(StateSlots_ptr + t).to(tl.int64)
    lane = pos & 3
    if (pos < 0) | (slot <= 0) | (lane == 3):
        return
    req = tl.load(Requests_ptr + t).to(tl.int64)
    end_idx = t + (3 - lane)
    completed_here = False
    if end_idx < M:
        end_pos = tl.load(Positions_ptr + end_idx).to(tl.int64)
        end_req = tl.load(Requests_ptr + end_idx).to(tl.int64)
        completed_here = (end_pos == pos + (3 - lane)) & (end_req == req)
    if completed_here:
        return
    d = tl.arange(0, D)
    tl.store(PendingRawK_ptr + slot * pr_slot_stride + lane * D + d, tl.load(RawK_ptr + t * raw_stride + d).to(tl.bfloat16))
    tl.store(PendingGateK_ptr + slot * pg_slot_stride + lane * D + d, tl.load(GateK_ptr + t * gate_stride + d).to(tl.bfloat16))
    if lane == 0:
        r64 = tl.arange(0, R)
        tl.store(PendingCosSin0_ptr + slot * pcs_slot_stride + r64, tl.load(Cos_ptr + t * cs_stride + r64).to(tl.bfloat16))
        tl.store(PendingCosSin0_ptr + slot * pcs_slot_stride + R + r64, tl.load(Sin_ptr + t * cs_stride + r64).to(tl.bfloat16))


@triton.jit
def _csa_commit_pending_verify_kernel(
    RawK_ptr,
    GateK_ptr,
    Cos_ptr,
    Sin_ptr,
    QueryStartLoc_ptr,
    Starts_ptr,
    Counts_ptr,
    StateRows_ptr,
    PendingRawK_ptr,
    PendingGateK_ptr,
    PendingCosSin0_ptr,
    raw_stride,
    gate_stride,
    cs_stride,
    pr_slot_stride,
    pg_slot_stride,
    pcs_slot_stride,
    M: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    """Commit ONLY accepted trailing incomplete tokens ``[start .. start+count-1]`` into ``Pending[slot]``."""
    req = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts_ptr + req).to(tl.int64)
    slot = tl.load(StateRows_ptr + req).to(tl.int64)
    if (cnt <= 0) | (slot <= 0):
        return
    start_pos = tl.load(Starts_ptr + req).to(tl.int64)
    end_pos = start_pos + cnt  # exclusive
    rem = end_pos & 3
    if rem == 0:
        return
    # Number of tokens of the final open block that were generated inside THIS verify step
    take = tl.minimum(cnt, rem)
    q_base = tl.load(QueryStartLoc_ptr + req).to(tl.int64)
    first_off = cnt - take
    d = tl.arange(0, D)
    r64 = tl.arange(0, R)
    for k in tl.static_range(3):
        if k < take:
            tok_idx = q_base + first_off + k
            if tok_idx < M:
                pos = start_pos + first_off + k
                lane = pos & 3
                tl.store(
                    PendingRawK_ptr + slot * pr_slot_stride + lane * D + d,
                    tl.load(RawK_ptr + tok_idx * raw_stride + d).to(tl.bfloat16),
                )
                tl.store(
                    PendingGateK_ptr + slot * pg_slot_stride + lane * D + d,
                    tl.load(GateK_ptr + tok_idx * gate_stride + d).to(tl.bfloat16),
                )
                if lane == 0:
                    tl.store(
                        PendingCosSin0_ptr + slot * pcs_slot_stride + r64,
                        tl.load(Cos_ptr + tok_idx * cs_stride + r64).to(tl.bfloat16),
                    )
                    tl.store(
                        PendingCosSin0_ptr + slot * pcs_slot_stride + R + r64,
                        tl.load(Sin_ptr + tok_idx * cs_stride + r64).to(tl.bfloat16),
                    )


@triton.jit
def _csa_commit_pending_verify_batched_kernel(
    RawKStack_ptr,
    GateKStack_ptr,
    Cos_ptr,
    Sin_ptr,
    QueryStartLoc_ptr,
    Starts_ptr,
    Counts_ptr,
    StateRows_ptr,
    Backing_ptr,
    RawOffsets_ptr,
    GateOffsets_ptr,
    CosSinOffsets_ptr,
    raw_layer_stride,
    raw_row_stride,
    gate_layer_stride,
    gate_row_stride,
    cs_stride,
    row_elems: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    """Single-launch batched commit of ALL 9 CSA layers' pending trailing incomplete tokens."""
    req = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    cnt = tl.load(Counts_ptr + req).to(tl.int64)
    slot = tl.load(StateRows_ptr + req).to(tl.int64)
    if (cnt <= 0) | (slot <= 0):
        return
    start_pos = tl.load(Starts_ptr + req).to(tl.int64)
    end_pos = start_pos + cnt
    rem = end_pos & 3
    if rem == 0:
        return
    take = tl.minimum(cnt, rem)
    q_base = tl.load(QueryStartLoc_ptr + req).to(tl.int64)
    first_off = cnt - take
    slot_base = Backing_ptr + slot * row_elems
    p_raw = slot_base + tl.load(RawOffsets_ptr + layer)
    p_gate = slot_base + tl.load(GateOffsets_ptr + layer)
    p_cs = slot_base + tl.load(CosSinOffsets_ptr + layer)
    rk_base = RawKStack_ptr + layer * raw_layer_stride
    gk_base = GateKStack_ptr + layer * gate_layer_stride
    d = tl.arange(0, D)
    r64 = tl.arange(0, R)
    for k in tl.static_range(3):
        if k < take:
            tok_idx = q_base + first_off + k
            if tok_idx < M:
                pos = start_pos + first_off + k
                lane = pos & 3
                tl.store(
                    p_raw + lane * D + d,
                    tl.load(rk_base + tok_idx * raw_row_stride + d).to(tl.bfloat16),
                )
                tl.store(
                    p_gate + lane * D + d,
                    tl.load(gk_base + tok_idx * gate_row_stride + d).to(tl.bfloat16),
                )
                if lane == 0:
                    tl.store(p_cs + r64, tl.load(Cos_ptr + tok_idx * cs_stride + r64).to(tl.bfloat16))
                    tl.store(p_cs + R + r64, tl.load(Sin_ptr + tok_idx * cs_stride + r64).to(tl.bfloat16))


@torch.library.custom_op("flare::ling33_csa_commit_pending_verify_batched", mutates_args=("backing_bf16",))
def _csa_commit_pending_verify_batched_op(
    raw_k_stack: torch.Tensor,
    gate_k_stack: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_start_loc: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    backing_bf16: torch.Tensor,
    raw_offsets: torch.Tensor,
    gate_offsets: torch.Tensor,
    cossin_offsets: torch.Tensor,
    row_elems: int,
) -> None:
    b = int(counts.shape[0])
    num_layers = int(raw_offsets.numel())
    m = int(raw_k_stack.shape[1])
    with torch.cuda.device(raw_k_stack.device):
        _csa_commit_pending_verify_batched_kernel[(b, num_layers)](
            raw_k_stack,
            gate_k_stack,
            cos,
            sin,
            query_start_loc,
            starts,
            counts,
            state_rows,
            backing_bf16,
            raw_offsets,
            gate_offsets,
            cossin_offsets,
            raw_k_stack.stride(0),
            raw_k_stack.stride(1),
            gate_k_stack.stride(0),
            gate_k_stack.stride(1),
            cos.stride(0),
            row_elems=int(row_elems),
            M=m,
            D=INDEX_HEAD_DIM,
            R=QK_ROPE_HEAD_DIM,
            num_warps=2,
        )


@_csa_commit_pending_verify_batched_op.register_fake
def _csa_commit_pending_verify_batched_fake(
    raw_k_stack, gate_k_stack, cos, sin, query_start_loc, starts, counts, state_rows,
    backing_bf16, raw_offsets, gate_offsets, cossin_offsets, row_elems,
):
    pass


def triton_csa_commit_pending_verify_batched(
    csa_rk_gk: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_start_loc: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    backing_bf16: torch.Tensor,
    raw_offsets: torch.Tensor,
    gate_offsets: torch.Tensor,
    cossin_offsets: torch.Tensor,
    row_elems: int,
) -> None:
    """Commit all 9 CSA layers' accepted trailing incomplete tokens in 1 single (B, 9) launch."""
    raw_k_stack = torch.stack([rk for rk, _ in csa_rk_gk], dim=0)
    gate_k_stack = torch.stack([gk for _, gk in csa_rk_gk], dim=0)
    _csa_commit_pending_verify_batched_op(
        raw_k_stack,
        gate_k_stack,
        cos,
        sin,
        query_start_loc,
        starts,
        counts,
        state_rows,
        backing_bf16,
        raw_offsets,
        gate_offsets,
        cossin_offsets,
        int(row_elems),
    )


@torch.library.custom_op(
    "flare::ling33_csa_prefill_pool_pack_index",
    mutates_args=("pending_raw_k", "pending_gate_k", "pending_cos_sin0", "index_flat"),
)
def _csa_prefill_pool_pack_index_op(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    state_slots: torch.Tensor,
    block_slots: torch.Tensor,
    pending_raw_k: torch.Tensor,
    pending_gate_k: torch.Tensor,
    pending_cos_sin0: torch.Tensor,
    wk_gate_ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    index_flat: torch.Tensor,
    update_pending: bool,
    eps: float,
) -> None:
    m = int(raw_k.shape[0])
    with torch.cuda.device(raw_k.device):
        _csa_prefill_chunk_pool_and_pack_kernel[(m,)](
            raw_k,
            gate_k,
            cos,
            sin,
            positions,
            requests,
            state_slots,
            block_slots,
            pending_raw_k,
            pending_gate_k,
            pending_cos_sin0,
            wk_gate_ape,
            k_norm_weight,
            k_norm_bias,
            index_flat,
            raw_k.stride(0),
            gate_k.stride(0),
            cos.stride(0),
            pending_raw_k.stride(0),
            pending_gate_k.stride(0),
            pending_cos_sin0.stride(0),
            float(eps),
            M=m,
            D=INDEX_HEAD_DIM,
            R=QK_ROPE_HEAD_DIM,
            num_warps=4,
        )
        if update_pending:
            _csa_prefill_tail_pending_kernel[(m,)](
                raw_k,
                gate_k,
                cos,
                sin,
                positions,
                requests,
                state_slots,
                pending_raw_k,
                pending_gate_k,
                pending_cos_sin0,
                raw_k.stride(0),
                gate_k.stride(0),
                cos.stride(0),
                pending_raw_k.stride(0),
                pending_gate_k.stride(0),
                pending_cos_sin0.stride(0),
                M=m,
                D=INDEX_HEAD_DIM,
                R=QK_ROPE_HEAD_DIM,
                num_warps=2,
            )


@_csa_prefill_pool_pack_index_op.register_fake
def _csa_prefill_pool_pack_index_fake(
    raw_k, gate_k, cos, sin, positions, requests, state_slots, block_slots,
    pending_raw_k, pending_gate_k, pending_cos_sin0,
    wk_gate_ape, k_norm_weight, k_norm_bias, index_flat, update_pending, eps,
):
    pass


def triton_csa_prefill_pool_and_pack_index(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    state_slots: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    pending: CSAPendingBlockState,
    shards: Block4DCPShards,
    *,
    wk_gate_ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    index_cache: torch.Tensor,
    block_slots: torch.Tensor | None = None,
    update_pending: bool = True,
    eps: float = INDEX_K_NORM_EPS,
) -> None:
    """Race-free CUDA-graph-safe prefill/verify 4-token CSA block pool + LayerNorm + MRoPE + FP8 pack."""
    m = raw_k.shape[0]
    if m == 0:
        return
    if block_slots is None:
        block_slots = shards.complete_block_slots(positions, block_table, requests)
    index_flat = index_cache.view(-1)
    _csa_prefill_pool_pack_index_op(
        raw_k,
        gate_k,
        cos,
        sin,
        positions,
        requests,
        state_slots,
        block_slots,
        pending.raw_k,
        pending.gate_k,
        pending.cos_sin0,
        wk_gate_ape,
        k_norm_weight,
        k_norm_bias,
        index_flat,
        bool(update_pending),
        float(eps),
    )


@torch.library.custom_op(
    "flare::ling33_csa_commit_pending_verify",
    mutates_args=("pending_raw_k", "pending_gate_k", "pending_cos_sin0"),
)
def _csa_commit_pending_verify_op(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_start_loc: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    pending_raw_k: torch.Tensor,
    pending_gate_k: torch.Tensor,
    pending_cos_sin0: torch.Tensor,
) -> None:
    b = int(counts.numel())
    m = int(raw_k.shape[0])
    with torch.cuda.device(raw_k.device):
        _csa_commit_pending_verify_kernel[(b,)](
            raw_k,
            gate_k,
            cos,
            sin,
            query_start_loc,
            starts,
            counts,
            state_rows,
            pending_raw_k,
            pending_gate_k,
            pending_cos_sin0,
            raw_k.stride(0),
            gate_k.stride(0),
            cos.stride(0),
            pending_raw_k.stride(0),
            pending_gate_k.stride(0),
            pending_cos_sin0.stride(0),
            M=m,
            D=INDEX_HEAD_DIM,
            R=QK_ROPE_HEAD_DIM,
            num_warps=2,
        )


@_csa_commit_pending_verify_op.register_fake
def _csa_commit_pending_verify_fake(
    raw_k, gate_k, cos, sin, query_start_loc, starts, counts, state_rows,
    pending_raw_k, pending_gate_k, pending_cos_sin0,
):
    pass


def triton_csa_commit_pending_verify(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_start_loc: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    pending: CSAPendingBlockState,
) -> None:
    """Commit accepted speculative trailing tokens into one CSA layer's ``pending`` buffer."""
    b = counts.numel()
    m = raw_k.shape[0]
    if b == 0 or m == 0:
        return
    _csa_commit_pending_verify_op(
        raw_k,
        gate_k,
        cos,
        sin,
        query_start_loc,
        starts,
        counts,
        state_rows,
        pending.raw_k,
        pending.gate_k,
        pending.cos_sin0,
    )


def pool_compressed_block_keys(
    raw_k: torch.Tensor,
    gate_k: torch.Tensor,
    cos0: torch.Tensor,
    sin0: torch.Tensor,
    *,
    wk_gate_ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float = INDEX_K_NORM_EPS,
) -> torch.Tensor:
    """Pool ``[B, 4, 128]`` raw keys + gates into ``[B, 128]`` normalized, rotated block keys.

    Matches ``BailingCSAIndexer._pool`` bit-for-bit.
    """
    logits = gate_k.float() + wk_gate_ape.float().unsqueeze(0)
    weights = torch.softmax(logits, dim=1)
    pooled = (raw_k.float() * weights).sum(dim=1).to(raw_k.dtype)
    normed = F.layer_norm(
        pooled,
        (INDEX_HEAD_DIM,),
        weight=k_norm_weight,
        bias=k_norm_bias,
        eps=eps,
    )
    return rotate_indexer_leading(normed, cos0, sin0)


def quantize_index_keys_fp8(keys: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, 128]`` BF16/FP32 compressed keys into ``[B, 132]`` uint8 (128 E4M3 + 4B FP32 scale)."""
    k_f32 = keys.float()
    amax = k_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)  # [B, 1]
    q = (k_f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch.empty((keys.shape[0], INDEX_RECORD_BYTES), dtype=torch.uint8, device=keys.device)
    out[:, :INDEX_HEAD_DIM].copy_(q.view(torch.uint8))
    out[:, INDEX_HEAD_DIM:].view(torch.float32).copy_(scale)
    return out


def dequantize_index_keys_fp8(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``[..., 132]`` uint8 FP8 indexer records back to ``[..., 128]`` FP32 keys."""
    q = packed[..., :INDEX_HEAD_DIM].view(torch.float8_e4m3fn).float()
    scale = packed[..., INDEX_HEAD_DIM:].contiguous().view(torch.float32)
    return q * scale


def score_compressed_blocks(
    queries: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """Compute CSA indexer block scores ``sum_h ReLU(q_h . k_b) * w_h``.

    Args:
        queries: ``[Q, 32, 128]`` rotated indexer queries.
        weights: ``[Q, 32]`` head weights from ``weights_proj(x)``.
        keys: ``[B, 128]`` compressed block keys (FP32 or BF16).
    Returns:
        ``[Q, B]`` FP32 block scores.
    """
    dots = torch.einsum("qhd,bd->qhb", queries.float(), keys.float())
    return (F.relu(dots) * weights.float().unsqueeze(-1)).sum(dim=1)


@dataclass(frozen=True)
class CSAPendingBlockState:
    """Per-slot trailing incomplete-block raw buffer for one CSA layer.

    Holds up to ``INDEX_COMPRESS_RATIO - 1 = 3`` raw tokens ``(wk, wk_gate)`` plus
    token-0 ``(cos, sin)`` of the currently-open 4-token block so decode/prefill can
    complete the block on ``pos % 4 == 3`` with zero cross-rank communication.
    Per-slot footprint per CSA layer:
      - ``raw_k``: ``[3, 128]`` BF16 = 768 B
      - ``gate_k``: ``[3, 128]`` BF16 = 768 B
      - ``cos_sin0``: ``[2, 64]`` BF16 = 256 B
      Total across 9 CSA layers = ~16 KiB/slot.
    """

    raw_k: torch.Tensor      # [slots, 3, 128] bf16
    gate_k: torch.Tensor     # [slots, 3, 128] bf16
    cos_sin0: torch.Tensor   # [slots, 2, 64]  bf16

    @classmethod
    def allocate(cls, slots: int, device: torch.device | str) -> CSAPendingBlockState:
        r_tail = INDEX_COMPRESS_RATIO - 1
        return cls(
            raw_k=torch.zeros((slots, r_tail, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
            gate_k=torch.zeros((slots, r_tail, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device),
            cos_sin0=torch.zeros((slots, 2, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device),
        )


def reference_csa_indexer_select(
    hidden_states: torch.Tensor,
    q_lora: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    wq_b: torch.Tensor,
    wk: torch.Tensor,
    wk_gate: torch.Tensor,
    wk_gate_ape: torch.Tensor,
    weights_proj: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    topk_blocks: int = INDEX_TOPK_BLOCKS,
    fp8_quantize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-sequence reference forward returning ``(selected_mask [L, L], compressed_keys [B, 128])``."""
    seq_len = hidden_states.shape[0]
    r = INDEX_COMPRESS_RATIO
    n_blocks = seq_len // r

    raw_k = F.linear(hidden_states, wk)
    gate_k = F.linear(hidden_states, wk_gate)
    if n_blocks > 0:
        stop = n_blocks * r
        comp_keys = pool_compressed_block_keys(
            raw_k[:stop].view(n_blocks, r, INDEX_HEAD_DIM),
            gate_k[:stop].view(n_blocks, r, INDEX_HEAD_DIM),
            cos[:stop:r],
            sin[:stop:r],
            wk_gate_ape=wk_gate_ape,
            k_norm_weight=k_norm_weight,
            k_norm_bias=k_norm_bias,
        )
        if fp8_quantize:
            comp_keys = dequantize_index_keys_fp8(quantize_index_keys_fp8(comp_keys))
    else:
        comp_keys = torch.empty((0, INDEX_HEAD_DIM), dtype=hidden_states.dtype, device=hidden_states.device)

    pos = torch.arange(seq_len, device=hidden_states.device)
    causal = pos[None, :] <= pos[:, None]
    if n_blocks <= topk_blocks:
        return causal, comp_keys

    queries = F.linear(q_lora, wq_b).view(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM)
    queries = rotate_indexer_leading(queries, cos.unsqueeze(1), sin.unsqueeze(1))
    weights = F.linear(hidden_states, weights_proj).float()
    scores = score_compressed_blocks(queries, weights, comp_keys)

    stop = n_blocks * r
    blk_causal = causal[:, :stop].view(seq_len, n_blocks, r)
    complete = blk_causal.all(dim=-1)
    scores = scores.masked_fill(~complete, float("-inf"))
    top = scores.topk(topk_blocks, dim=-1).indices
    keep = (~complete).scatter(1, top, True)
    selected = causal.clone()
    selected[:, :stop] = (blk_causal & keep.unsqueeze(-1)).flatten(1)
    return selected, comp_keys


class PreparedLingCSAIndexer:
    """Prepared CUDA-graph 4x-compressed CSA indexer for decode and prefill over paged 132B FP8 blocks."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        q_lora: torch.Tensor,
        index_cache: torch.Tensor,
        pending: CSAPendingBlockState,
        shards: Block4DCPShards,
        *,
        mode: str,
        max_page_table_width: int = 1024,
        session,
        name: str,
        workspace,
        buffers: dict,
        dcp_context=None,
    ) -> None:
        from hyperflare_recipes.components.collectives import PreparedAllGather
        from hyperflare_recipes.components.fp8_indexer import PreparedFP8Indexer
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from ignition.preparation.tuning import register_finalizer

        self.weights = weights
        self.index_cache = index_cache.view(-1, PAGE_COMPRESSED_BLOCKS * INDEX_RECORD_BYTES)
        self.index_cache_flat = self.index_cache.view(-1)
        self.pending = pending
        self.shards = shards
        self.mode = mode
        tokens = q_lora.shape[0]
        device = q_lora.device
        chunk_rows = tokens
        if (
            shards.world > 1
            and dcp_context is not None
            and dcp_context.candidate_gather is not None
            and tokens > dcp_context.candidate_gather.max_batch_size
        ):
            chunk_rows = int(dcp_context.candidate_gather.max_batch_size)
            if tokens % chunk_rows != 0:
                raise ValueError(f"CSA tokens ({tokens}) must be divisible by DCP chunk ({chunk_rows})")
        self.chunk_rows = chunk_rows

        def _buf(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
            key = (role, shape, dtype)
            t = buffers.get(key)
            if t is None:
                t = torch.zeros(shape, dtype=dtype, device=device)
                buffers[key] = t
            return t

        self.query = _buf("csa_idx.query", (tokens, INDEX_N_HEADS * INDEX_HEAD_DIM), torch.bfloat16)
        self.wq_b_proj = UnquantizedProjection(
            q_lora, weights["indexer.wq_b"], self.query, session=session, name=f"{name}.wq_b"
        )
        self.wq_b_proj.functional(session=session)

        # Native SM120 FP8 Tensor-Core b12x PreparedFP8Indexer (page_size=64 compressed blocks, topk=512)
        idx_w_decl = _buf("csa_idx.head_weights", (chunk_rows, INDEX_N_HEADS), torch.bfloat16)
        idx_pt_decl = _buf("csa_idx.page_table", (chunk_rows, max_page_table_width), torch.int32)
        idx_lens_decl = _buf("csa_idx.local_blks", (chunk_rows,), torch.int32)
        idx_ids_decl = _buf("csa_idx.top_ids", (chunk_rows, INDEX_TOPK_BLOCKS), torch.int32)
        idx_scores_decl = _buf("csa_idx.top_scores", (chunk_rows, INDEX_TOPK_BLOCKS), torch.float32)
        self.fp8_indexer = PreparedFP8Indexer(
            self.query[:chunk_rows].view(chunk_rows, INDEX_N_HEADS, INDEX_HEAD_DIM),
            idx_w_decl,
            self.index_cache,
            idx_pt_decl,
            idx_lens_decl,
            None,
            idx_ids_decl,
            mode="prefill" if mode == "prefill" else "decode",
            session=session,
            name=f"{name}.fp8",
            workspace=workspace,
            topk=INDEX_TOPK_BLOCKS,
            scores=idx_scores_decl,
            head_weight_scale=1.0,
            hadamard=False,
            key_power_of_two=False,
            prefill_records_per_call=16384 if mode == "prefill" else None,
        )
        self.fp8_indexer.functional(session=session)

        # Optional DCP=4 candidate AllGather for top-512 compressed block exchange (4 KiB/token!)
        self.candidate_gather = None
        if shards.world > 1 and dcp_context is not None and dcp_context.candidate_gather is not None:
            send = _buf("csa_idx.cand_send", (chunk_rows, INDEX_TOPK_BLOCKS * 4), torch.bfloat16)
            gathered = _buf("csa_idx.cand_gather", (chunk_rows, shards.world * INDEX_TOPK_BLOCKS * 4), torch.bfloat16)
            self.candidate_gather = PreparedAllGather(
                send,
                gathered,
                runtime=dcp_context.candidate_gather,
                session=session,
                coordinator=dcp_context.coordinator,
                name=f"{name}.cand_gather",
            )
            self.candidate_gather.functional(session=session)
        register_finalizer(session, self._release)

    def _release(self) -> None:
        self.query = None

    def update_cache_decode(
        self,
        raw_k: torch.Tensor,
        gate_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        state_slots: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        *,
        block_slots: torch.Tensor | None = None,
    ) -> None:
        """Update per-slot pending 4-token block buffer and scatter completed 132B planar FP8 blocks."""
        if self.mode in ("prefill", "verify"):
            triton_csa_prefill_pool_and_pack_index(
                raw_k,
                gate_k,
                cos,
                sin,
                positions,
                state_slots,
                block_table,
                requests,
                self.pending,
                self.shards,
                wk_gate_ape=self.weights["indexer.wk_gate_ape"],
                k_norm_weight=self.weights["indexer.k_norm.weight"],
                k_norm_bias=self.weights["indexer.k_norm.bias"],
                index_cache=self.index_cache,
                block_slots=block_slots,
                update_pending=(self.mode == "prefill"),
            )
            return
        if block_slots is None:
            block_slots = self.shards.complete_block_slots(positions, block_table, requests)
        triton_csa_decode_update_and_pack_index(
            raw_k,
            gate_k,
            cos,
            sin,
            positions,
            state_slots,
            block_slots,
            self.pending,
            wk_gate_ape=self.weights["indexer.wk_gate_ape"],
            k_norm_weight=self.weights["indexer.k_norm.weight"],
            k_norm_bias=self.weights["indexer.k_norm.bias"],
            index_cache_flat=self.index_cache_flat,
        )

    def project_and_rotate_queries(
        self,
        q_lora: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        tokens = q_lora.shape[0]
        q = self.wq_b_proj(q_lora).view(tokens, INDEX_N_HEADS, INDEX_HEAD_DIM)
        triton_rotate_indexer_q_leading64(q, cos, sin)
        return q

    def project_rotate_quantize_queries(
        self,
        q_lora: torch.Tensor,
        head_weights: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``wq_b`` + fused leading-64 MRoPE + FP8 E4M3 quant + strided head-weight scaling."""
        tokens = q_lora.shape[0]
        q_raw = self.wq_b_proj(q_lora).view(tokens, INDEX_N_HEADS, INDEX_HEAD_DIM)
        return triton_rotate_and_quantize_indexer_q(
            q_raw, head_weights, cos, sin, weight_norm=float(self.fp8_indexer.weight_normalization)
        )

    def select_local_slots_prequant_chunk(
        self,
        q_fp8_chunk: torch.Tensor,
        scaled_weights_chunk: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        *,
        local_blks: torch.Tensor | None = None,
        tok_page_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run hardware FP8 top-512 block scoring on pre-quantized queries + DCP=4 merge."""
        tokens = q_fp8_chunk.shape[0]
        if tok_page_table is None:
            if self.mode == "decode" and block_table.shape[0] == tokens and block_table.is_contiguous():
                tok_page_table = block_table
            else:
                safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
                tok_page_table = block_table[safe_req].contiguous()
        if local_blks is None:
            local_blks = self.shards.local_complete_blocks(seq_lens)
        pages = tok_page_table.clone() if self.fp8_indexer.copy_pages else tok_page_table
        top_ids, top_vals = self.fp8_indexer.selection(q_fp8_chunk, scaled_weights_chunk, pages, local_blks, None)
        packed_cand = pack_block_candidates(top_ids, top_vals, self.shards)
        gathered = self.candidate_gather(packed_cand) if self.candidate_gather is not None else packed_cand
        return merge_expand_local_kv_slots(
            gathered, seq_lens, block_table, requests, self.shards, topk_blocks=INDEX_TOPK_BLOCKS
        )

    def select_local_slots_chunk(
        self,
        q_chunk: torch.Tensor,
        head_weights: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        *,
        local_blks: torch.Tensor | None = None,
        tok_page_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run hardware FP8 top-512 block scoring + DCP=4 candidate exchange + merge on one chunk."""
        tokens = q_chunk.shape[0]
        if tok_page_table is None:
            if self.mode == "decode" and block_table.shape[0] == tokens and block_table.is_contiguous():
                tok_page_table = block_table
            else:
                safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
                tok_page_table = block_table[safe_req].contiguous()
        if local_blks is None:
            local_blks = self.shards.local_complete_blocks(seq_lens)
        top_ids, top_vals = self.fp8_indexer(q_chunk, head_weights.contiguous(), tok_page_table, local_blks)
        packed_cand = pack_block_candidates(top_ids, top_vals, self.shards)
        gathered = self.candidate_gather(packed_cand) if self.candidate_gather is not None else packed_cand
        return merge_expand_local_kv_slots(
            gathered, seq_lens, block_table, requests, self.shards, topk_blocks=INDEX_TOPK_BLOCKS
        )

    def select_local_slots(
        self,
        q_lora: torch.Tensor,
        head_weights: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        *,
        local_blks: torch.Tensor | None = None,
        tok_page_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-graph-safe hardware FP8 top-512 compressed block scoring + DCP=4 merge + 4-slot expansion."""
        if q_lora.is_cuda:
            q_fp8, scaled_w = self.project_rotate_quantize_queries(q_lora, head_weights, cos, sin)
            return self.select_local_slots_prequant_chunk(
                q_fp8, scaled_w, seq_lens, block_table, requests,
                local_blks=local_blks, tok_page_table=tok_page_table,
            )
        q = self.project_and_rotate_queries(q_lora, cos, sin)
        return self.select_local_slots_chunk(
            q, head_weights, seq_lens, block_table, requests,
            local_blks=local_blks, tok_page_table=tok_page_table,
        )


__all__ = [
    "CSAPendingBlockState",
    "INDEX_COMPRESS_RATIO",
    "INDEX_RECORD_BYTES",
    "PAGE_COMPRESSED_BLOCKS",
    "PreparedLingCSAIndexer",
    "dequantize_index_keys_fp8",
    "pool_compressed_block_keys",
    "quantize_index_keys_fp8",
    "reference_csa_indexer_select",
    "rotate_indexer_leading",
    "score_compressed_blocks",
    "triton_csa_commit_pending_verify",
    "triton_csa_decode_update_and_pack_index",
    "triton_csa_prefill_pool_and_pack_index",
    "triton_rotate_indexer_q_leading64",
]
