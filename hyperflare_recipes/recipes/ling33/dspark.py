# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native 8-bit MXFP8 DSpark MLA drafter, zero-copy SWA-2048 ring attention, and speculative preparation
for inclusionAI/Ling-3.3-flash-dspark."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math

import torch
import triton
import triton.language as tl

from .config import (
    HIDDEN_SIZE,
    KV_LORA_RANK,
    Q_LORA_RANK,
    QK_HEAD_DIM,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    RMS_NORM_EPS,
    V_HEAD_DIM,
)
from .csa import ABSORBED_HEAD_DIM, triton_csa_rotate_q_into_absorbed
from .decoder import triton_residual_add_rms_norm, triton_rms_norm
from .kda import _W8A16_GEMV_MAX_TOKENS, _extract_mxfp8_raw_parts
from .moe import triton_bailing_route_topk4_128_from_logits, triton_bailing_swiglu
from .mrope import build_mrope_axis_map, compute_bailing_inv_freq, compute_bailing_mrope_cos_sin
from .mxfp8_decode import SMALL_M_MXFP8_MAX_TOKENS, PreparedSmallMMXFP8Experts, run_w8a16_mxfp8_gemv


@triton.jit
def _dspark_context_kv_norm_rope_ring_kernel(
    KV_ptr,
    KVNormW_ptr,
    Cos_ptr,
    Sin_ptr,
    Positions_ptr,
    Requests_ptr,
    Starts_ptr,
    Counts_ptr,
    StateRows_ptr,
    Ring0_ptr,
    Ring1_ptr,
    Ring2_ptr,
    kv_row_stride,
    cs_row_stride,
    ring_slot_stride0,
    ring_slot_stride1,
    ring_slot_stride2,
    eps,
    WINDOW: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    USE_FILTER: tl.constexpr,
):
    """Fused 3-layer DSpark context KV RMSNorm(512) + interleaved MRoPE(64) + SWA-2048 ring write.

    One CTA handles one ``(row, layer)`` pair across all 3 draft layers in a single launch.
    """
    row = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    pos = tl.load(Positions_ptr + row).to(tl.int64)
    if pos < 0:
        return
    req = tl.load(Requests_ptr + row).to(tl.int64)
    if USE_FILTER:
        start = tl.load(Starts_ptr + req).to(tl.int64)
        cnt = tl.load(Counts_ptr + req).to(tl.int64)
        off = pos - start
        min_off = tl.maximum(cnt - WINDOW, 0)
        if (off < min_off) | (off >= cnt):
            return
    state_row = tl.load(StateRows_ptr + req).to(tl.int64)
    if (state_row <= 0) | (state_row >= MAX_SLOTS):
        return
    ring_pos = pos & (WINDOW - 1)
    dst = tl.where(
        layer == 0,
        Ring0_ptr + state_row * ring_slot_stride0 + ring_pos * 576,
        tl.where(
            layer == 1,
            Ring1_ptr + state_row * ring_slot_stride1 + ring_pos * 576,
            Ring2_ptr + state_row * ring_slot_stride2 + ring_pos * 576,
        ),
    )
    kv_base = KV_ptr + row * kv_row_stride + layer.to(tl.int64) * 576

    # 1. RMSNorm on k_pass [512]
    k_offs = tl.arange(0, 512)
    kv_raw = tl.load(kv_base + k_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(kv_raw * kv_raw, axis=0) / 512.0 + eps)
    w = tl.load(KVNormW_ptr + layer.to(tl.int64) * 512 + k_offs).to(tl.bfloat16)
    lat = (kv_raw * rstd).to(tl.bfloat16) * w
    tl.store(dst + k_offs, lat)

    # 2. Interleaved MRoPE on k_rot [64] -> [evens..., odds...] half-split rotate
    half = tl.arange(0, 32)
    even = half * 2
    odd = even + 1
    krot_base = kv_base + 512
    cs_base = row * cs_row_stride
    xe = tl.load(krot_base + even).to(tl.float32)
    xo = tl.load(krot_base + odd).to(tl.float32)
    c0 = tl.load(Cos_ptr + cs_base + half).to(tl.float32)
    c1 = tl.load(Cos_ptr + cs_base + 32 + half).to(tl.float32)
    s0 = tl.load(Sin_ptr + cs_base + half).to(tl.float32)
    s1 = tl.load(Sin_ptr + cs_base + 32 + half).to(tl.float32)
    tl.store(dst + 512 + half, (xe * c0 - xo * s0).to(tl.bfloat16))
    tl.store(dst + 512 + 32 + half, (xo * c1 + xe * s1).to(tl.bfloat16))


@triton.jit
def _dspark_layer_qkv_norm_rope_kernel(
    Fused_ptr,
    QANormW_ptr,
    KVNormW_ptr,
    Cos_ptr,
    Sin_ptr,
    QLoraOut_ptr,
    BlockKVOut_ptr,
    fused_stride,
    cs_stride,
    eps,
    Q_RANK: tl.constexpr,
):
    """Fused draft layer input norm (q_a [1536] + k_pass [512]) + interleaved MRoPE (k_rot [64]) -> block_kv [M, 576]."""
    row = tl.program_id(0).to(tl.int64)
    base = Fused_ptr + row * fused_stride

    sum_sq_q = 0.0
    for c in tl.static_range(3):
        offs = c * 512 + tl.arange(0, 512)
        v = tl.load(base + offs).to(tl.float32)
        sum_sq_q += tl.sum(v * v, axis=0)
    rstd_q = tl.rsqrt(sum_sq_q / Q_RANK + eps)
    for c in tl.static_range(3):
        offs = c * 512 + tl.arange(0, 512)
        v = tl.load(base + offs).to(tl.float32)
        w = tl.load(QANormW_ptr + offs).to(tl.bfloat16)
        tl.store(QLoraOut_ptr + row * Q_RANK + offs, (v * rstd_q).to(tl.bfloat16) * w)

    k_offs = tl.arange(0, 512)
    kv_raw = tl.load(base + Q_RANK + k_offs).to(tl.float32)
    rstd_kv = tl.rsqrt(tl.sum(kv_raw * kv_raw, axis=0) / 512.0 + eps)
    kv_w = tl.load(KVNormW_ptr + k_offs).to(tl.bfloat16)
    tl.store(BlockKVOut_ptr + row * 576 + k_offs, (kv_raw * rstd_kv).to(tl.bfloat16) * kv_w)

    half = tl.arange(0, 32)
    even = half * 2
    odd = even + 1
    krot_base = base + Q_RANK + 512
    cs_base = row * cs_stride
    xe = tl.load(krot_base + even).to(tl.float32)
    xo = tl.load(krot_base + odd).to(tl.float32)
    c0 = tl.load(Cos_ptr + cs_base + half).to(tl.float32)
    c1 = tl.load(Cos_ptr + cs_base + 32 + half).to(tl.float32)
    s0 = tl.load(Sin_ptr + cs_base + half).to(tl.float32)
    s1 = tl.load(Sin_ptr + cs_base + 32 + half).to(tl.float32)
    tl.store(BlockKVOut_ptr + row * 576 + 512 + half, (xe * c0 - xo * s0).to(tl.bfloat16))
    tl.store(BlockKVOut_ptr + row * 576 + 512 + 32 + half, (xo * c1 + xe * s1).to(tl.bfloat16))


@triton.jit
def _dspark_block_mla_split_kv_kernel(
    Q_ptr,          # [M, H_LOCAL, 576] BF16 (packed active tokens via QueryStartLoc)
    Ring_ptr,       # [state_rows, WINDOW, 576] BF16
    BlockKV_ptr,    # [M, 576] BF16 (packed active tokens via QueryStartLoc)
    StateRows_ptr,  # [B] int64
    Starts_ptr,     # [B] int64 (accepted history length before current block)
    QueryStartLoc_ptr,  # [B + 1] int32 (packed token offset per request)
    Lengths_ptr,    # [B] int32 (0 for inactive/finished requests, BLOCK_TOK for active)
    PartO_ptr,      # [B, SPLIT_KV, Q_ROWS, 512] float32
    PartLSE_ptr,    # [B, SPLIT_KV, Q_ROWS] float32
    ring_slot_stride,
    scale,
    H_LOCAL: tl.constexpr,
    Q_ROWS: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    Q_BLK: tl.constexpr,
    KV_BLK: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    """Single-kernel block-shared non-causal split-KV MLA over ``[ring[0:min(start, 2048)] || block_kv[qsl:qsl+block]]``.

    Indexes packed ``Q`` and ``BlockKV`` via ``QueryStartLoc[req]`` and skips inactive rows
    (``Lengths[req] <= 0``), so mixed active/finished batches (holes in ``active``) are 100% exact.
    Because DSpark MLA is non-causal (``ENCODER_ONLY``) and RoPE is baked into the ring,
    the SWA-2048 ring is 100% permutation-invariant — zero ring linearization copy!
    """
    req = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    sp = tl.program_id(2).to(tl.int64)

    req_len = tl.load(Lengths_ptr + req).to(tl.int64)
    if req_len <= 0:
        return
    tok_base = tl.load(QueryStartLoc_ptr + req).to(tl.int64)
    if tok_base + BLOCK_TOK > MAX_TOKENS:
        return

    q_offs = q_blk * Q_BLK + tl.arange(0, Q_BLK)
    q_mask = q_offs < Q_ROWS

    state_row = tl.load(StateRows_ptr + req).to(tl.int64)
    start_raw = tl.load(Starts_ptr + req).to(tl.int64)
    hist_len = tl.where((state_row > 0) & (state_row < MAX_SLOTS) & (start_raw > 0), tl.minimum(start_raw, WINDOW), 0)

    # Partition [0, hist_len) into SPLIT_KV chunks aligned to KV_BLK
    per_split = tl.cdiv(tl.cdiv(hist_len, SPLIT_KV), KV_BLK) * KV_BLK
    kv_start = sp * per_split
    kv_end = tl.minimum(kv_start + per_split, hist_len)

    # Split 0 ALWAYS handles the current block_kv [0..BLOCK_TOK-1] so even hist_len == 0 is valid!
    has_work = (sp == 0) | (kv_start < kv_end)
    out_lse_base = PartLSE_ptr + (req * SPLIT_KV + sp) * Q_ROWS
    out_o_base = PartO_ptr + (req * SPLIT_KV + sp) * (Q_ROWS * 512)
    if not has_work:
        tl.store(out_lse_base + q_offs, tl.full((Q_BLK,), float("-inf"), dtype=tl.float32), mask=q_mask)
        return

    q_base = Q_ptr + (tok_base * H_LOCAL + q_offs[:, None]) * 576
    ring_base = Ring_ptr + tl.maximum(state_row, 0) * ring_slot_stride

    m_i = tl.full((Q_BLK,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((Q_BLK,), dtype=tl.float32)
    # Accumulate output in two [Q_BLK, 256] FP32 halves to keep register footprint lean & zero-spill
    o0 = tl.zeros((Q_BLK, 256), dtype=tl.float32)
    o1 = tl.zeros((Q_BLK, 256), dtype=tl.float32)

    d64 = tl.arange(0, 64)
    d256 = tl.arange(0, 256)
    kv_lane = tl.arange(0, KV_BLK)

    # 1. History ring loop over [kv_start, kv_end)
    for k0 in range(kv_start, kv_end, KV_BLK):
        k_idx = k0 + kv_lane
        k_mask = k_idx < kv_end
        k_ptrs = ring_base + k_idx[None, :] * 576
        scores = tl.zeros((Q_BLK, KV_BLK), dtype=tl.float32)
        for c in tl.static_range(9):  # 9 * 64 = 576
            c_off = c * 64 + d64
            q_tile = tl.load(q_base + c_off[None, :], mask=q_mask[:, None], other=0.0)
            k_tile = tl.load(k_ptrs + c_off[:, None], mask=k_mask[None, :], other=0.0, eviction_policy="evict_first")
            scores = tl.dot(q_tile, k_tile, acc=scores, out_dtype=tl.float32)
        scores = tl.where(k_mask[None, :], scores * scale, float("-inf"))
        m_blk = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        o0 = o0 * alpha[:, None]
        o1 = o1 * alpha[:, None]
        p_bf16 = p.to(tl.bfloat16)
        v_ptrs = ring_base + k_idx[:, None] * 576
        v0 = tl.load(v_ptrs + d256[None, :], mask=k_mask[:, None], other=0.0, eviction_policy="evict_first")
        v1 = tl.load(v_ptrs + 256 + d256[None, :], mask=k_mask[:, None], other=0.0, eviction_policy="evict_first")
        o0 = tl.dot(p_bf16, v0, acc=o0, out_dtype=tl.float32)
        o1 = tl.dot(p_bf16, v1, acc=o1, out_dtype=tl.float32)
        m_i = m_new

    # 2. Current draft block_kv [tok_base .. tok_base + BLOCK_TOK - 1] on split 0 (padded to 16 for tl.dot)
    if sp == 0:
        b16 = tl.arange(0, 16)
        b_mask = b16 < BLOCK_TOK
        b_ptrs = BlockKV_ptr + (tok_base + tl.minimum(b16, BLOCK_TOK - 1)[None, :]) * 576
        scores_b = tl.zeros((Q_BLK, 16), dtype=tl.float32)
        for c in tl.static_range(9):
            c_off = c * 64 + d64
            q_tile = tl.load(q_base + c_off[None, :], mask=q_mask[:, None], other=0.0)
            k_tile = tl.load(b_ptrs + c_off[:, None], mask=b_mask[None, :], other=0.0)
            scores_b = tl.dot(q_tile, k_tile, acc=scores_b, out_dtype=tl.float32)
        scores_b = tl.where(b_mask[None, :], scores_b * scale, float("-inf"))
        m_blk = tl.max(scores_b, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
        p_b = tl.exp(scores_b - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_b, axis=1)
        o0 = o0 * alpha[:, None]
        o1 = o1 * alpha[:, None]
        p_bf16 = p_b.to(tl.bfloat16)
        bv_ptrs = BlockKV_ptr + (tok_base + tl.minimum(b16, BLOCK_TOK - 1)[:, None]) * 576
        bv0 = tl.load(bv_ptrs + d256[None, :], mask=b_mask[:, None], other=0.0)
        bv1 = tl.load(bv_ptrs + 256 + d256[None, :], mask=b_mask[:, None], other=0.0)
        o0 = tl.dot(p_bf16, bv0, acc=o0, out_dtype=tl.float32)
        o1 = tl.dot(p_bf16, bv1, acc=o1, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
    tl.store(out_lse_base + q_offs, lse, mask=q_mask)
    tl.store(out_o_base + q_offs[:, None] * 512 + d256[None, :], o0 * inv_l[:, None], mask=q_mask[:, None])
    tl.store(out_o_base + q_offs[:, None] * 512 + 256 + d256[None, :], o1 * inv_l[:, None], mask=q_mask[:, None])


@triton.jit
def _dspark_block_mla_reduce_kernel(
    PartO_ptr,
    PartLSE_ptr,
    QueryStartLoc_ptr,
    Lengths_ptr,
    Out_ptr,
    H_LOCAL: tl.constexpr,
    Q_ROWS: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    """Exact FP32 log-sum-exp combine across ``SPLIT_KV`` partitions -> packed BF16 ``[M, H_LOCAL, 512]``."""
    idx = tl.program_id(0).to(tl.int64)
    req = idx // Q_ROWS
    q = idx - req * Q_ROWS

    req_len = tl.load(Lengths_ptr + req).to(tl.int64)
    if req_len <= 0:
        return
    tok_base = tl.load(QueryStartLoc_ptr + req).to(tl.int64)
    if tok_base + BLOCK_TOK > MAX_TOKENS:
        return

    sp_offs = tl.arange(0, SPLIT_KV)
    lses = tl.load(PartLSE_ptr + (req * SPLIT_KV + sp_offs) * Q_ROWS + q)
    max_lse = tl.max(lses, axis=0)
    valid_max = max_lse > -1e30
    safe_max = tl.where(valid_max, max_lse, 0.0)
    ws = tl.where(lses > -1e30, tl.exp(lses - safe_max), 0.0)
    w_sum = tl.sum(ws, axis=0)
    inv_w = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    norm_w = ws * inv_w

    d = tl.arange(0, 512)
    acc = tl.zeros((512,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_KV):
        w_s = tl.sum(tl.where(sp_offs == s, norm_w, 0.0), axis=0)
        if w_s > 0.0:
            acc += w_s * tl.load(PartO_ptr + (req * SPLIT_KV + s) * (Q_ROWS * 512) + q * 512 + d)
    tl.store(Out_ptr + (tok_base * H_LOCAL + q) * 512 + d, acc.to(tl.bfloat16))


@torch.library.custom_op("flare::ling33_dspark_block_mla", mutates_args=("part_o", "part_lse", "out"))
def _dspark_block_mla_op(
    q_flat: torch.Tensor,
    ring: torch.Tensor,
    block_kv: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    part_o: torch.Tensor,
    part_lse: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    h_local: int,
    block_tok: int,
    q_rows: int,
    split_kv: int,
) -> None:
    b = int(state_rows.shape[0])
    max_tokens = int(block_kv.shape[0])
    window = int(ring.shape[1])
    # Measured L2-cold SM120 winner: Q_BLK=16 for B<=2 (more CTAs), Q_BLK=32 for B>=4 (-15% to -22%, diff=0.000)
    q_blk = 16 if b <= 2 else 32
    kv_blk = 32
    with torch.cuda.device(q_flat.device):
        _dspark_block_mla_split_kv_kernel[(b, triton.cdiv(q_rows, q_blk), split_kv)](
            q_flat,
            ring,
            block_kv,
            state_rows,
            starts,
            query_start_loc,
            lengths,
            part_o,
            part_lse,
            ring.stride(0),
            float(scale),
            H_LOCAL=h_local,
            Q_ROWS=q_rows,
            BLOCK_TOK=block_tok,
            WINDOW=window,
            SPLIT_KV=split_kv,
            Q_BLK=q_blk,
            KV_BLK=kv_blk,
            MAX_SLOTS=ring.shape[0],
            MAX_TOKENS=max_tokens,
            num_warps=4,
            num_stages=1,
        )
        _dspark_block_mla_reduce_kernel[(b * q_rows,)](
            part_o,
            part_lse,
            query_start_loc,
            lengths,
            out,
            H_LOCAL=h_local,
            Q_ROWS=q_rows,
            BLOCK_TOK=block_tok,
            SPLIT_KV=split_kv,
            MAX_TOKENS=max_tokens,
            num_warps=4,
        )


@_dspark_block_mla_op.register_fake
def _dspark_block_mla_fake(
    q_flat, ring, block_kv, state_rows, starts, query_start_loc, lengths,
    part_o, part_lse, out, scale, h_local, block_tok, q_rows, split_kv,
):
    pass


def triton_dspark_block_mla(
    q_absorbed: torch.Tensor,   # [M, H_local, 576] or [B, BLOCK_TOK, H_local, 576] BF16
    ring: torch.Tensor,         # [state_rows, WINDOW, 576] BF16
    block_kv: torch.Tensor,     # [M, 576] or [B, BLOCK_TOK, 576] BF16
    state_rows: torch.Tensor,   # [B] int64
    starts: torch.Tensor,       # [B] int64
    *,
    query_start_loc: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
    block_tok: int | None = None,
    scale: float = QK_HEAD_DIM ** -0.5,
) -> torch.Tensor:
    """Zero-copy non-causal split-KV MLA over packed ``[ring[state_row, 0:min(start, W)] || block_kv[qsl:qsl+block]]``."""
    b = int(state_rows.shape[0])
    dev = q_absorbed.device
    if q_absorbed.ndim == 4:
        b_q, blk, h_local, d_all = q_absorbed.shape
        assert b_q == b and d_all == ABSORBED_HEAD_DIM
        tokens = b * blk
        q_packed = q_absorbed.contiguous().view(tokens, h_local, d_all)
        bkv_packed = block_kv.contiguous().view(tokens, d_all)
        return_4d = True
    else:
        tokens, h_local, d_all = q_absorbed.shape
        assert d_all == ABSORBED_HEAD_DIM
        blk = (tokens // b) if block_tok is None else int(block_tok)
        q_packed = q_absorbed.contiguous()
        bkv_packed = block_kv.contiguous()
        return_4d = False

    if query_start_loc is None:
        query_start_loc = torch.arange(0, (b + 1) * blk, blk, dtype=torch.int32, device=dev)
    if lengths is None:
        lengths = torch.full((b,), blk, dtype=torch.int32, device=dev)

    q_rows = blk * h_local
    split_kv = 16 if b <= 8 else (8 if b <= 16 else (4 if b <= 32 else 2))

    part_o = torch.empty((b, split_kv, q_rows, KV_LORA_RANK), dtype=torch.float32, device=dev)
    part_lse = torch.empty((b, split_kv, q_rows), dtype=torch.float32, device=dev)
    out = torch.zeros((tokens, h_local, KV_LORA_RANK), dtype=torch.bfloat16, device=dev)

    _dspark_block_mla_op(
        q_packed, ring, bkv_packed, state_rows, starts, query_start_loc, lengths,
        part_o, part_lse, out,
        float(scale), int(h_local), int(blk), int(q_rows), int(split_kv),
    )
    return out.view(b, blk, h_local, KV_LORA_RANK) if return_4d else out


@torch.library.custom_op("flare::ling33_dspark_context_kv_ring", mutates_args=("r0", "r1", "r2"))
def _dspark_context_kv_ring_op(
    kv_all: torch.Tensor,
    kv_a_layernorms: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_1d: torch.Tensor,
    reqs: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    state_rows: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    eps: float,
    window: int,
    use_filter: bool,
) -> None:
    eff_tokens = int(kv_all.shape[0])
    with torch.cuda.device(kv_all.device):
        _dspark_context_kv_norm_rope_ring_kernel[(eff_tokens, 3)](
            kv_all,
            kv_a_layernorms,
            cos,
            sin,
            pos_1d,
            reqs,
            starts,
            counts,
            state_rows,
            r0,
            r1,
            r2,
            kv_all.stride(0),
            cos.stride(0),
            r0.stride(0),
            r1.stride(0),
            r2.stride(0),
            float(eps),
            WINDOW=int(window),
            MAX_SLOTS=int(r0.shape[0]),
            USE_FILTER=bool(use_filter),
            num_warps=4,
        )


@_dspark_context_kv_ring_op.register_fake
def _dspark_context_kv_ring_fake(
    kv_all, kv_a_layernorms, cos, sin, pos_1d, reqs, starts, counts, state_rows, r0, r1, r2, eps, window, use_filter
):
    pass


@torch.library.custom_op("flare::ling33_dspark_layer_qkv_norm_rope", mutates_args=("q_lora", "block_kv"))
def _dspark_layer_qkv_norm_rope_op(
    fused: torch.Tensor,
    q_a_ln: torch.Tensor,
    kv_a_ln: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_lora: torch.Tensor,
    block_kv: torch.Tensor,
    eps: float,
) -> None:
    tokens = int(fused.shape[0])
    with torch.cuda.device(fused.device):
        _dspark_layer_qkv_norm_rope_kernel[(tokens,)](
            fused,
            q_a_ln,
            kv_a_ln,
            cos,
            sin,
            q_lora,
            block_kv,
            fused.stride(0),
            cos.stride(0),
            float(eps),
            Q_RANK=Q_LORA_RANK,
            num_warps=4,
        )


@_dspark_layer_qkv_norm_rope_op.register_fake
def _dspark_layer_qkv_norm_rope_fake(fused, q_a_ln, kv_a_ln, cos, sin, q_lora, block_kv, eps):
    pass


class DraftScratch:
    """Minimal scratch handle expected by Helios ``SpeculativePreparation``."""

    def __init__(self, tokens: int, samples: int, local_vocab: int, device: torch.device):
        self.tokens = int(tokens)
        self.samples = int(samples)
        self.local_vocab = int(local_vocab)
        self.device = device
        self.local_logits = torch.empty((samples, local_vocab), dtype=torch.bfloat16, device=device)

    @classmethod
    def allocate(cls, tokens: int, samples: int, world: int, device: torch.device, *, vocab_size: int = 157_184, **_):
        return cls(tokens, samples, vocab_size // world, device)

    def rows(self, tokens: int, samples: int) -> DraftScratch:
        return DraftScratch(tokens, samples, self.local_vocab, self.device)


class PreparedLing33DraftContext:
    """Project 3-tap target residuals ``[M, 12288]`` -> MXFP8 ``target_proj`` -> ``target_norm``
    -> MXFP8 ``context_kv`` -> fused 3L ``kv_a_layernorm + MRoPE + SWA-2048 ring write``."""

    def __init__(
        self,
        weights,
        auxiliary: torch.Tensor,
        metadata,
        pool,
        *,
        session,
        name: str,
        workspace,
        compact_prefill: bool = True,
    ) -> None:
        from hyperflare_recipes.components.linear import prepare_projection
        from ignition.preparation.persistent import active_core_storage, persistent_copy
        from ignition.preparation.tuning import register_finalizer

        self.weights = weights
        self.draft_w = weights.draft
        self.pool = pool
        self.cfg = weights.config
        self.dcfg = weights.config.draft
        self.eps = float(self.dcfg.rms_norm_eps)
        self.window = int(self.dcfg.swa_window_size)
        tokens = int(auxiliary.shape[0])
        device = auxiliary.device
        self.device = device
        self.tokens = tokens
        self.compact = bool(compact_prefill and metadata.starts.numel() == 1 and tokens > self.window)
        self.eff_tokens = self.window if self.compact else tokens
        self.rings = tuple(pool.draft_swa(i) for i in range(self.dcfg.num_hidden_layers))

        inv_freq = compute_bailing_inv_freq(
            rotary_dim=self.cfg.qk_rope_head_dim,
            rope_theta=self.dcfg.rope_theta,
            device=device,
        )
        axis_map = build_mrope_axis_map(mrope_section=self.cfg.mrope_section, device=device)
        if active_core_storage() is not None and device.type == "cuda":
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            inv_freq = persistent_copy(inv_freq)
            axis_map = persistent_copy(axis_map)
            record_numeric_tensor(inv_freq)
            record_numeric_tensor(axis_map)
        self.inv_freq = inv_freq
        self.axis_map = axis_map

        aux_decl = torch.zeros((self.eff_tokens, 3 * HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        proj_decl = torch.zeros((self.eff_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        kv_decl = torch.zeros(
            (self.eff_tokens, self.dcfg.num_hidden_layers * ABSORBED_HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        self.target_proj = prepare_projection(
            aux_decl,
            self.draft_w.target_proj,
            proj_decl,
            session=session,
            name=f"{name}.target_proj",
            workspace=workspace,
        ).functional(session=session)
        self.context_kv = prepare_projection(
            proj_decl,
            self.draft_w.context_kv,
            kv_decl,
            session=session,
            name=f"{name}.context_kv",
            workspace=workspace,
        ).functional(session=session)
        self._overlap_task = None
        if (
            not self.compact
            and workspace is not None
            and getattr(workspace, "overlap", False)
            and device.type == "cuda"
        ):
            from hyperflare_recipes.components import side_streams

            _tp = self.target_proj
            _tn = self.draft_w.target_norm
            _ckv = self.context_kv
            _eps = self.eps

            def _run_context_side(inputs, outputs, tp=_tp, tn=_tn, ckv=_ckv, eps=_eps):
                aux_in = inputs[0]
                tp_out, tp_ws, h_norm, kv_out, kv_ws = outputs[:5]
                n_tp_b = 3 if getattr(tp, "allocates_bases", False) else 0
                tp_bases = tuple(outputs[5 : 5 + n_tp_b]) if n_tp_b else None
                n_kv_b = 3 if getattr(ckv, "allocates_bases", False) else 0
                kv_bases = tuple(outputs[5 + n_tp_b : 5 + n_tp_b + n_kv_b]) if n_kv_b else None
                tp.run_into(aux_in, tp_out, tp_ws, encoded_bases=tp_bases)
                triton_rms_norm(tp_out, tn, eps=eps, out=h_norm)
                ckv.run_into(h_norm, kv_out, kv_ws, encoded_bases=kv_bases)

            self._overlap_task = side_streams.register(_run_context_side, "ling33-aux", device)
        register_finalizer(session, lambda: None)

    def can_overlap_with(self, *other_runtimes) -> bool:
        del other_runtimes
        return self._overlap_task is not None

    def start_prepare(self, auxiliary: torch.Tensor, metadata, *, anchors=()):
        """Launch rank-local ``target_proj -> target_norm -> context_kv`` on ``ling33-aux``
        concurrently with VP sampling + verification + ``decoder.commit``!"""
        del metadata
        dev = auxiliary.device
        tp_alloc = self.target_proj.allocate(dev)
        if isinstance(tp_alloc, tuple):
            tp_out, tp_ws, tp_bases = tp_alloc
        else:
            tp_out, tp_ws, tp_bases = tp_alloc, torch.empty((1,), dtype=torch.uint8, device=dev), None
        h_norm = torch.empty_like(tp_out)
        kv_alloc = self.context_kv.allocate(dev)
        if isinstance(kv_alloc, tuple):
            kv_out, kv_ws, kv_bases = kv_alloc
        else:
            kv_out, kv_ws, kv_bases = kv_alloc, torch.empty((1,), dtype=torch.uint8, device=dev), None
        outputs = [tp_out, tp_ws, h_norm, kv_out, kv_ws, *list(tp_bases or ()), *list(kv_bases or ())]
        anchor = anchors[0] if anchors else auxiliary
        self._overlap_task.launch(anchor, [auxiliary], outputs)
        return (auxiliary, outputs, kv_out)

    def commit_prepared(self, pending, counts: torch.Tensor, metadata) -> None:
        """Join ``ling33-aux`` and write accepted draft KV rows into the 3L SWA-2048 rings."""
        auxiliary, outputs, kv_all = pending
        self._overlap_task.join(counts, [auxiliary], outputs)
        pos_in = metadata.positions
        pos_1d = pos_in[0] if pos_in.ndim == 2 else pos_in
        reqs = metadata.requests.to(torch.int64)
        cos, sin = compute_bailing_mrope_cos_sin(pos_in, self.inv_freq, self.axis_map, dtype=torch.bfloat16)
        r0, r1, r2 = self.rings
        _dspark_context_kv_ring_op(
            kv_all,
            self.draft_w.kv_a_layernorms,
            cos,
            sin,
            pos_1d,
            reqs,
            metadata.starts,
            counts,
            metadata.state_rows,
            r0,
            r1,
            r2,
            float(self.eps),
            int(self.window),
            True,
        )

    def release_outputs(self) -> None:
        pass

    def functional(self):
        return self

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata) -> None:
        pos_in = metadata.positions
        if self.compact:
            # Prefill chunk > 2048 tokens: retain ONLY the last min(lengths[0], 2048) live rows!
            dev = auxiliary.device
            offsets = torch.arange(self.eff_tokens, dtype=torch.int64, device=dev)
            cnt0 = counts[0].to(torch.int64)
            kept = cnt0.clamp(max=self.eff_tokens)
            idx = (metadata.query_start_loc[0].to(torch.int64) + cnt0 - kept + offsets).clamp(
                0, auxiliary.shape[0] - 1
            )
            live = offsets < kept
            aux_in = auxiliary.index_select(0, idx)
            if pos_in.ndim == 2:
                pos_sel = pos_in.index_select(1, idx)
                pos_1d = torch.where(live, pos_sel[0], -1)
                pos_mrope = pos_sel
            else:
                pos_1d = torch.where(live, pos_in.index_select(0, idx), -1)
                pos_mrope = pos_1d
            reqs = torch.zeros((self.eff_tokens,), dtype=torch.int64, device=dev)
            use_filter = False
        else:
            aux_in = auxiliary
            pos_mrope = pos_in
            pos_1d = pos_in[0] if pos_in.ndim == 2 else pos_in
            reqs = metadata.requests.to(torch.int64)
            use_filter = True

        h_proj = self.target_proj(aux_in)
        h_norm = triton_rms_norm(h_proj, self.draft_w.target_norm, eps=self.eps)
        kv_all = self.context_kv(h_norm)
        cos, sin = compute_bailing_mrope_cos_sin(pos_mrope, self.inv_freq, self.axis_map, dtype=torch.bfloat16)

        r0, r1, r2 = self.rings
        _dspark_context_kv_ring_op(
            kv_all,
            self.draft_w.kv_a_layernorms,
            cos,
            sin,
            pos_1d,
            reqs,
            metadata.starts,
            counts,
            metadata.state_rows,
            r0,
            r1,
            r2,
            float(self.eps),
            int(self.window),
            bool(use_filter),
        )


class _PreparedDraftLayer:
    """One prepared 8-bit DSpark MLA + 128E K=4 MoE draft layer."""

    def __init__(
        self,
        lw,
        ring: torch.Tensor,
        source: torch.Tensor,
        next_norm_w: torch.Tensor,
        *,
        batch: int,
        block_size: int,
        ar_runtime,
        coordinator,
        session,
        workspace,
        buffers: dict,
        name: str,
        eps: float = RMS_NORM_EPS,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        from hyperflare_recipes.components.collectives import PreparedAllReduce
        from hyperflare_recipes.components.head_gate import PreparedHeadGate
        from hyperflare_recipes.components.linear import (
            BatchedUnquantizedProjection,
            UnquantizedProjection,
            prepare_projection,
        )
        from hyperflare_recipes.components.moe import PreparedRoutedExperts
        from ignition.preparation.tuning import register_finalizer

        self.lw = lw
        self.ring = ring
        self.post_norm_w = lw.post_attention_layernorm
        self.next_norm_w = next_norm_w
        self.eps = float(eps)
        self.batch = int(batch)
        self.block_size = int(block_size)
        tokens, hidden = source.shape
        heads = int(lw.attention["w_kc"].shape[0])
        self.tokens, self.hidden, self.heads = tokens, hidden, heads
        device = source.device
        self._use_side_shared = bool(
            workspace is not None and getattr(workspace, "overlap", False) and device.type == "cuda"
        )
        self._shared_task = None

        def _buf(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
            key = (role, shape, dtype)
            t = buffers.get(key)
            if t is None:
                t = torch.zeros(shape, dtype=dtype, device=device)
                buffers[key] = t
            return t

        attn = lw.attention
        fused_w = attn["qkv_a_g"]
        fused_dim = int(fused_w.shape[0])
        fused_buf = _buf("dspark.fused_in", (tokens, fused_dim))
        q_lora_buf = _buf("dspark.q_lora", (tokens, Q_LORA_RANK))
        q_states_buf = _buf("dspark.q_states", (tokens, heads, QK_HEAD_DIM))
        absorbed_buf = _buf("dspark.absorbed", (tokens, heads, ABSORBED_HEAD_DIM))
        attended_buf = _buf("dspark.attended", (tokens, heads, KV_LORA_RANK))
        expanded_buf = _buf("dspark.expanded", (tokens, heads, V_HEAD_DIM))
        out_buf = _buf("dspark.hidden_out", (tokens, hidden))

        self.qkv_proj = UnquantizedProjection(
            source, fused_w, fused_buf, session=session, name=f"{name}.qkv_a_g"
        ).functional(session=session)
        self.q_b_proj = UnquantizedProjection(
            q_lora_buf, attn["q_b_proj"], q_states_buf.view(tokens, -1), session=session, name=f"{name}.q_b_proj"
        ).functional(session=session)
        self.absorb = BatchedUnquantizedProjection(
            q_states_buf[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            attn["w_kc"],
            absorbed_buf[:, :, :KV_LORA_RANK].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb",
        ).functional(session=session)
        self.expand = BatchedUnquantizedProjection(
            attended_buf.transpose(0, 1),
            attn["w_vc"],
            expanded_buf.transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.expand",
        ).functional(session=session)
        gate_slice = fused_buf[:, Q_LORA_RANK + ABSORBED_HEAD_DIM : Q_LORA_RANK + ABSORBED_HEAD_DIM + heads]
        self.head_gate = PreparedHeadGate(expanded_buf, gate_slice, session=session, name=f"{name}.head_gate").functional(
            session=session
        )

        self.use_dense_w8a16 = tokens <= _W8A16_GEMV_MAX_TOKENS and _extract_mxfp8_raw_parts(attn["dense"]) is not None
        self._dense_raw = _extract_mxfp8_raw_parts(attn["dense"]) if self.use_dense_w8a16 else None
        self.dense_proj = (
            None
            if self.use_dense_w8a16
            else prepare_projection(
                expanded_buf.view(tokens, heads * V_HEAD_DIM),
                attn["dense"],
                out_buf,
                session=session,
                name=f"{name}.dense",
                workspace=workspace,
            ).functional(session=session)
        )

        use_live = ar_runtime is not None and num_valid_tokens is not None
        self.attn_ar = (
            PreparedAllReduce(
                out_buf,
                out_buf,
                runtime=ar_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.attn_ar",
                has_live_rows=use_live,
            ).functional(session=session)
            if ar_runtime is not None
            else None
        )

        # 128E K=4 MoE (W8A16 Triton for M<=48 -> 2.33x faster at M=5!, b12x W8A8 for M>48)
        mlp = lw.mlp
        self.router_w = mlp.router
        self.expert_bias = mlp.expert_bias
        self.use_small_m = (
            tokens <= SMALL_M_MXFP8_MAX_TOKENS
            and int(getattr(mlp.experts, "intermediate_size", 0)) in (160, 640, 1280)
        )
        logits_buf = _buf("dspark.router_logits", (tokens, 128))
        self.router_proj = UnquantizedProjection(
            source, mlp.router, logits_buf, session=session, name=f"{name}.router"
        ).functional(session=session)

        sh_gu_w = mlp.shared.gate
        sh_two_i = int(sh_gu_w.shape[0])
        sh_gu_buf = _buf("dspark.sh_gu", (tokens, sh_two_i))
        sh_mid_buf = _buf("dspark.sh_mid", (tokens, sh_two_i // 2))
        sh_out_buf = _buf("dspark.sh_out", (tokens, hidden))
        self.sh_mid_dim = sh_two_i // 2
        self.sh_gu_proj = UnquantizedProjection(
            source, sh_gu_w, sh_gu_buf, session=session, name=f"{name}.shared.gate_up"
        ).functional(session=session)
        self.sh_dn_proj = UnquantizedProjection(
            sh_mid_buf, mlp.shared.down, sh_out_buf, session=session, name=f"{name}.shared.down"
        ).functional(session=session)
        if self._use_side_shared:
            from hyperflare_recipes.components import side_streams

            _gu, _dn = self.sh_gu_proj, self.sh_dn_proj

            def _run_dspark_shared(inputs, outputs, gu=_gu, dn=_dn):
                gu.run_into(inputs[0], outputs[0])
                triton_bailing_swiglu(outputs[0], out=outputs[1])
                dn.run_into(outputs[1], outputs[2])

            self._shared_task = side_streams.register(_run_dspark_shared, "ling33-aux", device)

        if self.use_small_m:
            self.small_m_experts = PreparedSmallMMXFP8Experts(mlp.experts, max_tokens=tokens, swiglu_limit=None)
            self.routed_experts = None
            can_split_shared = ar_runtime is not None
        else:
            ids_buf = _buf("dspark.moe_ids", (tokens, 4), torch.int32)
            w_buf = _buf("dspark.moe_w", (tokens, 4), torch.float32)
            self.small_m_experts = None
            self.routed_experts = PreparedRoutedExperts(
                source,
                mlp.experts,
                ids_buf,
                w_buf,
                out_buf,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
            ).functional(session=session)
            can_split_shared = ar_runtime is not None

        self.can_split_shared = can_split_shared
        self.mlp_ar = (
            PreparedAllReduce(
                out_buf,
                out_buf,
                runtime=ar_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.mlp_ar",
                has_addend=can_split_shared,
                has_live_rows=use_live,
            ).functional(session=session)
            if ar_runtime is not None
            else None
        )
        self.attn_tp8_resnorm = None
        self.mlp_tp8_resnorm = None
        if (
            ar_runtime is not None
            and 1 <= tokens <= 96
            and getattr(ar_runtime, "world_size", 0) == 8
            and type(ar_runtime).__module__ != "ignition.components.roce"
        ):
            from .cute_kernels import PreparedTP8RoResNorm4096

            self.attn_tp8_resnorm = PreparedTP8RoResNorm4096(
                ar_runtime, tokens, session=session, has_addend=False, has_live_rows=use_live
            )
            self.mlp_tp8_resnorm = PreparedTP8RoResNorm4096(
                ar_runtime, tokens, session=session, has_addend=can_split_shared, has_live_rows=use_live
            )
        register_finalizer(session, lambda: None)

    def release_outputs(self) -> None:
        pass

    def __call__(
        self,
        normed_in: torch.Tensor,
        residual: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state_rows: torch.Tensor,
        starts: torch.Tensor,
        query_start_loc: torch.Tensor,
        lengths: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens, h = self.tokens, self.heads
        b, blk = self.batch, self.block_size
        dev = normed_in.device

        # 1. MLA Attention (non-causal over packed [SWA-2048 ring || block_kv])
        fused = self.qkv_proj(normed_in)
        gate_slice = fused[:, Q_LORA_RANK + ABSORBED_HEAD_DIM : Q_LORA_RANK + ABSORBED_HEAD_DIM + h]
        q_lora = torch.empty((tokens, Q_LORA_RANK), dtype=torch.bfloat16, device=dev)
        block_kv = torch.empty((tokens, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=dev)
        _dspark_layer_qkv_norm_rope_op(
            fused,
            self.lw.attention["q_a_layernorm"],
            self.lw.attention["kv_a_layernorm"],
            cos,
            sin,
            q_lora,
            block_kv,
            float(self.eps),
        )
        q_states = self.q_b_proj(q_lora).view(tokens, h, QK_HEAD_DIM)
        absorbed = torch.empty((tokens, h, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.absorb(
            q_states[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
        )
        triton_csa_rotate_q_into_absorbed(q_states, absorbed, cos, sin)

        attended = triton_dspark_block_mla(
            absorbed,
            self.ring,
            block_kv,
            state_rows,
            starts,
            query_start_loc=query_start_loc,
            lengths=lengths,
            block_tok=blk,
        )

        expanded = torch.empty((tokens, h, V_HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.expand(attended.transpose(0, 1), expanded.transpose(0, 1))
        self.head_gate(expanded, gate_slice)
        flat_exp = expanded.reshape(tokens, h * V_HEAD_DIM)
        if self.use_dense_w8a16:
            w_fp8, w_sf = self._dense_raw
            attn_partial = run_w8a16_mxfp8_gemv(flat_exp, w_fp8, w_sf)
        else:
            attn_partial = self.dense_proj(flat_exp)

        if self.attn_tp8_resnorm is not None and self.attn_tp8_resnorm.active:
            live = num_valid_tokens if self.attn_tp8_resnorm.has_live_rows else None
            mlp_in = self.attn_tp8_resnorm(
                attn_partial, residual, self.post_norm_w, eps=self.eps, live_rows=live
            )
        else:
            if self.attn_ar is not None:
                live = num_valid_tokens if self.attn_ar.dynamic_live_rows else None
                attn_full = self.attn_ar(attn_partial, live_rows=live)
            else:
                attn_full = attn_partial
            mlp_in, _ = triton_residual_add_rms_norm(attn_full, residual, self.post_norm_w, eps=self.eps)

        # 2. 128E K=4 MoE + overlapped narrow BF16 shared expert
        shared_task = self._shared_task if mlp_in.is_cuda else None
        if shared_task is not None:
            sh_gu_buf = self.sh_gu_proj.allocate(dev)
            sh_mid_buf = torch.empty((mlp_in.shape[0], self.sh_mid_dim), dtype=mlp_in.dtype, device=dev)
            shared_out = self.sh_dn_proj.allocate(dev)
            shared_task.launch(mlp_in, [mlp_in], [sh_gu_buf, sh_mid_buf, shared_out])
        logits = self.router_proj(mlp_in)
        ids, route_w = triton_bailing_route_topk4_128_from_logits(
            logits, self.expert_bias, num_valid_tokens=num_valid_tokens
        )
        if self.use_small_m:
            if shared_task is not None and self.can_split_shared:
                routed_out = self.small_m_experts(
                    mlp_in, ids, route_w, num_valid_tokens=num_valid_tokens
                )
                shared_task.join(routed_out, [mlp_in], [sh_gu_buf, sh_mid_buf, shared_out])
                shared_addend = shared_out
            else:
                if shared_task is not None:
                    shared_task.join(ids, [mlp_in], [sh_gu_buf, sh_mid_buf, shared_out])
                else:
                    sh_mid = triton_bailing_swiglu(self.sh_gu_proj(mlp_in))
                    shared_out = self.sh_dn_proj(sh_mid)
                if self.can_split_shared:
                    routed_out = self.small_m_experts(
                        mlp_in, ids, route_w, num_valid_tokens=num_valid_tokens
                    )
                    shared_addend = shared_out
                else:
                    routed_out = self.small_m_experts(
                        mlp_in, ids, route_w, shared_out=shared_out, num_valid_tokens=num_valid_tokens
                    )
                    shared_addend = None
        else:
            routed_out = self.routed_experts(mlp_in, ids, route_w)
            if shared_task is not None:
                shared_task.join(routed_out, [mlp_in], [sh_gu_buf, sh_mid_buf, shared_out])
            else:
                sh_mid = triton_bailing_swiglu(self.sh_gu_proj(mlp_in))
                shared_out = self.sh_dn_proj(sh_mid)
            shared_addend = shared_out if self.can_split_shared else None
            if shared_addend is None:
                routed_out = routed_out + shared_out

        if self.mlp_tp8_resnorm is not None and self.mlp_tp8_resnorm.active:
            live = num_valid_tokens if self.mlp_tp8_resnorm.has_live_rows else None
            if shared_addend is not None and self.mlp_tp8_resnorm.has_addend:
                next_normed = self.mlp_tp8_resnorm(
                    routed_out, residual, self.next_norm_w, eps=self.eps, addend=shared_addend, live_rows=live
                )
            else:
                if shared_addend is not None:
                    routed_out = routed_out + shared_addend
                next_normed = self.mlp_tp8_resnorm(
                    routed_out, residual, self.next_norm_w, eps=self.eps, live_rows=live
                )
        else:
            if self.mlp_ar is not None:
                live = num_valid_tokens if self.mlp_ar.dynamic_live_rows else None
                if shared_addend is not None and self.mlp_ar.fused_addend:
                    mlp_full = self.mlp_ar(routed_out, addend=shared_addend, live_rows=live)
                else:
                    if shared_addend is not None:
                        routed_out = routed_out + shared_addend
                    mlp_full = self.mlp_ar(routed_out, live_rows=live)
            else:
                mlp_full = routed_out if shared_addend is None else (routed_out + shared_addend)
            next_normed, _ = triton_residual_add_rms_norm(mlp_full, residual, self.next_norm_w, eps=self.eps)
        return next_normed


class PreparedLing33Draft:
    """Complete 3-layer 8-bit MXFP8 DSpark MLA drafter compatible with ``PreparedParallelDraftRound``."""

    def __init__(
        self,
        weights,
        scratch,
        metadata,
        pool,
        *,
        session,
        name: str,
        workspace,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        vocabulary_parallel: bool = True,
        logit_slice: tuple[int, int] | None = None,
        backbone: PreparedLing33Draft | None = None,
    ) -> None:
        from hyperflare_recipes.components.bf12_csr import BF12CSRProjection, is_bf12_csr_weight
        from hyperflare_recipes.components.host_embedding import HostRowGather
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
        from ignition.preparation.persistent import active_core_storage, persistent_copy
        from ignition.preparation.tuning import register_finalizer

        self.weights = weights
        self.draft_w = weights.draft
        self.cfg = weights.config
        self.dcfg = weights.config.draft
        self.eps = float(self.dcfg.rms_norm_eps)
        self.device = weights.norm.device
        self.tokens = int(metadata.token_ids.numel())
        self.batch = int(metadata.starts.numel())
        self.block_size = self.tokens // self.batch
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.logit_slice = logit_slice
        self.logit_pre_sliced = logit_slice is not None
        self.head_hidden_pre_sliced = logit_slice is not None
        self.selector = None
        self.recurrent = None

        if logit_slice is not None:
            start_col, end_col = int(logit_slice[0]), int(logit_slice[1])
            self._slice_cols = (start_col, end_col)
            out_cols = end_col - start_col
        else:
            self._slice_cols = None
            out_cols = self.block_size
        self.out_cols = out_cols
        self.head_hidden_shape = (self.batch, out_cols, HIDDEN_SIZE)

        if backbone is not None:
            self._host_gather = backbone._host_gather
            self.inv_freq = backbone.inv_freq
            self.axis_map = backbone.axis_map
            self.layers = backbone.layers
        else:
            self._host_gather = (
                HostRowGather(weights.embedding, rows=self.tokens, noise_token=self.dcfg.mask_token_id)
                if (weights.host_embedding_owner is not None and self.device.type == "cuda")
                else None
            )
            inv_freq = compute_bailing_inv_freq(
                rotary_dim=self.cfg.qk_rope_head_dim,
                rope_theta=self.dcfg.rope_theta,
                device=self.device,
            )
            axis_map = build_mrope_axis_map(mrope_section=self.cfg.mrope_section, device=self.device)
            if active_core_storage() is not None and self.device.type == "cuda":
                from ignition.preparation.tensor_metadata import record_numeric_tensor

                inv_freq = persistent_copy(inv_freq)
                axis_map = persistent_copy(axis_map)
                record_numeric_tensor(inv_freq)
                record_numeric_tensor(axis_map)
            self.inv_freq = inv_freq
            self.axis_map = axis_map

            buffers: dict = {}
            norm_decl = torch.zeros((self.tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device)
            layers_list = []
            d_layers = self.draft_w.layers
            for i, lw in enumerate(d_layers):
                next_norm = d_layers[i + 1].input_layernorm if i + 1 < len(d_layers) else self.draft_w.final_layernorm
                layers_list.append(
                    _PreparedDraftLayer(
                        lw,
                        pool.draft_swa(i),
                        norm_decl,
                        next_norm,
                        batch=self.batch,
                        block_size=self.block_size,
                        ar_runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        workspace=workspace,
                        buffers=buffers,
                        name=f"{name}.layer{i}",
                        eps=self.eps,
                        num_valid_tokens=metadata.live_counts[0:1],
                    )
                )
            self.layers = tuple(layers_list)

        # Shared target LM head (BF12-CSR or BF16) on out_rows = batch * out_cols!
        out_rows = self.batch * self.out_cols
        lm_w = weights.lm_head
        v_local = int(lm_w.shape[0]) if isinstance(lm_w, torch.Tensor) else int(lm_w.out_features)
        self.v_local = v_local
        self.local_logit_shape = (out_rows, v_local)
        self.local_logit_dtype = torch.bfloat16
        self.logit_shape = (out_rows, self.cfg.vocab_size)
        self.logit_dtype = torch.bfloat16
        head_in = torch.zeros((out_rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device)
        local_decl = torch.zeros((out_rows, v_local), dtype=torch.bfloat16, device=self.device)
        if self.vocabulary_parallel:
            if is_bf12_csr_weight(lm_w):
                self.head = BF12CSRProjection(head_in, lm_w, local_decl, session=session, name=f"{name}.head").functional(
                    session=session
                )
            else:
                self.head = UnquantizedProjection(head_in, lm_w, local_decl, session=session, name=f"{name}.head").functional(
                    session=session
                )
        else:
            full_decl = torch.zeros((out_rows, self.cfg.vocab_size), dtype=torch.bfloat16, device=self.device)
            self.head = PreparedVocabularyProjection(
                head_in,
                lm_w,
                local_decl,
                full_decl,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.head",
                activation_mode="a16",
                workspace=workspace,
            ).functional(session=session)
        register_finalizer(session, lambda: None)

    def release_outputs(self) -> None:
        pass

    def _embed(self, token_ids: torch.Tensor, num_valid_tokens: torch.Tensor | None) -> torch.Tensor:
        if self._host_gather is not None:
            return self._host_gather(token_ids, num_valid_tokens)
        if self.weights.host_embedding_owner is not None:
            return self.weights.embedding.index_select(0, token_ids.to("cpu")).to(self.device)
        return self.weights.embedding.index_select(0, token_ids)

    def __call__(self, metadata):
        num_valid = metadata.live_counts[0:1]
        residual = self._embed(metadata.token_ids, num_valid)
        cos, sin = compute_bailing_mrope_cos_sin(
            metadata.positions, self.inv_freq, self.axis_map, dtype=torch.bfloat16
        )
        normed = triton_rms_norm(residual, self.draft_w.layers[0].input_layernorm, eps=self.eps)
        for layer in self.layers:
            normed = layer(
                normed,
                residual,
                cos=cos,
                sin=sin,
                state_rows=metadata.state_rows,
                starts=metadata.starts,
                query_start_loc=metadata.query_start_loc,
                lengths=metadata.lengths,
                num_valid_tokens=num_valid,
            )
        # Unpack compacted active rows back to [batch, out_cols, HIDDEN_SIZE] via sample_indices
        # and zero-mask inactive/finished rows (lengths == 0) so uninitialized tail padding never leaks!
        # confidence_head_pre_norm=True -> use pre-final_layernorm residual for head_hidden!
        sample_idx = metadata.sample_indices.view(self.batch, self.block_size)
        if self._slice_cols is not None:
            s0, s1 = self._slice_cols
            sample_idx = sample_idx[:, s0:s1]
        flat_idx = sample_idx.reshape(-1)
        live_row = (metadata.lengths > 0).view(self.batch, 1, 1)
        zero_val = residual.new_zeros(())
        pre_norm_sel = torch.where(
            live_row,
            residual.index_select(0, flat_idx).view(self.batch, self.out_cols, HIDDEN_SIZE),
            zero_val,
        )
        normed_sel = torch.where(
            live_row,
            normed.index_select(0, flat_idx).view(self.batch, self.out_cols, HIDDEN_SIZE),
            zero_val,
        )
        logits = self.head(normed_sel.reshape(self.batch * self.out_cols, HIDDEN_SIZE))
        return logits, None, {"head_hidden": pre_norm_sel}


@dataclass(frozen=True)
class _Ling33DecodePolicy:
    fuse_decode_prologue: bool = True
    deferred_vocab_norm: bool = True
    vocab_fused_summary: bool = True
    logprob_single_exchange: bool = True


@dataclass(frozen=True)
class _Ling33SpeculationPolicy:
    decode: _Ling33DecodePolicy = _Ling33DecodePolicy()
    deferred_vocab_norm: bool = True


LING33_SPECULATION_POLICY = _Ling33SpeculationPolicy()


__all__ = [
    "DraftScratch",
    "LING33_SPECULATION_POLICY",
    "PreparedLing33Draft",
    "PreparedLing33DraftContext",
    "triton_dspark_block_mla",
]
