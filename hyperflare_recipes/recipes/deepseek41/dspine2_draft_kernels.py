# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM121 Triton kernels for the native DSpine2 draft model."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _draft_q_norm_rope_kernel(
    Q, ANGLES, OUT, ROW_STRIDE, HEAD_STRIDE,
    HEADS: tl.constexpr, EPS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, 512)
    src = Q + tok * ROW_STRIDE + head * HEAD_STRIDE
    dst = OUT + tok * ROW_STRIDE + head * HEAD_STRIDE
    x = tl.load(src + offs).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + EPS)
    scale = inv.to(tl.bfloat16).to(tl.float32)
    qn = (x * scale).to(tl.bfloat16).to(tl.float32)
    xe, xo = tl.split(tl.reshape(qn, [256, 2]))
    idx = tl.arange(0, 256)
    is_rope = idx >= 224
    pair = tl.maximum(idx - 224, 0)
    base = ANGLES + tok * 64
    cos = tl.load(base + pair, mask=is_rope, other=1.0).to(tl.float32)
    sin = tl.load(base + 32 + pair, mask=is_rope, other=0.0).to(tl.float32)
    ye = tl.where(is_rope, xe * cos - xo * sin, xe)
    yo = tl.where(is_rope, xe * sin + xo * cos, xo)
    out = tl.reshape(tl.join(ye, yo), [512])
    tl.store(dst + offs, out.to(tl.bfloat16))


@triton.jit
def _draft_kv_norm_rope_fp8_kernel(
    KV, NORM_W, ANGLES, OUT, KV_STRIDE: tl.constexpr, EPS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 512)
    x = tl.load(KV + tok * KV_STRIDE + offs).to(tl.float32)
    w = tl.load(NORM_W + offs).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + EPS)
    normed = (w * (x * inv)).to(tl.bfloat16).to(tl.float32)
    xe, xo = tl.split(tl.reshape(normed, [256, 2]))
    idx = tl.arange(0, 256)
    is_rope = idx >= 224
    pair = tl.maximum(idx - 224, 0)
    base = ANGLES + tok * 64
    cos = tl.load(base + pair, mask=is_rope, other=1.0).to(tl.float32)
    sin = tl.load(base + 32 + pair, mask=is_rope, other=0.0).to(tl.float32)
    ye = tl.where(is_rope, xe * cos - xo * sin, xe)
    yo = tl.where(is_rope, xe * sin + xo * cos, xo)
    k = tl.reshape(tl.join(ye, yo), [512]).to(tl.bfloat16).to(tl.float32)
    kg = tl.reshape(k, [16, 32])
    amax = tl.max(tl.abs(kg), axis=1)
    raw_scale = tl.maximum(amax, 1e-4) * (1.0 / 448.0)
    bits = raw_scale.to(tl.uint32, bitcast=True)
    scale_bits = (bits & 0x7F800000) + tl.where((bits & 0x007FFFFF) != 0, 0x00800000, 0)
    scale = scale_bits.to(tl.float32, bitcast=True)
    q = tl.clamp(kg * (1.0 / scale[:, None]), -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
    out = (q * scale[:, None]).to(tl.bfloat16)
    tl.store(OUT + tok * 512 + offs, tl.reshape(out, [512]))


@triton.jit
def _dspine2_mqa_kernel(
    Q, SWA_RING, STATE_ROWS, ANCHOR_POS, GLOB_KV, GLOB_VALID, DRAFT_KV, SINKS, OUT,
    RING_STRIDE: tl.constexpr, BLOCK_SIZE: tl.constexpr, H_LOCAL: tl.constexpr,
    WIN_W: tl.constexpr, GLOB_W: tl.constexpr, CAUSAL_BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    BLOCK_M: tl.constexpr = 16
    BLOCK_N: tl.constexpr = 32
    LOG2E: tl.constexpr = 1.4426950408889634
    SM_SCALE: tl.constexpr = 0.06375872172453284
    Q_PER_ANC: tl.constexpr = BLOCK_SIZE * H_LOCAL
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_valid = offs_m < Q_PER_ANC
    slot_idx = offs_m // H_LOCAL
    head_idx = offs_m % H_LOCAL
    q_row = pid_b.to(tl.int64) * Q_PER_ANC + offs_m
    offs_d = tl.arange(0, 512)
    q = tl.load(Q + q_row[:, None] * 512 + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    sink_v = tl.load(SINKS + head_idx, mask=q_valid, other=0.0).to(tl.float32) * LOG2E
    m_i = sink_v
    l_i = tl.where(q_valid, 1.0, 0.0)
    acc_o = tl.zeros([BLOCK_M, 512], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    state_row = tl.maximum(tl.load(STATE_ROWS + pid_b).to(tl.int64), 0)
    anchor_pos = tl.load(ANCHOR_POS + pid_b).to(tl.int64)
    for w_start in range(0, WIN_W, BLOCK_N):
        col_n = w_start + offs_n
        in_w = col_n < WIN_W
        pos_j = anchor_pos - WIN_W + col_n
        vis = in_w & (pos_j >= 0) & (anchor_pos > 0)
        slot = tl.where(vis, pos_j & 127, 0)
        kv = tl.load(
            SWA_RING + (state_row * RING_STRIDE + slot[:, None] * 512 + offs_d[None, :]),
            mask=vis[:, None], other=0.0,
        )
        qk = tl.dot(q, tl.trans(kv)) * SM_SCALE
        qk = tl.where(vis[None, :], qk, -1.0e30)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv)
        m_i = m_ij
    offs_b16 = tl.arange(0, 16)
    b_ok = offs_b16 < BLOCK_SIZE
    bkv = tl.load(
        DRAFT_KV + ((pid_b.to(tl.int64) * BLOCK_SIZE + offs_b16[:, None]) * 512 + offs_d[None, :]),
        mask=b_ok[:, None], other=0.0,
    )
    qk_b = tl.dot(q, tl.trans(bkv)) * SM_SCALE
    if CAUSAL_BLOCK:
        b_mask = b_ok[None, :] & (offs_b16[None, :] <= slot_idx[:, None])
    else:
        b_mask = b_ok[None, :] & q_valid[:, None]
    qk_b = tl.where(b_mask, qk_b, -1.0e30)
    m_ij = tl.maximum(m_i, tl.max(qk_b, axis=1))
    p_b = tl.math.exp2(qk_b - m_ij[:, None])
    alpha = tl.math.exp2(m_i - m_ij)
    l_i = l_i * alpha + tl.sum(p_b, axis=1)
    acc_o = acc_o * alpha[:, None] + tl.dot(p_b.to(tl.bfloat16), bkv)
    m_i = m_ij
    for g_start in range(0, GLOB_W, BLOCK_N):
        col_g = g_start + offs_n
        in_g = col_g < GLOB_W
        gv = tl.load(GLOB_VALID + pid_b * GLOB_W + col_g, mask=in_g, other=0) != 0
        g_vis = in_g & gv & (anchor_pos > 0)
        kv_g = tl.load(
            GLOB_KV + ((pid_b.to(tl.int64) * GLOB_W + col_g[:, None]) * 512 + offs_d[None, :]),
            mask=g_vis[:, None], other=0.0,
        )
        qk_g = tl.dot(q, tl.trans(kv_g)) * SM_SCALE
        qk_g = tl.where(g_vis[None, :], qk_g, -1.0e30)
        m_ij = tl.maximum(m_i, tl.max(qk_g, axis=1))
        p_g = tl.math.exp2(qk_g - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p_g, axis=1)
        acc_o = acc_o * alpha[:, None] + tl.dot(p_g.to(tl.bfloat16), kv_g)
        m_i = m_ij
    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    o = (acc_o * inv_l[:, None]).to(tl.bfloat16)
    tl.store(OUT + q_row[:, None] * 512 + offs_d[None, :], o, mask=q_valid[:, None])


@triton.jit
def _mhc_post_combine_kernel(
    X, STREAMS, POST, COMB, PRE, OUT_STREAMS, H_OUT,
    X_S0, S_S0, S_S1, PRE_S0, H: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    p0 = tl.load(PRE + row * PRE_S0 + 0).to(tl.float32)
    p1 = tl.load(PRE + row * PRE_S0 + 1).to(tl.float32)
    p2 = tl.load(PRE + row * PRE_S0 + 2).to(tl.float32)
    p3 = tl.load(PRE + row * PRE_S0 + 3).to(tl.float32)
    pm0 = tl.load(POST + row * 4 + 0).to(tl.float32)
    pm1 = tl.load(POST + row * 4 + 1).to(tl.float32)
    pm2 = tl.load(POST + row * 4 + 2).to(tl.float32)
    pm3 = tl.load(POST + row * 4 + 3).to(tl.float32)
    cb = COMB + row * 16
    c00 = tl.load(cb + 0); c01 = tl.load(cb + 1); c02 = tl.load(cb + 2); c03 = tl.load(cb + 3)
    c10 = tl.load(cb + 4); c11 = tl.load(cb + 5); c12 = tl.load(cb + 6); c13 = tl.load(cb + 7)
    c20 = tl.load(cb + 8); c21 = tl.load(cb + 9); c22 = tl.load(cb + 10); c23 = tl.load(cb + 11)
    c30 = tl.load(cb + 12); c31 = tl.load(cb + 13); c32 = tl.load(cb + 14); c33 = tl.load(cb + 15)
    xv = tl.load(X + row * X_S0 + offs).to(tl.float32)
    sb = STREAMS + row * S_S0
    r0 = tl.load(sb + 0 * S_S1 + offs).to(tl.float32)
    r1 = tl.load(sb + 1 * S_S1 + offs).to(tl.float32)
    r2 = tl.load(sb + 2 * S_S1 + offs).to(tl.float32)
    r3 = tl.load(sb + 3 * S_S1 + offs).to(tl.float32)
    y0 = tl.fma(c30, r3, tl.fma(c20, r2, tl.fma(c10, r1, tl.fma(c00, r0, pm0 * xv)))).to(tl.bfloat16)
    y1 = tl.fma(c31, r3, tl.fma(c21, r2, tl.fma(c11, r1, tl.fma(c01, r0, pm1 * xv)))).to(tl.bfloat16)
    y2 = tl.fma(c32, r3, tl.fma(c22, r2, tl.fma(c12, r1, tl.fma(c02, r0, pm2 * xv)))).to(tl.bfloat16)
    y3 = tl.fma(c33, r3, tl.fma(c23, r2, tl.fma(c13, r1, tl.fma(c03, r0, pm3 * xv)))).to(tl.bfloat16)
    ob = OUT_STREAMS + row * S_S0
    tl.store(ob + 0 * S_S1 + offs, y0)
    tl.store(ob + 1 * S_S1 + offs, y1)
    tl.store(ob + 2 * S_S1 + offs, y2)
    tl.store(ob + 3 * S_S1 + offs, y3)
    acc = tl.fma(p3, y3.to(tl.float32), tl.fma(p2, y2.to(tl.float32),
          tl.fma(p1, y1.to(tl.float32), p0 * y0.to(tl.float32))))
    tl.store(H_OUT + row * H + offs, acc.to(tl.bfloat16))


@triton.jit
def _rmsnorm_weight_kernel(X, W, OUT, ROW_STRIDE, H: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    src = X + row * ROW_STRIDE
    dst = OUT + row * H
    offs = tl.arange(0, 1024)
    ss = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        x = tl.load(src + idx, mask=m, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv = tl.rsqrt(ss * (1.0 / H) + EPS)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        x = tl.load(src + idx, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(dst + idx, (x * inv * w).to(tl.bfloat16), mask=m)


@triton.jit
def _spine_topm_embed_norm_kernel(
    ANCHOR_IDS, TOP_VALS, TOP_IDX, BETA_RAW, FULL_EMBED, EMB_CORE, EMB_NORM_W, OUT,
    B: tl.constexpr, H: tl.constexpr, TOP_M: tl.constexpr, CORE_K: tl.constexpr,
    VOCAB: tl.constexpr, EPS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    b = tok // B
    j = tok - b * B
    dst = OUT + tok * H
    offs = tl.arange(0, 1024)
    if j == 0:
        aid = tl.load(ANCHOR_IDS + b).to(tl.int64)
        aid = tl.maximum(tl.minimum(aid, VOCAB - 1), 0)
        src = FULL_EMBED + aid * H
        ss = tl.zeros([], dtype=tl.float32)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs
            m = idx < H
            x = tl.load(src + idx, mask=m, other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=0)
        inv = tl.rsqrt(ss * (1.0 / H) + EPS)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs
            m = idx < H
            x = tl.load(src + idx, mask=m, other=0.0).to(tl.float32)
            w = tl.load(EMB_NORM_W + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(dst + idx, (x * inv * w).to(tl.bfloat16), mask=m)
        return
    row = b * (B - 1) + (j - 1)
    offs_m = tl.arange(0, 16)
    tv = tl.load(TOP_VALS + row * TOP_M + offs_m).to(tl.float32)
    ti = tl.load(TOP_IDX + row * TOP_M + offs_m).to(tl.int64)
    ti = tl.maximum(tl.minimum(ti, CORE_K - 1), 0)
    beta = 0.5 + 11.5 * tl.sigmoid(tl.load(BETA_RAW).to(tl.float32))
    sc = tv * beta
    mx = tl.max(sc, axis=0)
    ex = tl.exp(sc - mx)
    p_bf = (ex / tl.maximum(tl.sum(ex, axis=0), 1.0e-30)).to(tl.bfloat16).to(tl.float32)
    db = tl.arange(0, 256)
    ss = tl.zeros([], dtype=tl.float32)
    for c0 in range(0, H, 256):
        idx = c0 + db
        m = idx < H
        e = tl.load(
            EMB_CORE + ti[:, None] * H + idx[None, :], mask=m[None, :], other=0.0
        ).to(tl.float32)
        ep = tl.sum(e * p_bf[:, None], axis=0).to(tl.bfloat16)
        tl.store(dst + idx, ep, mask=m)
        epf = ep.to(tl.float32)
        ss += tl.sum(tl.where(m, epf * epf, 0.0), axis=0)
    inv = tl.rsqrt(ss * (1.0 / H) + EPS)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        epf = tl.load(dst + idx, mask=m, other=0.0).to(tl.float32)
        w = tl.load(EMB_NORM_W + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(dst + idx, (epf * inv * w).to(tl.bfloat16), mask=m)


@triton.jit
def _spine_attn_recur_kernel(
    Q, K, V, ALIBI, REC_BIAS, U_STATE, OUT_TAIL,
    B: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr, HDIM: tl.constexpr,
    IS_HOP1: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slope = tl.load(ALIBI + h).to(tl.float32)
    offs_b = tl.arange(0, 16)
    valid = offs_b < B
    offs_d = tl.arange(0, HDIM)
    hoff = h * HDIM + offs_d
    q = tl.load(
        Q + (b * B + offs_b[:, None]) * RANK + hoff[None, :],
        mask=valid[:, None], other=0.0,
    ).to(tl.float32)
    k = tl.load(
        K + (b * B + offs_b[:, None]) * RANK + hoff[None, :],
        mask=valid[:, None], other=0.0,
    ).to(tl.float32)
    v = tl.load(
        V + (b * B + offs_b[:, None]) * RANK + hoff[None, :],
        mask=valid[:, None], other=0.0,
    ).to(tl.float32)
    scores = tl.sum(
        q[:, None, :] * k[None, :, :], axis=2
    ) * (1.0 / (HDIM ** 0.5))
    dist = offs_b[:, None] - offs_b[None, :]
    causal = (dist >= 0) & valid[None, :]
    alibi = -slope * tl.maximum(dist, 0).to(tl.float32)
    scores = tl.where(causal, scores + alibi, -1.0e30)
    mx = tl.max(scores, axis=1)
    ex = tl.where(causal, tl.exp(scores - mx[:, None]), 0.0)
    attn = ex / tl.maximum(tl.sum(ex, axis=1)[:, None], 1.0e-30)
    msg = tl.sum(attn[:, :, None] * v[None, :, :], axis=1)
    ubase = U_STATE + (b * B + offs_b[:, None]) * RANK + hoff[None, :]
    if IS_HOP1:
        u_prev = tl.load(ubase, mask=valid[:, None], other=0.0).to(tl.float32)
        rg = tl.sigmoid(tl.load(REC_BIAS + hoff).to(tl.float32))
        u_next = rg[None, :] * u_prev + msg
    else:
        u_next = msg
        tl.store(ubase, u_next, mask=valid[:, None])
    tail_idx = tl.maximum(offs_b - 1, 0)
    out = OUT_TAIL + (b * (B - 1) + tail_idx[:, None]) * RANK + hoff[None, :]
    tl.store(out, u_next.to(tl.bfloat16), mask=(offs_b > 0)[:, None] & valid[:, None])


@triton.jit
def _spine_write_lift_kernel(
    H_PRE, WRITE_OUT, WRITE_SCALE, STREAMS, PRE_MIX,
    B: tl.constexpr, H: tl.constexpr, HC_MULT: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    b = tok // B
    j = tok - b * B
    if j == 0:
        return
    offs = tl.arange(0, 1024)
    hb = H_PRE + tok * H
    ss = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        hv = tl.load(hb + idx, mask=m, other=0.0).to(tl.float32)
        ss += tl.sum(hv * hv, axis=0)
    rms_h = tl.math.sqrt(tl.maximum(ss * (1.0 / H), 1e-6))
    eff_scale = rms_h * tl.load(WRITE_SCALE).to(tl.float32)
    pb = PRE_MIX + tok * 4
    denom = (tl.load(pb + 0) + tl.load(pb + 1) + tl.load(pb + 2) + tl.load(pb + 3)).to(tl.float32)
    inv_denom = 1.0 / tl.maximum(denom, 1e-6)
    wb = WRITE_OUT + (b * (B - 1) + (j - 1)) * H
    sb = STREAMS + tok * (HC_MULT * H)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        wv = tl.load(wb + idx, mask=m, other=0.0).to(tl.float32)
        delta = (eff_scale * wv).to(tl.bfloat16).to(tl.float32)
        hv = tl.load(hb + idx, mask=m, other=0.0).to(tl.float32)
        hpost = (hv + delta).to(tl.bfloat16).to(tl.float32)
        lift = (hpost - hv) * inv_denom
        for st in tl.static_range(0, HC_MULT):
            sv = tl.load(sb + st * H + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(sb + st * H + idx, (sv + lift).to(tl.bfloat16), mask=m)


@triton.jit
def _tail_embed_norm_kernel(EMBED, IDS, NORM_W, OUT, H: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tid = tl.load(IDS + row).to(tl.int64)
    tid = tl.maximum(tid, 0)
    src = EMBED + tid * H
    dst = OUT + row * H
    offs = tl.arange(0, 1024)
    ss = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        x = tl.load(src + idx, mask=m, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv = tl.rsqrt(ss * (1.0 / H) + EPS)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        x = tl.load(src + idx, mask=m, other=0.0).to(tl.float32)
        w = tl.load(NORM_W + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(dst + idx, (x * inv * w).to(tl.bfloat16), mask=m)


@triton.jit
def _tail_align_kernel(
    H_BASE, DOWN, TS1, OUT,
    SLOTS: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, J: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = J if J < SLOTS else SLOTS - 1
    base = H_BASE + (row * SLOTS + slot) * H
    down = DOWN + row * H
    out = OUT + row * H
    offs = tl.arange(0, BLOCK)
    base_ss = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, BLOCK):
        idx = c0 + offs
        m = idx < H
        h = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        base_ss += tl.sum(h * h, axis=0)
    rms_base = tl.math.sqrt(tl.maximum(base_ss * (1.0 / H), 1e-8))
    ts = tl.load(TS1).to(tl.float32)
    m_ss = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, BLOCK):
        idx = c0 + offs
        m = idx < H
        h = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        d = tl.load(down + idx, mask=m, other=0.0).to(tl.float32)
        mb = (h + ts * d).to(tl.bfloat16).to(tl.float32)
        m_ss += tl.sum(mb * mb, axis=0)
    rms_corr = tl.math.sqrt(tl.maximum(m_ss * (1.0 / H), 1e-8))
    ratio = rms_base / rms_corr
    for c0 in tl.static_range(0, H, BLOCK):
        idx = c0 + offs
        m = idx < H
        h = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        d = tl.load(down + idx, mask=m, other=0.0).to(tl.float32)
        mb = (h + ts * d).to(tl.bfloat16).to(tl.float32)
        tl.store(out + idx, (mb * ratio).to(tl.bfloat16), mask=m)


@triton.jit
def _tail_cand_dot_kernel(
    H_CORR, CAND_IDS, LM_HEAD, SCORES,
    H: tl.constexpr, K: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cid = tl.load(CAND_IDS + b * K + k).to(tl.int64)
    cid = tl.maximum(tl.minimum(cid, VOCAB - 1), 0)
    hb = H_CORR + b * H
    wb = LM_HEAD + cid * H
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, BLOCK):
        idx = c0 + offs
        m = idx < H
        hv = tl.load(hb + idx, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(wb + idx, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(hv * wv, axis=0)
    tl.store(SCORES + b * K + k, acc)


@triton.jit
def _tail_cand_dot_fp8_kernel(
    H_CORR, CAND_IDS, HEAD_FP8, HEAD_SCALE, SCORES,
    H: tl.constexpr, K: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cid = tl.load(CAND_IDS + b * K + k).to(tl.int64)
    cid = tl.maximum(tl.minimum(cid, VOCAB - 1), 0)
    scale = tl.load(HEAD_SCALE + cid).to(tl.float32)
    hb = H_CORR + b * H
    wb = HEAD_FP8 + cid * H
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, BLOCK):
        idx = c0 + offs
        m = idx < H
        hv = tl.load(hb + idx, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(wb + idx, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(hv * wv, axis=0)
    tl.store(SCORES + b * K + k, acc * scale)


@triton.jit
def _tail_swiglu_add_kernel(
    GU_H, GU_E, OUT, H: tl.constexpr, B: tl.constexpr, J: tl.constexpr,
    SHARED: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    hrow = (row if SHARED else row * (B - 1) + (J - 1)) * (2 * H)
    erow = row * (2 * H)
    offs = tl.arange(0, 1024)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        gh = tl.load(GU_H + hrow + idx, mask=m, other=0.0).to(tl.float32)
        uh = tl.load(GU_H + hrow + H + idx, mask=m, other=0.0).to(tl.float32)
        ge = tl.load(GU_E + erow + idx, mask=m, other=0.0).to(tl.float32)
        ue = tl.load(GU_E + erow + H + idx, mask=m, other=0.0).to(tl.float32)
        g = gh + ge
        u = uh + ue
        tl.store(OUT + row * H + idx, ((g * tl.sigmoid(g)) * u).to(tl.bfloat16), mask=m)


@triton.jit
def _argmax_gather_kernel(SCORES, IDS, OUT, K: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, K)
    s = tl.load(SCORES + b * K + offs).to(tl.float32)
    best = tl.argmax(s, axis=0)
    val = tl.load(IDS + b * K + best).to(tl.int64)
    tl.store(OUT + b, val)


@triton.jit
def _scatter_topk_logits_kernel(LOGITS, CAND_IDS, SCORES, VOCAB: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k0 = tl.program_id(1).to(tl.int64) * 128
    offs = tl.arange(0, 128)
    idx = k0 + offs
    m = idx < K
    cid = tl.load(CAND_IDS + row * K + idx, mask=m, other=0).to(tl.int64)
    cid = tl.maximum(tl.minimum(cid, VOCAB - 1), 0)
    val = tl.load(SCORES + row * K + idx, mask=m, other=0.0)
    tl.store(LOGITS + row * VOCAB + cid, val, mask=m)


@triton.jit
def _scatter_local_topk_logits_kernel(
    LOGITS, CAND_IDS, SCORES, START,
    LOCAL: tl.constexpr, VOCAB: tl.constexpr, K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(START).to(tl.int64)
    k0 = tl.program_id(1).to(tl.int64) * 128
    offs = tl.arange(0, 128)
    idx = k0 + offs
    m = idx < K
    cid = tl.load(CAND_IDS + row * K + idx, mask=m, other=0).to(tl.int64)
    local = cid - start
    valid = m & (cid >= 0) & (cid < VOCAB) & (local >= 0) & (local < LOCAL)
    val = tl.load(SCORES + row * K + idx, mask=m, other=0.0)
    tl.store(LOGITS + row * LOCAL + tl.maximum(local, 0), val, mask=valid)


@triton.jit
def _silu_mul_kernel(GATE, UP, OUT, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 1024)
    for c0 in tl.static_range(0, N, 1024):
        idx = c0 + offs
        m = idx < N
        g = tl.load(GATE + row * N + idx, mask=m, other=0.0).to(tl.float32)
        u = tl.load(UP + row * N + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + row * N + idx, ((g * tl.sigmoid(g)) * u).to(tl.bfloat16), mask=m)


@triton.jit
def _silu_kernel(X, OUT, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 1024)
    for c0 in tl.static_range(0, N, 1024):
        idx = c0 + offs
        m = idx < N
        x = tl.load(X + row * N + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + row * N + idx, (x * tl.sigmoid(x)).to(tl.bfloat16), mask=m)


@triton.jit
def _load_global_kv_kernel(
    SPARSE, STATE_ROWS, ANCHOR_POS, LATENT_PAGE,
    OUT_KV, OUT_VALID,
    SPARSE_STRIDE, PAGE_STRIDE: tl.constexpr, NUM_PAGES: tl.constexpr,
    K: tl.constexpr, PAGE_SIZE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    state = tl.load(STATE_ROWS + b).to(tl.int64)
    anchor = tl.load(ANCHOR_POS + b).to(tl.int64)
    slot = tl.load(SPARSE + state * SPARSE_STRIDE + k).to(tl.int64)
    valid = (slot >= 0) & (anchor > 0)
    lp = slot // PAGE_SIZE
    off = slot - lp * PAGE_SIZE
    valid = valid & (lp >= 0) & (lp < NUM_PAGES)
    base = tl.where(valid, lp * PAGE_STRIDE + off * 288, 0)
    j = tl.arange(0, 256)
    packed = tl.load(LATENT_PAGE + base + j, mask=valid, other=0).to(tl.int32)
    group = j >> 3
    scale_u8 = tl.load(LATENT_PAGE + base + 256 + group, mask=valid, other=0).to(tl.int32)
    s_sign = (scale_u8 >> 7) & 1
    s_exp = (scale_u8 >> 3) & 15
    s_man = scale_u8 & 7
    s_nan = (s_exp == 15) & (s_man == 7)
    s_norm = ((s_sign << 31) | ((s_exp + 120) << 23) | (s_man << 20)).to(tl.float32, bitcast=True)
    s_sub = s_man.to(tl.float32) * 0.001953125
    s_sub = tl.where(s_sign != 0, -s_sub, s_sub)
    scale = tl.where(valid & (~s_nan), tl.where(s_exp == 0, s_sub, s_norm), 0.0)
    lo = packed & 15
    lo_m = lo & 7
    lo_e = lo_m >> 1
    lo_f = (lo_m & 1).to(tl.float32)
    lo_pow2 = ((lo_e + 126) << 23).to(tl.float32, bitcast=True)
    lo_mag = tl.where(lo_e == 0, lo_f * 0.5, (1.0 + 0.5 * lo_f) * lo_pow2)
    val_lo = tl.where((lo & 8) != 0, -lo_mag, lo_mag) * scale
    hi = (packed >> 4) & 15
    hi_m = hi & 7
    hi_e = hi_m >> 1
    hi_f = (hi_m & 1).to(tl.float32)
    hi_pow2 = ((hi_e + 126) << 23).to(tl.float32, bitcast=True)
    hi_mag = tl.where(hi_e == 0, hi_f * 0.5, (1.0 + 0.5 * hi_f) * hi_pow2)
    val_hi = tl.where((hi & 8) != 0, -hi_mag, hi_mag) * scale
    lo_u32 = tl.where(valid, val_lo, 0.0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_u32 = tl.where(valid, val_hi, 0.0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    out = OUT_KV + (b * K + k) * 256
    tl.store(out + j, (lo_u32 | (hi_u32 << 16)).to(tl.int32, bitcast=True))
    tl.store(OUT_VALID + b * K + k, valid.to(tl.int8))


@triton.jit
def _spine_act_kernel(GATE, DOWN, OUT, R: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, R)
    g = tl.load(GATE + row * R + offs).to(tl.float32)
    d = tl.load(DOWN + row * R + offs).to(tl.float32)
    tl.store(OUT + row * R + offs, ((g * tl.sigmoid(g)) * d).to(tl.bfloat16))


@triton.jit
def _spine_hq_kernel(HN, UP, RES_SCALE, OUT, H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 1024)
    scale = tl.load(RES_SCALE).to(tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        h = tl.load(HN + row * H + idx, mask=m, other=0.0).to(tl.float32)
        u = tl.load(UP + row * H + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + row * H + idx, (h + scale * u).to(tl.bfloat16), mask=m)
