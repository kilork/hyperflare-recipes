# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared DSpine2 target capture, aux fusion, and own-SWA ring commits."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.rotary import CompressedRotary
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

_CLAUSE = 1e-20


@triton.jit
def _aux_norm_cat_kernel(
    FEATURES, W0, W1, W2, W3, OUT,
    ROW_STRIDE, H: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    if which == 0:
        W = W0
    elif which == 1:
        W = W1
    elif which == 2:
        W = W2
    else:
        W = W3
    src = FEATURES + row * ROW_STRIDE + which.to(tl.int64) * H
    dst = OUT + row * (4 * H) + which.to(tl.int64) * H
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
def _rmsnorm_none_kernel(X, OUT, ROW_STRIDE, H: tl.constexpr, EPS: tl.constexpr):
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
        tl.store(dst + idx, (x * inv).to(tl.bfloat16), mask=m)


@triton.jit
def _aux_act_kernel(DOWN, GATE, OUT, R: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, R)
    d = tl.load(DOWN + row * R + offs).to(tl.float32)
    g = tl.load(GATE + row * R + offs).to(tl.float32)
    act = (d * tl.sigmoid(d)) * tl.sigmoid(g)
    tl.store(OUT + row * R + offs, act.to(tl.bfloat16))


@triton.jit
def _bf16_add_kernel(A, B, OUT, H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 1024)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        a = tl.load(A + row * H + idx, mask=m, other=0.0).to(tl.float32)
        b = tl.load(B + row * H + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + row * H + idx, (a + b).to(tl.bfloat16), mask=m)


@triton.jit
def _select_swa_rows_kernel(
    FUSED, COUNTS, QSL, STATE_ROWS, POSITIONS,
    SEL_H, SEL_STATE, SEL_POS, SEL_ACTIVE,
    BATCH, K: tl.constexpr, H: tl.constexpr, COMPACT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    cnt = tl.load(COUNTS + req).to(tl.int64)
    cnt = tl.maximum(cnt, 0)
    n_sel = tl.minimum(cnt, K)
    sel = req * K + j
    active = j < n_sel
    if active:
        src_pos = tl.load(QSL + req).to(tl.int64) + cnt - n_sel + j
        if COMPACT:
            src_fused = j
        else:
            src_fused = src_pos
        state = tl.load(STATE_ROWS + req).to(tl.int64)
        pos = tl.load(POSITIONS + src_pos).to(tl.int64)
    else:
        src_fused = tl.full([], 0, dtype=tl.int64)
        state = tl.full([], -1, dtype=tl.int64)
        pos = tl.full([], -1, dtype=tl.int64)
    tl.store(SEL_STATE + sel, state)
    tl.store(SEL_POS + sel, pos)
    tl.store(SEL_ACTIVE + sel, active)
    offs = tl.arange(0, 1024)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        v = tl.load(FUSED + src_fused * H + idx, mask=m & active, other=0.0).to(tl.bfloat16)
        tl.store(SEL_H + sel * H + idx, v, mask=m)


@triton.jit
def _last_hidden_and_sparse_kernel(
    FUSED, INDICES, COUNTS, QSL, STATE_ROWS,
    LAST_HIDDEN, SPARSE, LAST_STRIDE, SPARSE_STRIDE,
    H: tl.constexpr, SPARSE_K: tl.constexpr, COMPACT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    cnt = tl.load(COUNTS + req).to(tl.int64)
    if cnt <= 0:
        return
    if COMPACT:
        src = tl.minimum(cnt, 128) - 1
    else:
        src = tl.load(QSL + req).to(tl.int64) + cnt - 1
    state = tl.load(STATE_ROWS + req).to(tl.int64)
    offs = tl.arange(0, 1024)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs
        m = idx < H
        v = tl.load(FUSED + src * H + idx, mask=m, other=0.0).to(tl.bfloat16)
        tl.store(LAST_HIDDEN + state * LAST_STRIDE + idx, v, mask=m)
    k = tl.arange(0, 512)
    idx_base = INDICES + src * 1024
    l36 = tl.load(idx_base + k).to(tl.int32)
    l32 = tl.load(idx_base + 512 + k).to(tl.int32)
    out_base = SPARSE + state * SPARSE_STRIDE
    tl.store(out_base + k, l36)
    extra = tl.arange(0, 256)
    tl.store(out_base + 512 + extra, tl.full([256], -1, dtype=tl.int32))
    seen = tl.zeros([512], dtype=tl.int1)
    for chunk in tl.static_range(0, 512, 32):
        vals = tl.load(idx_base + chunk + tl.arange(0, 32)).to(tl.int32)
        hit = (l32[:, None] == vals[None, :]) & (l32[:, None] >= 0)
        seen = seen | (tl.sum(hit.to(tl.int32), axis=1) > 0)
    novel = (l32 >= 0) & (~seen)
    rank = tl.cumsum(novel.to(tl.int32), axis=0) - 1
    take = novel & (rank < 256)
    tl.store(out_base + 512 + rank, l32, mask=take)


@triton.jit
def _swa_commit_kernel(
    SWA_RAW, SEL_STATE, SEL_POS, SEL_ACTIVE,
    KV_SCALE, FREQS,
    WIN0_U8, WIN0_F8, WIN1_U8, WIN1_F8, WIN2_U8, WIN2_F8,
    CACHE0, CACHE1, CACHE2,
    WIN_STRIDE0, WIN_STRIDE1, WIN_STRIDE2,
    CACHE_STRIDE: tl.constexpr,
    STAGES: tl.constexpr, EPS: tl.constexpr,
):
    sel = tl.program_id(0).to(tl.int64)
    st = tl.program_id(1)
    active = tl.load(SEL_ACTIVE + sel).to(tl.int1)
    if not active:
        return
    state = tl.load(SEL_STATE + sel).to(tl.int64)
    pos = tl.load(SEL_POS + sel).to(tl.int64)
    slot = pos & 127
    src = SWA_RAW + sel * (STAGES * 512) + st.to(tl.int64) * 512
    col = tl.arange(0, 512)
    x = tl.load(src + col).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + EPS)
    xs = (x * rstd).to(tl.bfloat16).to(tl.float32)
    sc = tl.load(KV_SCALE + st.to(tl.int64) * 512 + col).to(tl.bfloat16).to(tl.float32)
    x = (xs * sc).to(tl.bfloat16).to(tl.float32)
    offs_256 = tl.arange(0, 256)
    is_rope = offs_256 >= 224
    r_idx = tl.maximum(offs_256 - 224, 0)
    freq = tl.load(FREQS + r_idx, mask=is_rope, other=0.0).to(tl.float32)
    angle = tl.maximum(pos, 0).to(tl.float32) * freq
    cos = tl.where(is_rope, tl.cos(angle), 1.0)
    sin = tl.where(is_rope, tl.sin(angle), 0.0)
    xe, xo = tl.split(tl.reshape(x, [256, 2]))
    ye = (xe * cos - xo * sin).to(tl.bfloat16).to(tl.float32)
    yo = (xe * sin + xo * cos).to(tl.bfloat16).to(tl.float32)
    proj = tl.reshape(tl.join(ye, yo), [512])

    if st == 0:
        wu, wf, ws, cache = WIN0_U8, WIN0_F8, WIN_STRIDE0, CACHE0
    elif st == 1:
        wu, wf, ws, cache = WIN1_U8, WIN1_F8, WIN_STRIDE1, CACHE1
    else:
        wu, wf, ws, cache = WIN2_U8, WIN2_F8, WIN_STRIDE2, CACHE2
    wbase = state * ws + slot * 528
    vals = tl.load(wf + wbase + col).to(tl.bfloat16).to(tl.float32)
    e_u8 = tl.load(wu + wbase + 512 + tl.arange(0, 16)).to(tl.int32)
    sc_e = tl.where(
        (e_u8 > 0) & (e_u8 < 255),
        (e_u8 << 23).to(tl.float32, bitcast=True),
        0.0,
    ).to(tl.bfloat16).to(tl.float32)
    tgt = tl.reshape(tl.reshape(vals, [16, 32]) * tl.reshape(sc_e, [16, 1]), [512])
    out = (proj + tgt).to(tl.bfloat16)
    dst = cache + state * CACHE_STRIDE + slot * 512
    tl.store(dst + col, out)


class PreparedDSpine2Context:
    """Capture target DSpine2 features, commit own-SWA keys, and save anchor state."""

    side_task = None

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace, examples=None, **kwargs):
        del kwargs
        self.weights = weights
        self.pool = pool
        self.name = name
        text = weights.config.text
        draft = weights.config.draft
        self.eps = float(text["rms_norm_eps"])
        self.rows = int(auxiliary[0].shape[0])
        self.hidden = int(text["hidden_size"])
        self.stages = int(draft.stages)
        self.batch_cap = int(metadata.starts.numel())
        full_rows = int(metadata.positions.numel())
        self.compact_prefill = self.batch_cap == 1 and full_rows > 128 and self.rows == 128
        if self.batch_cap == 1 and full_rows > 128 and self.rows not in (128, full_rows):
            raise ValueError("compact prefill DSpine2 context requires either the 128-row suffix or the full prompt rows")
        self.k_rows = min(128, int(metadata.max_query_tokens))
        self.sel_cap = self.batch_cap * self.k_rows
        device = auxiliary[0].device

        def decl(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, "dspine2_context." + role, shape, dtype, device)
            return torch.empty(shape, dtype=dtype, device=device)

        self.aux_features_tpl = auxiliary[0]
        self.aux_hidden_tpl = auxiliary[1]
        self.aux_indices_tpl = auxiliary[2]
        self.aux_w = tuple(weights.draft.aux_fusion["aux_norms"])
        self.hnorm_w = weights.draft.aux_fusion["l40_norm"]
        for tensor in (*self.aux_w, self.hnorm_w, weights.draft.aux_fusion["gate_bias"]):
            record_numeric_tensor(tensor)
        self.aux_cat = decl("aux_cat", (self.rows, 4 * self.hidden))
        self.h_norm = decl("h_norm", (self.rows, self.hidden))
        self.act = decl("act", (self.rows, 1024))
        self.down = prepare_projection(
            self.aux_cat, weights.draft.aux_fusion["down"],
            decl("aux_down", (self.rows, 1024)), session=session, name=name + ".aux_down", workspace=workspace,
        ).functional(session=session)
        self.gate = prepare_projection(
            self.h_norm, weights.draft.aux_fusion["gate"],
            decl("aux_gate", (self.rows, 1024)), session=session, name=name + ".aux_gate", workspace=workspace,
            bias=weights.draft.aux_fusion["gate_bias"],
        ).functional(session=session)
        self.up = prepare_projection(
            self.act, weights.draft.aux_fusion["up"],
            decl("aux_up", (self.rows, self.hidden)), session=session, name=name + ".aux_up", workspace=workspace,
        ).functional(session=session)

        self.sel_hidden = decl("sel_hidden", (self.sel_cap, self.hidden))
        self.sel_state = decl("sel_state", (self.sel_cap,), torch.int64)
        self.sel_pos = decl("sel_pos", (self.sel_cap,), torch.int64)
        self.sel_active = decl("sel_active", (self.sel_cap,), torch.bool)
        self.sel_norm = decl("sel_norm", (self.sel_cap, self.hidden))
        self.swa_fused = weights.draft.shared["swa_fused"]
        record_numeric_tensor(self.swa_fused)
        self.swa_proj = prepare_projection(
            self.sel_hidden, self.swa_fused,
            decl("swa_raw", (self.sel_cap, self.stages * 512)),
            session=session, name=name + ".swa_proj", workspace=workspace,
        ).functional(session=session)
        self.kv_scale = weights.draft.shared["swa_kv_scale"]
        record_numeric_tensor(self.kv_scale)
        rotary = CompressedRotary(weights.config, device)
        self.freqs = rotary.frequencies[True]
        record_numeric_tensor(self.freqs)
        window_layers = tuple(int(layer) for layer in draft.window_kv_layers)
        self.window_regions = tuple(pool.window(layer) for layer in window_layers)
        self.swa_regions = tuple(pool.dspine2_swa(i) for i in range(self.stages))
        self.sparse_region = pool.dspine2_sparse
        self.last_hidden = pool.last_hidden
        record_numeric_tensor(self.last_hidden)
        record_numeric_tensor(self.sparse_region)
        for region in (*self.window_regions, *self.swa_regions):
            record_numeric_tensor(region)

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata, **extra):
        del extra
        features, hidden, indices = auxiliary
        if tuple(features.shape) != tuple(self.aux_features_tpl.shape):
            raise ValueError("DSpine2 context auxiliary feature shape mismatch")
        torch.library.wrap_triton(_aux_norm_cat_kernel)[(self.rows, 4)](
            features, *self.aux_w, self.aux_cat,
            ROW_STRIDE=int(features.stride(0)), H=self.hidden, EPS=self.eps, num_warps=8,
        )
        torch.library.wrap_triton(_rmsnorm_weight_kernel)[(self.rows,)](
            hidden, self.hnorm_w, self.h_norm,
            ROW_STRIDE=int(hidden.stride(0)), H=self.hidden, EPS=self.eps, num_warps=8,
        )
        down = self.down(self.aux_cat)
        gate = self.gate(self.h_norm)
        torch.library.wrap_triton(_aux_act_kernel)[(self.rows,)](down, gate, self.act, R=1024, num_warps=4)
        up = self.up(self.act)
        fused = torch.empty_like(hidden)
        torch.library.wrap_triton(_bf16_add_kernel)[(self.rows,)](hidden, up, fused, H=self.hidden, num_warps=8)

        torch.library.wrap_triton(_select_swa_rows_kernel)[(self.batch_cap, self.k_rows)](
            fused, counts, metadata.query_start_loc, metadata.state_rows, metadata.positions,
            self.sel_hidden, self.sel_state, self.sel_pos, self.sel_active,
            BATCH=self.batch_cap, K=self.k_rows, H=self.hidden,
            COMPACT=self.compact_prefill, num_warps=8,
        )
        torch.library.wrap_triton(_last_hidden_and_sparse_kernel)[(self.batch_cap,)](
            fused, indices, counts, metadata.query_start_loc, metadata.state_rows,
            self.last_hidden, self.sparse_region,
            int(self.last_hidden.stride(0)), int(self.sparse_region.stride(0)),
            H=self.hidden, SPARSE_K=int(self.weights.config.draft.sparse_topk),
            COMPACT=self.compact_prefill, num_warps=8,
        )
        torch.library.wrap_triton(_rmsnorm_none_kernel)[(self.sel_cap,)](
            self.sel_hidden, self.sel_norm, ROW_STRIDE=self.hidden,
            H=self.hidden, EPS=self.eps, num_warps=8,
        )
        swa_raw = self.swa_proj(self.sel_norm)
        win0, win1, win2 = self.window_regions
        wf0, wf1, wf2 = (w.view(torch.float8_e4m3fn) for w in (win0, win1, win2))
        c0, c1, c2 = self.swa_regions
        torch.library.wrap_triton(_swa_commit_kernel)[(self.sel_cap, self.stages)](
            swa_raw, self.sel_state, self.sel_pos, self.sel_active, self.kv_scale, self.freqs,
            win0, wf0, win1, wf1, win2, wf2, c0, c1, c2,
            int(win0.stride(0)), int(win1.stride(0)), int(win2.stride(0)),
            CACHE_STRIDE=int(c0.stride(0)), STAGES=self.stages, EPS=self.eps, num_warps=8,
        )
        return None
