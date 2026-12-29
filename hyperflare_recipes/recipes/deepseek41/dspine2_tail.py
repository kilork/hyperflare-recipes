# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Pass-1 Top-K + hoisted 7-step SwiGLU tail for native DSpine2."""

from __future__ import annotations

import torch
import triton

from hyperflare_recipes.components.linear import prepare_projection
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dspine2_draft_kernels import (
    _argmax_gather_kernel,
    _rmsnorm_weight_kernel,
    _scatter_topk_logits_kernel,
    _silu_mul_kernel,
    _tail_align_kernel,
    _tail_cand_dot_kernel,
    _tail_embed_norm_kernel,
)


class PreparedDSpine2Tail:
    """Pass-1 full-head top-k followed by the slot 0..7 autoregressive SwiGLU tail."""

    def __init__(self, weights, metadata, *, session, name, workspace, device):
        draft = weights.draft
        g = draft.geometry
        bridge = draft.bridge
        shared = draft.shared
        self.weights = weights
        self.b = int(metadata.starts.numel())
        self.block = int(g.block_size)
        self.tokens = self.b * self.block
        self.hidden = int(g.hidden_size)
        self.vocab = int(g.vocab_size)
        self.k_cand = int(draft.config.pass1_topk_cand)
        self.embed_weight = draft.embed_weight
        self.head_full = draft.head_full
        self.eps = float(weights.config.text["rms_norm_eps"])
        self.bridge_eps = 1e-6
        rows = self.b * (self.block - 1)

        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        h_base_tpl = zeros((self.tokens, self.hidden))
        logits_tpl = zeros((self.tokens, self.vocab))
        self.pass1 = prepare_projection(
            h_base_tpl, self.head_full, logits_tpl,
            session=session, name=name + ".pass1", workspace=workspace,
        ).functional(session=session)
        hn_tpl = zeros((rows, self.hidden))
        self.h_proj = prepare_projection(
            hn_tpl, shared["tail_gate_h"], zeros((rows, self.hidden)),
            session=session, name=name + ".gate_h", workspace=workspace,
        ).functional(session=session)
        self.u_proj = prepare_projection(
            hn_tpl, shared["tail_up_h"], zeros((rows, self.hidden)),
            session=session, name=name + ".up_h", workspace=workspace,
        ).functional(session=session)
        en_tpl = zeros((self.b, self.hidden))
        self.gate_e = prepare_projection(
            en_tpl, shared["tail_gate_e"], zeros((self.b, self.hidden)),
            session=session, name=name + ".gate_e", workspace=workspace,
        ).functional(session=session)
        self.up_e = prepare_projection(
            en_tpl, shared["tail_up_e"], zeros((self.b, self.hidden)),
            session=session, name=name + ".up_e", workspace=workspace,
        ).functional(session=session)
        self.down = prepare_projection(
            zeros((self.b, self.hidden)), bridge["tail_down_proj"], zeros((self.b, self.hidden)),
            session=session, name=name + ".tail_down", workspace=workspace,
        ).functional(session=session)
        for tensor in (
            bridge["tail_h_norm"], bridge["tail_embed_norm"], bridge["tail_scales"],
            bridge["tail_down_proj"], shared["tail_gate_h"], shared["tail_up_h"],
            shared["tail_gate_e"], shared["tail_up_e"], self.head_full, self.embed_weight,
        ):
            record_numeric_tensor(tensor)
        self.tail_h_norm_w = bridge["tail_h_norm"]
        self.tail_embed_norm_w = bridge["tail_embed_norm"]
        self.tail_ts1 = bridge["tail_scales"][1:2]

    def __call__(self, h_base):
        b, block, h, tokens, vocab, k = (
            self.b, self.block, self.hidden, self.tokens, self.vocab, self.k_cand
        )
        device = h_base.device
        pass1_logits = self.pass1(h_base)
        topk_vals, topk_ids = pass1_logits.topk(k, dim=-1)
        score_rows = topk_vals
        h_slots = h_base.view(b, block, h)[:, 1:, :].contiguous().reshape(b * (block - 1), h)
        hn = torch.empty_like(h_slots)
        torch.library.wrap_triton(_rmsnorm_weight_kernel)[(b * (block - 1),)](
            h_slots, self.tail_h_norm_w, hn,
            ROW_STRIDE=h, H=h, EPS=self.bridge_eps, num_warps=8,
        )
        g_h_all = self.h_proj(hn)
        u_h_all = self.u_proj(hn)
        y_prev = topk_ids.view(b, block, k)[:, 0, 0].contiguous()
        for j in range(1, block):
            en = torch.empty((b, h), dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_tail_embed_norm_kernel)[(b,)](
                self.embed_weight, y_prev, self.tail_embed_norm_w, en,
                H=h, EPS=self.bridge_eps, num_warps=8,
            )
            g_e = self.gate_e(en)
            u_e = self.up_e(en)
            gate = (g_h_all.view(b, block - 1, h)[:, j - 1, :].float() + g_e.float()).to(torch.bfloat16)
            up = (u_h_all.view(b, block - 1, h)[:, j - 1, :].float() + u_e.float()).to(torch.bfloat16)
            act = torch.empty((b, h), dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_silu_mul_kernel)[(b,)](gate, up, act, N=h, num_warps=8)
            down_out = self.down(act)
            h_corr = torch.empty((b, h), dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_tail_align_kernel)[(b,)](
                h_base, down_out, self.tail_ts1, h_corr,
                B=b, H=h, BLOCK=1024, J=j, num_warps=8,
            )
            cand_ids = topk_ids.view(b, block, k)[:, j, :].contiguous()
            scores = torch.empty((b, k), dtype=torch.float32, device=device)
            torch.library.wrap_triton(_tail_cand_dot_kernel)[(b, k)](
                h_corr, cand_ids, self.head_full, scores,
                H=h, K=k, VOCAB=vocab, BLOCK=1024, num_warps=4,
            )
            y_next = torch.empty((b,), dtype=torch.int64, device=device)
            torch.library.wrap_triton(_argmax_gather_kernel)[(b,)](
                scores, cand_ids, y_next, K=k, num_warps=4,
            )
            y_prev = y_next
            score_rows.view(b, block, k)[:, j, :].copy_(scores.to(torch.bfloat16))
        logits = torch.full((tokens, vocab), -1.0e4, dtype=torch.bfloat16, device=device)
        torch.library.wrap_triton(_scatter_topk_logits_kernel)[(tokens, triton.cdiv(k, 128))](
            logits, topk_ids, score_rows, VOCAB=vocab, K=k, num_warps=4,
        )
        return logits
