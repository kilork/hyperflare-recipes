# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared pre-MoE Top-16 soft-token spine hop for native DSpine2 stages."""

from __future__ import annotations

import torch
import triton

from hyperflare_recipes.components.linear import prepare_projection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dspine2_draft_kernels import (
    _rmsnorm_weight_kernel,
    _spine_act_kernel,
    _spine_attn_recur_kernel,
    _spine_hq_kernel,
    _spine_topm_embed_norm_kernel,
    _spine_write_lift_kernel,
)


class PreparedDSpine2SpineHop:
    """One hop of the 2-hop spine bridge (hop 0 on stage 1, hop 1 on stage 2)."""

    def __init__(self, weights, metadata, *, hop, session, name, workspace, u_state, device):
        g = weights.draft.geometry
        b = int(metadata.starts.numel())
        tokens = int(metadata.token_ids.numel())
        block = tokens // b
        rows = b * (block - 1)
        h = int(g.hidden_size)
        rank = int(g.spine_translator_rank)
        core_k = int(g.spine_core_k)
        top_m = int(g.spine_top_m)
        spine_dim = int(g.spine_dim)
        heads = int(g.spine_heads)
        self.weights, self.hop, self.b, self.block = weights, hop, b, block
        self.tokens, self.rows, self.hidden = tokens, rows, h
        self.u_state = u_state
        bridge = weights.draft.bridge
        shared = weights.draft.shared
        self.eps = 1e-6
        for tensor in (
            bridge["read_norms"][hop], bridge["state_norms"][hop], bridge["emb_norms"][hop],
            bridge["read_res_scales"], bridge["raw_inv_temp"], bridge["write_scales"],
            bridge["rec_gate_biases"], shared["lm_core"], shared["emb_core"],
            weights.draft.embed_weight,
        ):
            if isinstance(tensor, torch.Tensor):
                record_numeric_tensor(tensor)

        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        h_pre_tpl = zeros((tokens, h))
        h_snd_tpl = zeros((rows, h))
        hn_tpl = zeros((rows, h))
        gate_tpl = zeros((rows, rank))
        down_tpl = zeros((rows, rank))
        act_tpl = zeros((rows, rank))
        up_tpl = zeros((rows, h))
        hq_tpl = zeros((rows, h))
        core_tpl = zeros((rows, core_k))
        en_tpl = zeros((tokens, h))
        sn_tpl = zeros((tokens, h))
        q_tpl = zeros((tokens, spine_dim))
        k_tpl = zeros((tokens, spine_dim))
        v_tpl = zeros((tokens, spine_dim))
        u_tail_tpl = zeros((rows, spine_dim))
        write_tpl = zeros((rows, h))
        self.gate_proj = prepare_projection(
            hn_tpl, bridge["read_gate"][hop], gate_tpl,
            session=session, name=name + f".h{hop}.gate", workspace=workspace,
        ).functional(session=session)
        self.down_proj = prepare_projection(
            hn_tpl, bridge["read_down"][hop], down_tpl,
            session=session, name=name + f".h{hop}.down", workspace=workspace,
        ).functional(session=session)
        self.up_proj = prepare_projection(
            act_tpl, bridge["read_up"][hop], up_tpl,
            session=session, name=name + f".h{hop}.up", workspace=workspace,
        ).functional(session=session)
        self.core_proj = prepare_projection(
            hq_tpl, shared["lm_core"], core_tpl,
            session=session, name=name + f".h{hop}.core", workspace=workspace,
        ).functional(session=session)
        self.q_proj = prepare_projection(
            sn_tpl, bridge["pfx_q"], q_tpl,
            session=session, name=name + f".h{hop}.q", workspace=workspace,
        ).functional(session=session)
        self.k_proj = prepare_projection(
            en_tpl, bridge["pfx_k"], k_tpl,
            session=session, name=name + f".h{hop}.k", workspace=workspace,
        ).functional(session=session)
        self.v_proj = prepare_projection(
            en_tpl, bridge["pfx_v"], v_tpl,
            session=session, name=name + f".h{hop}.v", workspace=workspace,
        ).functional(session=session)
        self.write_proj = prepare_projection(
            u_tail_tpl, bridge["write_projs"][hop], write_tpl,
            session=session, name=name + f".h{hop}.write", workspace=workspace,
        ).functional(session=session)
        self.alibi = persistent_copy(torch.tensor(
            (0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0), dtype=torch.float32, device=device
        ))
        record_numeric_tensor(self.alibi)
        self.rec_bias = persistent_copy(bridge["rec_gate_biases"].reshape(-1)[:spine_dim].contiguous())
        record_numeric_tensor(self.rec_bias)
        self.top_m = top_m
        self.rank = rank
        self.spine_dim = spine_dim
        self.heads = heads
        self.core_k = core_k
        self.vocab = int(g.vocab_size)

    def run(self, h_pre, anchor_ids, streams, pre_mix):
        b, block, h, rows = self.b, self.block, self.hidden, self.rows
        h_snd = h_pre.view(b, block, h)[:, :-1].contiguous().reshape(rows, h)
        hn = torch.empty((rows, h), dtype=torch.bfloat16, device=h_pre.device)
        torch.library.wrap_triton(_rmsnorm_weight_kernel)[(rows,)](
            h_snd, self.weights.draft.bridge["read_norms"][self.hop], hn,
            ROW_STRIDE=h, H=h, EPS=self.eps, num_warps=8,
        )
        gate = self.gate_proj(hn)
        down = self.down_proj(hn)
        act = torch.empty((rows, self.rank), dtype=torch.bfloat16, device=h_pre.device)
        torch.library.wrap_triton(_spine_act_kernel)[(rows,)](gate, down, act, R=self.rank, num_warps=4)
        up = self.up_proj(act)
        hq = torch.empty((rows, h), dtype=torch.bfloat16, device=h_pre.device)
        rs = self.weights.draft.bridge["read_res_scales"][self.hop : self.hop + 1]
        torch.library.wrap_triton(_spine_hq_kernel)[(rows,)](
            hn, up, rs, hq, H=h, num_warps=8,
        )
        logits_core = self.core_proj(hq)
        top_vals, top_idx = logits_core.topk(self.top_m, dim=-1)
        en = torch.empty((self.tokens, h), dtype=torch.bfloat16, device=h_pre.device)
        beta_raw = self.weights.draft.bridge["raw_inv_temp"][self.hop : self.hop + 1]
        torch.library.wrap_triton(_spine_topm_embed_norm_kernel)[(self.tokens,)](
            anchor_ids, top_vals.contiguous(), top_idx.contiguous(), beta_raw,
            self.weights.draft.embed_weight, self.weights.draft.shared["emb_core"],
            self.weights.draft.bridge["emb_norms"][self.hop], en,
            B=block, H=h, TOP_M=self.top_m, CORE_K=self.core_k,
            VOCAB=self.vocab, EPS=self.eps, num_warps=8,
        )
        sn = torch.empty((self.tokens, h), dtype=torch.bfloat16, device=h_pre.device)
        torch.library.wrap_triton(_rmsnorm_weight_kernel)[(self.tokens,)](
            h_pre, self.weights.draft.bridge["state_norms"][self.hop], sn,
            ROW_STRIDE=h, H=h, EPS=self.eps, num_warps=8,
        )
        q = self.q_proj(sn)
        k = self.k_proj(en)
        v = self.v_proj(en)
        u_tail = torch.empty((rows, self.spine_dim), dtype=torch.bfloat16, device=h_pre.device)
        torch.library.wrap_triton(_spine_attn_recur_kernel)[(b, self.heads)](
            q, k, v, self.alibi, self.rec_bias, self.u_state, u_tail,
            B=block, RANK=self.spine_dim, HEADS=self.heads,
            HDIM=self.spine_dim // self.heads, IS_HOP1=(self.hop == 1), num_warps=2,
        )
        write_out = self.write_proj(u_tail)
        ws = self.weights.draft.bridge["write_scales"][self.hop : self.hop + 1]
        torch.library.wrap_triton(_spine_write_lift_kernel)[(self.tokens,)](
            h_pre, write_out, ws, streams, pre_mix,
            B=block, H=h, HC_MULT=4, num_warps=8,
        )
        return streams
