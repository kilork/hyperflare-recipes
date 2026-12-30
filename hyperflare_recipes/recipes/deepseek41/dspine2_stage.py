# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared native DSpine2 stage: mHC, hybrid shared-KV attention, MoE, and spine hop."""

from __future__ import annotations

import torch
import triton

from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.mhc import (
    MHCScratch,
    MHCWeights,
    PreparedMHC,
    PreparedMHCPost,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dspine2_context import _bf16_add_kernel
from .dspine2_draft_kernels import (
    _draft_kv_norm_rope_fp8_kernel,
    _draft_q_norm_rope_kernel,
    _dspine2_mqa_kernel,
    _mhc_post_combine_kernel,
)


def _mhc_weights(stage, kind: str, norm: str) -> MHCWeights:
    residual = stage.residual
    return MHCWeights(
        residual[f"hc_{kind}_fn"],
        residual[f"hc_{kind}_scale"],
        residual[f"hc_{kind}_base"],
        residual[norm + ".weight"],
    )


class PreparedDSpine2Stage:
    """One DSpine2 stage bound to a fixed draft block shape."""

    def __init__(self, index, weights, shard, metadata, pool, *, session, name, workspace,
                 runtime, coordinator, examples=None):
        del examples
        self.index = index
        self.weights = weights
        self.pool = pool
        draft = weights.draft
        stage = draft.stages[index]
        g = draft.geometry
        text = weights.config.text
        self.batch = int(metadata.starts.numel())
        self.tokens = int(metadata.token_ids.numel())
        self.block = self.tokens // self.batch
        self.hidden = int(g.hidden_size)
        self.eps = float(text["rms_norm_eps"])
        self.hc_eps = float(text.get("hc_eps", 1e-6))
        self.sinkhorn_iters = int(text.get("hc_sinkhorn_iters", 20))
        self.swiglu_limit = float(text["swiglu_limit"])
        self.routed_scaling_factor = float(text["routed_scaling_factor"])
        self.sparse_topk = int(draft.config.sparse_topk)
        self.local_groups = g.o_groups // shard.world_size
        self.local_heads = self.local_groups * g.heads_per_group
        self.qkv_width = int(g.q_lora_rank + g.head_dim)
        self.q_lora_rank = int(g.q_lora_rank)
        self.head_dim = int(g.head_dim)
        self.group_width = int(g.group_width)
        self.o_lora_rank = int(g.o_lora_rank)
        self.thread = int(g.moe_intermediate_size)
        local_inter = shard.partition(int(g.moe_intermediate_size), alignment=32)
        self.local_inter = local_inter[1] - local_inter[0]
        device = metadata.token_ids.device

        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        for tensor in (
            stage.attention["qkv_a"], stage.attention["q_b"], stage.attention["output"],
            stage.attention["q_norm"], stage.attention["kv_norm"], stage.attention["sink"],
            stage.experts.router, stage.experts.correction, stage.experts.experts,
            stage.experts.shared.gate_up, stage.experts.shared.down,
        ):
            if isinstance(tensor, torch.Tensor):
                record_numeric_tensor(tensor)
        for tensor in stage.residual.values():
            record_numeric_tensor(tensor)

        streams_tpl = zeros((self.tokens, 4, self.hidden))
        pre_mix_tpl = zeros((self.tokens, 4), dtype=torch.float32)
        pre_out_tpl = torch.empty_like(pre_mix_tpl)
        mhc_scratch = MHCScratch.allocate(self.tokens, self.hidden, device)
        self.attn_hc = PreparedMHC(
            (streams_tpl,), _mhc_weights(stage, "attn", "attn_norm"), mhc_scratch,
            session=session, name=name + ".attn_hc", workspace=workspace,
            rms_eps=self.eps, hc_eps=self.hc_eps, sinkhorn_iters=self.sinkhorn_iters,
            norm_eps=self.eps, pre_mix=pre_mix_tpl, pre_out=pre_out_tpl,
        ).functional()
        ffn_scratch = MHCScratch.allocate(self.tokens, self.hidden, device)
        self.has_spine = index in g.qsp_hop_stages
        if self.has_spine:
            self.ffn_hc = PreparedMHC(
                (streams_tpl,), _mhc_weights(stage, "ffn", "ffn_norm"), ffn_scratch,
                session=session, name=name + ".ffn_hc", workspace=workspace,
                rms_eps=self.eps, hc_eps=self.hc_eps, sinkhorn_iters=self.sinkhorn_iters,
                norm_eps=self.eps, pre_mix=pre_mix_tpl, pre_out=pre_out_tpl,
            ).functional()
        else:
            self.ffn_hc = PreparedMHC(
                (zeros((self.tokens, self.hidden)), streams_tpl,
                 zeros((self.tokens, 4), dtype=torch.float32),
                 zeros((self.tokens, 4, 4), dtype=torch.float32)),
                _mhc_weights(stage, "ffn", "ffn_norm"), ffn_scratch,
                session=session, name=name + ".ffn_hc", workspace=workspace,
                rms_eps=self.eps, hc_eps=self.hc_eps, sinkhorn_iters=self.sinkhorn_iters,
                norm_eps=self.eps, pre_mix=pre_mix_tpl, pre_out=pre_out_tpl,
            ).functional()
        post_tpl = zeros((self.tokens, 4), dtype=torch.float32)
        comb_tpl = zeros((self.tokens, 4, 4), dtype=torch.float32)
        self.ffn_post = PreparedMHCPost(
            zeros((self.tokens, self.hidden)), streams_tpl, post_tpl, comb_tpl,
            zeros((self.tokens, 4, self.hidden)),
            session=session, name=name + ".ffn_post",
        ).functional()

        norm_tpl = zeros((self.tokens, self.hidden))
        qkv_tpl = zeros((self.tokens, self.qkv_width))
        self.qkv = prepare_projection(
            norm_tpl, stage.attention["qkv_a"], qkv_tpl,
            session=session, name=name + ".qkv", workspace=workspace, activation_mode="auto",
        ).functional(session=session)
        q_low_tpl = zeros((self.tokens, self.q_lora_rank))
        self.q_norm = PreparedRMSNorm(
            q_low_tpl, stage.attention["q_norm"], zeros((self.tokens, self.q_lora_rank)),
            eps=self.eps, session=session, name=name + ".q_norm",
        ).functional()
        q_b_tpl = zeros((self.tokens, self.local_heads * self.head_dim))
        self.q_b = prepare_projection(
            q_low_tpl, stage.attention["q_b"], q_b_tpl,
            session=session, name=name + ".q_b", workspace=workspace, activation_mode="auto",
        ).functional(session=session)
        attn_tpl = zeros((self.tokens, self.local_heads, self.head_dim))
        partial_tpl = zeros((self.tokens, self.hidden))
        full_tpl = zeros((self.tokens, self.hidden))
        self.token_offsets = persistent_copy(torch.arange(self.tokens, dtype=torch.int64, device=device))
        record_numeric_tensor(self.token_offsets)
        self.output_proj = PreparedGroupedOutputProjection(
            attn_tpl, stage.attention["output"], partial_tpl,
            session=session, name=name + ".output", workspace=workspace,
            inv_rope=True, heads_per_group=g.heads_per_group, nope_dim=448, rope_dim=64,
            positions=self.token_offsets,
            cos_sin_cache=torch.zeros((self.tokens, 64), dtype=torch.float32, device=device),
        ).functional(session=session)
        self.attn_reduce = PreparedAllReduce(
            partial_tpl, full_tpl, runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".attn_reduce", has_addend=False,
        ).functional(session=session)

        router_logits_tpl = zeros((self.tokens, g.num_routed_experts), dtype=torch.float32)
        self.router_proj = prepare_projection(
            norm_tpl, stage.experts.router, router_logits_tpl,
            session=session, name=name + ".router_proj", workspace=workspace,
        ).functional(session=session)
        router_scratch = RouterScratch.allocate(
            self.tokens, device, experts=g.num_routed_experts, top_k=g.num_experts_per_tok
        )
        self.router = PreparedRouter(
            router_logits_tpl, router_scratch, session=session, name=name + ".router",
            score_func="sqrtsoftplus", renormalize=True,
            routed_scaling_factor=self.routed_scaling_factor,
            correction_bias=stage.experts.correction,
        ).functional(session=session)
        routed_tpl = zeros((self.tokens, self.hidden))
        self.experts = PreparedRoutedExperts(
            norm_tpl, stage.experts.experts, router_scratch.ids, router_scratch.weights,
            routed_tpl, session=session, name=name + ".experts", workspace=workspace,
            router_plan=self.router.plan,
        ).functional(session=session)
        mlp_scratch = MLPScratch.allocate(self.tokens, self.hidden, self.local_inter, device)
        self.shared = PreparedMLP(
            norm_tpl, stage.experts.shared, mlp_scratch.gate_up, mlp_scratch.intermediate,
            mlp_scratch.output, session=session, name=name + ".shared", workspace=workspace,
            swiglu_limit=self.swiglu_limit, round_silu=False, activation_mode="auto",
        ).functional(session=session)
        self.mlp_reduce = PreparedAllReduce(
            zeros((self.tokens, self.hidden)), zeros((self.tokens, self.hidden)),
            runtime=runtime, coordinator=coordinator, session=session,
            name=name + ".mlp_reduce", has_addend=False,
        ).functional(session=session)
        self.sink = stage.attention["sink"]
        record_numeric_tensor(self.sink)

    def forward(self, streams, pre_mix, *, positions, angles, anchor_ids, anchor_positions,
                state_rows, global_kv, global_valid, windows, spine):
        tokens, block, h = self.tokens, self.block, self.hidden
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, normed = self.attn_hc(streams, pre_mix=pre_mix, pre_out=attn_mix)
        qkv = self.qkv(normed)
        qn = self.q_norm(qkv[:, : self.q_lora_rank])
        q_raw = self.q_b(qn)
        q = torch.empty((tokens, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=streams.device)
        torch.library.wrap_triton(_draft_q_norm_rope_kernel)[(tokens, self.local_heads)](
            q_raw, angles, q,
            ROW_STRIDE=self.local_heads * self.head_dim, HEAD_STRIDE=self.head_dim,
            HEADS=self.local_heads, EPS=self.eps, num_warps=4,
        )
        draft_kv = torch.empty((tokens, self.head_dim), dtype=torch.bfloat16, device=streams.device)
        kv_norm = self.weights.draft.stages[self.index].attention["kv_norm"]
        torch.library.wrap_triton(_draft_kv_norm_rope_fp8_kernel)[(tokens,)](
            qkv[:, self.q_lora_rank :], kv_norm,
            angles, draft_kv, KV_STRIDE=self.qkv_width, EPS=self.eps, num_warps=4,
        )
        attn_o = torch.empty_like(q)
        torch.library.wrap_triton(_dspine2_mqa_kernel)[
            (self.batch, triton.cdiv(block * self.local_heads, 16))
        ](
            q, windows[self.index], state_rows, anchor_positions, global_kv, global_valid,
            draft_kv, self.sink, attn_o,
            RING_STRIDE=int(windows[self.index].stride(0)), BLOCK_SIZE=block, H_LOCAL=self.local_heads,
            WIN_W=128, GLOB_W=self.sparse_topk, CAUSAL_BLOCK=True, num_warps=8, num_stages=1,
        )
        partial = self.output_proj(attn_o, positions=self.token_offsets, cos_sin_cache=angles)
        attn_out = self.attn_reduce(partial)
        next_pre = torch.empty_like(pre_mix)
        if self.has_spine:
            streams_post = torch.empty_like(streams)
            h_pre = torch.empty((tokens, h), dtype=torch.bfloat16, device=streams.device)
            torch.library.wrap_triton(_mhc_post_combine_kernel)[(tokens, h // 1024)](
                attn_out, streams, post, comb, attn_mix, streams_post, h_pre,
                X_S0=h, S_S0=4 * h, S_S1=h, PRE_S0=4, H=h, BLOCK_D=1024, num_warps=4,
            )
            if self.block > 1:
                spine.run(h_pre, anchor_ids, streams_post, attn_mix)
            res_streams, post_f, comb_f, norm_f = self.ffn_hc(
                streams_post, pre_mix=attn_mix, pre_out=next_pre
            )
        else:
            res_streams, post_f, comb_f, norm_f = self.ffn_hc(
                attn_out, residual, post, comb, pre_mix=attn_mix, pre_out=next_pre
            )
        router_logits = self.router_proj(norm_f)
        routes = self.router(router_logits)
        routed = self.experts(source=norm_f, ids=routes.ids, weights=routes.weights)
        shared = self.shared(norm_f)
        partial_mlp = torch.empty_like(routed)
        torch.library.wrap_triton(_bf16_add_kernel)[(tokens,)](routed, shared, partial_mlp, H=h, num_warps=8)
        mlp_out = self.mlp_reduce(partial_mlp)
        streams_next = self.ffn_post(mlp_out, res_streams, post_f, comb_f)
        return streams_next, next_pre
