# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared native DSpine2-B8 draft forward for resident TP4 GB10/SM121 lanes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, prepare_projection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.rotary import CompressedRotary, PreparedRotaryAngles
from ignition.components.state import gather_rows
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import collapse_rmsnorm
from .dspine2_draft_kernels import (
    _load_global_kv_kernel,
    _silu_kernel,
)
from .dspine2_spine import PreparedDSpine2SpineHop
from .dspine2_stage import PreparedDSpine2Stage
from .dspine2_tail import PreparedDSpine2Tail, _DSpine2TailSelector


@dataclass(frozen=True)
class DSpine2DraftScratch:
    """Minimal per-round draft scratch token capacity."""

    tokens: int

    @classmethod
    def allocate(cls, tokens, samples, world, device, *, experts=128, top_k=3):
        del samples, world, device, experts, top_k
        return cls(int(tokens))

    def rows(self, tokens, samples):
        del samples
        return type(self)(int(tokens))


class PreparedDSpine2Draft:
    """Three-stage DSpine2 draft block proposal with own-SWA and shared target KV."""

    head = None
    lm_head = None
    recurrent = None
    recurrent_only = False
    shortlist_output = False
    logit_pre_sliced = False
    uniform_distribution_confidence = True

    def __init__(self, weights, scratch, metadata, pool, *, session, name, workspace,
                 runtime=None, vocabulary_runtime=None, coordinator=None, mla_compute_mode="auto",
                 vocabulary_parallel=False, examples=None, **kwargs):
        del scratch, vocabulary_runtime, mla_compute_mode, examples, kwargs
        self.vocabulary_parallel = bool(vocabulary_parallel)
        draft = weights.draft
        g = draft.geometry
        text = weights.config.text
        self.weights, self.pool, self.metadata = weights, pool, metadata
        self.b = int(metadata.starts.numel())
        self.tokens = int(metadata.token_ids.numel())
        self.block = self.tokens // self.b
        if not 1 <= self.block <= int(g.block_size):
            raise ValueError(
                f"DSpine2 draft block has {self.block} slots for {self.tokens} tokens and {self.b} batch rows"
            )
        self.hidden = int(g.hidden_size)
        self.vocab = int(g.vocab_size)
        self.eps = float(text["rms_norm_eps"])
        device = metadata.token_ids.device
        self.logit_shape = (self.tokens, self.vocab)
        self.logit_dtype = torch.bfloat16
        self.local_logit_shape = None
        self.local_logit_dtype = torch.bfloat16
        self.final_norm_w = draft.slot0["final_norm"]
        record_numeric_tensor(self.final_norm_w)

        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        emb_tpl = zeros((self.tokens, self.hidden))
        self.embedding = PreparedEmbedding(
            draft.embed_weight, metadata.token_ids, emb_tpl,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embed",
        ).functional(session=session, dynamic_inputs=True)
        slot0 = draft.slot0
        for tensor in slot0.values():
            if isinstance(tensor, torch.Tensor):
                record_numeric_tensor(tensor)
        slot_h_tpl = zeros((self.b, self.hidden))
        self.slot_enorm = PreparedRMSNorm(
            slot_h_tpl, slot0["enorm"], zeros((self.b, self.hidden)),
            eps=self.eps, session=session, name=name + ".slot_enorm",
        ).functional()
        self.slot_hnorm = PreparedRMSNorm(
            slot_h_tpl, slot0["hnorm"], zeros((self.b, self.hidden)),
            eps=self.eps, session=session, name=name + ".slot_hnorm",
        ).functional()
        self.ctx_enorm = PreparedRMSNorm(
            slot_h_tpl, slot0["ctx_enorm"], zeros((self.b, self.hidden)),
            eps=self.eps, session=session, name=name + ".ctx_enorm",
        ).functional()
        self.ctx_hnorm = PreparedRMSNorm(
            slot_h_tpl, slot0["ctx_hnorm"], zeros((self.b, self.hidden)),
            eps=self.eps, session=session, name=name + ".ctx_hnorm",
        ).functional()
        cat_tpl = zeros((self.b, 2 * self.hidden))
        self.slot_eh = prepare_projection(
            cat_tpl, slot0["eh_proj"], zeros((self.b, self.hidden)),
            session=session, name=name + ".slot_eh", workspace=workspace,
        ).functional(session=session)
        self.ctx_down = None
        self.ctx_up = None
        self.slot_embed = None
        if self.block > 1:
            ctx_down_weight = slot0["ctx_down"][: (self.block - 1) * 512]
            ctx_up_weight = slot0["ctx_up"][: self.block - 1]
            slot_embed = slot0["slot_embed"][:, : self.block - 1]
            if self.block < int(g.block_size):
                ctx_down_weight = persistent_copy(ctx_down_weight.contiguous())
                ctx_up_weight = persistent_copy(ctx_up_weight.contiguous())
                slot_embed = persistent_copy(slot_embed.contiguous())
                record_numeric_tensor(ctx_down_weight)
                record_numeric_tensor(ctx_up_weight)
                record_numeric_tensor(slot_embed)
            self.ctx_down = prepare_projection(
                cat_tpl, ctx_down_weight, zeros((self.b, (self.block - 1) * 512)),
                session=session, name=name + ".ctx_down", workspace=workspace,
            ).functional(session=session)
            self.ctx_up = BatchedUnquantizedProjection(
                zeros((self.block - 1, self.b, 512)), ctx_up_weight,
                zeros((self.block - 1, self.b, self.hidden)), major="n",
                session=session, name=name + ".ctx_up",
            ).functional(session=session)
            self.slot_embed = slot_embed
        self.slot_gate = slot0["gate"]
        if self.slot_embed is not None:
            record_numeric_tensor(self.slot_embed)
        record_numeric_tensor(self.slot_gate)

        rotary = CompressedRotary(weights.config, device)
        self.rotary = PreparedRotaryAngles(
            torch.zeros(self.tokens, dtype=torch.int64, device=device),
            rotary.frequencies[True], split=True,
        ).functional()
        self.swa_windows = tuple(pool.dspine2_swa(i) for i in range(g.stages))
        self.latent_page = pool.pages["layer20.latent_page"]
        self.sparse_region = pool.dspine2_sparse
        for region in (*self.swa_windows, self.sparse_region, self.latent_page):
            record_numeric_tensor(region)
        self.stages = tuple(
            PreparedDSpine2Stage(
                i, weights, weights.shard, metadata, pool,
                session=session, name=f"{name}.stage{i}", workspace=workspace,
                runtime=runtime, coordinator=coordinator,
            )
            for i in range(g.stages)
        )
        u_state = persistent_copy(torch.zeros(
            (self.b, self.block, int(g.spine_dim)), dtype=torch.float32, device=device
        ))
        record_numeric_tensor(u_state)
        self.spines = ({} if self.block == 1 else {
            stage_id: PreparedDSpine2SpineHop(
                weights, metadata, hop=hop, session=session,
                name=f"{name}.spine{hop}", workspace=workspace, u_state=u_state, device=device,
            )
            for hop, stage_id in enumerate(g.qsp_hop_stages)
        })
        self.tail = PreparedDSpine2Tail(
            weights, metadata, session=session, name=name + ".tail",
            workspace=workspace, device=device, runtime=runtime, coordinator=coordinator,
            vocabulary_parallel=self.vocabulary_parallel,
        )
        self.selector = _DSpine2TailSelector(self.tail)
        if self.vocabulary_parallel:
            self.local_cols = int(self.tail.local_cols)
            self.logit_shape = (self.tokens, self.local_cols)
            self.local_logit_shape = self.logit_shape

    def release_outputs(self):
        return None

    def __call__(self, metadata):
        b, block, h, tokens = self.b, self.block, self.hidden, self.tokens
        device = metadata.token_ids.device
        emb_packed = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        raw_emb = torch.index_select(emb_packed, 0, metadata.sample_indices).view(b, block, h)
        token_rows = metadata.token_ids.index_select(0, metadata.sample_indices).view(b, block)
        anchor_ids = token_rows[:, 0].contiguous()
        positions = metadata.positions.index_select(0, metadata.sample_indices)
        anchor_positions = torch.where(
            metadata.lengths > 0, metadata.starts, torch.zeros_like(metadata.starts)
        )
        valid = anchor_positions > 0
        raw_slot0 = raw_emb[:, 0, :].contiguous()
        last_hidden = torch.empty((b, h), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hidden, metadata.state_rows, last_hidden)
        en = self.slot_enorm(raw_slot0)
        hn = self.slot_hnorm(last_hidden)
        fused = self.slot_eh(torch.cat((en, hn), dim=-1))
        delta = fused.float() * self.slot_gate.float()
        delta = torch.where(valid[:, None], delta, torch.zeros_like(delta))
        slot0_fused = (raw_slot0.float() + delta).to(torch.bfloat16)
        blocks = torch.cat((slot0_fused.unsqueeze(1), raw_emb[:, 1:, :]), dim=1)
        if block > 1:
            anchor_rms = blocks[:, :1, :].float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
            slot_delta = anchor_rms * self.slot_embed.t().float().unsqueeze(0)
            blocks = torch.cat(
                (blocks[:, :1, :], (blocks[:, 1:, :].float() + slot_delta).to(torch.bfloat16)), dim=1
            )
            anchor_rms_raw = raw_slot0.float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
            ctx_e = self.ctx_enorm(raw_slot0)
            ctx_h = self.ctx_hnorm(last_hidden)
            ctx_h = torch.where(valid[:, None], ctx_h, torch.zeros_like(ctx_h))
            latent = self.ctx_down(torch.cat((ctx_e, ctx_h), dim=-1))
            act = torch.empty_like(latent)
            torch.library.wrap_triton(_silu_kernel)[(b,)](latent, act, N=(block - 1) * 512, num_warps=8)
            latents = act.view(b, block - 1, 512).transpose(0, 1).contiguous()
            deltas = self.ctx_up(latents).transpose(0, 1).float()
            prior = anchor_rms_raw.unsqueeze(1) * deltas
            blocks = torch.cat(
                (blocks[:, :1, :], (blocks[:, 1:, :].float() + prior).to(torch.bfloat16)), dim=1
            )
        streams = blocks.reshape(tokens, h)[:, None, :].expand(-1, 4, -1).contiguous()
        pre_mix = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
        pre_mix[:, 0].fill_(1.0)
        angles = self.rotary(positions)
        sparse_k = int(self.weights.draft.config.sparse_topk)
        global_kv = torch.empty((b, sparse_k, 512), dtype=torch.bfloat16, device=device)
        global_valid = torch.empty((b, sparse_k), dtype=torch.int8, device=device)
        torch.library.wrap_triton(_load_global_kv_kernel)[(b, sparse_k)](
            self.sparse_region, metadata.state_rows, anchor_positions,
            self.latent_page, global_kv.view(torch.int32), global_valid,
            int(self.sparse_region.stride(0)),
            PAGE_STRIDE=int(self.latent_page.stride(0)),
            NUM_PAGES=int(self.latent_page.shape[0]),
            K=sparse_k, PAGE_SIZE=128, num_warps=4,
        )
        for i, stage in enumerate(self.stages):
            streams, pre_mix = stage.forward(
                streams, pre_mix, positions=positions, angles=angles, anchor_ids=anchor_ids,
                anchor_positions=anchor_positions, state_rows=metadata.state_rows,
                global_kv=global_kv, global_valid=global_valid, windows=self.swa_windows,
                spine=self.spines.get(i),
            )
        _, h_base = collapse_rmsnorm(
            streams, pre_mix, self.final_norm_w, self.eps, write_unnormed=True
        )
        logits, features = self.tail(h_base)
        return logits, features
