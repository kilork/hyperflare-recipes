# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Pass-1 Top-K + hoisted 7-step SwiGLU tail for native DSpine2."""

from __future__ import annotations

import torch
import triton

from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.linear import prepare_projection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dspine2_draft_kernels import (
    _argmax_gather_kernel,
    _rmsnorm_weight_kernel,
    _scatter_local_topk_logits_kernel,
    _scatter_topk_logits_kernel,
    _tail_align_kernel,
    _tail_cand_dot_fp8_kernel,
    _tail_cand_dot_kernel,
    _tail_embed_norm_kernel,
    _tail_swiglu_add_kernel,
)


class PreparedDSpine2Tail:
    """Pass-1 top-k followed by the slot 0..7 autoregressive SwiGLU tail."""

    def __init__(self, weights, metadata, *, session, name, workspace, device,
                 runtime=None, coordinator=None, vocabulary_parallel=False):
        draft = weights.draft
        g = draft.geometry
        bridge = draft.bridge
        shared = draft.shared
        self.weights = weights
        self.b = int(metadata.starts.numel())
        self.tokens = int(metadata.token_ids.numel())
        self.block = self.tokens // self.b
        self.hidden = int(g.hidden_size)
        self.vocab = int(g.vocab_size)
        self.k_cand = int(draft.config.pass1_topk_cand)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.vocab_start = 0
        self.local_cols = self.vocab
        self.vocab_valid = self.vocab
        self.vocab_start_t = persistent_copy(torch.zeros(1, dtype=torch.int64, device=device))
        record_numeric_tensor(self.vocab_start_t)
        self.embed_weight = draft.embed_weight
        self.head_full = draft.head_full
        self.head_fp8 = shared.get("head_fp8")
        self.head_scale = shared.get("head_scale")
        self.eps = float(weights.config.text["rms_norm_eps"])
        self.bridge_eps = 1e-6
        rows = self.b * max(self.block - 1, 1)

        record_numeric_tensor(self.head_full)
        record_numeric_tensor(self.embed_weight)
        if self.head_fp8 is not None:
            record_numeric_tensor(self.head_fp8)
            record_numeric_tensor(self.head_scale)

        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        h_base_tpl = zeros((self.tokens, self.hidden))
        shard = getattr(weights, "shard", None)
        world = int(shard.world_size) if shard is not None else 1
        head_local = shared.get("head_local")
        target_head = getattr(weights, "head", None)
        use_local = (
            head_local is not None
            and shard is not None
            and target_head is not None
            and (world == 1 or runtime is not None)
        )
        self.use_local_pass1 = bool(use_local)
        self.pass1_local = None
        self.pass1_roll_local = None
        self.pass1_full = None
        self.pass1_gather = None
        if self.use_local_pass1:
            self.world = world
            self.local_cols = int(target_head.shape[0])
            vocab_start = int(shard.rank) * self.local_cols
            self.vocab_start = vocab_start
            self.vocab_start_t.fill_(vocab_start)
            self.vocab_valid = max(
                0, min(self.vocab, vocab_start + self.local_cols) - vocab_start
            )
            local_logits_tpl = zeros((self.tokens, self.local_cols))
            self.pass1_local = prepare_projection(
                h_base_tpl, head_local, local_logits_tpl,
                session=session, name=name + ".pass1_local", workspace=workspace,
            ).functional(session=session)
            if self.block > 1:
                roll_tpl = zeros((self.b, self.hidden))
                roll_logits_tpl = zeros((self.b, self.local_cols))
                self.pass1_roll_local = prepare_projection(
                    roll_tpl, head_local, roll_logits_tpl,
                    session=session, name=name + ".pass1_roll_local", workspace=workspace,
                ).functional(session=session)
            if world > 1:
                packet_width = 3 * self.k_cand
                row_bytes = packet_width * 2
                max_bytes = getattr(runtime, "max_gather_bytes", None)
                if isinstance(max_bytes, int) and max_bytes > 0 and self.tokens * row_bytes > max_bytes:
                    step = max(1, max_bytes // row_bytes)
                    bounds = tuple(
                        (start, min(start + step, self.tokens))
                        for start in range(0, self.tokens, step)
                    )
                else:
                    bounds = ((0, self.tokens),)
                gathers = []
                for index, (begin, end) in enumerate(bounds):
                    chunk_rows = end - begin
                    send_tpl = torch.empty(
                        (chunk_rows, packet_width), dtype=torch.bfloat16, device=device
                    )
                    gathered_tpl = torch.empty(
                        (chunk_rows, world * packet_width), dtype=torch.bfloat16, device=device
                    )
                    gathers.append((
                        begin, end,
                        PreparedAllGather(
                            send_tpl, gathered_tpl, runtime=runtime, session=session,
                            coordinator=coordinator,
                            name=name + f".pass1_gather.{index}",
                        ).functional(session=session),
                    ))
                self.pass1_gather = tuple(gathers)
        else:
            logits_tpl = zeros((self.tokens, self.vocab))
            self.pass1_full = prepare_projection(
                h_base_tpl, self.head_full, logits_tpl,
                session=session, name=name + ".pass1_full", workspace=workspace,
            ).functional(session=session)

        hn_tpl = zeros((rows, self.hidden))
        self.gu_h = prepare_projection(
            hn_tpl, shared["tail_gu_h"], zeros((rows, 2 * self.hidden)),
            session=session, name=name + ".gu_h", workspace=workspace,
        ).functional(session=session)
        self.roll_gu_h = None
        if self.block > 2:
            self.roll_gu_h = prepare_projection(
                zeros((self.b, self.hidden)), shared["tail_gu_h"],
                zeros((self.b, 2 * self.hidden)),
                session=session, name=name + ".roll_gu_h", workspace=workspace,
            ).functional(session=session)
        en_tpl = zeros((self.b, self.hidden))
        self.gu_e = prepare_projection(
            en_tpl, shared["tail_gu_e"], zeros((self.b, 2 * self.hidden)),
            session=session, name=name + ".gu_e", workspace=workspace,
        ).functional(session=session)
        self.down = prepare_projection(
            zeros((self.b, self.hidden)), shared["tail_down"],
            zeros((self.b, self.hidden)),
            session=session, name=name + ".tail_down", workspace=workspace,
        ).functional(session=session)
        for tensor in (
            bridge["tail_h_norm"], bridge["tail_embed_norm"], bridge["tail_scales"],
        ):
            record_numeric_tensor(tensor)
        self.tail_h_norm_w = bridge["tail_h_norm"]
        self.tail_embed_norm_w = bridge["tail_embed_norm"]
        self.tail_ts1 = bridge["tail_scales"][1:2]

    def _pass1(self, h_base):
        b, block, h, tokens, k = self.b, self.block, self.hidden, self.tokens, self.k_cand
        device = h_base.device
        if not self.use_local_pass1:
            pass1_logits = self.pass1_full(h_base)
            return pass1_logits.topk(k, dim=-1)
        local_logits = self.pass1_local(h_base)
        if self.vocab_valid < self.local_cols:
            local_logits = torch.where(
                torch.arange(self.local_cols, device=device) < self.vocab_valid,
                local_logits,
                torch.full_like(local_logits, -1.0e4),
            )
        local_vals, local_ids = local_logits.topk(k, dim=-1)
        if self.world == 1:
            return local_vals, local_ids
        ids_i32 = local_ids.to(torch.int32)
        send = torch.cat((local_vals, ids_i32.view(torch.bfloat16)), dim=1)
        if len(self.pass1_gather) == 1:
            gathered = self.pass1_gather[0][2](send)
        else:
            gathered = torch.cat([
                gather(send[begin:end])
                for begin, end, gather in self.pass1_gather
            ], dim=0)
        packed = gathered.view(tokens, self.world, 3 * k)
        values = packed[:, :, :k].contiguous().view(tokens, self.world * k)
        ids = packed[:, :, k:].contiguous().view(torch.int32).view(tokens, self.world * k)
        merged_vals, positions = values.topk(k, dim=-1)
        merged_local = ids.gather(1, positions).to(torch.int64)
        merged_ids = merged_local + (positions // k) * self.local_cols
        return merged_vals, merged_ids

    def __call__(self, h_base):
        b, block, h, tokens, vocab, k = (
            self.b, self.block, self.hidden, self.tokens, self.vocab, self.k_cand
        )
        device = h_base.device
        topk_vals, topk_ids = self._pass1(h_base)
        gu_h_all = None
        if block > 1:
            h_slots = h_base.view(b, block, h)[:, 1:, :].contiguous().reshape(b * (block - 1), h)
            hn = torch.empty_like(h_slots)
            torch.library.wrap_triton(_rmsnorm_weight_kernel)[(b * (block - 1),)](
                h_slots, self.tail_h_norm_w, hn,
                ROW_STRIDE=h, H=h, EPS=self.bridge_eps, num_warps=8,
            )
            gu_h_all = self.gu_h(hn)
        if self.vocabulary_parallel:
            logits = torch.full((tokens, self.local_cols), -1.0e4, dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_scatter_local_topk_logits_kernel)[(tokens, triton.cdiv(k, 128))](
                logits, topk_ids, topk_vals, self.vocab_start_t,
                LOCAL=self.local_cols, VOCAB=vocab, K=k, num_warps=4,
            )
        else:
            logits = torch.full((tokens, vocab), -1.0e4, dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_scatter_topk_logits_kernel)[(tokens, triton.cdiv(k, 128))](
                logits, topk_ids, topk_vals, VOCAB=vocab, K=k, num_warps=4,
            )
        features = {
            "h_base": h_base,
            "topk_ids": topk_ids.reshape(b, block, k),
            "gu_h_all": gu_h_all,
        }
        return logits, features

    def _step_hidden(self, features, j, predecessor):
        b, block, h, vocab = self.b, self.block, self.hidden, self.vocab
        h_base = features["h_base"]
        device = h_base.device
        pre = predecessor.to(torch.long).clamp(0, vocab - 1).contiguous()
        en = torch.empty((b, h), dtype=torch.bfloat16, device=device)
        torch.library.wrap_triton(_tail_embed_norm_kernel)[(b,)](
            self.embed_weight, pre, self.tail_embed_norm_w, en,
            H=h, EPS=self.bridge_eps, num_warps=8,
        )
        gu_e = self.gu_e(en)
        shared = block == 1
        align_base = h_base
        align_slots = self.block
        if block == 1:
            gu_h = features.get("gu_h0")
            if gu_h is None:
                hn = torch.empty((b, h), dtype=torch.bfloat16, device=device)
                torch.library.wrap_triton(_rmsnorm_weight_kernel)[(b,)](
                    h_base, self.tail_h_norm_w, hn,
                    ROW_STRIDE=h, H=h, EPS=self.bridge_eps, num_warps=8,
                )
                gu_h = self.gu_h(hn)
                features["gu_h0"] = gu_h
        elif j >= block:
            # Deeper than the draft block's trunk slots: roll the tail state
            # forward from the previous corrected hidden instead of clamping
            # back onto the last trunk slot.
            h_cur = features.get("tail_h_prev")
            if h_cur is None:
                h_cur = h_base.view(b, block, h)[:, block - 1, :].contiguous()
            hn = torch.empty((b, h), dtype=torch.bfloat16, device=device)
            torch.library.wrap_triton(_rmsnorm_weight_kernel)[(b,)](
                h_cur, self.tail_h_norm_w, hn,
                ROW_STRIDE=h, H=h, EPS=self.bridge_eps, num_warps=8,
            )
            gu_h = self.gu_h(hn) if self.roll_gu_h is None else self.roll_gu_h(hn)
            shared = True
            align_base = h_cur
            align_slots = 1
        else:
            gu_h = features["gu_h_all"]
        act = torch.empty((b, h), dtype=torch.bfloat16, device=device)
        swiglu_j = min(j, block - 1) if block > 1 else j
        torch.library.wrap_triton(_tail_swiglu_add_kernel)[(b,)](
            gu_h, gu_e, act, H=h, B=block, J=swiglu_j, SHARED=shared, num_warps=8,
        )
        down_out = self.down(act)
        h_corr = torch.empty((b, h), dtype=torch.bfloat16, device=device)
        torch.library.wrap_triton(_tail_align_kernel)[(b,)](
            align_base, down_out, self.tail_ts1, h_corr,
            SLOTS=align_slots, H=h, BLOCK=1024, J=j, num_warps=8,
        )
        if block > 1 and (j == block - 1 or j >= block):
            features["tail_h_prev"] = h_corr
        return h_corr

    def _step_candidate_scores(self, features, j, predecessor):
        b, block, h, vocab, k = (
            self.b, self.block, self.hidden, self.vocab, self.k_cand
        )
        h_corr = self._step_hidden(features, j, predecessor)
        topk_ids = features["topk_ids"]
        slot = min(j, block - 1)
        cand_ids = topk_ids[:, slot, :].contiguous()
        scores = torch.empty((b, k), dtype=torch.float32, device=h_corr.device)
        if self.head_fp8 is not None:
            torch.library.wrap_triton(_tail_cand_dot_fp8_kernel)[(b, k)](
                h_corr, cand_ids, self.head_fp8, self.head_scale, scores,
                H=h, K=k, VOCAB=vocab, BLOCK=1024, num_warps=4,
            )
        else:
            torch.library.wrap_triton(_tail_cand_dot_kernel)[(b, k)](
                h_corr, cand_ids, self.head_full, scores,
                H=h, K=k, VOCAB=vocab, BLOCK=1024, num_warps=4,
            )
        return cand_ids, scores

    def step_logits(self, features, j, predecessor):
        """Score one tail slot conditioned on the sampled predecessor token."""
        b, vocab, k = self.b, self.vocab, self.k_cand
        device = features["h_base"].device
        cand_ids, scores = self._step_candidate_scores(features, j, predecessor)
        logits = torch.full((b, vocab), -1.0e4, dtype=torch.float32, device=device)
        torch.library.wrap_triton(_scatter_topk_logits_kernel)[(b, triton.cdiv(k, 128))](
            logits, cand_ids, scores, VOCAB=vocab, K=k, num_warps=4,
        )
        return logits

    def step_local_logits(self, features, j, predecessor):
        """Score one tail slot into this rank's vocabulary shard."""
        if self.use_local_pass1 and (self.block == 1 or j >= self.block):
            h_corr = self._step_hidden(features, j, predecessor)
            if self.block == 1:
                return self.pass1_local(h_corr)
            return self.pass1_roll_local(h_corr)
        b, vocab, k = self.b, self.vocab, self.k_cand
        device = features["h_base"].device
        cand_ids, scores = self._step_candidate_scores(features, j, predecessor)
        logits = torch.full((b, self.local_cols), -1.0e4, dtype=torch.bfloat16, device=device)
        torch.library.wrap_triton(_scatter_local_topk_logits_kernel)[(b, triton.cdiv(k, 128))](
            logits, cand_ids, scores, self.vocab_start_t,
            LOCAL=self.local_cols, VOCAB=vocab, K=k, num_warps=4,
        )
        return logits

class _DSpine2TailSelector:
    """Feed tail logits per proposal position conditioned on the sampled predecessor."""

    def __init__(self, tail):
        self.tail = tail

    def apply(self, proposal_logits, predecessor, position, selector_features=None):
        if selector_features is None:
            raise ValueError("DSpine2 tail selector requires draft features")
        if position == 0:
            return proposal_logits
        return self.tail.step_logits(selector_features, position, predecessor)

    def apply_local(self, predecessor, position, selector_features=None):
        if selector_features is None:
            raise ValueError("DSpine2 tail selector requires draft features")
        return self.tail.step_local_logits(selector_features, position, predecessor)
