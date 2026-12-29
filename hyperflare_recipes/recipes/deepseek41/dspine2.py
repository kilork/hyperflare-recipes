# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone pure-PyTorch DSpine2-b8 draft forward (reference implementation)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .dspine2_math import (
    apply_rope,
    apply_rope_inverse,
    clamped_swiglu,
    context_slot_init,
    hc_head_collapse,
    lift_delta_to_streams,
    mhc_combine,
    mhc_mixes,
    mhc_post,
    position_cos_sin,
    precompute_cos_sin,
    quantize_cache_fp8,
    rms_norm,
    shared_kv_attention,
    slot0_fusion,
    slot_embed_blocks,
    sqrtsoftplus_topk,
)
from .dspine2_weights import DSpine2Geometry, DSpine2Weights

_BRIDGE_EPS = 1e-6
_ALIBI_8 = (0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0)


@dataclass
class DSpine2DraftOutput:
    hidden_post_hc: torch.Tensor
    h_base: torch.Tensor
    draft_tokens: torch.Tensor | None
    verify_ids: torch.Tensor | None
    topk_ids: torch.Tensor | None
    topk_logits: torch.Tensor | None
    streams: torch.Tensor
    stage_streams: tuple[torch.Tensor, ...]
    spine_states: tuple[torch.Tensor, ...]


class DSpine2DraftModel:
    """Reference DSpine2-b8 draft model over an explicit target KV context."""

    def __init__(
        self,
        weights: DSpine2Weights,
        *,
        full_embed_weight: torch.Tensor,
        full_lm_head_weight: torch.Tensor | None = None,
    ) -> None:
        weights.validate()
        self.weights = weights
        self.geometry = weights.geometry
        self.tensors = weights.tensors
        self.embed_weight = full_embed_weight
        self.lm_head_weight = full_lm_head_weight
        self.dtype = self.tensors["mtp.0.attn.wq_a.weight"].dtype
        if self.embed_weight.shape[-1] != self.geometry.hidden_size:
            raise ValueError("DSpine2 embedding hidden size mismatch")
        if full_lm_head_weight is not None and tuple(full_lm_head_weight.shape) != (
            self.geometry.vocab_size, self.geometry.hidden_size
        ):
            raise ValueError("DSpine2 lm_head shape mismatch")
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._core_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def _w(self, name: str) -> torch.Tensor:
        return self.tensors[name]

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        weight = self._w(name)
        return F.linear(x.to(weight.dtype), weight)

    def _norm(self, x: torch.Tensor, name: str, *, eps: float | None = None) -> torch.Tensor:
        return rms_norm(x, self._w(name), self.geometry.rms_norm_eps if eps is None else eps)

    def _head_norm(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        scale = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        return x * scale.to(x.dtype)

    def _cos_sin_for(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_pos = max(int(positions.max().item()) + 1 if positions.numel() else 1, 1)
        if self._rope_cache is None or self._rope_cache[0].shape[0] < max_pos:
            g = self.geometry
            cos, sin = precompute_cos_sin(
                g.rope_head_dim,
                max_pos,
                original_seq_len=g.rope_original_seq_len,
                base=g.compress_rope_theta,
                factor=g.rope_factor,
                beta_fast=g.rope_beta_fast,
                beta_slow=g.rope_beta_slow,
                device=positions.device,
            )
            self._rope_cache = (cos, sin)
        cos = self._rope_cache[0].to(positions.device)
        sin = self._rope_cache[1].to(positions.device)
        return position_cos_sin(positions, cos, sin)

    def _mhc_mixes(self, streams: torch.Tensor, name: str) -> tuple[torch.Tensor, ...]:
        g = self.geometry
        return mhc_mixes(
            streams,
            self._w(name + "_fn"),
            self._w(name + "_scale"),
            self._w(name + "_base"),
            hc_mult=g.hc_mult,
            rms_eps=g.rms_norm_eps,
            eps=g.hc_eps,
            sinkhorn_iters=g.hc_sinkhorn_iters,
        )

    def fuse_aux_hidden(
        self, h_l40: torch.Tensor, aux_hidden: torch.Tensor
    ) -> torch.Tensor:
        g = self.geometry
        if aux_hidden.shape[-2] != g.aux_layers:
            raise ValueError(f"DSpine2 expects {g.aux_layers} auxiliary target layers")
        parts = [
            rms_norm(
                aux_hidden[..., i, :].to(h_l40.dtype),
                self._w(f"aux_hidden_fusion.aux_norms.{i}.weight"),
                g.rms_norm_eps,
            )
            for i in range(g.aux_layers)
        ]
        aux_cat = torch.cat(parts, dim=-1)
        w_dtype = self._w("aux_hidden_fusion.down.weight").dtype
        a_lat = F.silu(F.linear(aux_cat.to(w_dtype), self._w("aux_hidden_fusion.down.weight")).float())
        gate_in = rms_norm(
            h_l40.to(w_dtype), self._w("aux_hidden_fusion.l40_norm.weight").to(w_dtype), g.rms_norm_eps
        )
        gate = torch.sigmoid(
            F.linear(gate_in, self._w("aux_hidden_fusion.gate.weight").to(w_dtype),
                     self._w("aux_hidden_fusion.gate.bias").to(w_dtype)).float()
        )
        delta = F.linear((a_lat * gate).to(w_dtype), self._w("aux_hidden_fusion.up.weight")).float()
        return (h_l40.float() + delta).to(h_l40.dtype)

    def project_hybrid_swa(self, final_hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Project target hidden states into per-stage own-SWA KV ``[stages, T, D]``."""
        g = self.geometry
        t = final_hidden.shape[0]
        pos = positions.reshape(-1)
        cos, sin = self._cos_sin_for(pos)
        out = []
        for stage in range(g.stages):
            p = f"mtp.{stage}.attn."
            x = rms_norm(
                final_hidden.to(self._w(p + "swa_in_norm.weight").dtype),
                self._w(p + "swa_in_norm.weight"),
                g.rms_norm_eps,
            )
            k = F.linear(x, self._w(p + "swa_wkv.weight"))
            k = rms_norm(k, self._w(p + "swa_kv_norm.weight"), g.rms_norm_eps)
            k = k * self._w(p + "swa_gate").to(k.dtype)
            k = apply_rope(k, cos, sin)
            out.append(k.view(t, g.head_dim))
        return torch.stack(out, dim=0)

    def _stage_attention(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        stage: int,
        window_kv: torch.Tensor,
        window_visible: torch.Tensor,
        global_kv: torch.Tensor,
        global_visible: torch.Tensor,
    ) -> torch.Tensor:
        g = self.geometry
        p = f"mtp.{stage}.attn."
        bs, block = positions.shape
        t = bs * block
        x_flat = x.reshape(t, g.hidden_size)
        pos_flat = positions.reshape(-1)
        cos, sin = self._cos_sin_for(pos_flat)
        q = self._linear(x_flat, p + "wq_a.weight")
        q = rms_norm(q, self._w(p + "q_norm.weight"), g.rms_norm_eps)
        q = self._linear(q, p + "wq_b.weight").view(t, g.num_attention_heads, g.head_dim)
        q = self._head_norm(q, g.rms_norm_eps)
        q = apply_rope(q, cos, sin)
        kv = self._linear(x_flat, p + "wkv.weight")
        kv = rms_norm(kv, self._w(p + "kv_norm.weight"), g.rms_norm_eps)
        kv = apply_rope(kv, cos, sin)
        kv = quantize_cache_fp8(kv, block_size=32).view(bs, block, g.head_dim)
        q = q.view(bs, block, g.num_attention_heads, g.head_dim)
        win = window_kv[stage] if window_kv.ndim == 4 and window_kv.shape[0] == g.stages else window_kv
        win_vis = window_visible[stage] if window_visible.ndim == 3 else window_visible
        out = shared_kv_attention(
            q, win, win_vis, global_kv, global_visible, kv, self._w(p + "attn_sink"),
            causal_block=True,
        ).reshape(t, g.num_attention_heads, g.head_dim)
        out = apply_rope_inverse(out, cos, sin)
        o_groups = out.reshape(t, g.o_groups, g.group_width)
        wo_a = self._w(p + "wo_a.weight").view(
            g.o_groups, g.o_lora_rank, g.group_width
        ).to(device=o_groups.device, dtype=o_groups.dtype)
        val = torch.einsum("tgd,grd->tgr", o_groups, wo_a).reshape(
            t, g.o_groups * g.o_lora_rank
        )
        return F.linear(val.to(self._w(p + "wo_b.weight").dtype), self._w(p + "wo_b.weight"))

    def _stage_moe(self, x: torch.Tensor, stage: int) -> torch.Tensor:
        g = self.geometry
        p = f"mtp.{stage}.ffn."
        top_w, top_ids = sqrtsoftplus_topk(
            x,
            self._w(p + "gate.weight"),
            self._w(p + "gate.bias"),
            top_k=g.num_experts_per_tok,
            routed_scaling_factor=g.routed_scaling_factor,
            renormalize=True,
        )
        out = torch.zeros_like(x)
        for expert in torch.unique(top_ids).tolist():
            mask = top_ids == expert
            rows, slots = mask.nonzero(as_tuple=True)
            h = x[rows].to(self._w(p + f"experts.{expert}.w1.weight").dtype)
            e = p + f"experts.{expert}."
            gate = F.linear(h, self._w(e + "w1.weight"))
            up = F.linear(h, self._w(e + "w3.weight"))
            act = clamped_swiglu(gate, up, g.swiglu_limit)
            contrib = F.linear(act.to(self._w(e + "w2.weight").dtype), self._w(e + "w2.weight"))
            weight = top_w[rows, slots].to(contrib.dtype).unsqueeze(-1)
            out.index_add_(0, rows, (contrib * weight).to(out.dtype))
        s = p + "shared_experts."
        sw_dtype = self._w(s + "w1.weight").dtype
        hs = x.to(sw_dtype)
        sg = F.linear(hs, self._w(s + "w1.weight"))
        su = F.linear(hs, self._w(s + "w3.weight"))
        sact = clamped_swiglu(sg, su, g.swiglu_limit)
        shared = F.linear(sact.to(self._w(s + "w2.weight").dtype), self._w(s + "w2.weight"))
        return (out + shared.to(out.dtype))

    def _controls(self) -> dict[str, torch.Tensor]:
        p = "selected_prefix_bridge.fp32_controls."
        return {
            "read_res_scales": self._w(p + "read_res_scales").float().reshape(-1),
            "raw_inv_temp": self._w(p + "raw_inv_temp").float().reshape(-1),
            "write_scales": self._w(p + "write_scales").float().reshape(-1),
            "rec_gate_biases": self._w(p + "rec_gate_biases").float().reshape(-1)[
                : self.geometry.spine_dim
            ],
            "tail_scales": self._w(p + "tail_scales").float().reshape(-1),
        }

    def _core_tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self._core_cache:
            if self.lm_head_weight is None:
                raise ValueError("DSpine2 spine/tail requires full_lm_head_weight")
            core_ids = self._w("selected_prefix_bridge.core_ids").to(device=device, dtype=torch.long)
            emb = self.embed_weight.to(device=device).index_select(0, core_ids)
            lm = self.lm_head_weight.to(device=device).index_select(0, core_ids)
            self._core_cache[device] = (emb, lm)
        return self._core_cache[device]

    def forward_hop_reference(
        self,
        h_pre_3d: torch.Tensor,
        anchor_ids: torch.Tensor,
        hop: int,
        *,
        u_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact reference of one pre-MoE Top-16 soft-token spine hop."""
        g = self.geometry
        bs, block, hidden = h_pre_3d.shape
        ctrls = self._controls()
        emb_core, lm_core = self._core_tables(h_pre_3d.device)
        p = "selected_prefix_bridge."
        h_snd = h_pre_3d[:, :-1, :]
        hn_s = rms_norm(h_snd, self._w(p + f"read_norms.{hop}.weight"), _BRIDGE_EPS)
        w_dtype = self._w(p + f"read_gate.{hop}.weight").dtype
        gate = F.linear(hn_s.to(w_dtype), self._w(p + f"read_gate.{hop}.weight")).float()
        down = F.linear(hn_s.to(w_dtype), self._w(p + f"read_down.{hop}.weight")).float()
        act = (F.silu(gate) * down).to(w_dtype)
        up_out = F.linear(act, self._w(p + f"read_up.{hop}.weight")).float()
        h_q = (hn_s.float() + ctrls["read_res_scales"][hop] * up_out).to(h_pre_3d.dtype)
        logits_core = F.linear(h_q.to(lm_core.dtype), lm_core)
        top_m = min(g.spine_top_m, logits_core.shape[-1])
        top_vals, top_idx = logits_core.topk(top_m, dim=-1)
        beta = 0.5 + 11.5 * torch.sigmoid(ctrls["raw_inv_temp"][hop])
        p_top = torch.softmax(top_vals.float() * beta, dim=-1).to(emb_core.dtype)
        gathered = emb_core[top_idx]
        e_pred = (p_top.unsqueeze(-1).float() * gathered.float()).sum(dim=-2).to(h_pre_3d.dtype)
        safe_anc = anchor_ids.to(torch.long).clamp(0, self.embed_weight.shape[0] - 1)
        e_slot0 = F.embedding(safe_anc, self.embed_weight.to(h_pre_3d.device)).to(
            h_pre_3d.dtype
        ).unsqueeze(1)
        e_in = torch.cat((e_slot0, e_pred), dim=1)
        en = rms_norm(e_in, self._w(p + f"emb_norms.{hop}.weight"), _BRIDGE_EPS)
        sn = rms_norm(h_pre_3d, self._w(p + f"state_norms.{hop}.weight"), _BRIDGE_EPS)
        sp_dtype = self._w(p + "spine_pfx_q.weight").dtype
        q = F.linear(sn.to(sp_dtype), self._w(p + "spine_pfx_q.weight")).view(
            bs, block, g.spine_heads, g.spine_head_dim
        ).transpose(1, 2).float()
        k = F.linear(en.to(sp_dtype), self._w(p + "spine_pfx_k.weight")).view(
            bs, block, g.spine_heads, g.spine_head_dim
        ).transpose(1, 2).float()
        v = F.linear(en.to(sp_dtype), self._w(p + "spine_pfx_v.weight")).view(
            bs, block, g.spine_heads, g.spine_head_dim
        ).transpose(1, 2).float()
        scores = torch.matmul(q, k.transpose(-2, -1)) * (g.spine_head_dim ** -0.5)
        idx = torch.arange(block, device=h_pre_3d.device)
        dist = idx[:, None] - idx[None, :]
        causal = dist >= 0
        slopes = (
            torch.tensor(_ALIBI_8, dtype=torch.float32, device=h_pre_3d.device)
            if g.spine_heads == 8
            else torch.linspace(0.0, 4.0, steps=g.spine_heads, device=h_pre_3d.device)
        )
        alibi = -slopes.view(1, g.spine_heads, 1, 1) * dist.clamp_min(0).float().view(
            1, 1, block, block
        )
        scores = scores + alibi
        scores = scores.masked_fill(~causal.view(1, 1, block, block), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        msg = torch.matmul(attn, v).transpose(1, 2).reshape(bs, block, g.spine_dim)
        if hop >= 1:
            if u_prev is None:
                raise ValueError("DSpine2 spine hop 1 requires u_prev from hop 0")
            rg = torch.sigmoid(ctrls["rec_gate_biases"]).view(1, 1, g.spine_dim)
            u_next = rg * u_prev.float() + msg
        else:
            u_next = msg
        w_out = F.linear(u_next[:, 1:, :].to(sp_dtype), self._w(p + f"write_projs.{hop}.weight")).float()
        rms_h = h_pre_3d[:, 1:, :].float().square().mean(dim=-1, keepdim=True).clamp_min(1e-6).sqrt()
        delta = (rms_h * ctrls["write_scales"][hop] * w_out).to(h_pre_3d.dtype)
        tail = (h_pre_3d[:, 1:, :].float() + delta.float()).to(h_pre_3d.dtype)
        return torch.cat((h_pre_3d[:, :1, :], tail), dim=1), u_next

    def forward_tail_parallel_reference(
        self,
        h_base_3d: torch.Tensor,
        prev_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        g = self.geometry
        p = "selected_prefix_bridge."
        ctrls = self._controls()
        h_slots = h_base_3d[:, 1:, :]
        rms_base = h_slots.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        hn = rms_norm(h_slots, self._w(p + "tail_h_norm.weight"), _BRIDGE_EPS)
        safe_prev = prev_token_ids.to(torch.long).clamp(0, self.embed_weight.shape[0] - 1)
        e_prev = F.embedding(safe_prev, self.embed_weight.to(h_base_3d.device)).to(h_base_3d.dtype)
        en = rms_norm(e_prev, self._w(p + "tail_embed_norm.weight"), _BRIDGE_EPS)
        w_dtype = self._w(p + "tail_gate_proj.weight").dtype
        he = torch.cat((hn.to(w_dtype), en.to(w_dtype)), dim=-1)
        gate = F.linear(he, self._w(p + "tail_gate_proj.weight")).float()
        up = F.linear(he, self._w(p + "tail_up_proj.weight")).float()
        act = (F.silu(gate) * up).to(self._w(p + "tail_down_proj.weight").dtype)
        down_out = F.linear(act, self._w(p + "tail_down_proj.weight")).float()
        ts1 = ctrls["tail_scales"][1]
        m = (h_slots.float() + ts1 * down_out).to(h_base_3d.dtype)
        rms_corr = m.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        h_corr = (m.float() * (rms_base / rms_corr)).to(h_base_3d.dtype)
        return torch.cat((h_base_3d[:, :1, :], h_corr), dim=1)

    def walk_tail_reference(
        self,
        h_base_3d: torch.Tensor,
        p1_cands: torch.Tensor,
        s0_cands: torch.Tensor,
        s0_vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geometry
        if self.lm_head_weight is None:
            raise ValueError("DSpine2 tail walk requires full_lm_head_weight")
        bs, block, hidden = h_base_3d.shape
        k_cand = p1_cands.shape[-1]
        p = "selected_prefix_bridge."
        ctrls = self._controls()
        ts1 = ctrls["tail_scales"][1]
        w_dtype = self._w(p + "tail_gate_proj.weight").dtype
        out_toks = torch.empty((bs, block), dtype=torch.long, device=h_base_3d.device)
        out_scores = torch.empty((bs, block, k_cand), dtype=torch.float32, device=h_base_3d.device)
        out_scores[:, 0, :] = s0_vals.float()
        y_prev = s0_cands[:, 0]
        out_toks[:, 0] = y_prev
        h_slots = h_base_3d[:, 1:, :]
        rms_base = h_slots.float().square().mean(dim=-1).clamp_min(1e-8).sqrt()
        hn = rms_norm(h_slots, self._w(p + "tail_h_norm.weight"), _BRIDGE_EPS).to(w_dtype)
        gate_w = self._w(p + "tail_gate_proj.weight")
        up_w = self._w(p + "tail_up_proj.weight")
        g_h_all = F.linear(hn, gate_w[:, :hidden])
        u_h_all = F.linear(hn, up_w[:, :hidden])
        embed = self.embed_weight.to(h_base_3d.device)
        lm_weight = self.lm_head_weight.to(h_base_3d.device)
        for j in range(1, block):
            safe_prev = y_prev.to(torch.long).clamp(0, embed.shape[0] - 1)
            e_prev = F.embedding(safe_prev, embed).to(h_base_3d.dtype)
            en = rms_norm(e_prev, self._w(p + "tail_embed_norm.weight"), _BRIDGE_EPS).to(w_dtype)
            gate = (g_h_all[:, j - 1, :].float() + F.linear(en, gate_w[:, hidden:]).float()).to(w_dtype)
            up = (u_h_all[:, j - 1, :].float() + F.linear(en, up_w[:, hidden:]).float()).to(w_dtype)
            act = (F.silu(gate.float()) * up.float()).to(self._w(p + "tail_down_proj.weight").dtype)
            down_out = F.linear(act, self._w(p + "tail_down_proj.weight")).float()
            m = (h_base_3d[:, j, :].float() + ts1 * down_out).to(h_base_3d.dtype)
            rms_corr = m.float().square().mean(dim=-1).clamp_min(1e-8).sqrt()
            h_corr = (m.float() * (rms_base[:, j - 1] / rms_corr).unsqueeze(-1)).to(
                h_base_3d.dtype
            )
            cand_j = p1_cands[:, j - 1, :].to(torch.long).clamp(
                0, lm_weight.shape[0] - 1
            )
            w_cand = lm_weight[cand_j]
            scores_j = (w_cand.float() * h_corr.float().unsqueeze(1)).sum(dim=-1)
            out_scores[:, j, :] = scores_j
            best = scores_j.argmax(dim=-1, keepdim=True)
            y_prev = cand_j.gather(-1, best).squeeze(-1)
            out_toks[:, j] = y_prev
        return out_toks, out_scores

    def _slot_fusion(
        self, input_ids: torch.Tensor, anchor_prev_hidden: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        g = self.geometry
        bs, block = input_ids.shape
        embed = self.embed_weight.to(input_ids.device)
        raw = F.embedding(input_ids.to(torch.long).clamp(0, embed.shape[0] - 1), embed).to(self.dtype)
        raw_slot0 = raw[:, 0, :]
        p = "mtp.0."
        slot0 = slot0_fusion(
            raw_slot0,
            anchor_prev_hidden.to(self.dtype),
            enorm_weight=self._w(p + "mtp_fusion.enorm.weight"),
            hnorm_weight=self._w(p + "mtp_fusion.hnorm.weight"),
            eh_proj_weight=self._w(p + "mtp_fusion.eh_proj.weight"),
            gate=self._w(p + "mtp_fusion.gate"),
            eps=g.rms_norm_eps,
            valid_mask=valid_mask,
        )
        blocks = torch.cat((slot0.unsqueeze(1), raw[:, 1:, :]), dim=1)
        blocks = slot_embed_blocks(blocks, self._w(p + "slot_conv.slot_embed"))
        if bs and block > 1:
            up_weights = torch.stack(
                [self._w(p + f"ctx_slot_init.up.{j}.weight").t() for j in range(block - 1)],
                dim=0,
            )
            blocks = context_slot_init(
                blocks,
                raw_slot0,
                anchor_prev_hidden.to(self.dtype),
                enorm_weight=self._w(p + "ctx_slot_init.enorm.weight"),
                hnorm_weight=self._w(p + "ctx_slot_init.hnorm.weight"),
                down_weight=self._w(p + "ctx_slot_init.down.weight"),
                up_weights=up_weights,
                eps=g.rms_norm_eps,
                valid_mask=valid_mask,
            )
        return blocks.unsqueeze(2).expand(bs, block, g.hc_mult, g.hidden_size).reshape(
            bs * block, g.hc_mult, g.hidden_size
        )

    def forward(
        self,
        *,
        anchor_ids: torch.Tensor | None = None,
        positions: torch.Tensor,
        anchor_prev_hidden: torch.Tensor,
        window_kv: torch.Tensor,
        global_kv: torch.Tensor,
        own_swa_kv: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        window_visible: torch.Tensor | None = None,
        global_visible: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        sample: bool = True,
        topk_cand: int | None = None,
    ) -> DSpine2DraftOutput:
        """Run the draft block against explicit target KV context.

        ``window_kv`` is ``[stages, batch, window, head_dim]`` target SWA KV;
        pass ``own_swa_kv`` (same shape, e.g. gathered from
        :meth:`project_hybrid_swa`) to add the residual own-SWA contribution.
        ``global_kv`` is ``[batch, sparse_topk, head_dim]`` target L20 KV.
        """
        g = self.geometry
        if positions.ndim != 2:
            raise ValueError("DSpine2 positions must be [batch, block]")
        bs, block = positions.shape
        if block != g.block_size:
            raise ValueError(f"DSpine2 requires block_size={g.block_size}, got {block}")
        device = positions.device
        if input_ids is None:
            if anchor_ids is None:
                raise ValueError("DSpine2 forward needs anchor_ids or input_ids")
            anchor_ids = anchor_ids.to(device)
            fill = torch.full_like(anchor_ids[:, None], g.noise_token)
            input_ids = torch.cat((anchor_ids[:, None], fill.expand(bs, block - 1)), dim=1)
        else:
            input_ids = input_ids.to(device)
            if anchor_ids is None:
                anchor_ids = input_ids[:, 0]
        anchor_ids = anchor_ids.to(device)
        if valid_mask is None:
            valid_mask = torch.ones(bs, dtype=torch.bool, device=device)
        if window_kv.ndim != 4 or window_kv.shape[0] != g.stages:
            raise ValueError("window_kv must be [stages, batch, window, head_dim]")
        if own_swa_kv is not None:
            if own_swa_kv.shape != window_kv.shape:
                raise ValueError("own_swa_kv must match window_kv shape")
            window_kv = window_kv + own_swa_kv.to(device=device, dtype=window_kv.dtype)
        if window_visible is None:
            window_visible = torch.ones(window_kv.shape[:3], dtype=torch.bool, device=device)
        if global_visible is None:
            global_visible = torch.ones(global_kv.shape[:2], dtype=torch.bool, device=device)
        streams = self._slot_fusion(input_ids, anchor_prev_hidden, valid_mask)
        prev_pre: torch.Tensor | None = None
        prev_u: torch.Tensor | None = None
        stage_streams: list[torch.Tensor] = []
        spine_states: list[torch.Tensor] = []
        hop_stages = {int(stage): hop for hop, stage in enumerate(g.qsp_hop_stages)}
        for stage in range(g.stages):
            p = f"mtp.{stage}."
            attn_pre, attn_post, attn_comb = self._mhc_mixes(streams, p + "hc_attn")
            h_attn_in = streams[:, 0, :] if prev_pre is None else mhc_combine(streams, prev_pre)
            h_attn = rms_norm(h_attn_in, self._w(p + "attn_norm.weight"), g.rms_norm_eps)
            attn_out = self._stage_attention(
                h_attn,
                positions,
                stage=stage,
                window_kv=window_kv,
                window_visible=window_visible,
                global_kv=global_kv,
                global_visible=global_visible,
            )
            streams = mhc_post(attn_out, streams, attn_post, attn_comb)
            h_ffn_pre = mhc_combine(streams, attn_pre)
            hop = hop_stages.get(stage)
            if hop is not None:
                h_post, prev_u = self.forward_hop_reference(
                    h_ffn_pre.view(bs, block, g.hidden_size),
                    anchor_ids,
                    hop,
                    u_prev=prev_u,
                )
                spine_states.append(prev_u)
                delta = h_post.float() - h_ffn_pre.view(bs, block, g.hidden_size).float()
                streams = lift_delta_to_streams(streams, attn_pre, delta).view(
                    bs * block, g.hc_mult, g.hidden_size
                )
                h_ffn_in = h_post.reshape(bs * block, g.hidden_size)
            else:
                h_ffn_in = h_ffn_pre
            # Standalone recomputes FFN mixes from the current residual after
            # the spine lift (the reference carries the pending pre-mix into the
            # hop); the resulting ffn_pre feeds the next stage/final collapse.
            ffn_pre, ffn_post, ffn_comb = self._mhc_mixes(streams, p + "hc_ffn")
            h_ffn = rms_norm(h_ffn_in, self._w(p + "ffn_norm.weight"), g.rms_norm_eps)
            moe_out = self._stage_moe(h_ffn, stage)
            streams = mhc_post(moe_out, streams, ffn_post, ffn_comb)
            prev_pre = ffn_pre
            stage_streams.append(streams.view(bs, block, g.hc_mult, g.hidden_size))
        hidden_post_hc = mhc_combine(streams, prev_pre).view(bs, block, g.hidden_size)
        last_norm = f"mtp.{g.stages - 1}.norm.weight"
        if last_norm in self.tensors:
            h_base = rms_norm(hidden_post_hc, self._w(last_norm), g.rms_norm_eps)
        else:
            h_base = hidden_post_hc
        draft_tokens = verify_ids = topk_ids = topk_logits = None
        if sample:
            if self.lm_head_weight is None:
                raise ValueError("DSpine2 sample=True requires full_lm_head_weight")
            k_cand = min(
                int(topk_cand or g.pass1_topk_cand), g.vocab_size, g.vocab_size
            )
            logits = F.linear(
                h_base.reshape(bs * block, g.hidden_size).to(self.lm_head_weight.dtype),
                self.lm_head_weight.to(device),
            ).float().view(bs, block, g.vocab_size)
            vals, ids = torch.topk(logits, k_cand, dim=-1)
            s0_vals, s0_cands = vals[:, 0, :], ids[:, 0, :]
            p1_cands = ids[:, 1:, :]
            draft_tokens, topk_logits = self.walk_tail_reference(
                h_base, p1_cands, s0_cands, s0_vals
            )
            topk_ids = ids
            verify_ids = torch.cat((anchor_ids[:, None], draft_tokens), dim=1)
        return DSpine2DraftOutput(
            hidden_post_hc=hidden_post_hc,
            h_base=h_base,
            draft_tokens=draft_tokens,
            verify_ids=verify_ids,
            topk_ids=topk_ids,
            topk_logits=topk_logits,
            streams=streams.view(bs, block, g.hc_mult, g.hidden_size),
            stage_streams=tuple(stage_streams),
            spine_states=tuple(spine_states),
        )
