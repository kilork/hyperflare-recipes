# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete 72-layer Ling-3.3-flash TP=8 + DCP=4 text stack (63 KDA + 9 CSA, 4 Dense + 68 MoE,
host-mapped embeddings, BF16/BF12-CSR LM head, and WARMIND DUO live steering)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import HIDDEN_SIZE, KDA_HEAD_DIM, RMS_NORM_EPS
from .dcp import PAGE_RECORDS, Block4DCPShards
from .decoder import (
    PIPELINED_PREFILL_MIN_TOKENS,
    Ling33SteeringProbe,
    PreparedLing33DecoderLayer,
    triton_residual_add_rms_norm,
    triton_residual_add_rms_norm_mxfp8,
    triton_rms_norm,
    triton_rms_norm_mxfp8,
)
from .mrope import build_mrope_axis_map, compute_bailing_inv_freq, compute_bailing_mrope_cos_sin


@dataclass(frozen=True)
class _SplitKDAMetadata:
    """Dynamo-traceable split KDA metadata for causal 2 x half prefill ping-pong."""

    query_start_loc: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    initial_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    checkpoint_state_indices: torch.Tensor
    checkpoint_offsets: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor


def _split_prefill_kda_metadata(meta, half: int) -> tuple[_SplitKDAMetadata, _SplitKDAMetadata]:
    """Split single-sequence prefill KDA metadata cleanly across ``[0, half)`` and ``[half, 2*half)``."""
    live = meta.num_tokens
    active = meta.num_seqs > 0
    qsl_scale = torch.arange(2, dtype=torch.int32, device=live.device)

    len_a = live.clamp(0, half).to(torch.int32)
    has_a = active & (len_a > 0)
    ckpt_a = (meta.checkpoint_offsets > 0) & (meta.checkpoint_offsets <= half)
    meta_a = _SplitKDAMetadata(
        query_start_loc=qsl_scale * len_a,
        convolution_slots=torch.where(has_a, meta.convolution_slots, -1),
        fresh=meta.fresh & has_a,
        accepted_tokens=meta.accepted_tokens,
        initial_state_indices=meta.initial_state_indices,
        final_state_indices=meta.final_state_indices,
        checkpoint_state_indices=torch.where(ckpt_a, meta.checkpoint_state_indices, 0),
        checkpoint_offsets=torch.where(ckpt_a, meta.checkpoint_offsets, -1),
        num_seqs=has_a.to(torch.int32),
        num_tokens=len_a,
    )

    len_b = (live - half).clamp(0, half).to(torch.int32)
    has_b = active & (len_b > 0)
    ckpt_b = meta.checkpoint_offsets > half
    meta_b = _SplitKDAMetadata(
        query_start_loc=qsl_scale * len_b,
        convolution_slots=torch.where(has_b, meta.convolution_slots, -1),
        fresh=torch.zeros_like(meta.fresh),
        accepted_tokens=meta.accepted_tokens,
        initial_state_indices=torch.where(has_b, meta.final_state_indices, 0),
        final_state_indices=torch.where(has_b, meta.final_state_indices, 0),
        checkpoint_state_indices=torch.where(ckpt_b, meta.checkpoint_state_indices, 0),
        checkpoint_offsets=torch.where(ckpt_b, meta.checkpoint_offsets - half, -1),
        num_seqs=has_b.to(torch.int32),
        num_tokens=len_b,
    )
    return meta_a, meta_b


@dataclass(frozen=True)
class Ling33StepInputs:
    """All per-step device tensors needed by one 72-layer Ling-3.3 forward pass."""

    token_ids: torch.Tensor              # [M] int64
    positions: torch.Tensor              # [M] int64 or [3, M] int64 (3D MRoPE)
    seq_lens: torch.Tensor               # [M] int32 (visible length including current token)
    block_table: torch.Tensor            # [B, max_pages] int32
    requests: torch.Tensor               # [M] int32 (request index per token)
    state_slots: torch.Tensor            # [M] int64 (continuation slot id per token)
    kda_metadata: object                 # SimpleNamespace with query_start_loc, convolution_slots, etc.
    num_valid_tokens: torch.Tensor | None = None
    token_scale: torch.Tensor | None = None  # [M, 1] float32 WARMIND DUO live steering scale


class PreparedLing33Stack:
    """Full 72-layer prepared Ling-3.3-flash stack with inter-layer collective fusion."""

    def __init__(
        self,
        weights,
        pool,
        *,
        tokens: int,
        mode: str,
        kda_metadata_example,
        shards: Block4DCPShards,
        dcp_context=None,
        ar_runtime=None,
        wire_runtime=None,
        dma_runtime=None,
        coordinator=None,
        session,
        workspace,
        name: str = "stack",
        num_valid_tokens: torch.Tensor | None = None,
        reserve_sms: int = 0,
        include_lm_head: bool = True,
        kda_records=None,
        capture_tap_layers: tuple[int, ...] = (),
        noise_token: int | None = None,
        max_page_table_width: int | None = None,
    ) -> None:
        from hyperflare_recipes.components.bf12_csr import BF12CSRProjection, is_bf12_csr_weight
        from hyperflare_recipes.components.host_embedding import HostRowGather
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from ignition.preparation.persistent import active_core_storage, persistent_copy

        self.weights = weights
        self.config = weights.config
        self.pool = pool
        self.tokens = int(tokens)
        self.mode = mode
        self.eps = float(self.config.rms_norm_eps)
        self.shards = shards
        self.device = weights.norm.device
        self.host_embedding = weights.host_embedding_owner is not None
        self.world_size = weights.shard.world_size
        self.rank = weights.shard.rank
        self.capture_tap_layers = tuple(int(x) for x in capture_tap_layers)
        self._tap_set = set(self.capture_tap_layers)
        self.max_page_table_width = int(
            max_page_table_width
            if max_page_table_width is not None
            else self.config.max_position_embeddings // PAGE_RECORDS
        )
        self._host_gather = (
            HostRowGather(weights.embedding, rows=self.tokens, noise_token=noise_token)
            if (self.host_embedding and self.device.type == "cuda")
            else None
        )

        # Precomputed 3D MRoPE tables on device
        inv_freq = compute_bailing_inv_freq(
            rotary_dim=self.config.qk_rope_head_dim,
            rope_theta=self.config.rope_theta,
            device=self.device,
        )
        axis_map = build_mrope_axis_map(mrope_section=self.config.mrope_section, device=self.device)
        if active_core_storage() is not None and self.device.type == "cuda":
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            inv_freq = persistent_copy(inv_freq)
            axis_map = persistent_copy(axis_map)
            record_numeric_tensor(inv_freq)
            record_numeric_tensor(axis_map)
        self.inv_freq = inv_freq
        self.axis_map = axis_map

        # 0-VRAM Prefill Rooftop: Causal 2 x half dual-microbatch ping-pong overlapping
        # Copy-Engine DmaAllReduce on auxiliary_stream behind SM compute on main_stream!
        self.pipelined_prefill = bool(
            mode == "prefill"
            and self.tokens >= PIPELINED_PREFILL_MIN_TOKENS
            and self.tokens % 2 == 0
            and dma_runtime is not None
            and workspace is not None
            and getattr(workspace, "overlap", False)
            and kda_records is None
        )
        self.half_tokens = (self.tokens // 2) if self.pipelined_prefill else self.tokens
        layer_tokens = self.half_tokens
        layer_kda_meta = (
            _split_prefill_kda_metadata(kda_metadata_example, layer_tokens)[0]
            if (self.pipelined_prefill and kda_metadata_example is not None)
            else kda_metadata_example
        )

        buffers: dict = {}
        residual_decl = torch.zeros((layer_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device)
        norm_decl = buffers.setdefault(
            ("ling.normed_out", (layer_tokens, HIDDEN_SIZE), torch.bfloat16),
            torch.zeros((layer_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device),
        )

        # Build all layers chained with inter-layer norm carry
        layers = weights.layers
        num_layers = len(layers)
        steering_layers = {} if weights.steering is None else dict(weights.steering.layers)
        prepared_layers: list[PreparedLing33DecoderLayer] = []
        incoming_encoded = None
        self._first_encoded_shapes = None
        if (
            mode == "prefill"
            and layer_tokens >= 128
            and layer_tokens % 128 == 0
            and layers
            and layers[0].kind == "kda"
            and hasattr(layers[0].attention.get("qkvfg"), "padded_in_features")
            and layers[0].attention["qkvfg"].padded_in_features == HIDDEN_SIZE
        ):
            from b12x.quantization import mxfp8

            v_s, sr_s, sm_s = mxfp8.dense_rows_storage_shapes(layer_tokens, HIDDEN_SIZE)
            self._first_encoded_shapes = (v_s, sr_s, sm_s)
            incoming_encoded = mxfp8.dense_rows_from_bases(
                buffers.setdefault(("ling.next_enc_v", v_s, torch.float8_e4m3fn), torch.zeros(v_s, dtype=torch.float8_e4m3fn, device=self.device)),
                buffers.setdefault(("ling.next_enc_sr", sr_s, torch.uint8), torch.zeros(sr_s, dtype=torch.uint8, device=self.device)),
                buffers.setdefault(("ling.next_enc_sm", sm_s, torch.uint8), torch.zeros(sm_s, dtype=torch.uint8, device=self.device)),
            )

        for i, lw in enumerate(layers):
            if i + 1 < num_layers:
                next_norm_w = layers[i + 1].input_layernorm
                next_kind = layers[i + 1].kind
            else:
                next_norm_w = weights.norm
                next_kind = "final"

            kda_state = pool.recurrent(lw.layer_idx) if lw.kind == "kda" else None
            kda_rec = kda_records.layer(lw.layer_idx) if (lw.kind == "kda" and kda_records is not None) else None
            csa_lat = pool.latent_pages(lw.layer_idx) if lw.kind == "csa" else None
            csa_idx = pool.indexer_pages(lw.layer_idx) if lw.kind == "csa" else None
            csa_pend = pool.pending_indexer(lw.layer_idx) if lw.kind == "csa" else None

            layer_mod = PreparedLing33DecoderLayer(
                lw,
                norm_decl,
                residual_decl,
                next_norm_w,
                next_layer_kind=next_kind,
                mode=mode,
                kda_state=kda_state,
                kda_metadata=layer_kda_meta if lw.kind == "kda" else None,
                kda_records=kda_rec,
                csa_latent_cache=csa_lat,
                csa_index_cache=csa_idx,
                csa_pending=csa_pend,
                csa_shards=shards if lw.kind == "csa" else None,
                dcp_context=dcp_context if lw.kind == "csa" else None,
                max_page_table_width=self.max_page_table_width,
                ar_runtime=ar_runtime,
                wire_runtime=wire_runtime,
                dma_runtime=dma_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{lw.layer_idx}",
                workspace=workspace,
                buffers=buffers,
                eps=self.eps,
                num_valid_tokens=num_valid_tokens,
                steering=steering_layers.get(lw.layer_idx),
                incoming_encoded=incoming_encoded if lw.kind == "kda" else None,
                reserve_sms=reserve_sms,
                pipelined_dma=self.pipelined_prefill,
            )
            prepared_layers.append(layer_mod)
            incoming_encoded = layer_mod.next_encoded_decl
            layer_mod.next_encoded_decl = None

        incoming_encoded = None
        self.layers = tuple(prepared_layers)
        self.kda_layer_indices = tuple(lw.layer_idx for lw in layers if lw.kind == "kda")
        self.csa_layer_indices = tuple(lw.layer_idx for lw in layers if lw.kind == "csa")

        # LM head (BF16 or BF12-CSR, TP-sharded along vocab dimension)
        lm_w = weights.lm_head
        v_local = int(lm_w.shape[0]) if isinstance(lm_w, torch.Tensor) else int(lm_w.out_features)
        self.v_local = v_local
        if include_lm_head:
            logits_decl = torch.zeros((self.tokens, v_local), dtype=torch.bfloat16, device=self.device)
            if is_bf12_csr_weight(lm_w):
                self.lm_head = BF12CSRProjection(norm_decl, lm_w, logits_decl, session=session, name=f"{name}.lm_head")
            else:
                self.lm_head = UnquantizedProjection(norm_decl, lm_w, logits_decl, session=session, name=f"{name}.lm_head")
            self.lm_head.functional(session=session)
        else:
            self.lm_head = None

    def embed_tokens(
        self,
        token_ids: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CUDA-graph-safe token embedding gather via GPU UVA ``HostRowGather`` or device shard."""
        if self._host_gather is not None:
            return self._host_gather(token_ids, num_valid_tokens)
        if self.host_embedding:
            ids_cpu = token_ids.to("cpu", non_blocking=False)
            return self.weights.embedding.index_select(0, ids_cpu).to(self.device, non_blocking=True)
        v_local = self.weights.embedding.shape[0]
        start = self.rank * v_local
        end = start + v_local
        in_range = (token_ids >= start) & (token_ids < end)
        local_ids = (token_ids - start).clamp(0, v_local - 1)
        out = self.weights.embedding.index_select(0, local_ids)
        return out * in_range.unsqueeze(-1).to(out.dtype)

    def forward_hidden(
        self,
        hidden_in: torch.Tensor,
        step: Ling33StepInputs,
        *,
        kda_records=None,
        collect_csa_verify: bool = False,
        probe: Ling33SteeringProbe | None = None,
        probe_indices: torch.Tensor | None = None,
    ):
        """Run all 72 decoder layers from ``hidden_in [M, 4096]`` -> final RMSNorm'd hidden ``[M, 4096]``."""
        sharded_res = bool(self.layers and self.layers[0].uses_sharded_residual)
        if sharded_res:
            rpr = hidden_in.shape[0] // self.world_size
            residual = hidden_in[self.rank * rpr : (self.rank + 1) * rpr].contiguous()
        else:
            residual = hidden_in
        pos_1d = step.positions[0] if step.positions.ndim == 2 else step.positions
        cos, sin = compute_bailing_mrope_cos_sin(
            step.positions, self.inv_freq, self.axis_map, dtype=torch.bfloat16
        )
        # Compute all 4 CSA/DCP per-step slot/length tensors ONCE per step in 1 single 2.5us Triton kernel!
        from .dcp import triton_csa_step_metadata

        w_slots, b_slots, l_blks, c_lens = triton_csa_step_metadata(
            pos_1d, step.seq_lens, step.block_table, step.requests, self.shards
        )
        if self.mode == "decode" and step.block_table.shape[0] == pos_1d.shape[0] and step.block_table.is_contiguous():
            tok_pt = step.block_table
        else:
            safe_req = step.requests.to(torch.int64).clamp(0, step.block_table.shape[0] - 1)
            tok_pt = step.block_table[safe_req].contiguous()
        step_meta = (w_slots, b_slots, l_blks, c_lens, tok_pt)

        if self.pipelined_prefill and probe is None and not collect_csa_verify:
            # Causal 2 x half dual-microbatch ping-pong with cross-layer DmaAllReduce overlap!
            half = self.half_tokens
            res_a = residual[:half].contiguous()
            res_b = residual[half:].contiguous()
            if self._first_encoded_shapes is not None and res_a.is_cuda:
                norm_a, enc_a = triton_rms_norm_mxfp8(
                    res_a, self.weights.layers[0].input_layernorm, eps=self.eps,
                    write_norm_bf16=True, encoded_shapes=self._first_encoded_shapes,
                )
                norm_b, enc_b = triton_rms_norm_mxfp8(
                    res_b, self.weights.layers[0].input_layernorm, eps=self.eps,
                    write_norm_bf16=True, encoded_shapes=self._first_encoded_shapes,
                )
            else:
                norm_a = triton_rms_norm(res_a, self.weights.layers[0].input_layernorm, eps=self.eps)
                norm_b = triton_rms_norm(res_b, self.weights.layers[0].input_layernorm, eps=self.eps)
                enc_a = enc_b = None
            kda_a, kda_b = _split_prefill_kda_metadata(step.kda_metadata, half)
            sm_a = (w_slots[:half], b_slots[:half], l_blks[:half], c_lens[:half], tok_pt[:half])
            sm_b = (w_slots[half:], b_slots[half:], l_blks[half:], c_lens[half:], tok_pt[half:])
            csa_a = (
                cos[:half], sin[:half], pos_1d[:half], step.seq_lens[:half],
                step.block_table, step.requests[:half], step.state_slots[:half], sm_a,
            )
            csa_b = (
                cos[half:], sin[half:], pos_1d[half:], step.seq_lens[half:],
                step.block_table, step.requests[half:], step.state_slots[half:], sm_b,
            )
            scale_a = None if step.token_scale is None else step.token_scale[:half]
            scale_b = None if step.token_scale is None else step.token_scale[half:]
            taps_a: list[torch.Tensor] | None = [] if self.capture_tap_layers else None
            taps_b: list[torch.Tensor] | None = [] if self.capture_tap_layers else None
            pending_mlp_b = None

            for layer in self.layers:
                # 1. Attention A (runs concurrently with previous layer's DmaAllReduce(mlp_b)!)
                attn_a = layer.run_attention(
                    norm_a, kda_metadata=kda_a, csa_args=csa_a, incoming_encoded=enc_a
                )
                if pending_mlp_b is not None:
                    prev_pending, prev_conc, prev_norm_w, prev_idx, prev_enc_shapes = pending_mlp_b
                    mlp_b_full = prev_conc.finish(prev_pending, dependency=attn_a)
                    if prev_enc_shapes is not None and res_b.is_cuda:
                        norm_b, _, enc_b = triton_residual_add_rms_norm_mxfp8(
                            mlp_b_full, res_b, prev_norm_w, eps=self.eps,
                            write_norm_bf16=True, encoded_shapes=prev_enc_shapes,
                        )
                    else:
                        norm_b, _ = triton_residual_add_rms_norm(mlp_b_full, res_b, prev_norm_w, eps=self.eps)
                        enc_b = None
                    if taps_b is not None and prev_idx in self._tap_set:
                        taps_b.append(res_b.clone())
                    pending_mlp_b = None

                # 2. DmaAllReduce(attn_a) overlapped with Attention B (strictly causal after Attention A!)
                ar_attn_a = layer.attn_ar_conc.start(attn_a, own_source=True)
                attn_b = layer.run_attention(
                    norm_b, kda_metadata=kda_b, csa_args=csa_b, incoming_encoded=enc_b
                )
                attn_a_full = layer.attn_ar_conc.finish(ar_attn_a, dependency=attn_b)

                # 3. DmaAllReduce(attn_b) overlapped with MLP A!
                ar_attn_b = layer.attn_ar_conc.start(attn_b, own_source=True)
                mlp_in_a, mlp_enc_a = layer.apply_post_attn_norm(attn_a_full, res_a, token_scale=scale_a)
                mlp_a = layer.run_mlp(mlp_in_a, num_valid_tokens=kda_a.num_tokens, mlp_encoded=mlp_enc_a)
                attn_b_full = layer.attn_ar_conc.finish(ar_attn_b, dependency=mlp_a)

                # 4. DmaAllReduce(mlp_a) overlapped with MLP B!
                ar_mlp_a = layer.mlp_ar_conc.start(mlp_a, own_source=True)
                mlp_in_b, mlp_enc_b = layer.apply_post_attn_norm(attn_b_full, res_b, token_scale=scale_b)
                mlp_b = layer.run_mlp(mlp_in_b, num_valid_tokens=kda_b.num_tokens, mlp_encoded=mlp_enc_b)
                mlp_a_full = layer.mlp_ar_conc.finish(ar_mlp_a, dependency=mlp_b)

                if layer._next_encoded_shapes is not None and res_a.is_cuda:
                    norm_a, _, enc_a = triton_residual_add_rms_norm_mxfp8(
                        mlp_a_full, res_a, layer.next_norm_w, eps=self.eps,
                        write_norm_bf16=True, encoded_shapes=layer._next_encoded_shapes,
                    )
                else:
                    norm_a, _ = triton_residual_add_rms_norm(mlp_a_full, res_a, layer.next_norm_w, eps=self.eps)
                    enc_a = None
                if taps_a is not None and layer.layer_idx in self._tap_set:
                    taps_a.append(res_a.clone())

                # 5. Start DmaAllReduce(mlp_b) overlapped with NEXT layer's Attention A!
                pending_mlp_b = (
                    layer.mlp_ar_conc.start(mlp_b, own_source=True),
                    layer.mlp_ar_conc,
                    layer.next_norm_w,
                    layer.layer_idx,
                    layer._next_encoded_shapes,
                )

            if pending_mlp_b is not None:
                prev_pending, prev_conc, prev_norm_w, prev_idx, _prev_enc_shapes = pending_mlp_b
                mlp_b_full = prev_conc.finish(prev_pending, dependency=norm_a)
                norm_b, _ = triton_residual_add_rms_norm(mlp_b_full, res_b, prev_norm_w, eps=self.eps)
                if taps_b is not None and prev_idx in self._tap_set:
                    taps_b.append(res_b.clone())

            normed_all = torch.cat((norm_a, norm_b), dim=0)
            if taps_a is not None:
                aux_a = torch.cat(taps_a, dim=-1)
                aux_b = torch.cat(taps_b, dim=-1)
                return normed_all, torch.cat((aux_a, aux_b), dim=0)
            return normed_all

        csa_args = (cos, sin, pos_1d, step.seq_lens, step.block_table, step.requests, step.state_slots, step_meta)

        if self._first_encoded_shapes is not None and hidden_in.is_cuda:
            normed, encoded = triton_rms_norm_mxfp8(
                hidden_in, self.weights.layers[0].input_layernorm, eps=self.eps,
                write_norm_bf16=True, encoded_shapes=self._first_encoded_shapes,
            )
        else:
            normed = triton_rms_norm(hidden_in, self.weights.layers[0].input_layernorm, eps=self.eps)
            encoded = None
        taps: list[torch.Tensor] | None = [] if self.capture_tap_layers else None
        csa_verify_records: list | None = [] if collect_csa_verify else None
        for layer in self.layers:
            k_rec = kda_records.layer(layer.layer_idx) if (kda_records is not None and layer.kind == "kda") else None
            normed, encoded = layer(
                normed,
                residual,
                kda_metadata=step.kda_metadata,
                kda_records=k_rec,
                csa_args=csa_args,
                csa_verify_records=csa_verify_records if layer.kind == "csa" else None,
                incoming_encoded=encoded,
                num_valid_tokens=step.num_valid_tokens,
                token_scale=step.token_scale,
                probe=probe,
                probe_indices=probe_indices,
            )
            if taps is not None and layer.layer_idx in self._tap_set:
                taps.append(residual.clone())
        aux = torch.cat(taps, dim=-1) if taps is not None else None
        if collect_csa_verify:
            return normed, aux, (tuple(csa_verify_records), cos, sin)
        if taps is not None:
            return normed, aux
        return normed

    def __call__(
        self,
        hidden_in: torch.Tensor,
        step: Ling33StepInputs,
        *,
        probe: Ling33SteeringProbe | None = None,
        probe_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run 72 layers + TP-local LM head returning ``[M, vocab_size // world]`` BF16 logits."""
        final_normed = self.forward_hidden(hidden_in, step, probe=probe, probe_indices=probe_indices)
        return self.lm_head(final_normed)


__all__ = ["Ling33StepInputs", "PreparedLing33Stack"]
