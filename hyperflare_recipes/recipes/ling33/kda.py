# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""63-layer Kimi Delta Attention (KDA) for Ling-3.3-flash (no_kda_lora=True, kda_safe_gate=True).

Matches ``BailingMoeV3KimiDeltaAttention`` in ``modeling_bailing_moe_v3_3.py``:
  - Direct projections (no LoRA bottleneck): ``q_proj, k_proj, v_proj, f_proj, g_proj``
    (all ``[local_heads * 128, 4096]``, fused into a single ``[5 * width, 4096]`` GEMM),
    plus BF16 ``b_proj [local_heads, 4096]``.
  - Depthwise ``short_conv1d`` (``kernel_size=4``, ``activation='silu'``) on ``[q, k, v]``.
  - Lower-bounded safe decay gate ``log_decay = -5.0 * sigmoid(exp(A_log) * (raw_g + dt_bias))``,
    ``beta = sigmoid(b_proj(x).float())``, L2-normalized Q/K, FP32 recurrent state ``[H, 128, 128]``.
  - Gated RMSNorm (``o_norm``, ``activation='sigmoid'``, ``eps=1e-6``) with ``g_proj(x)``
    followed by row-parallel ``o_proj [4096, width]``.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .config import KDA_HEAD_DIM, KDA_LOWER_BOUND, KDA_SHORT_CONV_KERNEL, RMS_NORM_EPS
from .mxfp8_decode import run_w8a16_mxfp8_gemv

# Disabled: b12x Pure-CuTeDSL mxfp8_tc_gemv (with B12X_MXFP8_TC_GEMV_PDL=1) beats Triton W8A16 GEMV
# across M=1..6 (qkvfg 18.4 vs 19.7 us @ M=1, o_proj 6.1 vs 9.5 us @ M=1..2, diff=0.000).
_W8A16_GEMV_MAX_TOKENS = 0


def _extract_mxfp8_raw_parts(weight):
    """Return ``(values_fp8, scale_mma_u8)`` for ``MXFP8LinearWeight`` or ``None`` if BF16."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from hyperflare_recipes.components.linear import mxfp8_scale_mma_storage

    if not isinstance(weight, MXFP8LinearWeight):
        return None
    w_rows = weight.weight
    return w_rows.values, mxfp8_scale_mma_storage(w_rows.scale_mma)


def reference_kda_step(
    hidden_states: torch.Tensor,
    *,
    q_proj_w: torch.Tensor,
    k_proj_w: torch.Tensor,
    v_proj_w: torch.Tensor,
    f_proj_w: torch.Tensor,
    g_proj_w: torch.Tensor,
    b_proj_w: torch.Tensor,
    o_proj_w: torch.Tensor,
    q_conv_w: torch.Tensor,
    k_conv_w: torch.Tensor,
    v_conv_w: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_w: torch.Tensor,
    recurrent_state: torch.Tensor | None = None,
    conv_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    lower_bound: float = KDA_LOWER_BOUND,
    eps: float = RMS_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Exact FP32-state single-sequence reference KDA matching ``BailingMoeV3KimiDeltaAttention``.

    Args:
        hidden_states: ``[T, H]`` BF16/FP32 input sequence.
        recurrent_state: optional ``[heads, 128, 128]`` FP32 state (zeros if None).
        conv_states: optional triple of ``[width, 3]`` pre-conv history buffers.
    Returns:
        ``(output [T, H], final_recurrent_state [heads, 128, 128], final_conv_states)``.
    """
    t_len = hidden_states.shape[0]
    width = q_proj_w.shape[0]
    heads = width // KDA_HEAD_DIM
    device = hidden_states.device
    dtype = hidden_states.dtype

    q_raw = F.linear(hidden_states, q_proj_w)
    k_raw = F.linear(hidden_states, k_proj_w)
    v_raw = F.linear(hidden_states, v_proj_w)
    raw_g = F.linear(hidden_states, f_proj_w).view(t_len, heads, KDA_HEAD_DIM)
    gate_z = F.linear(hidden_states, g_proj_w).view(t_len, heads, KDA_HEAD_DIM)
    beta = torch.sigmoid(F.linear(hidden_states, b_proj_w).float())  # [T, heads]

    if conv_states is None:
        cq = torch.zeros((width, KDA_SHORT_CONV_KERNEL - 1), dtype=dtype, device=device)
        ck = torch.zeros((width, KDA_SHORT_CONV_KERNEL - 1), dtype=dtype, device=device)
        cv = torch.zeros((width, KDA_SHORT_CONV_KERNEL - 1), dtype=dtype, device=device)
    else:
        cq, ck, cv = conv_states

    def _causal_conv_silu(x: torch.Tensor, w: torch.Tensor, state: torch.Tensor):
        # x: [T, width], state: [width, 3], w: [width, 1, 4]
        x_cat = torch.cat([state, x.transpose(0, 1)], dim=1).unsqueeze(0)  # [1, width, 3+T]
        new_state = x_cat[0, :, -(KDA_SHORT_CONV_KERNEL - 1):].contiguous()
        y = F.conv1d(x_cat.float(), w.float(), groups=width)[0].transpose(0, 1)  # [T, width]
        return F.silu(y).to(dtype), new_state

    q, cq = _causal_conv_silu(q_raw, q_conv_w, cq)
    k, ck = _causal_conv_silu(k_raw, k_conv_w, ck)
    v, cv = _causal_conv_silu(v_raw, v_conv_w, cv)

    q = q.view(t_len, heads, KDA_HEAD_DIM).float()
    k = k.view(t_len, heads, KDA_HEAD_DIM).float()
    v = v.view(t_len, heads, KDA_HEAD_DIM).float()

    # L2-normalize Q and K in FP32 with eps=1e-6 (matching fla & b12x kda_math)
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) * (KDA_HEAD_DIM ** -0.5)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)

    # Lower-bounded safe decay gate: lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))
    rate = torch.exp(A_log.float()).view(1, heads, 1)
    bias = dt_bias.float().view(1, heads, KDA_HEAD_DIM)
    decay = torch.exp(float(lower_bound) * torch.sigmoid(rate * (raw_g.float() + bias)))  # [T, H, D]

    state = (
        torch.zeros((heads, KDA_HEAD_DIM, KDA_HEAD_DIM), dtype=torch.float32, device=device)
        if recurrent_state is None
        else recurrent_state.float().clone()
    )
    outs = torch.empty((t_len, heads, KDA_HEAD_DIM), dtype=torch.float32, device=device)
    for t in range(t_len):
        # State layout [H, K, V]: decay per key coordinate
        state = state * decay[t].unsqueeze(-1)
        kv_pred = torch.einsum("hk,hkv->hv", k[t], state)
        delta = (v[t] - kv_pred) * beta[t].unsqueeze(-1)
        state = state + torch.einsum("hk,hv->hkv", k[t], delta)
        outs[t] = torch.einsum("hk,hkv->hv", q[t], state)

    # FusedRMSNormGated(..., activation='sigmoid'): rms_norm(o) * sigmoid(z)
    rms = torch.rsqrt(outs.square().mean(dim=-1, keepdim=True) + eps)
    normed = (outs * rms * o_norm_w.float().view(1, 1, KDA_HEAD_DIM)) * torch.sigmoid(gate_z.float())
    out = F.linear(normed.to(dtype).reshape(t_len, width), o_proj_w)
    return out, state, (cq, ck, cv)


class PreparedLingKDA:
    """Prepared CUDA-graph KDA block using b12x ``short_conv`` + ``kda_prefill`` / ``gdn_decode``.

    Unlike Kimi K3, Ling-3.3 sets ``no_kda_lora=True`` so ``q, k, v, f, g`` fuse cleanly
    into a single ``5 * width`` projection with zero intermediate LoRA bottleneck.
    """

    def __init__(
        self,
        weights: dict,
        source: torch.Tensor,
        state,
        metadata,
        *,
        mode: str,
        eps: float = RMS_NORM_EPS,
        lower_bound: float = KDA_LOWER_BOUND,
        session,
        name: str,
        workspace,
        buffers: dict,
        records=None,
        encoded=None,
        allow_aux_stream: bool = True,
    ):
        from b12x.preparation import PreparedCall
        from b12x.sequence import gdn_decode, kda_prefill, short_conv
        from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
        from hyperflare_recipes.components.kda_speculation import register_recording
        from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
        from hyperflare_recipes.components.recurrent import prepare_sequence_binding
        from ignition.preparation.tuning import declare, register_finalizer

        mode = "decode" if mode == "verify" else mode
        self.recording = records is not None
        self.state = state
        self.metadata = metadata
        self.weights = weights
        self.eps = float(eps)
        self.lower_bound = float(lower_bound)
        self.mode = mode
        self.fused = None

        tokens, hidden = source.shape
        heads = state.recurrent.shape[1]
        width = heads * KDA_HEAD_DIM
        device = source.device
        self.tokens, self.heads, self.width = tokens, heads, width
        self._use_side_beta = bool(
            allow_aux_stream
            and workspace is not None
            and getattr(workspace, "overlap", False)
            and device.type == "cuda"
            and tokens > 8
        )
        self._beta_task = None
        self.use_w8a16_gemv = (
            mode == "decode"
            and tokens <= _W8A16_GEMV_MAX_TOKENS
            and encoded is None
            and _extract_mxfp8_raw_parts(weights["qkvfg"]) is not None
            and _extract_mxfp8_raw_parts(weights["o_proj"]) is not None
        )
        self._qkvfg_raw = _extract_mxfp8_raw_parts(weights["qkvfg"]) if self.use_w8a16_gemv else None
        self._oproj_raw = _extract_mxfp8_raw_parts(weights["o_proj"]) if self.use_w8a16_gemv else None
        self.uses_encoded_input = encoded is not None

        def _buf(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
            key = (role, shape, dtype)
            t = buffers.get(key)
            if t is None:
                t = torch.zeros(shape, dtype=dtype, device=device)
                buffers[key] = t
            return t

        self.qkvfg = _buf("kda.qkvfg", (tokens, 5 * width))
        self.beta = _buf("kda.beta", (tokens, heads))
        mixed = _buf("kda.mixed", (tokens, 3 * width))
        recurrence = _buf("kda.recurrence", (tokens, width))
        gated = _buf("kda.gated", (tokens, width))
        output_decl = _buf("ling.hidden_output", (tokens, hidden))

        qkv = self.qkvfg[:, : 3 * width]
        raw_g_3d = torch.as_strided(
            self.qkvfg, (tokens, heads, KDA_HEAD_DIM), (5 * width, KDA_HEAD_DIM, 1), 3 * width
        )
        gate_3d = torch.as_strided(
            self.qkvfg, (tokens, heads, KDA_HEAD_DIM), (5 * width, KDA_HEAD_DIM, 1), 4 * width
        )
        from b12x.gemm.blockscaled import MXFP8LinearWeight
        from b12x.quantization import mxfp8

        self.use_encoded_o_proj = (
            mode == "prefill"
            and tokens >= 128
            and tokens % 128 == 0
            and isinstance(weights["o_proj"], MXFP8LinearWeight)
            and weights["o_proj"].padded_in_features == width
            and not self.use_w8a16_gemv
        )
        encoded_o_decl = None
        self._encoded_o_shapes = None
        if self.use_encoded_o_proj:
            v_s, sr_s, sm_s = mxfp8.dense_rows_storage_shapes(tokens, width)
            self._encoded_o_shapes = (v_s, sr_s, sm_s)
            encoded_o_decl = mxfp8.dense_rows_from_bases(
                _buf("kda.o_enc_v", v_s, torch.float8_e4m3fn),
                _buf("kda.o_enc_sr", sr_s, torch.uint8),
                _buf("kda.o_enc_sm", sm_s, torch.uint8),
            )

        if self.use_w8a16_gemv:
            self.input_proj = None
            self.output_proj = None
        else:
            self.input_proj = prepare_projection(
                source,
                weights["qkvfg"],
                self.qkvfg,
                session=session,
                name=f"{name}.qkvfg",
                workspace=workspace,
                encoded=encoded,
            )
            self.output_proj = prepare_projection(
                gated,
                weights["o_proj"],
                output_decl,
                session=session,
                name=f"{name}.o_proj",
                workspace=workspace,
                encoded=encoded_o_decl,
            )
        self.beta_proj = UnquantizedProjection(
            source, weights["b_proj"], self.beta, session=session, name=f"{name}.b_proj"
        )
        if self._use_side_beta:
            from hyperflare_recipes.components import side_streams

            bp = self.beta_proj
            self._beta_task = side_streams.register(
                lambda inputs, outputs, _p=bp: _p.run_into(inputs[0], outputs[0]),
                "ling33-aux",
                device,
            )

        sequences = metadata.query_start_loc.numel() - 1
        conv_args = dict(
            x=qkv,
            conv_weight=weights["convolution"],
            query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            conv_state=state.convolution,
            out=mixed,
        )
        conv_caps = short_conv.Caps(
            device=device,
            mode=mode,
            channels=3 * width,
            kernel_size=KDA_SHORT_CONV_KERNEL,
            max_tokens=tokens,
            max_seqs=sequences,
            max_state_slots=state.convolution.shape[0],
            max_speculative_tokens=state.convolution.shape[-1] - (KDA_SHORT_CONV_KERNEL - 1),
        )
        self.conv_plan = short_conv.plan(conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args))
        prepare_sequence_binding(
            self.conv_plan,
            conv_args,
            session=session,
            name=f"{name}.conv",
            mode=mode,
            public_bind=short_conv.bind,
            bind_plan=True,
            workspace=workspace,
            set_binding=lambda b: setattr(self, "convolution", b),
        )

        recurrent = state.recurrent if records is None else state.recurrent[: records[0].shape[0]]
        self.recurrent_state = recurrent
        common = dict(
            raw_g=raw_g_3d,
            raw_beta=self.beta,
            A_log=weights["A_log"],
            dt_bias=weights["dt_bias"].view(heads, KDA_HEAD_DIM),
            recurrent_state=recurrent,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            output=(gated if mode == "decode" else recurrence).view(tokens, heads, KDA_HEAD_DIM),
        )
        self.options = {"lower_bound": self.lower_bound}
        if mode == "decode":
            self.options["eps"] = self.eps
            caps = gdn_decode.Caps(
                device=device,
                max_tokens=tokens,
                max_seqs=sequences,
                max_state_slots=recurrent.shape[0],
                key_heads=heads,
                value_heads=heads,
                state_index_columns=metadata.state_indices.shape[1],
                gate_activation="sigmoid",
                null_state_index=0,
                recover_speculative_state=records is not None,
            )
            args = dict(
                common,
                mixed_qkv=mixed,
                z=gate_3d,
                norm_weight=weights["o_norm"],
                query_start_loc=metadata.query_start_loc,
                num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices,
            )
            if records is not None:
                args.update(correction_cache=records[0], kg_cache=records[1])
                self.handle = register_recording(self)
            plan = gdn_decode.plan(caps, invocation=gdn_decode.invocation_from_tensors(caps, **args))
            bind, method = gdn_decode.bind_kda, "bind_kda"
        else:
            caps = kda_prefill.Caps(
                device=device,
                max_tokens=tokens,
                max_seqs=sequences,
                max_state_slots=state.recurrent.shape[0],
                heads=heads,
                null_state_index=0,
            )
            q, k, v = (x.view(tokens, heads, KDA_HEAD_DIM) for x in mixed.split(width, dim=-1))
            args = dict(
                common,
                q=q,
                k=k,
                v=v,
                cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices,
                final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices,
                checkpoint_offsets=metadata.checkpoint_offsets,
            )
            plan = kda_prefill.plan(caps, invocation=kda_prefill.invocation_from_tensors(**args))
            bind, method = kda_prefill.bind, "bind"
            self.norm = PreparedGatedRMSNorm(
                recurrence.view(tokens, heads, KDA_HEAD_DIM),
                gate_3d,
                weights["o_norm"],
                None if encoded_o_decl is not None else gated.view(tokens, heads, KDA_HEAD_DIM),
                metadata.num_tokens,
                eps=self.eps,
                encoded=encoded_o_decl,
            )
        self.plan = plan
        prepare_sequence_binding(
            plan,
            args,
            session=session,
            name=f"{name}.recurrence",
            mode=mode,
            public_bind=bind,
            bind_method=method,
            workspace=workspace,
            run_options=self.options,
            set_binding=lambda b: setattr(self, "recurrence", b),
        )
        self.fused_plan = None
        if self.recording:
            self.fused_plan = gdn_decode.plan_kda_fused_verify(
                self.plan,
                self.conv_plan,
                conv_weight=weights["convolution"],
                norm_weight=weights["o_norm"],
                conv_state=state.convolution,
            )
            declare(
                session,
                (
                    self.fused_plan.request(
                        name=f"{name}.fused_verify",
                        prepare_call=lambda _state: PreparedCall(run=lambda: None),
                    ),
                ),
            )
        for proj in (self.input_proj, self.beta_proj, self.output_proj):
            if proj is not None:
                proj.functional(session=session)
        if mode == "prefill":
            self.norm.functional(session=session, dynamic_live=True)
        register_finalizer(session, self._finalize)

    def _finalize(self):
        from b12x.sequence import gdn_decode

        self.conv_bytes = self.conv_plan.scratch_specs()[0].nbytes
        self.recurrence_bytes = sum(spec.nbytes for spec in self.plan.scratch_specs())
        if self.recording and self.fused_plan is not None:
            self.fused = gdn_decode.prepare_kda_fused_verify(
                self.recurrence,
                self.convolution,
                retain_examples=False,
                plan=self.fused_plan,
            )
        self.qkvfg = self.beta = self.metadata = None
        self.convolution = self.recurrence = None

    def __call__(self, source: torch.Tensor, metadata, *, records=None, encoded=None) -> torch.Tensor:
        from b12x.sequence.gdn_decode import gdn_decode_out as kda_decode_out
        from b12x.sequence.kda_prefill import kda_prefill_out
        from hyperflare_recipes.components.kda_speculation import _record, _record_fused
        from hyperflare_recipes.components.recurrent import run_short_conv

        tokens, heads, width = source.shape[0], self.heads, self.width
        beta_task = self._beta_task if source.is_cuda else None
        if beta_task is not None:
            beta = self.beta_proj.allocate(source.device)
            beta_task.launch(source, [source], [beta])
        if self.use_w8a16_gemv:
            w_fp8, w_sf = self._qkvfg_raw
            qkvfg = run_w8a16_mxfp8_gemv(source, w_fp8, w_sf)
        elif encoded is not None and self.uses_encoded_input:
            qkvfg = self.input_proj(source, encoded_bases=encoded)
        else:
            qkvfg = self.input_proj(source)
        if beta_task is not None:
            beta_task.join(qkvfg, [source], [beta])
        else:
            beta = self.beta_proj(source)
        qkv = qkvfg[:, : 3 * width]
        raw_g = torch.as_strided(
            qkvfg, (tokens, heads, KDA_HEAD_DIM), (5 * width, KDA_HEAD_DIM, 1), 3 * width
        )
        gate = torch.as_strided(
            qkvfg, (tokens, heads, KDA_HEAD_DIM), (5 * width, KDA_HEAD_DIM, 1), 4 * width
        )
        dt_bias = self.weights["dt_bias"].view(heads, KDA_HEAD_DIM)

        def _project_out(gated_flat: torch.Tensor) -> torch.Tensor:
            if self.use_w8a16_gemv:
                w_fp8, w_sf = self._oproj_raw
                return run_w8a16_mxfp8_gemv(gated_flat, w_fp8, w_sf)
            return self.output_proj(gated_flat)

        if self.recording and self.fused is not None:
            output = torch.empty((tokens, heads, KDA_HEAD_DIM), dtype=source.dtype, device=source.device)
            _record_fused(
                [
                    qkv, raw_g, beta, gate, self.weights["A_log"], dt_bias,
                    self.weights["o_norm"], self.weights["convolution"],
                    metadata.query_start_loc, metadata.convolution_slots,
                    metadata.fresh, metadata.accepted_tokens, metadata.state_indices,
                    metadata.num_seqs, metadata.num_tokens,
                ],
                self.recurrent_state,
                output,
                *records,
                self.state.convolution,
                self.handle,
            )
            return _project_out(output.reshape(tokens, width))

        mixed = torch.empty((tokens, 3 * width), dtype=source.dtype, device=source.device)
        conv_scratch = torch.empty(self.conv_bytes, dtype=torch.uint8, device=source.device)
        run_short_conv(
            self.conv_plan,
            x=qkv,
            conv_weight=self.weights["convolution"],
            query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            conv_state=self.state.convolution,
            out=mixed,
            scratch=conv_scratch,
        )
        output = torch.empty((tokens, heads, KDA_HEAD_DIM), dtype=source.dtype, device=source.device)
        if self.recording:
            scratch = torch.empty(self.recurrence_bytes, dtype=torch.uint8, device=source.device)
            _record(
                [
                    mixed, raw_g, beta, gate, self.weights["A_log"], dt_bias,
                    self.weights["o_norm"], metadata.query_start_loc,
                    metadata.accepted_tokens, metadata.state_indices,
                    metadata.num_seqs, metadata.num_tokens,
                ],
                self.recurrent_state,
                output,
                *records,
                scratch,
                self.handle,
            )
        elif self.mode == "decode":
            kda_decode_out(
                mixed, raw_g, beta, gate, self.weights["A_log"], dt_bias,
                self.weights["o_norm"], self.recurrent_state,
                metadata.query_start_loc, metadata.accepted_tokens, metadata.state_indices,
                metadata.num_seqs, metadata.num_tokens,
                output, self.eps, KDA_HEAD_DIM ** -0.5, self.lower_bound, self.plan.handle,
            )
        else:
            scratch = torch.empty(self.recurrence_bytes, dtype=torch.uint8, device=source.device)
            q, k, v = (val.view(tokens, heads, KDA_HEAD_DIM) for val in mixed.split(width, dim=-1))
            kda_prefill_out(
                [
                    q, k, v, raw_g, beta, self.weights["A_log"], dt_bias,
                    metadata.query_start_loc, metadata.initial_state_indices,
                    metadata.final_state_indices, metadata.checkpoint_state_indices,
                    metadata.checkpoint_offsets, metadata.num_seqs, metadata.num_tokens,
                ],
                scratch,
                self.recurrent_state,
                output,
                self.plan.handle,
                self.lower_bound,
                None,
                self.eps,
                None,
                None,
            )
            if self.use_encoded_o_proj:
                v_s, sr_s, sm_s = self._encoded_o_shapes
                enc_bases = (
                    torch.empty(v_s, dtype=torch.float8_e4m3fn, device=source.device),
                    torch.empty(sr_s, dtype=torch.uint8, device=source.device),
                    torch.empty(sm_s, dtype=torch.uint8, device=source.device),
                )
                self.norm(output, gate, encoded_bases=enc_bases, live=metadata.num_tokens)
                return self.output_proj(output.reshape(tokens, width), encoded_bases=enc_bases)
            output = self.norm(output, gate, live=metadata.num_tokens)
        return _project_out(output.reshape(tokens, width))

    def run_fused(self, reads, recurrent_state, output, corrections, keys_gates, convolution_state):
        (
            qkv, raw_g, raw_beta, z, A_log, dt_bias, norm_weight, conv_weight,
            query_start_loc, convolution_slots, fresh, accepted_tokens, state_indices,
            num_seqs, num_tokens,
        ) = reads
        binding = SimpleNamespace(
            raw_g=raw_g, raw_beta=raw_beta, A_log=A_log, dt_bias=dt_bias,
            recurrent_state=recurrent_state, query_start_loc=query_start_loc,
            state_indices=state_indices, num_accepted_tokens=accepted_tokens,
            num_seqs=num_seqs, num_tokens=num_tokens, output=output, z=z,
            norm_weight=norm_weight, correction_cache=corrections, kg_cache=keys_gates,
        )
        convolution = SimpleNamespace(
            x=qkv, conv_weight=conv_weight, state_slot_ids=convolution_slots,
            state_is_fresh=fresh, num_accepted_tokens=accepted_tokens,
            conv_state=convolution_state, query_start_loc=query_start_loc,
            num_seqs=num_seqs, num_tokens=num_tokens,
        )
        self.fused.run_dynamic(
            binding, convolution, scale=KDA_HEAD_DIM ** -0.5, lower_bound=self.lower_bound, eps=self.eps
        )

    def run_recorded(self, reads, recurrent_state, output, corrections, keys_gates, scratch):
        from b12x.sequence import gdn_decode

        (
            mixed_qkv, raw_g, raw_beta, z, A_log, dt_bias, norm_weight, query_start_loc,
            num_accepted_tokens, state_indices, num_seqs, num_tokens,
        ) = reads
        binding = gdn_decode.bind_kda(
            self.plan, scratch=scratch, mixed_qkv=mixed_qkv, raw_g=raw_g, raw_beta=raw_beta,
            z=z, A_log=A_log, dt_bias=dt_bias, norm_weight=norm_weight,
            recurrent_state=recurrent_state, query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens, state_indices=state_indices,
            num_seqs=num_seqs, num_tokens=num_tokens, output=output,
            correction_cache=corrections, kg_cache=keys_gates,
        )
        gdn_decode.run_kda(binding, lower_bound=self.lower_bound, eps=self.eps)
