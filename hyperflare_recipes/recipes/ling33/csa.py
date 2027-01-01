# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""9-layer Compressed Sparse MLA (CSA) for Ling-3.3-flash with absorbed w_kc/w_vc,
fused [2408, 4096] BF16 input projection, 656B FP8 latent cache, PreparedHeadGate,
and intra-switch Block-4 striped DCP=4."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .config import (
    INDEX_HEAD_DIM,
    INDEX_N_HEADS,
    INDEX_TOPK,
    INDEX_TOPK_BLOCKS,
    KV_LORA_RANK,
    Q_LORA_RANK,
    QK_HEAD_DIM,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    RMS_NORM_EPS,
    V_HEAD_DIM,
)
from .dcp import LATENT_RECORD_BYTES, LATENT_SUBPAGE_RECORDS, PAGE_RECORDS, Block4DCPShards
from .indexer import CSAPendingBlockState, PreparedLingCSAIndexer, reference_csa_indexer_select
from .kda import _W8A16_GEMV_MAX_TOKENS, _extract_mxfp8_raw_parts
from .mrope import apply_rotary_interleave
from .mxfp8_decode import run_w8a16_mxfp8_gemv

ABSORBED_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


@triton.jit
def _csa_norm_rope_pack_latent_kernel(
    FusedIn_ptr,
    QANormW_ptr,
    KVNormW_ptr,
    Cos_ptr,
    Sin_ptr,
    WriteSlots_ptr,
    QLoraOut_ptr,
    LatentOut_ptr,
    KRotOut_ptr,
    LatentCache_ptr,
    fused_stride,
    cs_stride,
    qlora_stride,
    lat_stride,
    krot_stride,
    eps,
    Q_RANK: tl.constexpr,
    KV_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    WRITE_DEBUG_OUTS: tl.constexpr,
):
    """Single-kernel CSA input norm + interleaved MRoPE on k_rot + 656B FP8 latent cache pack.

    Reads ``fused_in [M, 2408]`` (``q_a [0:1536]``, ``k_pass [1536:2048]``, ``k_rot [2048:2112]``):
      1. ``q_lora = RMSNorm(q_a, q_a_norm_w, eps)``
      2. ``latent = RMSNorm(k_pass, kv_a_norm_w, eps)``
      3. ``k_rot  = interleave_mrope(k_rot_in, cos, sin)``
      4. When ``WRITE_CACHE`` and ``slot >= 0``: packs ``(latent 4x128 E4M3 + 4 FP32 scales + 64 BF16 k_rot)``
         directly into ``LatentCache[slot]`` (656 bytes) using aligned vectorized 32b/16b stores.
    """
    row = tl.program_id(0).to(tl.int64)
    base_in = FusedIn_ptr + row * fused_stride

    # 1. RMSNorm on q_a [1536] in 3x512 chunks
    sum_sq_q = 0.0
    for c in tl.static_range(3):
        offs = c * 512 + tl.arange(0, 512)
        v = tl.load(base_in + offs).to(tl.float32)
        sum_sq_q += tl.sum(v * v, axis=0)
    rstd_q = tl.rsqrt(sum_sq_q / Q_RANK + eps)
    for c in tl.static_range(3):
        offs = c * 512 + tl.arange(0, 512)
        v = tl.load(base_in + offs).to(tl.float32)
        w = tl.load(QANormW_ptr + offs).to(tl.bfloat16)
        q_n = (v * rstd_q).to(tl.bfloat16) * w
        tl.store(QLoraOut_ptr + row * qlora_stride + offs, q_n)

    # 2. RMSNorm on k_pass [512]
    k_offs = tl.arange(0, 512)
    kv_raw = tl.load(base_in + Q_RANK + k_offs).to(tl.float32)
    rstd_kv = tl.rsqrt(tl.sum(kv_raw * kv_raw, axis=0) / KV_RANK + eps)
    kv_w = tl.load(KVNormW_ptr + k_offs).to(tl.bfloat16)
    lat_bf16 = (kv_raw * rstd_kv).to(tl.bfloat16) * kv_w
    if WRITE_DEBUG_OUTS:
        tl.store(LatentOut_ptr + row * lat_stride + k_offs, lat_bf16)

    # 3. Interleaved MRoPE on k_rot [64]: reorder [evens..., odds...] -> half-split rotate
    half = tl.arange(0, 32)
    even = half * 2
    odd = even + 1
    krot_base = base_in + Q_RANK + KV_RANK
    cs_base = row * cs_stride
    xe = tl.load(krot_base + even).to(tl.float32)
    xo = tl.load(krot_base + odd).to(tl.float32)
    c0 = tl.load(Cos_ptr + cs_base + half).to(tl.float32)
    c1 = tl.load(Cos_ptr + cs_base + 32 + half).to(tl.float32)
    s0 = tl.load(Sin_ptr + cs_base + half).to(tl.float32)
    s1 = tl.load(Sin_ptr + cs_base + 32 + half).to(tl.float32)
    y0 = (xe * c0 - xo * s0).to(tl.bfloat16)
    y1 = (xo * c1 + xe * s1).to(tl.bfloat16)
    if WRITE_DEBUG_OUTS:
        tl.store(KRotOut_ptr + row * krot_stride + half, y0)
        tl.store(KRotOut_ptr + row * krot_stride + 32 + half, y1)

    # 4. Pack 656-byte FP8 latent record directly into paged cache (16B aligned per slot)
    if WRITE_CACHE:
        slot = tl.load(WriteSlots_ptr + row).to(tl.int64)
        if slot >= 0:
            dst = LatentCache_ptr + slot * 656
            lat_f32 = lat_bf16.to(tl.float32)
            # 4 groups of 128 elements -> 512 E4M3 at [0..512), 4 FP32 scales at [512..528), 64 BF16 k_rot at [528..656)
            # Matches b12x ModelType.GLM_NSA (concat_and_cache_glm_nsa_mla) byte-for-byte!
            lat_4 = tl.reshape(lat_f32, (4, 128))
            amax4 = tl.maximum(tl.max(tl.abs(lat_4), axis=1), 1e-12)  # [4]
            scales4 = amax4 / 448.0  # [4]
            q4 = tl.minimum(tl.maximum(lat_4 / scales4[:, None], -448.0), 448.0).to(tl.float8e4nv)
            tl.store(dst + k_offs, tl.reshape(q4, (512,)).to(tl.uint8, bitcast=True))

            # Vectorized aligned 32-bit stores for 4 FP32 scales at bytes [512..528)
            g4 = tl.arange(0, 4)
            s_u32 = scales4.to(tl.uint32, bitcast=True)
            tl.store(tl.cast(dst + 512, tl.pointer_type(tl.uint32)) + g4, s_u32)

            # Vectorized aligned 16-bit stores for 64 BF16 k_rot at bytes [528..656)
            krot_u16_ptr = tl.cast(dst + 528, tl.pointer_type(tl.uint16))
            tl.store(krot_u16_ptr + half, y0.to(tl.uint16, bitcast=True))
            tl.store(krot_u16_ptr + 32 + half, y1.to(tl.uint16, bitcast=True))


@triton.jit
def _csa_rotate_q_and_copy_absorbed_kernel(
    QStates_ptr,
    Absorbed_ptr,
    Cos_ptr,
    Sin_ptr,
    q_row_stride,
    q_head_stride,
    abs_row_stride,
    abs_head_stride,
    cs_row_stride,
    HEADS: tl.constexpr,
):
    """Apply interleaved MRoPE to ``q_states[:, :, 128:192]`` and write directly to ``absorbed[:, :, 512:576]``."""
    idx = tl.program_id(0).to(tl.int64)
    row = idx // HEADS
    head = idx - row * HEADS
    half = tl.arange(0, 32)
    even = half * 2
    odd = even + 1
    q_base = QStates_ptr + row * q_row_stride + head * q_head_stride + 128
    a_base = Absorbed_ptr + row * abs_row_stride + head * abs_head_stride + 512
    cs_base = row * cs_row_stride
    xe = tl.load(q_base + even).to(tl.float32)
    xo = tl.load(q_base + odd).to(tl.float32)
    c0 = tl.load(Cos_ptr + cs_base + half).to(tl.float32)
    c1 = tl.load(Cos_ptr + cs_base + 32 + half).to(tl.float32)
    s0 = tl.load(Sin_ptr + cs_base + half).to(tl.float32)
    s1 = tl.load(Sin_ptr + cs_base + 32 + half).to(tl.float32)
    tl.store(a_base + half, (xe * c0 - xo * s0).to(tl.bfloat16))
    tl.store(a_base + 32 + half, (xo * c1 + xe * s1).to(tl.bfloat16))


@torch.library.custom_op(
    "flare::ling33_csa_norm_rope_pack_latent",
    mutates_args=("q_lora", "latent", "k_rot", "latent_cache_flat"),
)
def _csa_norm_rope_pack_latent_op(
    fused_in: torch.Tensor,
    q_a_norm_w: torch.Tensor,
    kv_a_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    write_slots: torch.Tensor | None,
    q_lora: torch.Tensor,
    latent: torch.Tensor,
    k_rot: torch.Tensor,
    latent_cache_flat: torch.Tensor | None,
    eps: float,
    write_debug_outs: bool,
) -> None:
    m = int(fused_in.shape[0])
    write_cache = write_slots is not None and latent_cache_flat is not None
    dummy_slots = write_slots if write_cache else q_lora
    dummy_cache = latent_cache_flat if write_cache else q_lora
    with torch.cuda.device(fused_in.device):
        _csa_norm_rope_pack_latent_kernel[(m,)](
            fused_in,
            q_a_norm_w,
            kv_a_norm_w,
            cos,
            sin,
            dummy_slots,
            q_lora,
            latent,
            k_rot,
            dummy_cache,
            fused_in.stride(0),
            cos.stride(0),
            q_lora.stride(0),
            latent.stride(0),
            k_rot.stride(0),
            float(eps),
            Q_RANK=Q_LORA_RANK,
            KV_RANK=KV_LORA_RANK,
            ROPE_DIM=QK_ROPE_HEAD_DIM,
            WRITE_CACHE=write_cache,
            WRITE_DEBUG_OUTS=bool(write_debug_outs),
            num_warps=4,
        )


@_csa_norm_rope_pack_latent_op.register_fake
def _csa_norm_rope_pack_latent_fake(
    fused_in, q_a_norm_w, kv_a_norm_w, cos, sin, write_slots, q_lora, latent, k_rot,
    latent_cache_flat, eps, write_debug_outs,
):
    pass


def triton_csa_norm_rope_pack_latent_fp8(
    fused_in: torch.Tensor,
    q_a_norm_w: torch.Tensor,
    kv_a_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    write_slots: torch.Tensor | None = None,
    latent_cache_flat: torch.Tensor | None = None,
    eps: float = RMS_NORM_EPS,
    write_debug_outs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused RMSNorm(q_a, k_pass) + interleaved MRoPE(k_rot) + optional 656B FP8 paged cache write."""
    m = fused_in.shape[0]
    dev = fused_in.device
    q_lora = torch.empty((m, Q_LORA_RANK), dtype=torch.bfloat16, device=dev)
    if write_debug_outs:
        latent = torch.empty((m, KV_LORA_RANK), dtype=torch.bfloat16, device=dev)
        k_rot = torch.empty((m, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        latent = q_lora
        k_rot = q_lora
    write_cache = write_slots is not None and latent_cache_flat is not None
    _csa_norm_rope_pack_latent_op(
        fused_in,
        q_a_norm_w,
        kv_a_norm_w,
        cos,
        sin,
        write_slots if write_cache else None,
        q_lora,
        latent,
        k_rot,
        latent_cache_flat if write_cache else None,
        float(eps),
        bool(write_debug_outs),
    )
    return q_lora, latent, k_rot


@torch.library.custom_op("flare::ling33_csa_rotate_q_into_absorbed", mutates_args=("absorbed",))
def _csa_rotate_q_into_absorbed_op(
    q_states: torch.Tensor,
    absorbed: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    m, h, _ = q_states.shape
    with torch.cuda.device(q_states.device):
        _csa_rotate_q_and_copy_absorbed_kernel[(m * h,)](
            q_states,
            absorbed,
            cos,
            sin,
            q_states.stride(0),
            q_states.stride(1),
            absorbed.stride(0),
            absorbed.stride(1),
            cos.stride(0),
            HEADS=h,
            num_warps=2,
        )


@_csa_rotate_q_into_absorbed_op.register_fake
def _csa_rotate_q_into_absorbed_fake(q_states, absorbed, cos, sin):
    pass


def triton_csa_rotate_q_into_absorbed(
    q_states: torch.Tensor,
    absorbed: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    """Apply interleaved MRoPE to ``q_states[:, :, 128:192]`` and write directly to ``absorbed[:, :, 512:576]``."""
    _csa_rotate_q_into_absorbed_op(q_states, absorbed, cos, sin)


def reference_csa_forward(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_a_proj_w: torch.Tensor,
    q_a_norm_w: torch.Tensor,
    q_b_proj_w: torch.Tensor,
    kv_a_proj_w: torch.Tensor,
    kv_a_norm_w: torch.Tensor,
    w_kc: torch.Tensor,
    w_vc: torch.Tensor,
    g_proj_w: torch.Tensor,
    dense_w: torch.Tensor,
    indexer_weights: dict[str, torch.Tensor] | None = None,
    topk_blocks: int = INDEX_TOPK_BLOCKS,
    eps: float = RMS_NORM_EPS,
) -> torch.Tensor:
    """Exact single-sequence absorbed CSA reference matching ``BailingMoeV3MultiLatentAttention``."""
    t_len = hidden_states.shape[0]
    num_heads = w_kc.shape[0]
    dtype = hidden_states.dtype

    q_lora = _rms_norm(F.linear(hidden_states, q_a_proj_w), q_a_norm_w, eps=eps)
    q_states = F.linear(q_lora, q_b_proj_w).view(t_len, num_heads, QK_HEAD_DIM)
    q_pass, q_rot = torch.split(q_states, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)

    kv_a = F.linear(hidden_states, kv_a_proj_w)
    k_pass, k_rot = torch.split(kv_a, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
    latent = _rms_norm(k_pass, kv_a_norm_w, eps=eps)

    q_rot = apply_rotary_interleave(q_rot, cos.unsqueeze(1), sin.unsqueeze(1))
    k_rot = apply_rotary_interleave(k_rot, cos, sin)

    # Absorbed query & MQA key [T, H, 576] vs [T, 576]
    q_abs = torch.einsum("qhd,hdr->qhr", q_pass, w_kc)
    query = torch.cat((q_abs, q_rot), dim=-1)  # [T, H, 576]
    key = torch.cat((latent, k_rot), dim=-1)   # [T, 576]

    if indexer_weights is not None:
        keep, _ = reference_csa_indexer_select(
            hidden_states,
            q_lora,
            cos,
            sin,
            wq_b=indexer_weights["wq_b"],
            wk=indexer_weights["wk"],
            wk_gate=indexer_weights["wk_gate"],
            wk_gate_ape=indexer_weights["wk_gate_ape"],
            weights_proj=indexer_weights["weights_proj"],
            k_norm_weight=indexer_weights["k_norm.weight"],
            k_norm_bias=indexer_weights["k_norm.bias"],
            topk_blocks=topk_blocks,
        )
    else:
        pos = torch.arange(t_len, device=hidden_states.device)
        keep = pos[None, :] <= pos[:, None]

    scale = QK_HEAD_DIM ** -0.5
    logits = torch.einsum("qhr,kr->hqk", query.float(), key.float()) * scale
    logits = logits.masked_fill(~keep.unsqueeze(0), torch.finfo(logits.dtype).min)
    probs = torch.softmax(logits, dim=-1).masked_fill(~keep.unsqueeze(0), 0.0).to(dtype)
    context = torch.einsum("hqk,kr->qhr", probs, latent)
    attn_out = torch.einsum("qhr,hrd->qhd", context, w_vc)  # [T, H, 128]

    # Head-wise sigmoid output gate
    gate = torch.sigmoid(F.linear(hidden_states, g_proj_w).float()).to(dtype)  # [T, H]
    attn_out = (attn_out * gate.unsqueeze(-1)).reshape(t_len, num_heads * V_HEAD_DIM)
    return F.linear(attn_out, dense_w)


def pack_latent_fp8_record(latent: torch.Tensor, k_rot: torch.Tensor) -> torch.Tensor:
    """Pack ``(latent [N, 512], k_rot [N, 64])`` into 656-byte GLM_NSA FP8 MLA record
    (512 E4M3 at [0..512), 4 FP32 scales at [512..528), 64 BF16 k_rot at [528..656))."""
    n = latent.shape[0]
    device = latent.device
    lat_f = latent.float().view(n, 4, 128)
    amax = lat_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scales = (amax / 448.0).squeeze(-1).to(torch.float32)  # [N, 4]
    q = (lat_f / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(n, 512)
    out = torch.empty((n, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
    out[:, :512].copy_(q.view(torch.uint8))
    out[:, 512:528].view(torch.float32).copy_(scales)
    out[:, 528:656].copy_(k_rot.to(torch.bfloat16).contiguous().view(torch.uint8).view(n, 128))
    return out


class PreparedLingCSA:
    """Prepared CUDA-graph 9-layer Compressed Sparse MLA with 656B FP8 cache, PreparedHeadGate, and DCP=4."""

    def __init__(
        self,
        weights: dict[str, object],
        source: torch.Tensor,
        latent_cache: torch.Tensor,
        index_cache: torch.Tensor,
        pending: CSAPendingBlockState,
        shards: Block4DCPShards,
        *,
        mode: str,
        eps: float = RMS_NORM_EPS,
        session,
        name: str,
        workspace,
        buffers: dict,
        dcp_context=None,
        max_page_table_width: int = 1024,
        allow_aux_stream: bool = True,
    ) -> None:
        from b12x.attention import sparse_mla
        from hyperflare_recipes.components.collectives import PreparedAllGather
        from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter
        from hyperflare_recipes.components.head_gate import PreparedHeadGate
        from hyperflare_recipes.components.linear import (
            BatchedUnquantizedProjection,
            UnquantizedProjection,
            prepare_projection,
        )
        from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA
        from ignition.preparation.tuning import register_finalizer

        self.weights = weights
        self.latent_cache = latent_cache  # [pages, 64, 656] uint8
        self.latent_cache_flat = latent_cache.view(-1, LATENT_RECORD_BYTES)
        self.shards = shards
        self.mode = mode
        self.eps = float(eps)

        tokens, hidden = source.shape
        q_heads = int(weights["w_kc"].shape[0])
        fused_w = weights["qkv_a_g_idx"]
        fused_out_dim = int(fused_w.shape[0])  # 2408 = 1536 + 576 + local_heads + 128 + 128 + 32
        local_heads = fused_out_dim - (Q_LORA_RANK + ABSORBED_HEAD_DIM + 2 * INDEX_HEAD_DIM + INDEX_N_HEADS)
        self.dcp_world = shards.world
        use_dcp = (
            self.dcp_world > 1
            and dcp_context is not None
            and dcp_context.head_exchange is not None
        )
        self.replicated_dcp_heads = bool(use_dcp and q_heads == local_heads * self.dcp_world)
        heads = local_heads
        self.tokens, self.hidden, self.heads, self.q_heads = tokens, hidden, heads, q_heads
        device = source.device
        self._use_side_q = bool(
            allow_aux_stream
            and workspace is not None
            and getattr(workspace, "overlap", False)
            and device.type == "cuda"
        )
        self._q_task = None
        self.use_w8a16_gemv = (
            mode == "decode"
            and tokens <= _W8A16_GEMV_MAX_TOKENS
            and _extract_mxfp8_raw_parts(weights["dense"]) is not None
        )
        self._dense_raw = _extract_mxfp8_raw_parts(weights["dense"]) if self.use_w8a16_gemv else None

        def _buf(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
            key = (role, shape, dtype)
            t = buffers.get(key)
            if t is None:
                t = torch.zeros(shape, dtype=dtype, device=device)
                buffers[key] = t
            return t

        chunk_rows = tokens
        if use_dcp and tokens > dcp_context.head_exchange.max_batch_size:
            chunk_rows = int(dcp_context.head_exchange.max_batch_size)
            if tokens % chunk_rows != 0:
                raise ValueError(f"CSA tokens ({tokens}) must be divisible by DCP chunk ({chunk_rows})")
        self.dcp_chunk = chunk_rows

        self.fused_in = _buf("csa.fused_in", (tokens, fused_out_dim))
        self.q_lora = _buf("csa.q_lora", (tokens, Q_LORA_RANK))
        self.q_states = _buf("csa.q_states", (tokens, q_heads, QK_HEAD_DIM))
        self.absorbed = _buf("csa.absorbed", (tokens, q_heads, ABSORBED_HEAD_DIM))
        self.attended = _buf("csa.attended", (tokens, heads, KV_LORA_RANK))
        self.expanded = _buf("csa.expanded", (tokens, heads, V_HEAD_DIM))
        self.output_decl = _buf("ling.hidden_output", (tokens, hidden))

        self.input_proj = UnquantizedProjection(
            source, fused_w, self.fused_in, session=session, name=f"{name}.qkv_a_g_idx"
        )
        self.q_b_proj = UnquantizedProjection(
            self.q_lora, weights["q_b_proj"], self.q_states.view(tokens, -1), session=session, name=f"{name}.q_b_proj"
        )
        self.absorb = BatchedUnquantizedProjection(
            self.q_states[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            weights["w_kc"],
            self.absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb",
        )
        total_heads = heads * self.dcp_world if use_dcp else heads
        max_sel = INDEX_TOPK
        self.sel_indices = _buf("csa.sel_indices", (chunk_rows, max_sel), torch.int32)
        self.sel_lengths = _buf("csa.sel_lengths", (chunk_rows,), torch.int32)
        self.cache_lengths = _buf("csa.cache_lengths", (chunk_rows,), torch.int32)

        self.head_gather = None
        self.lse_combine = None
        if self.replicated_dcp_heads:
            # No head_gather (all total_heads computed locally from replicated q_lora)
            # AND expand partial_o [512 -> 128] BEFORE lse_combine for 4x less PCIe bytes!
            partial_o = _buf("csa.partial_o", (chunk_rows, total_heads, KV_LORA_RANK), torch.bfloat16)
            partial_exp = _buf("csa.partial_exp", (chunk_rows, total_heads, V_HEAD_DIM), torch.bfloat16)
            lse_buf = _buf("csa.lse", (chunk_rows, total_heads), torch.float32)
            self.expand = BatchedUnquantizedProjection(
                partial_o.transpose(0, 1),
                weights["w_vc"],
                partial_exp.transpose(0, 1),
                major="n",
                session=session,
                name=f"{name}.expand",
            )
            self.lse_combine = PreparedLseReduceScatter(
                partial_exp,
                lse_buf,
                self.expanded[:chunk_rows],
                runtime=dcp_context.head_exchange,
                session=session,
                coordinator=dcp_context.coordinator,
                name=f"{name}.lse_combine",
                threads=128,
                block_limit=64,
            )
            mla_q, mla_o, mla_lse = self.absorbed[:chunk_rows], partial_o, lse_buf
        else:
            self.expand = BatchedUnquantizedProjection(
                self.attended.transpose(0, 1),
                weights["w_vc"],
                self.expanded.transpose(0, 1),
                major="n",
                session=session,
                name=f"{name}.expand",
            )
            if use_dcp:
                gathered_q = _buf("csa.gathered_q", (chunk_rows, total_heads, ABSORBED_HEAD_DIM), torch.bfloat16)
                partial_o = _buf("csa.partial_o", (chunk_rows, total_heads, KV_LORA_RANK), torch.bfloat16)
                lse_buf = _buf("csa.lse", (chunk_rows, total_heads), torch.float32)
                self.head_gather = PreparedAllGather(
                    self.absorbed[:chunk_rows].view(chunk_rows, -1),
                    gathered_q.view(chunk_rows, -1),
                    runtime=dcp_context.head_exchange,
                    session=session,
                    coordinator=dcp_context.coordinator,
                    name=f"{name}.head_gather",
                )
                self.lse_combine = PreparedLseReduceScatter(
                    partial_o,
                    lse_buf,
                    self.attended[:chunk_rows],
                    runtime=dcp_context.head_exchange,
                    session=session,
                    coordinator=dcp_context.coordinator,
                    name=f"{name}.lse_combine",
                    threads=128,
                    block_limit=64,
                )
                mla_q, mla_o, mla_lse = gathered_q, partial_o, lse_buf
            else:
                mla_q, mla_o, mla_lse = self.absorbed, self.attended, None

        gate_slice = self.fused_in[:, Q_LORA_RANK + ABSORBED_HEAD_DIM : Q_LORA_RANK + ABSORBED_HEAD_DIM + heads]
        self.head_gate = PreparedHeadGate(self.expanded, gate_slice, session=session, name=f"{name}.head_gate")

        if self.use_w8a16_gemv:
            self.output_proj = None
        else:
            self.output_proj = prepare_projection(
                self.expanded.view(tokens, heads * V_HEAD_DIM),
                weights["dense"],
                self.output_decl,
                session=session,
                name=f"{name}.dense",
                workspace=workspace,
            )

        self.indexer = PreparedLingCSAIndexer(
            weights,
            self.q_lora,
            index_cache,
            pending,
            shards,
            mode=mode,
            session=session,
            name=f"{name}.indexer",
            workspace=workspace,
            buffers=buffers,
            dcp_context=dcp_context,
            max_page_table_width=max_page_table_width,
        )

        mla_caps = sparse_mla.Caps(
            device=device,
            num_q_heads=total_heads,
            max_q_rows=chunk_rows,
            max_width=max_sel,
            softmax_scale=QK_HEAD_DIM ** -0.5,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            head_dim=ABSORBED_HEAD_DIM,
            v_head_dim=KV_LORA_RANK,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=LATENT_RECORD_BYTES,
            max_batch=chunk_rows,
            max_kv_rows=latent_cache.shape[0] * LATENT_SUBPAGE_RECORDS,
            page_size=LATENT_SUBPAGE_RECORDS,
            mode="decode" if mode in ("decode", "verify") else "extend",
            return_lse=mla_lse is not None,
            lse_scale="natural",
        )
        self.sparse_mla = PreparedSparseMLA(
            mla_q,
            latent_cache,
            self.sel_indices,
            self.cache_lengths,
            self.sel_lengths,
            mla_o,
            caps=mla_caps,
            session=session,
            name=f"{name}.sparse_mla",
            workspace=workspace,
            lse=mla_lse,
        )

        self.input_proj.functional(session=session)
        self.q_b_proj.functional(session=session)
        self.absorb.functional(session=session)
        self.expand.functional(session=session)
        self.head_gate.functional(session=session)
        if self.output_proj is not None:
            self.output_proj.functional(session=session)
        if self.head_gather is not None:
            self.head_gather.functional(session=session)
        if self.lse_combine is not None:
            self.lse_combine.functional(session=session)
        self.sparse_mla.functional(session=session)
        if self._use_side_q:
            from hyperflare_recipes.components import side_streams

            _qb, _ab, _tok, _hd = self.q_b_proj, self.absorb, tokens, q_heads

            def _run_q_side(inputs, outputs, qb=_qb, ab=_ab, t=_tok, nh=_hd):
                q_lora_in, cos_in, sin_in = inputs
                q_flat_out, abs_out = outputs
                qb.run_into(q_lora_in, q_flat_out)
                qs = q_flat_out.view(t, nh, QK_HEAD_DIM)
                ab(
                    qs[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
                    abs_out[:, :, :KV_LORA_RANK].transpose(0, 1),
                )
                triton_csa_rotate_q_into_absorbed(qs, abs_out, cos_in, sin_in)

            self._q_task = side_streams.register(_run_q_side, "ling33-aux", device)
        register_finalizer(session, self._release)

    def _release(self) -> None:
        for attr in (
            "fused_in", "q_lora", "q_states", "absorbed", "attended",
            "expanded", "output_decl", "sel_indices", "sel_lengths", "cache_lengths",
        ):
            setattr(self, attr, None)

    def __call__(
        self,
        source: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        state_slots: torch.Tensor,
        *,
        step_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        verify_records: list | None = None,
    ) -> torch.Tensor:
        from .dcp import triton_csa_step_metadata

        tokens = source.shape[0]
        h = self.heads

        fused = self.input_proj(source)
        # Split layout: q_a(1536) | k_pass(512) | k_rot(64) | g_proj(h) | wk(128) | wk_gate(128) | weights_proj(32)
        off_g = Q_LORA_RANK + ABSORBED_HEAD_DIM
        gate_slice = fused[:, off_g : off_g + h]
        raw_k = fused[:, off_g + h : off_g + h + INDEX_HEAD_DIM]
        gate_k = fused[:, off_g + h + INDEX_HEAD_DIM : off_g + h + 2 * INDEX_HEAD_DIM]
        idx_w = fused[:, off_g + h + 2 * INDEX_HEAD_DIM : off_g + h + 2 * INDEX_HEAD_DIM + INDEX_N_HEADS]
        if verify_records is not None:
            verify_records.append((raw_k, gate_k))

        # 1. Fused RMSNorm(q_a, k_pass) + MRoPE(k_rot) + 656B FP8 latent cache write
        if step_meta is not None:
            write_slots, block_slots, local_blks, cache_lens, tok_page_table = step_meta
        else:
            write_slots, block_slots, local_blks, cache_lens = triton_csa_step_metadata(
                positions, seq_lens, block_table, requests, self.shards
            )
            tok_page_table = None
        q_lora, _, _ = triton_csa_norm_rope_pack_latent_fp8(
            fused,
            self.weights["q_a_layernorm"],
            self.weights["kv_a_layernorm"],
            cos,
            sin,
            write_slots=write_slots,
            latent_cache_flat=self.latent_cache_flat,
            eps=self.eps,
            write_debug_outs=False,
        )

        # 2. Chunked DCP=4 prefill path (M > dcp_chunk) vs single-shot decode/verify/small-prefill
        qh = self.q_heads
        if self.dcp_chunk < tokens:
            self.indexer.update_cache_decode(
                raw_k, gate_k, cos, sin, positions, state_slots, block_table, requests,
                block_slots=block_slots,
            )
            q_states = self.q_b_proj(q_lora).view(tokens, qh, QK_HEAD_DIM)
            absorbed = torch.empty((tokens, qh, ABSORBED_HEAD_DIM), dtype=source.dtype, device=source.device)
            self.absorb(
                q_states[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
                absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
            )
            triton_csa_rotate_q_into_absorbed(q_states, absorbed, cos, sin)
            idx_q_fp8_all, idx_sw_all = self.indexer.project_rotate_quantize_queries(q_lora, idx_w, cos, sin)
            step = self.dcp_chunk
            if self.replicated_dcp_heads:
                expanded = torch.empty((tokens, h, V_HEAD_DIM), dtype=source.dtype, device=source.device)
                for off in range(0, tokens, step):
                    end = off + step
                    pt_slice = None if tok_page_table is None else tok_page_table[off:end]
                    sel_slots, sel_counts = self.indexer.select_local_slots_prequant_chunk(
                        idx_q_fp8_all[off:end],
                        idx_sw_all[off:end],
                        seq_lens[off:end],
                        block_table,
                        requests[off:end],
                        local_blks=local_blks[off:end],
                        tok_page_table=pt_slice,
                    )
                    partial_o, lse = self.sparse_mla(absorbed[off:end], sel_slots, cache_lens[off:end], sel_counts)
                    partial_exp = torch.empty((step, qh, V_HEAD_DIM), dtype=source.dtype, device=source.device)
                    self.expand(partial_o.transpose(0, 1), partial_exp.transpose(0, 1))
                    expanded[off:end].copy_(self.lse_combine(partial_exp, lse))
            else:
                attended = torch.empty((tokens, h, KV_LORA_RANK), dtype=source.dtype, device=source.device)
                for off in range(0, tokens, step):
                    end = off + step
                    pt_slice = None if tok_page_table is None else tok_page_table[off:end]
                    sel_slots, sel_counts = self.indexer.select_local_slots_prequant_chunk(
                        idx_q_fp8_all[off:end],
                        idx_sw_all[off:end],
                        seq_lens[off:end],
                        block_table,
                        requests[off:end],
                        local_blks=local_blks[off:end],
                        tok_page_table=pt_slice,
                    )
                    gq = self.head_gather(absorbed[off:end].reshape(step, -1)).view(
                        step, h * self.dcp_world, ABSORBED_HEAD_DIM
                    )
                    partial_o, lse = self.sparse_mla(gq, sel_slots, cache_lens[off:end], sel_counts)
                    attended[off:end].copy_(self.lse_combine(partial_o, lse))
                expanded = torch.empty((tokens, h, V_HEAD_DIM), dtype=source.dtype, device=source.device)
                self.expand(attended.transpose(0, 1), expanded.transpose(0, 1))
        else:
            # Overlap Branch 1 (q_b + w_kc absorb + MRoPE on AOT-safe side stream)
            # with Branch 2 (indexer cache update + FP8 top-512 + DCP4 cand_gather + Triton merge on main_stream)!
            q_task = self._q_task if source.is_cuda else None
            if q_task is not None:
                q_flat = self.q_b_proj.allocate(source.device)
                absorbed = torch.empty((tokens, qh, ABSORBED_HEAD_DIM), dtype=source.dtype, device=source.device)
                q_task.launch(q_lora, [q_lora, cos, sin], [q_flat, absorbed])
                self.indexer.update_cache_decode(
                    raw_k, gate_k, cos, sin, positions, state_slots, block_table, requests,
                    block_slots=block_slots,
                )
                sel_slots, sel_counts = self.indexer.select_local_slots(
                    q_lora, idx_w, cos, sin, seq_lens, block_table, requests,
                    local_blks=local_blks, tok_page_table=tok_page_table,
                )
                q_task.join(sel_slots, [q_lora, cos, sin], [q_flat, absorbed])
            else:
                self.indexer.update_cache_decode(
                    raw_k, gate_k, cos, sin, positions, state_slots, block_table, requests,
                    block_slots=block_slots,
                )
                q_states = self.q_b_proj(q_lora).view(tokens, qh, QK_HEAD_DIM)
                absorbed = torch.empty((tokens, qh, ABSORBED_HEAD_DIM), dtype=source.dtype, device=source.device)
                self.absorb(
                    q_states[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
                    absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
                )
                triton_csa_rotate_q_into_absorbed(q_states, absorbed, cos, sin)
                sel_slots, sel_counts = self.indexer.select_local_slots(
                    q_lora, idx_w, cos, sin, seq_lens, block_table, requests,
                    local_blks=local_blks, tok_page_table=tok_page_table,
                )

            # 3. Sparse MLA over 656B FP8 cache (+ DCP=4 LSE combine or fused attend_and_expand when DCP=1)
            if self.replicated_dcp_heads:
                partial_o, lse = self.sparse_mla(absorbed, sel_slots, cache_lens, sel_counts)
                partial_exp = torch.empty((tokens, qh, V_HEAD_DIM), dtype=source.dtype, device=source.device)
                self.expand(partial_o.transpose(0, 1), partial_exp.transpose(0, 1))
                expanded = self.lse_combine(partial_exp, lse)
            elif self.head_gather is not None:
                gathered_q = self.head_gather(absorbed.view(tokens, -1)).view(
                    tokens, h * self.dcp_world, ABSORBED_HEAD_DIM
                )
                partial_o, lse = self.sparse_mla(gathered_q, sel_slots, cache_lens, sel_counts)
                attended = self.lse_combine(partial_o, lse)
                expanded = torch.empty((tokens, h, V_HEAD_DIM), dtype=source.dtype, device=source.device)
                self.expand(attended.transpose(0, 1), expanded.transpose(0, 1))
            else:
                expanded = self.sparse_mla.attend_and_expand(
                    absorbed, sel_slots, cache_lens, sel_counts, self.weights["w_vc"]
                )

        # 4. Head-wise sigmoid gate + dense output projection
        self.head_gate(expanded, gate_slice)
        flat_exp = expanded.reshape(tokens, h * V_HEAD_DIM)
        if self.use_w8a16_gemv:
            w_fp8, w_sf = self._dense_raw
            return run_w8a16_mxfp8_gemv(flat_exp, w_fp8, w_sf)
        return self.output_proj(flat_exp)


__all__ = [
    "ABSORBED_HEAD_DIM",
    "PreparedLingCSA",
    "pack_latent_fp8_record",
    "reference_csa_forward",
    "triton_csa_norm_rope_pack_latent_fp8",
    "triton_csa_rotate_q_into_absorbed",
]
