# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-flash 72-layer decoder with inter-layer fused TP=8 collectives,
WireMxfp8RSAG (64<=M<=2048), DmaAllReduce (M>=4096), and WARMIND DUO Schema-v2 live steering."""

from __future__ import annotations

from collections.abc import Callable
import itertools
import weakref

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.steering import LayerSteeringV2

from .config import HIDDEN_SIZE, RMS_NORM_EPS

WIRE_MXFP8_MIN_TOKENS = 16
WIRE_MXFP8_MAX_TOKENS = 0  # Disabled: CoreStorage-native PreparedAllReduce beats WireMxfp8RSAG by 1.37-1.76x!
DMA_PREFILL_MIN_TOKENS = 1024
PIPELINED_PREFILL_MIN_TOKENS = 4096


def _collect_plans(*objs) -> tuple:
    plans = []
    for obj in objs:
        if obj is None:
            continue
        for attr in ("plan", "quantizer_plan", "conv_plan"):
            p = getattr(obj, attr, None)
            if p is not None:
                plans.append(p)
    return tuple(plans)

_WIRE_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_WIRE_HANDLES = itertools.count()


@triton.jit
def _residual_add_rms_norm_kernel(
    Delta_ptr,
    Residual_ptr,
    Addend_ptr,
    Weight_ptr,
    NormOut_ptr,
    ResOut_ptr,
    eps,
    H: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``res = residual + delta (+ addend)``, ``norm = rms_norm(res, weight, eps)``."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    d = tl.load(Delta_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_ADDEND:
        a = tl.load(Addend_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        d = (d + a).to(tl.bfloat16).to(tl.float32)
    r = tl.load(Residual_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    updated = (r + d).to(tl.bfloat16)
    tl.store(ResOut_ptr + row * H + offs, updated, mask=mask)
    uf = updated.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(uf * uf, axis=0) / H + eps)
    w = tl.load(Weight_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16)
    out = (uf * rstd).to(tl.bfloat16) * w
    tl.store(NormOut_ptr + row * H + offs, out, mask=mask)


@torch.library.custom_op("flare::ling33_residual_add_rms_norm", mutates_args=("residual", "norm_out"))
def _residual_add_rms_norm_op(
    delta: torch.Tensor,
    residual: torch.Tensor,
    addend: torch.Tensor | None,
    weight: torch.Tensor,
    norm_out: torch.Tensor,
    eps: float,
) -> None:
    m, h = delta.shape
    has_addend = addend is not None
    dummy_add = addend if has_addend else delta
    with torch.cuda.device(delta.device):
        _residual_add_rms_norm_kernel[(m,)](
            delta,
            residual,
            dummy_add,
            weight,
            norm_out,
            residual,
            float(eps),
            H=h,
            HAS_ADDEND=has_addend,
            BLOCK=triton.next_power_of_2(h),
            num_warps=8,
        )


@_residual_add_rms_norm_op.register_fake
def _residual_add_rms_norm_fake(delta, residual, addend, weight, norm_out, eps):
    pass


def triton_residual_add_rms_norm(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = RMS_NORM_EPS,
    addend: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add (+ optional addend) + RMSNorm returning ``(norm_out, residual_out)``."""
    if residual_out is None:
        residual_out = residual
    elif residual_out is not residual:
        residual_out.copy_(residual)
    if norm_out is None:
        norm_out = torch.empty_like(delta)
    if delta.device.type != "cuda":
        d_f = delta.float() if addend is None else (delta.float() + addend.float()).to(delta.dtype).float()
        upd = (residual_out.float() + d_f).to(delta.dtype)
        residual_out.copy_(upd)
        uf = upd.float()
        normed = (uf * torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + eps)).to(delta.dtype) * weight
        norm_out.copy_(normed)
        return norm_out, residual_out
    _residual_add_rms_norm_op(delta, residual_out, addend, weight, norm_out, float(eps))
    return norm_out, residual_out


@triton.jit
def _rms_norm_only_kernel(
    X_ptr,
    Weight_ptr,
    Out_ptr,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(X_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    w = tl.load(Weight_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16)
    tl.store(Out_ptr + row * H + offs, (x * rstd).to(tl.bfloat16) * w, mask=mask)


@torch.library.custom_op("flare::ling33_rms_norm", mutates_args=("out",))
def _rms_norm_only_op(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float) -> None:
    m, h = x.shape
    with torch.cuda.device(x.device):
        _rms_norm_only_kernel[(m,)](
            x, weight, out, float(eps), H=h, BLOCK=triton.next_power_of_2(h), num_warps=8,
        )


@_rms_norm_only_op.register_fake
def _rms_norm_only_fake(x, weight, out, eps):
    pass


def triton_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = RMS_NORM_EPS,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    if x.device.type != "cuda":
        xf = x.float()
        out.copy_((xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight)
        return out
    _rms_norm_only_op(x, weight, out, float(eps))
    return out


@triton.jit
def _residual_add_rms_norm_mxfp8_kernel(
    Delta_ptr,
    Residual_ptr,
    Addend_ptr,
    Weight_ptr,
    NormOut_ptr,
    ResOut_ptr,
    ValOut_ptr,
    ScaleRows_ptr,
    ScaleMma_ptr,
    eps,
    H: tl.constexpr,
    GROUPS: tl.constexpr,
    K_TILES: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    WRITE_NORM_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ResidualAdd + RMSNorm + bit-exact MXFP8 quantization (E4M3 + UE8M0 + F8_128x4 MMA scales).

    Eliminates separate ``mxfp8.quantize_dense_rows`` passes before KDA ``qkvfg`` (63L) and
    Dense MLP ``gate_up`` (4L) in prefill with 0 extra HBM reads!
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    if ADD_RESIDUAL:
        d = tl.load(Delta_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_ADDEND:
            a = tl.load(Addend_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            d = (d + a).to(tl.bfloat16).to(tl.float32)
        r = tl.load(Residual_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        updated = (r + d).to(tl.bfloat16)
        tl.store(ResOut_ptr + row * H + offs, updated, mask=mask)
    else:
        updated = tl.load(Residual_ptr + row * H + offs, mask=mask, other=0.0).to(tl.bfloat16)

    uf = updated.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(uf * uf, axis=0) / H + eps)
    w = tl.load(Weight_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16)
    out_bf16 = (uf * rstd).to(tl.bfloat16) * w
    if WRITE_NORM_BF16:
        tl.store(NormOut_ptr + row * H + offs, out_bf16, mask=mask)

    out_grp = tl.reshape(out_bf16.to(tl.float32), (GROUPS, 32))
    amax = tl.max(tl.abs(out_grp), axis=1)
    safe = tl.where(amax > 0.0, amax / 448.0, 1.0)
    bits = safe.to(tl.uint32, bitcast=True)
    sf_u8 = tl.minimum(
        tl.maximum(((bits >> 23) & 0xFF).to(tl.int32) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 0),
        254,
    ).to(tl.uint8)
    scale_f32 = (sf_u8.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(out_grp / scale_f32[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(ValOut_ptr + row * H + offs, tl.reshape(q, (H,)), mask=mask)

    g = tl.arange(0, GROUPS).to(tl.int64)
    tl.store(ScaleRows_ptr + row * GROUPS + g, sf_u8)
    tile_r = row >> 7
    local_r = row & 127
    grp_r = local_r >> 5
    lane_r = local_r & 31
    tile_k = g >> 2
    rem_k = g & 3
    mma_off = ((tile_r * K_TILES + tile_k) * 32 + lane_r) * 16 + grp_r * 4 + rem_k
    tl.store(ScaleMma_ptr + mma_off, sf_u8)


@torch.library.custom_op(
    "flare::ling33_residual_add_rms_norm_mxfp8",
    mutates_args=("residual", "norm_out", "val_out", "scale_rows", "scale_mma"),
)
def _residual_add_rms_norm_mxfp8_op(
    delta: torch.Tensor,
    residual: torch.Tensor,
    addend: torch.Tensor | None,
    weight: torch.Tensor,
    norm_out: torch.Tensor,
    val_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    eps: float,
    add_residual: bool,
    write_norm_bf16: bool,
) -> None:
    m, h = residual.shape
    has_addend = addend is not None and add_residual
    dummy_add = addend if has_addend else residual
    with torch.cuda.device(residual.device):
        _residual_add_rms_norm_mxfp8_kernel[(m,)](
            delta,
            residual,
            dummy_add,
            weight,
            norm_out,
            residual,
            val_out,
            scale_rows.view(-1),
            scale_mma.view(-1),
            float(eps),
            H=h,
            GROUPS=h // 32,
            K_TILES=h // 128,
            ADD_RESIDUAL=bool(add_residual),
            HAS_ADDEND=bool(has_addend),
            WRITE_NORM_BF16=bool(write_norm_bf16),
            BLOCK=triton.next_power_of_2(h),
            num_warps=8,
        )


@_residual_add_rms_norm_mxfp8_op.register_fake
def _residual_add_rms_norm_mxfp8_fake(
    delta, residual, addend, weight, norm_out, val_out, scale_rows, scale_mma,
    eps, add_residual, write_norm_bf16,
):
    pass


def triton_rms_norm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = RMS_NORM_EPS,
    write_norm_bf16: bool = True,
    encoded_shapes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused RMSNorm + MXFP8 dense quantization returning ``(norm_bf16, (values, scale_rows, scale_mma))``."""
    from b12x.quantization import mxfp8

    m, h = x.shape
    if encoded_shapes is None:
        encoded_shapes = mxfp8.dense_rows_storage_shapes(m, h)
    v_s, sr_s, sm_s = encoded_shapes
    norm_out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    val_out = torch.empty(v_s, dtype=torch.float8_e4m3fn, device=x.device)
    scale_rows = torch.empty(sr_s, dtype=torch.uint8, device=x.device)
    scale_mma = torch.empty(sm_s, dtype=torch.uint8, device=x.device)
    _residual_add_rms_norm_mxfp8_op(
        x, x, None, weight, norm_out, val_out, scale_rows, scale_mma,
        float(eps), False, bool(write_norm_bf16),
    )
    return norm_out, (val_out, scale_rows, scale_mma)


def triton_residual_add_rms_norm_mxfp8(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = RMS_NORM_EPS,
    addend: torch.Tensor | None = None,
    write_norm_bf16: bool = True,
    encoded_shapes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused ResidualAdd + RMSNorm + MXFP8 dense quant returning ``(norm_bf16, residual, encoded_bases)``."""
    from b12x.quantization import mxfp8

    m, h = residual.shape
    if encoded_shapes is None:
        encoded_shapes = mxfp8.dense_rows_storage_shapes(m, h)
    v_s, sr_s, sm_s = encoded_shapes
    norm_out = torch.empty((m, h), dtype=residual.dtype, device=residual.device)
    val_out = torch.empty(v_s, dtype=torch.float8_e4m3fn, device=residual.device)
    scale_rows = torch.empty(sr_s, dtype=torch.uint8, device=residual.device)
    scale_mma = torch.empty(sm_s, dtype=torch.uint8, device=residual.device)
    _residual_add_rms_norm_mxfp8_op(
        delta, residual, addend, weight, norm_out, val_out, scale_rows, scale_mma,
        float(eps), True, bool(write_norm_bf16),
    )
    return norm_out, residual, (val_out, scale_rows, scale_mma)


@triton.jit
def _mxfp8_to_bf16_kernel(
    Val_ptr,
    Scale_ptr,
    Out_ptr,
    H: tl.constexpr,
    GROUPS: tl.constexpr,
):
    """Dequantize row-major MXFP8 ``(E4M3 [M, H], UE8M0 [M, H//32])`` -> BF16 ``[M, H]`` (~3 us at M=64)."""
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, GROUPS)[:, None]
    lane = tl.arange(0, 32)[None, :]
    cols = g * 32 + lane
    q = tl.load(Val_ptr + row * H + cols).to(tl.float32)
    sf_u8 = tl.load(Scale_ptr + row * GROUPS + tl.arange(0, GROUPS)).to(tl.int32)
    sf = (sf_u8 << 23).to(tl.float32, bitcast=True)
    out = (q * sf[:, None]).to(tl.bfloat16)
    tl.store(Out_ptr + row * H + cols, out)


@torch.library.custom_op("flare::ling33_mxfp8_to_bf16", mutates_args=("out",))
def _mxfp8_to_bf16_op(values: torch.Tensor, scale_rows: torch.Tensor, out: torch.Tensor) -> None:
    m, h = values.shape
    with torch.cuda.device(values.device):
        _mxfp8_to_bf16_kernel[(m,)](
            values.view(torch.float8_e4m3fn),
            scale_rows.view(torch.uint8),
            out,
            H=h,
            GROUPS=h // 32,
            num_warps=8,
        )


@_mxfp8_to_bf16_op.register_fake
def _mxfp8_to_bf16_fake(values, scale_rows, out):
    pass


def triton_mxfp8_to_bf16(values: torch.Tensor, scale_rows: torch.Tensor) -> torch.Tensor:
    """Fast 1-launch dequantization of MXFP8 row-major ``(values, scale_rows)`` -> BF16."""
    m, h = values.shape
    out = torch.empty((m, h), dtype=torch.bfloat16, device=values.device)
    _mxfp8_to_bf16_op(values, scale_rows, out)
    return out


@torch.library.custom_op("flare::ling33_wire_mxfp8_rsag", mutates_args=("residual_shard", "out_values", "out_scale_rows", "out_scale_mma"))
def _wire_mxfp8_rsag_op(
    source: torch.Tensor,
    residual_shard: torch.Tensor,
    weight: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor,
    out_scale_mma: torch.Tensor,
    handle: int,
) -> None:
    owner = _WIRE_OWNERS[handle]
    owner.runtime.rs_rmsnorm_mxfp8_ag(
        source,
        weight,
        eps=owner.eps,
        residual=residual_shard,
        out_values=out_values,
        out_scale_rows=out_scale_rows if owner.write_scale_rows else None,
        out_scale_mma=out_scale_mma if owner.write_scale_mma else None,
        residual_out=residual_shard,
        write_scale_rows=owner.write_scale_rows,
        write_scale_mma=owner.write_scale_mma,
    )


@_wire_mxfp8_rsag_op.register_fake
def _wire_mxfp8_rsag_fake(source, residual_shard, weight, out_values, out_scale_rows, out_scale_mma, handle):
    pass


class PreparedWireMxfp8RSAG:
    """CUDA-graph-safe wrapper for ``b12x.comm.pcie.WireMxfp8RSAG(rs_wire='bf16')``.

    Performs lossless BF16 Reduce-Scatter + rank-local Residual Shard Add (``[M//W, H]``) +
    FP32 RMSNorm + MXFP8 Quantization + CUTLASS 128x4 scale swizzle + MXFP8 All-Gather
    in a single TP=8 collective (45 us at M=64, 140 us at M=256, 564 us at M=1024, 1120 us at M=2048).
    """

    def __init__(
        self,
        runtime,
        weight: torch.Tensor,
        tokens: int,
        hidden: int,
        *,
        eps: float = RMS_NORM_EPS,
        write_scale_rows: bool = True,
        write_scale_mma: bool = True,
    ) -> None:
        self.runtime = runtime
        self.weight = weight
        self.eps = float(eps)
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.shard_rows = self.tokens // int(runtime.world_size)
        self.write_scale_rows = bool(write_scale_rows)
        self.write_scale_mma = bool(write_scale_mma)
        self.handle = next(_WIRE_HANDLES)
        _WIRE_OWNERS[self.handle] = self

        # Pre-query exact scale buffer shapes from WireMxfp8RSAG layout
        dev = weight.device
        dummy_src = torch.zeros((self.tokens, self.hidden), dtype=torch.bfloat16, device=dev)
        dummy_res = torch.zeros((self.shard_rows, self.hidden), dtype=torch.bfloat16, device=dev)
        v, sr, sm, _ = runtime.rs_rmsnorm_mxfp8_ag(
            dummy_src,
            weight,
            eps=self.eps,
            residual=dummy_res,
            write_scale_rows=True,
            write_scale_mma=True,
        )
        self.values_shape = tuple(v.shape)
        self.scale_rows_shape = tuple(sr.shape)
        self.scale_rows_dtype = sr.dtype
        self.scale_mma_shape = tuple(sm.shape)
        self.scale_mma_stride = tuple(sm.stride())
        self.scale_mma_dtype = sm.dtype
        from b12x.quantization import mxfp8

        self.mma_storage_shape = mxfp8.dense_rows_storage_shapes(self.tokens, self.hidden)[2]

    def make_encoded_decl(self, device: torch.device):
        """Build an ``mxfp8.MXFP8Rows`` declaration descriptor matching ``QuantizedProjection(..., encoded=)``."""
        from b12x.quantization import mxfp8

        vals_s, rows_s, mma_s = mxfp8.dense_rows_storage_shapes(self.tokens, self.hidden)
        return mxfp8.dense_rows_from_bases(
            torch.zeros(vals_s, dtype=torch.float8_e4m3fn, device=device),
            torch.zeros(rows_s, dtype=torch.uint8, device=device),
            torch.zeros(mma_s, dtype=torch.uint8, device=device),
        )

    def __call__(
        self,
        source: torch.Tensor,
        residual_shard: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from b12x.quantization import mxfp8

        dev = source.device
        out_values = torch.empty(self.values_shape, dtype=torch.float8_e4m3fn, device=dev)
        out_scale_rows = torch.empty(self.scale_rows_shape, dtype=self.scale_rows_dtype, device=dev)
        out_scale_mma = torch.empty_strided(
            self.scale_mma_shape, self.scale_mma_stride, dtype=self.scale_mma_dtype, device=dev
        )
        _wire_mxfp8_rsag_op(
            source, residual_shard, self.weight, out_values, out_scale_rows, out_scale_mma, self.handle
        )
        mma_storage = (
            mxfp8.dense_scale_storage(out_scale_mma)
            if out_scale_mma.ndim == 6
            else out_scale_mma.view(torch.uint8).reshape(self.mma_storage_shape)
        )
        return out_values, out_scale_rows.view(torch.uint8), mma_storage


def apply_layer_steering_v2(
    attn_out: torch.Tensor,
    steering: LayerSteeringV2 | None,
    token_scale: torch.Tensor | None,
    *,
    read_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Schema-v2 subspace projection steering with exact 0-ULP bypass when scale == 0.0.

    Matches ``hyperflare_recipes.components.steering._project_subspace_steering_kernel`` semantics:
      - When ``steering is None`` or ``token_scale is None`` or all scales are ``0.0``:
        returns ``attn_out`` untouched (exact 0-ULP stock parity!).
      - For each active row ``i`` with scale ``s_i > 0``:
        ``out[i] = x[i] - sum_r (s_i * strength[r] * dot(read[i], read_basis[r])) * basis[r]``
    """
    if steering is None or token_scale is None:
        return attn_out
    scale = token_scale.reshape(-1, 1).float()
    if not bool((scale != 0.0).any().item()):
        return attn_out

    orig_dtype = attn_out.dtype
    x_f = attn_out.float()
    r_f = x_f if read_tensor is None else read_tensor.float()

    basis = steering.basis.to(device=attn_out.device, dtype=torch.float32)  # [R, H]
    read_basis = (
        basis
        if steering.read_basis is None
        else steering.read_basis.to(device=attn_out.device, dtype=torch.float32)
    )
    if isinstance(steering.strength, torch.Tensor):
        strength = steering.strength.to(device=attn_out.device, dtype=torch.float32).reshape(1, -1)
    else:
        strength = torch.full((1, basis.shape[0]), float(steering.strength), dtype=torch.float32, device=attn_out.device)

    coeffs = (r_f @ read_basis.t()) * (scale * strength)  # [M, R]
    steered = (x_f - coeffs @ basis).to(orig_dtype)
    # Guarantee bit-exact preservation on rows with scale == 0.0 (mixed batch C=1..64 isolation!)
    active_mask = scale != 0.0
    return torch.where(active_mask, steered, attn_out)


def apply_layer_steering_cuda(
    attn_out: torch.Tensor,
    steering: LayerSteeringV2 | None,
    token_scale: torch.Tensor | None,
    *,
    read_tensor: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """CUDA-graph-safe WARMIND DUO Schema-v2 steering using Flare's Triton subspace kernel."""
    if steering is None or token_scale is None:
        return attn_out if addend is None else (attn_out + addend)
    if attn_out.device.type != "cuda":
        steered = apply_layer_steering_v2(attn_out, steering, token_scale, read_tensor=read_tensor)
        return steered if addend is None else (steered + addend)

    from hyperflare_recipes.components.steering import project_subspace_steering

    read_in = (attn_out if read_tensor is None else read_tensor) if steering.read_basis is not None else None
    return project_subspace_steering(
        attn_out,
        steering.basis,
        steering.strength,
        token_scale.reshape(-1, 1),
        read_input=read_in,
        read_basis=steering.read_basis,
        addend=addend,
        inplace=inplace,
    )


class Ling33SteeringProbe:
    """Optional activation capture hook for single-load 8-GPU WARMIND DUO sidecar extraction."""

    def __init__(self, layers: tuple[int, ...] | None = None):
        self.layers = None if layers is None else set(layers)
        self.post_attn: dict[int, list[torch.Tensor]] = {}
        self.post_layer: dict[int, list[torch.Tensor]] = {}

    def record(
        self,
        layer_idx: int,
        *,
        post_attn: torch.Tensor,
        post_layer: torch.Tensor,
        token_indices: torch.Tensor | None = None,
    ) -> None:
        if self.layers is not None and layer_idx not in self.layers:
            return
        pa = post_attn if token_indices is None else post_attn[token_indices]
        pl = post_layer if token_indices is None else post_layer[token_indices]
        self.post_attn.setdefault(layer_idx, []).append(pa.detach().float().cpu())
        self.post_layer.setdefault(layer_idx, []).append(pl.detach().float().cpu())


def run_decoder_layer_with_duo(
    hidden: torch.Tensor,
    *,
    layer_idx: int,
    input_norm_fn: Callable[[torch.Tensor], torch.Tensor],
    attention_fn: Callable[[torch.Tensor], torch.Tensor],
    post_attn_norm_fn: Callable[[torch.Tensor], torch.Tensor],
    mlp_fn: Callable[[torch.Tensor], torch.Tensor],
    steering: LayerSteeringV2 | None = None,
    token_scale: torch.Tensor | None = None,
    probe: Ling33SteeringProbe | None = None,
    probe_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one Ling-3.3 decoder layer (KDA or CSA + Dense or MoE) with WARMIND DUO steering.

    Steering is applied at the post-attention residual boundary (``post_o_proj``) with
    0-ULP stock parity when ``steering_scale == 0.0``, matching ``GLM-5.4`` & ``Mistral-5`` DUO.
    """
    normed = input_norm_fn(hidden)
    attn_out = attention_fn(normed)
    h_mid = hidden + attn_out
    if steering is not None and token_scale is not None:
        h_mid = apply_layer_steering_cuda(h_mid, steering, token_scale)

    mlp_in = post_attn_norm_fn(h_mid)
    mlp_out = mlp_fn(mlp_in)
    h_out = h_mid + mlp_out

    if probe is not None:
        probe.record(layer_idx, post_attn=attn_out, post_layer=h_out, token_indices=probe_indices)
    return h_out


class PreparedLing33DecoderLayer:
    """One prepared TP=8 Ling-3.3 decoder layer with inter-layer fused collectives & WARMIND DUO.

    Receives already-normalized ``normed_in`` (produced by the previous layer's fused
    ``AllReduce + Residual + RMSNorm``, or by stack entry on layer 0) and updates ``residual``
    in-place while returning ``(next_normed, next_encoded)`` for the next layer (or final norm)!
    """

    def __init__(
        self,
        layer_weights,
        source: torch.Tensor,
        residual: torch.Tensor,
        next_norm_weight: torch.Tensor,
        *,
        next_layer_kind: str,  # "kda" | "csa" | "final"
        mode: str,
        kda_state=None,
        kda_metadata=None,
        kda_records=None,
        csa_latent_cache: torch.Tensor | None = None,
        csa_index_cache: torch.Tensor | None = None,
        csa_pending=None,
        csa_shards=None,
        dcp_context=None,
        max_page_table_width: int = 1024,
        ar_runtime=None,
        wire_runtime=None,
        dma_runtime=None,
        coordinator=None,
        session,
        name: str,
        workspace,
        buffers: dict,
        eps: float = RMS_NORM_EPS,
        num_valid_tokens: torch.Tensor | None = None,
        steering: LayerSteeringV2 | None = None,
        incoming_encoded=None,
        reserve_sms: int = 0,
        pipelined_dma: bool = False,
    ) -> None:
        from hyperflare_recipes.components.collectives import (
            ConcurrentAllReduce,
            PreparedAllReduce,
            PreparedAllReduceRMSNorm,
        )
        from .csa import PreparedLingCSA
        from .kda import PreparedLingKDA
        from .moe import PreparedLing33DenseMLP, PreparedLing33Moe
        from .weights import MoEWeights

        self.layer_idx = int(layer_weights.layer_idx)
        self.kind = layer_weights.kind
        self.next_layer_kind = next_layer_kind
        self.eps = float(eps)
        self.post_norm_w = layer_weights.post_attention_layernorm
        self.next_norm_w = next_norm_weight
        self.steering = steering
        self.is_moe = isinstance(layer_weights.mlp, MoEWeights)
        self.pipelined_dma = bool(pipelined_dma)
        allow_aux = not self.pipelined_dma

        tokens, hidden = source.shape
        self.tokens, self.hidden = tokens, hidden
        device = source.device
        out_decl = buffers.setdefault(
            ("ling.hidden_output", (tokens, hidden), torch.bfloat16),
            torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        )
        ar_out_decl = (
            buffers.setdefault(
                ("ling.ar_output", (tokens, hidden), torch.bfloat16),
                torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
            )
            if self.pipelined_dma
            else out_decl
        )
        norm_decl = buffers.setdefault(
            ("ling.normed_out", (tokens, hidden), torch.bfloat16),
            torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        )

        # 1. Attention block (KDA or CSA)
        if self.kind == "kda":
            self.attention = PreparedLingKDA(
                layer_weights.attention,
                source,
                kda_state,
                kda_metadata,
                mode=mode,
                eps=eps,
                session=session,
                name=f"{name}.kda",
                workspace=workspace,
                buffers=buffers,
                records=kda_records,
                encoded=incoming_encoded,
                allow_aux_stream=allow_aux,
            )
            attn_plans = _collect_plans(
                self.attention.input_proj,
                self.attention.beta_proj,
                self.attention.output_proj,
                self.attention,
            )
        else:
            self.attention = PreparedLingCSA(
                layer_weights.attention,
                source,
                csa_latent_cache,
                csa_index_cache,
                csa_pending,
                csa_shards,
                mode=mode,
                eps=eps,
                session=session,
                name=f"{name}.csa",
                workspace=workspace,
                buffers=buffers,
                dcp_context=dcp_context,
                max_page_table_width=max_page_table_width,
                allow_aux_stream=allow_aux,
            )
            attn_plans = _collect_plans(
                self.attention.input_proj,
                self.attention.q_b_proj,
                self.attention.absorb,
                self.attention.expand,
                self.attention.output_proj,
                self.attention.sparse_mla,
            )

        # 2. Post-attention collective + residual + post_attention_layernorm
        from b12x.gemm.blockscaled import MXFP8LinearWeight
        from b12x.quantization import mxfp8

        use_dma = dma_runtime is not None and (tokens >= DMA_PREFILL_MIN_TOKENS or self.pipelined_dma)
        use_live_rows = (not use_dma) and (ar_runtime is not None) and (num_valid_tokens is not None)
        self.uses_sharded_residual = False
        self.attn_wire = None
        self.attn_ar_norm = None
        self.attn_ar = None
        self.attn_ar_conc = None
        self.attn_tp8_resnorm = None
        self._can_fuse_steering = False
        self._steer_strength = 0.0
        mlp_encoded_decl = None
        mlp_prequant_mxfp8 = False
        self._mlp_encoded_shapes = None
        if (
            mode == "prefill"
            and (not self.is_moe)
            and tokens >= 128
            and tokens % 128 == 0
            and isinstance(layer_weights.mlp.gate, MXFP8LinearWeight)
            and layer_weights.mlp.gate.padded_in_features == hidden
        ):
            v_s, sr_s, sm_s = mxfp8.dense_rows_storage_shapes(tokens, hidden)
            self._mlp_encoded_shapes = (v_s, sr_s, sm_s)
            mlp_encoded_decl = mxfp8.dense_rows_from_bases(
                buffers.setdefault(("ling.mlp_enc_v", v_s, torch.float8_e4m3fn), torch.zeros(v_s, dtype=torch.float8_e4m3fn, device=device)),
                buffers.setdefault(("ling.mlp_enc_sr", sr_s, torch.uint8), torch.zeros(sr_s, dtype=torch.uint8, device=device)),
                buffers.setdefault(("ling.mlp_enc_sm", sm_s, torch.uint8), torch.zeros(sm_s, dtype=torch.uint8, device=device)),
            )
        self.mlp_uses_encoded = mlp_encoded_decl is not None

        # 3. MLP (Dense or MoE) — constructed before ConcurrentAllReduce so mlp_plans are available!
        # Enable split shared expert for ALL M <= 96 so shared_task overlaps behind router + FC1+FC2
        # and +shared_out fuses for 0 us inside PreparedTP8RoResNorm4096(..., addend=shared_out)!
        can_split_shared = bool(
            self.is_moe
            and (not use_dma)
            and (ar_runtime is not None)
        )
        self.mlp_wire = None
        self.mlp_ar_norm = None
        self.mlp_ar = None
        self.mlp_ar_conc = None
        self.mlp_tp8_resnorm = None
        self.next_encoded_decl = None
        self._next_encoded_shapes = None
        if (
            mode == "prefill"
            and next_layer_kind == "kda"
            and tokens >= 128
            and tokens % 128 == 0
            and (
                isinstance(layer_weights.attention.get("qkvfg"), MXFP8LinearWeight)
                or isinstance(layer_weights.attention.get("dense"), MXFP8LinearWeight)
            )
        ):
            v_s, sr_s, sm_s = mxfp8.dense_rows_storage_shapes(tokens, hidden)
            self._next_encoded_shapes = (v_s, sr_s, sm_s)
            self.next_encoded_decl = mxfp8.dense_rows_from_bases(
                buffers.setdefault(("ling.next_enc_v", v_s, torch.float8_e4m3fn), torch.zeros(v_s, dtype=torch.float8_e4m3fn, device=device)),
                buffers.setdefault(("ling.next_enc_sr", sr_s, torch.uint8), torch.zeros(sr_s, dtype=torch.uint8, device=device)),
                buffers.setdefault(("ling.next_enc_sm", sm_s, torch.uint8), torch.zeros(sm_s, dtype=torch.uint8, device=device)),
            )

        if self.is_moe:
            self.mlp = PreparedLing33Moe(
                layer_weights.mlp,
                norm_decl,
                mode=mode,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
                buffers=buffers,
                num_valid_tokens=num_valid_tokens,
                return_split_shared=can_split_shared,
                prequant_mxfp8=mlp_prequant_mxfp8,
                reserve_sms=reserve_sms,
                allow_aux_stream=allow_aux,
            )
            mlp_plans = _collect_plans(
                self.mlp.router_proj,
                self.mlp.shared_gu_proj,
                self.mlp.shared_dn_proj,
                self.mlp.routed_experts,
            )
        else:
            self.mlp = PreparedLing33DenseMLP(
                layer_weights.mlp,
                norm_decl,
                mode=mode,
                session=session,
                name=f"{name}.dense_mlp",
                workspace=workspace,
                buffers=buffers,
                encoded=mlp_encoded_decl,
            )
            mlp_plans = _collect_plans(self.mlp.gate_up_proj, self.mlp.down_proj)

        if (dma_runtime if use_dma else ar_runtime) is not None:
            rt = dma_runtime if use_dma else ar_runtime
            self.attn_ar = PreparedAllReduce(
                out_decl,
                ar_out_decl,
                runtime=rt,
                session=session,
                coordinator=coordinator,
                name=f"{name}.attn_ar",
                has_live_rows=use_live_rows,
            )
            if self.pipelined_dma and attn_plans:
                self.attn_ar_conc = ConcurrentAllReduce(
                    self.attn_ar,
                    workspace=workspace,
                    session=session,
                    parallel_plans=attn_plans + mlp_plans,
                ).functional(session=session)
            else:
                self.attn_ar.functional(session=session)

            self.mlp_ar = PreparedAllReduce(
                out_decl,
                ar_out_decl,
                runtime=rt,
                session=session,
                coordinator=coordinator,
                name=f"{name}.mlp_ar",
                has_addend=can_split_shared,
                has_live_rows=use_live_rows,
            )
            if self.pipelined_dma and mlp_plans:
                self.mlp_ar_conc = ConcurrentAllReduce(
                    self.mlp_ar,
                    workspace=workspace,
                    session=session,
                    parallel_plans=mlp_plans + attn_plans,
                ).functional(session=session)
            else:
                self.mlp_ar.functional(session=session)

            # Pure-CuTeDSL TP=8 RO fused AllReduce (+ addend) + live_rows + rank-1 WARMIND DUO + Residual + RMSNorm (1 <= M <= 96)
            self._can_fuse_steering = bool(
                self.steering is not None
                and self.steering.read_basis is None
                and self.steering.basis.shape == (1, HIDDEN_SIZE)
                and self.steering.basis.dtype == torch.float32
                and self.steering.basis.is_contiguous()
            )
            self._steer_strength = (
                float(self.steering.strength.item())
                if (self._can_fuse_steering and isinstance(self.steering.strength, torch.Tensor))
                else (float(self.steering.strength) if self._can_fuse_steering else 0.0)
            )
            if (
                ar_runtime is not None
                and (not use_dma)
                and (not self.pipelined_dma)
                and 1 <= tokens <= 96
                and getattr(ar_runtime, "world_size", 0) == 8
                and type(ar_runtime).__module__ != "ignition.components.roce"
            ):
                from .cute_kernels import PreparedTP8RoResNorm4096

                if self.steering is None or self._can_fuse_steering:
                    self.attn_tp8_resnorm = PreparedTP8RoResNorm4096(
                        ar_runtime,
                        tokens,
                        session=session,
                        has_addend=False,
                        has_live_rows=use_live_rows,
                        has_steering=self._can_fuse_steering,
                    )
                self.mlp_tp8_resnorm = PreparedTP8RoResNorm4096(
                    ar_runtime,
                    tokens,
                    session=session,
                    has_addend=can_split_shared,
                    has_live_rows=use_live_rows,
                    has_steering=False,
                )

    def run_attention(
        self,
        normed_in: torch.Tensor,
        *,
        kda_metadata=None,
        kda_records=None,
        csa_args: tuple | None = None,
        csa_verify_records: list | None = None,
        incoming_encoded=None,
    ) -> torch.Tensor:
        if self.kind == "kda":
            return self.attention(normed_in, kda_metadata, records=kda_records, encoded=incoming_encoded)
        if len(csa_args) == 8:
            cos, sin, positions, seq_lens, block_table, requests, state_slots, step_meta = csa_args
        else:
            cos, sin, positions, seq_lens, block_table, requests, state_slots = csa_args
            step_meta = None
        return self.attention(
            normed_in, cos, sin, positions, seq_lens, block_table, requests, state_slots,
            step_meta=step_meta,
            verify_records=csa_verify_records,
        )

    def run_mlp(
        self,
        mlp_in: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        mlp_encoded=None,
    ):
        if self.is_moe:
            pq_v = mlp_encoded[0] if mlp_encoded is not None else None
            pq_s = mlp_encoded[1] if mlp_encoded is not None else None
            return self.mlp(
                mlp_in,
                num_valid_tokens=num_valid_tokens,
                prequant_a_values=pq_v,
                prequant_a_scales=pq_s,
            )
        return self.mlp(mlp_in, encoded=mlp_encoded)

    def apply_post_attn_norm(
        self,
        attn_full: torch.Tensor,
        residual: torch.Tensor,
        *,
        token_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple | None]:
        if self.steering is not None and token_scale is not None:
            residual.add_(attn_full)
            apply_layer_steering_cuda(residual, self.steering, token_scale, inplace=True)
            if self.mlp_uses_encoded and residual.is_cuda:
                mlp_in, enc = triton_rms_norm_mxfp8(
                    residual, self.post_norm_w, eps=self.eps, write_norm_bf16=False,
                    encoded_shapes=self._mlp_encoded_shapes,
                )
                return mlp_in, enc
            return triton_rms_norm(residual, self.post_norm_w, eps=self.eps), None
        if self.mlp_uses_encoded and residual.is_cuda:
            mlp_in, _, enc = triton_residual_add_rms_norm_mxfp8(
                attn_full, residual, self.post_norm_w, eps=self.eps, write_norm_bf16=False,
                encoded_shapes=self._mlp_encoded_shapes,
            )
            return mlp_in, enc
        mlp_in, _ = triton_residual_add_rms_norm(attn_full, residual, self.post_norm_w, eps=self.eps)
        return mlp_in, None

    def __call__(
        self,
        normed_in: torch.Tensor,
        residual: torch.Tensor,
        *,
        kda_metadata=None,
        kda_records=None,
        csa_args: tuple | None = None,
        csa_verify_records: list | None = None,
        incoming_encoded=None,
        num_valid_tokens: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        probe: Ling33SteeringProbe | None = None,
        probe_indices: torch.Tensor | None = None,
    ):
        # 1. Attention
        if self.kind == "kda":
            attn_partial = self.attention(
                normed_in, kda_metadata, records=kda_records, encoded=incoming_encoded
            )
        else:
            if len(csa_args) == 8:
                cos, sin, positions, seq_lens, block_table, requests, state_slots, step_meta = csa_args
            else:
                cos, sin, positions, seq_lens, block_table, requests, state_slots = csa_args
                step_meta = None
            attn_partial = self.attention(
                normed_in, cos, sin, positions, seq_lens, block_table, requests, state_slots,
                step_meta=step_meta,
                verify_records=csa_verify_records,
            )

        # 2. Attention AllReduce + (optional WARMIND DUO) + Residual + post_attention_layernorm
        mlp_encoded = None
        attn_for_probe = None
        if self.attn_wire is not None and probe is None:
            v, sr, sm = self.attn_wire(attn_partial, residual)
            mlp_encoded = (v, sr, sm)
            # Router & BF16 shared expert read BF16 normed residual recovered from MXFP8 in ~3us;
            # Dense MLP consumes pre-quantized MXFP8 bases directly without reading BF16 source.
            mlp_in = (
                triton_mxfp8_to_bf16(v, sr)
                if self.is_moe
                else torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=residual.device)
            )
        elif self.attn_ar_norm is not None and probe is None:
            mlp_in = self.attn_ar_norm(attn_partial, residual)
        elif (
            self.attn_tp8_resnorm is not None
            and self.attn_tp8_resnorm.active
            and probe is None
            and (self.steering is None or token_scale is None or self._can_fuse_steering)
        ):
            live = num_valid_tokens if self.attn_tp8_resnorm.has_live_rows else None
            use_steer = self._can_fuse_steering and token_scale is not None
            mlp_in = self.attn_tp8_resnorm(
                attn_partial,
                residual,
                self.post_norm_w,
                eps=self.eps,
                live_rows=live,
                steering_basis=self.steering.basis if use_steer else None,
                steering_strength=self._steer_strength if use_steer else 0.0,
                token_scale=token_scale if use_steer else None,
            )
        else:
            if self.attn_ar is not None:
                live = num_valid_tokens if self.attn_ar.dynamic_live_rows else None
                attn_full = self.attn_ar(attn_partial, live_rows=live)
            elif (
                probe is not None
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            ):
                if torch.distributed.get_backend() == "gloo":
                    tmp = attn_partial.float().cpu()
                    torch.distributed.all_reduce(tmp)
                    attn_full = tmp.to(device=attn_partial.device, dtype=attn_partial.dtype)
                else:
                    attn_full = attn_partial.clone()
                    torch.distributed.all_reduce(attn_full)
            else:
                attn_full = attn_partial
            attn_for_probe = attn_full
            if self.steering is not None and token_scale is not None:
                residual.add_(attn_full)
                apply_layer_steering_cuda(residual, self.steering, token_scale, inplace=True)
                if self.mlp_uses_encoded and residual.is_cuda:
                    mlp_in, mlp_encoded = triton_rms_norm_mxfp8(
                        residual, self.post_norm_w, eps=self.eps, write_norm_bf16=False,
                        encoded_shapes=self._mlp_encoded_shapes,
                    )
                else:
                    mlp_in = triton_rms_norm(residual, self.post_norm_w, eps=self.eps)
            elif self.mlp_uses_encoded and residual.is_cuda:
                mlp_in, _, mlp_encoded = triton_residual_add_rms_norm_mxfp8(
                    attn_full, residual, self.post_norm_w, eps=self.eps, write_norm_bf16=False,
                    encoded_shapes=self._mlp_encoded_shapes,
                )
            else:
                mlp_in, _ = triton_residual_add_rms_norm(attn_full, residual, self.post_norm_w, eps=self.eps)

        # 3. MLP (Dense or MoE)
        if self.is_moe:
            pq_v = mlp_encoded[0] if mlp_encoded is not None else None
            pq_s = mlp_encoded[1] if mlp_encoded is not None else None
            mlp_res = self.mlp(
                mlp_in,
                num_valid_tokens=num_valid_tokens,
                prequant_a_values=pq_v,
                prequant_a_scales=pq_s,
            )
            if isinstance(mlp_res, tuple):
                routed_partial, shared_partial = mlp_res
            else:
                routed_partial, shared_partial = mlp_res, None
        else:
            routed_partial = self.mlp(mlp_in, encoded=mlp_encoded)
            shared_partial = None

        # 4. MLP AllReduce (+ fused shared_partial!) + Residual + next-layer input_layernorm
        next_encoded = None
        if self.mlp_wire is not None:
            if shared_partial is not None:
                routed_partial = routed_partial + shared_partial
            v, sr, sm = self.mlp_wire(routed_partial, residual)
            next_encoded = (v, sr, sm) if self.next_layer_kind == "kda" else None
            # Recover exact BF16 normed hidden for b_proj / CSA / final LM head in ~3us!
            next_normed = triton_mxfp8_to_bf16(v, sr)
        elif self.mlp_ar_norm is not None:
            next_normed = self.mlp_ar_norm(routed_partial, residual, input_addend=shared_partial)
        elif self.mlp_tp8_resnorm is not None and self.mlp_tp8_resnorm.active and probe is None:
            live = num_valid_tokens if self.mlp_tp8_resnorm.has_live_rows else None
            if shared_partial is not None and self.mlp_tp8_resnorm.has_addend:
                next_normed = self.mlp_tp8_resnorm(
                    routed_partial, residual, self.next_norm_w, eps=self.eps, addend=shared_partial, live_rows=live
                )
            else:
                if shared_partial is not None:
                    routed_partial = routed_partial + shared_partial
                next_normed = self.mlp_tp8_resnorm(
                    routed_partial, residual, self.next_norm_w, eps=self.eps, live_rows=live
                )
        else:
            if self.mlp_ar is not None:
                live = num_valid_tokens if self.mlp_ar.dynamic_live_rows else None
                if shared_partial is not None and self.mlp_ar.fused_addend:
                    mlp_full = self.mlp_ar(routed_partial, addend=shared_partial, live_rows=live)
                else:
                    if shared_partial is not None:
                        routed_partial = routed_partial + shared_partial
                    mlp_full = self.mlp_ar(routed_partial, live_rows=live)
            else:
                if shared_partial is not None:
                    routed_partial = routed_partial + shared_partial
                mlp_full = routed_partial
            if self._next_encoded_shapes is not None and residual.is_cuda:
                next_normed, _, next_encoded = triton_residual_add_rms_norm_mxfp8(
                    mlp_full, residual, self.next_norm_w, eps=self.eps, write_norm_bf16=True,
                    encoded_shapes=self._next_encoded_shapes,
                )
            else:
                next_normed, _ = triton_residual_add_rms_norm(mlp_full, residual, self.next_norm_w, eps=self.eps)

        if probe is not None:
            probe.record(
                self.layer_idx,
                post_attn=attn_for_probe if attn_for_probe is not None else attn_partial,
                post_layer=residual,
                token_indices=probe_indices,
            )
        return next_normed, next_encoded


__all__ = [
    "DMA_PREFILL_MIN_TOKENS",
    "Ling33SteeringProbe",
    "PIPELINED_PREFILL_MIN_TOKENS",
    "PreparedLing33DecoderLayer",
    "PreparedWireMxfp8RSAG",
    "WIRE_MXFP8_MAX_TOKENS",
    "WIRE_MXFP8_MIN_TOKENS",
    "apply_layer_steering_cuda",
    "apply_layer_steering_v2",
    "run_decoder_layer_with_duo",
    "triton_residual_add_rms_norm",
    "triton_residual_add_rms_norm_mxfp8",
    "triton_rms_norm",
    "triton_rms_norm_mxfp8",
]
