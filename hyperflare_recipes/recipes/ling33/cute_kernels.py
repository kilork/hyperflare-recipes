# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""100% Pure-CuTeDSL (0 .cu/.so) SM120 Rooftop kernels for Ling-3.3-flash:

  1. ``run_cute_small_m_mxfp8`` / ``PreparedCuteSmallMMXFP8Experts``:
     2-launch zero-SMEM SM120a PTX W8A16 MXFP8 MoE (``H=4096, I_local=160, K in {4, 8}``)
     reading ``PreparedW8A8MXFP8Weights`` F8_128x4 storage in place via native SM120a
     ``cvt.rn.bf16x2.e4m3x2`` + ``cvt.rn.bf16x2.ue8m0x2`` + ``mul.bf16x2`` and 128-bit
     ``ld.global.nc.L1::evict_first.v4.u32`` streaming with warp-butterfly reduction
     (zero split-K global buffers, zero separate reduce launches).
  2. ``get_tp8_ro_resnorm4096_launcher`` / ``PreparedTP8RoResNorm4096``:
     Single-launch TP=8 PCIe Relaxed-Ordering AllReduce (+ optional inline addend) +
     concurrent residual/norm preload + Residual Add + RMSNorm (``H=4096``), reusing
     ``PCIeOneshotAllReduce``'s existing IPC slabs (zero extra IPC VRAM) with bit-exact
     (``(rank + 0..7) % 8``) FP32 reduction order.
"""

from __future__ import annotations

from collections.abc import Callable
import itertools
import weakref

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    ld_relaxed_gpu_u32,
    pack_f32x2_to_bf16x2,
    unpack_bf16x2,
)
from b12x.comm.pcie._island_rs_cute import (
    _add_rn_f32,
    _atom_acqrel_gpu_add_u32,
    _div_full_f32,
    _ld_cg_v4_u32,
    _load_acquire_gpu_u32,
    _mul_rn_f32,
    _pair_tree_dot_fma_f32,
    _store_relaxed_gpu_u32,
    _store_release_gpu_u32,
    _triton_bfly_reduce_8warps,
)
from b12x.comm.pcie._oneshot_cute import _LAMPORT_GRAPH_EPOCH_OFFSET
from b12x.comm.pcie._tp8_ro_fused_cute import (
    _FUSED_BAR_CNT_OFFSET,
    _FUSED_BAR_DONE_OFFSET,
    _FUSED_CALL_SEQ_OFFSET,
    _tp8_grid_exit_advance,
    _tp8_ro_allreduce_phase,
)
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _ld_global_nc_evict_v4_u32_ro,
    _ld_global_nc_u8,
    _ld_global_nc_v4_u32_ro,
    _ue8m0_to_bf16x2_sm120,
)
from b12x.quantization.mxfp8._fused_act_mxfp8 import _shfl_xor_f32


@dsl_user_op
def _st_global_bf16_bits(addr: Int64, val_u32: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val_u32).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 b;
            cvt.u16.u32 b, $1;
            st.global.u16 [$0], b;
        }""",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 b;
                ld.global.nc.u16 b, [$1];
                cvt.f32.bf16 $0, b;
            }""",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_bf16_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 b;
                cvt.rn.bf16.f32 b, $1;
                cvt.u32.u16 $0, b;
            }""",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dot_bf16x2_pair_f32(a0: Uint32, a1: Uint32, b0: Uint32, b1: Uint32, acc: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(a0).ir_value(loc=loc, ip=ip),
                Uint32(a1).ir_value(loc=loc, ip=ip),
                Uint32(b0).ir_value(loc=loc, ip=ip),
                Uint32(b1).ir_value(loc=loc, ip=ip),
                Float32(acc).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b16 a0l, a0h, a1l, a1h, b0l, b0h, b1l, b1h;
                .reg .f32 fa0l, fa0h, fa1l, fa1h, fb0l, fb0h, fb1l, fb1h;
                mov.b32 {a0l, a0h}, $1;
                mov.b32 {a1l, a1h}, $2;
                mov.b32 {b0l, b0h}, $3;
                mov.b32 {b1l, b1h}, $4;
                cvt.f32.bf16 fa0l, a0l; cvt.f32.bf16 fa0h, a0h;
                cvt.f32.bf16 fa1l, a1l; cvt.f32.bf16 fa1h, a1h;
                cvt.f32.bf16 fb0l, b0l; cvt.f32.bf16 fb0h, b0h;
                cvt.f32.bf16 fb1l, b1l; cvt.f32.bf16 fb1h, b1h;
                fma.rn.f32 $0, fa0l, fb0l, $5;
                fma.rn.f32 $0, fa0h, fb0h, $0;
                fma.rn.f32 $0, fa1l, fb1l, $0;
                fma.rn.f32 $0, fa1h, fb1h, $0;
            }""",
            "=f,r,r,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_silu_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    # Exact FP32 silu(x) = x / (1 + exp(-x)) using IEEE-accurate ex2.approx + rcp.rn
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 nx, t, e, denom;
                neg.f32 nx, $1;
                mul.rn.f32 t, nx, 0f3FB8AA3B;
                ex2.approx.f32 e, t;
                add.rn.f32 denom, e, 0f3F800000;
                div.rn.f32 $0, $1, denom;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_4096_f32(ss: Float32, eps: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(ss).ir_value(loc=loc, ip=ip), Float32(eps).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 mean, v, s;
                mul.rn.f32 mean, $1, 0f39800000;
                add.rn.f32 v, mean, $2;
                sqrt.rn.f32 s, v;
                div.rn.f32 $0, 0f3F800000, s;
            }""",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _f8_128x4_byte_offset(row: Int64, k_grp: Int64, k_tiles: cutlass.Constexpr[int]) -> Int64:
    """Exact byte offset of ``(row, k_grp)`` in CUTLASS F8_128x4 swizzled UE8M0 scale storage."""
    tile_r = row >> Int64(7)
    local_r = row & Int64(127)
    grp_r = local_r >> Int64(5)
    lane_r = local_r & Int64(31)
    tile_k = k_grp >> Int64(2)
    rem_k = k_grp & Int64(3)
    return (tile_r * Int64(k_tiles) + tile_k) * Int64(512) + lane_r * Int64(16) + grp_r * Int64(4) + rem_k


# =============================================================================
# 1. Pure-CuTeDSL 2-Launch Zero-SMEM Small-M W8A16 MXFP8 MoE (H=4096, I=160)
# =============================================================================

class _CuteMXFP8MoEFC1SiLULaunch:
    """Single-launch fused FC1 (paired Up + Gate) + exact clamped SwiGLU (0 B SMEM, 0 split-K buffer).

    Grid: ``(routes, 20, 1)``, Block: ``(256, 1, 1)`` = 8 warps/CTA, 1 warp per output channel ``n``.
    Each warp's 32 lanes stream 16-byte coalesced ``v4.u32`` E4M3 weight chunks across ``K=4096``
    (8 iterations x 512 weights/iter = 4096), sharing BF16 activation loads between Up and Gate,
    reducing in registers via 5-step warp butterfly shuffle.
    """

    def __init__(
        self,
        routes: int,
        k_top: int,
        sf_byte_stride_e: int,
        swiglu_limit: float,
        has_valid: bool,
    ):
        self._routes = int(routes)
        self._k_top = int(k_top)
        self._sf_stride_e = int(sf_byte_stride_e)
        self._limit = float(swiglu_limit)
        self._has_valid = bool(has_valid)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        sf_up_ptr: cute.Pointer,
        sf_gt_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        num_valid_ptr: cute.Pointer,
        mid_ptr: cute.Pointer,
        stream: object,
    ):
        self.kernel(
            a_ptr, w13_ptr, sf_up_ptr, sf_gt_ptr, topk_ids_ptr, num_valid_ptr, mid_ptr
        ).launch(
            grid=(self._routes, 20, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        sf_up_ptr: cute.Pointer,
        sf_gt_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        num_valid_ptr: cute.Pointer,
        mid_ptr: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        route, n_blk, _ = cute.arch.block_idx()
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        tok = route // Int32(self._k_top)
        active = cutlass.Boolean(True)
        if cutlass.const_expr(self._has_valid):
            active = tok < num_valid_ptr[0]
        eid = Int64(-1)
        if active:
            eid = Int64(topk_ids_ptr[route])
        if eid >= Int64(0):
            n_row = Int64(n_blk * Int32(8) + warp)  # [0..159]
            a_base = Int64(a_ptr.toint()) + Int64(tok) * Int64(4096 * 2)
            w_up_base = Int64(w13_ptr.toint()) + (eid * Int64(320 * 4096) + n_row * Int64(4096))
            w_gt_base = w_up_base + Int64(160 * 4096)
            sf_up_base = Int64(sf_up_ptr.toint()) + eid * Int64(self._sf_stride_e)
            sf_gt_base = Int64(sf_gt_ptr.toint()) + eid * Int64(self._sf_stride_e)

            acc_up = Float32(0.0)
            acc_gt = Float32(0.0)
            lane_k_off = Int64(lane) * Int64(16)

            for it in cutlass.range_constexpr(8):
                k_col = Int64(it * 512) + lane_k_off
                k_grp = k_col >> Int64(5)
                sf_off = _f8_128x4_byte_offset(n_row, k_grp, 32)

                # Shared BF16 activation load: 16 BF16 elements = 32 bytes (2 x v4.u32)
                a0, a1, a2, a3 = _ld_global_nc_v4_u32_ro(a_base + k_col * Int64(2))
                a4, a5, a6, a7 = _ld_global_nc_v4_u32_ro(a_base + k_col * Int64(2) + Int64(16))

                # Up projection: 16 E4M3 weights + 1 UE8M0 scale byte
                su_b = _ld_global_nc_u8(sf_up_base + sf_off)
                su_f = _ue8m0_to_bf16x2_sm120(su_b)
                wu0, wu1, wu2, wu3 = _ld_global_nc_evict_v4_u32_ro(w_up_base + k_col)
                u0, u1 = _e4m3x4_scaled_to_bf16x2x2_sm120(wu0, su_f)
                u2, u3 = _e4m3x4_scaled_to_bf16x2x2_sm120(wu1, su_f)
                u4, u5 = _e4m3x4_scaled_to_bf16x2x2_sm120(wu2, su_f)
                u6, u7 = _e4m3x4_scaled_to_bf16x2x2_sm120(wu3, su_f)
                acc_up = _dot_bf16x2_pair_f32(u0, u1, a0, a1, acc_up)
                acc_up = _dot_bf16x2_pair_f32(u2, u3, a2, a3, acc_up)
                acc_up = _dot_bf16x2_pair_f32(u4, u5, a4, a5, acc_up)
                acc_up = _dot_bf16x2_pair_f32(u6, u7, a6, a7, acc_up)

                # Gate projection: 16 E4M3 weights + 1 UE8M0 scale byte
                sg_b = _ld_global_nc_u8(sf_gt_base + sf_off)
                sg_f = _ue8m0_to_bf16x2_sm120(sg_b)
                wg0, wg1, wg2, wg3 = _ld_global_nc_evict_v4_u32_ro(w_gt_base + k_col)
                g0, g1 = _e4m3x4_scaled_to_bf16x2x2_sm120(wg0, sg_f)
                g2, g3 = _e4m3x4_scaled_to_bf16x2x2_sm120(wg1, sg_f)
                g4, g5 = _e4m3x4_scaled_to_bf16x2x2_sm120(wg2, sg_f)
                g6, g7 = _e4m3x4_scaled_to_bf16x2x2_sm120(wg3, sg_f)
                acc_gt = _dot_bf16x2_pair_f32(g0, g1, a0, a1, acc_gt)
                acc_gt = _dot_bf16x2_pair_f32(g2, g3, a2, a3, acc_gt)
                acc_gt = _dot_bf16x2_pair_f32(g4, g5, a4, a5, acc_gt)
                acc_gt = _dot_bf16x2_pair_f32(g6, g7, a6, a7, acc_gt)

            # 5-step warp butterfly reduction (0 B SMEM, 0 sync_threads!)
            for offset in cutlass.range_constexpr(5):
                mask_d = 16 >> offset
                acc_up = acc_up + _shfl_xor_f32(acc_up, Int32(mask_d))
                acc_gt = acc_gt + _shfl_xor_f32(acc_gt, Int32(mask_d))

            if lane == Int32(0):
                act_gt = _fast_silu_f32(acc_gt)
                if cutlass.const_expr(self._limit > 0.0):
                    lim = Float32(self._limit)
                    nlim = Float32(-self._limit)
                    if act_gt > lim:
                        act_gt = lim
                    if acc_up > lim:
                        acc_up = lim
                    if acc_up < nlim:
                        acc_up = nlim
                val = _f32_to_bf16_u32(act_gt * acc_up)
                _st_global_bf16_bits(
                    Int64(mid_ptr.toint()) + (Int64(route) * Int64(160) + n_row) * Int64(2),
                    val,
                )


class _CuteMXFP8MoEFC2Launch:
    """Single-launch fused FC2 + top-k weighted sum + optional shared_out add (0 B SMEM, 0 split buffer).

    Grid: ``(tokens, 512, 1)``, Block: ``(256, 1, 1)`` = 8 warps/CTA, 1 warp per output channel ``h``.
    All 32 lanes in a warp divide the ``K_TOP * 10`` (80 for K=8, 40 for K=4) 16-byte chunks of
    ``W2[eid, h, 0:160]`` across experts and reduce in registers via 5-step warp butterfly shuffle.
    """

    def __init__(
        self,
        tokens: int,
        k_top: int,
        sf_byte_stride_e: int,
        has_shared: bool,
        has_valid: bool,
    ):
        self._tokens = int(tokens)
        self._k_top = int(k_top)
        self._sf_stride_e = int(sf_byte_stride_e)
        self._has_shared = bool(has_shared)
        self._has_valid = bool(has_valid)
        self._total_work = int(k_top) * 10  # 80 (K=8) or 40 (K=4)
        self._iters = (self._total_work + 31) // 32  # 3 (K=8) or 2 (K=4)

    @cute.jit
    def __call__(
        self,
        mid_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        sf2_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_w_ptr: cute.Pointer,
        shared_ptr: cute.Pointer,
        num_valid_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        stream: object,
    ):
        self.kernel(
            mid_ptr, w2_ptr, sf2_ptr, topk_ids_ptr, topk_w_ptr, shared_ptr, num_valid_ptr, out_ptr
        ).launch(
            grid=(self._tokens, 512, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mid_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        sf2_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_w_ptr: cute.Pointer,
        shared_ptr: cute.Pointer,
        num_valid_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok, h_blk, _ = cute.arch.block_idx()
        active = cutlass.Boolean(True)
        if cutlass.const_expr(self._has_valid):
            active = tok < num_valid_ptr[0]
        if active:
            warp = tidx >> Int32(5)
            lane = tidx & Int32(31)
            h_row = Int64(h_blk * Int32(8) + warp)  # [0..4095]

            acc = Float32(0.0)
            for it in cutlass.range_constexpr(self._iters):
                work_id = lane + Int32(it * 32)
                if work_id < Int32(self._total_work):
                    k_idx = work_id // Int32(10)
                    chunk = work_id - k_idx * Int32(10)
                    route = tok * Int32(self._k_top) + k_idx
                    eid = Int64(topk_ids_ptr[route])
                    if eid >= Int64(0):
                        rw = Float32(topk_w_ptr[route])
                        k_col = Int64(chunk) * Int64(16)
                        k_grp = Int64(chunk >> Int32(1))
                        sf_off = _f8_128x4_byte_offset(h_row, k_grp, 2)
                        sb = _ld_global_nc_u8(Int64(sf2_ptr.toint()) + eid * Int64(self._sf_stride_e) + sf_off)
                        sf = _ue8m0_to_bf16x2_sm120(sb)
                        w_addr = Int64(w2_ptr.toint()) + (eid * Int64(4096 * 160) + h_row * Int64(160) + k_col)
                        w0, w1, w2, w3 = _ld_global_nc_evict_v4_u32_ro(w_addr)
                        d0, d1 = _e4m3x4_scaled_to_bf16x2x2_sm120(w0, sf)
                        d2, d3 = _e4m3x4_scaled_to_bf16x2x2_sm120(w1, sf)
                        d4, d5 = _e4m3x4_scaled_to_bf16x2x2_sm120(w2, sf)
                        d6, d7 = _e4m3x4_scaled_to_bf16x2x2_sm120(w3, sf)

                        m_addr = Int64(mid_ptr.toint()) + (Int64(route) * Int64(160) + k_col) * Int64(2)
                        m0, m1, m2, m3 = _ld_global_nc_v4_u32_ro(m_addr)
                        m4, m5, m6, m7 = _ld_global_nc_v4_u32_ro(m_addr + Int64(16))

                        dot = Float32(0.0)
                        dot = _dot_bf16x2_pair_f32(d0, d1, m0, m1, dot)
                        dot = _dot_bf16x2_pair_f32(d2, d3, m2, m3, dot)
                        dot = _dot_bf16x2_pair_f32(d4, d5, m4, m5, dot)
                        dot = _dot_bf16x2_pair_f32(d6, d7, m6, m7, dot)
                        acc = acc + dot * rw

            for offset in cutlass.range_constexpr(5):
                mask_d = 16 >> offset
                acc = acc + _shfl_xor_f32(acc, Int32(mask_d))

            if lane == Int32(0):
                if cutlass.const_expr(self._has_shared):
                    sh_val = _ld_global_nc_bf16_f32(
                        Int64(shared_ptr.toint()) + (Int64(tok) * Int64(4096) + h_row) * Int64(2)
                    )
                    acc = acc + sh_val
                _st_global_bf16_bits(
                    Int64(out_ptr.toint()) + (Int64(tok) * Int64(4096) + h_row) * Int64(2),
                    _f32_to_bf16_u32(acc),
                )
        else:
            warp = tidx >> Int32(5)
            lane = tidx & Int32(31)
            if lane == Int32(0):
                h_row = Int64(h_blk * Int32(8) + warp)
                _st_global_bf16_bits(
                    Int64(out_ptr.toint()) + (Int64(tok) * Int64(4096) + h_row) * Int64(2),
                    Uint32(0),
                )


@program_cache
def _get_cute_moe_fc1_launcher(
    routes: int,
    k_top: int,
    sf_stride_e: int,
    swiglu_limit: float,
    has_valid: bool,
    device_index: int,
) -> Callable[..., None]:
    del device_index
    launch = _CuteMXFP8MoEFC1SiLULaunch(routes, k_top, sf_stride_e, swiglu_limit, has_valid)
    bf_ph = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    u8_ph = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    i32_ph = make_ptr(Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    raw = b12x_compile(
        launch,
        bf_ph, u8_ph, u8_ph, u8_ph, i32_ph, i32_ph, bf_ph,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "ling33.cute_moe_fc1_silu.w8a16",
            1,
            (int(routes), int(k_top), int(sf_stride_e), float(swiglu_limit), bool(has_valid)),
        ),
    )

    def run(a_addr, w13_addr, sf_up_addr, sf_gt_addr, ids_addr, nv_addr, mid_addr, stream=None):
        st = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
        raw(
            make_ptr(BFloat16, int(a_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(w13_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(sf_up_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(sf_gt_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(ids_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, int(nv_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, int(mid_addr), cute.AddressSpace.gmem, assumed_align=16),
            st,
        )

    return attach_programs(run, raw)


@program_cache
def _get_cute_moe_fc2_launcher(
    tokens: int,
    k_top: int,
    sf_stride_e: int,
    has_shared: bool,
    has_valid: bool,
    device_index: int,
) -> Callable[..., None]:
    del device_index
    launch = _CuteMXFP8MoEFC2Launch(tokens, k_top, sf_stride_e, has_shared, has_valid)
    bf_ph = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    u8_ph = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    i32_ph = make_ptr(Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    f32_ph = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    raw = b12x_compile(
        launch,
        bf_ph, u8_ph, u8_ph, i32_ph, f32_ph, bf_ph, i32_ph, bf_ph,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "ling33.cute_moe_fc2.w8a16",
            1,
            (int(tokens), int(k_top), int(sf_stride_e), bool(has_shared), bool(has_valid)),
        ),
    )

    def run(mid_addr, w2_addr, sf2_addr, ids_addr, w_addr, sh_addr, nv_addr, out_addr, stream=None):
        st = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
        raw(
            make_ptr(BFloat16, int(mid_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(w2_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(sf2_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(ids_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, int(w_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, int(sh_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(nv_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(BFloat16, int(out_addr), cute.AddressSpace.gmem, assumed_align=16),
            st,
        )

    return attach_programs(run, raw)


@torch.library.custom_op("flare::ling33_cute_small_m_mxfp8", mutates_args=("mid", "out"))
def _cute_small_m_mxfp8_op(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    sf13_up: torch.Tensor,
    sf13_gt: torch.Tensor,
    w2: torch.Tensor,
    sf2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    num_valid_tokens: torch.Tensor,
    mid: torch.Tensor,
    out: torch.Tensor,
    k_top: int,
    sf13_stride_e: int,
    sf2_stride_e: int,
    swiglu_limit: float,
    has_shared: bool,
    has_valid: bool,
) -> None:
    tokens = hidden.shape[0]
    routes = tokens * k_top
    dev_idx = hidden.device.index or 0
    fc1 = _get_cute_moe_fc1_launcher(routes, k_top, sf13_stride_e, swiglu_limit, has_valid, dev_idx)
    fc2 = _get_cute_moe_fc2_launcher(tokens, k_top, sf2_stride_e, has_shared, has_valid, dev_idx)
    fc1(
        hidden.data_ptr(),
        w13.data_ptr(),
        sf13_up.data_ptr(),
        sf13_gt.data_ptr(),
        topk_ids.data_ptr(),
        num_valid_tokens.data_ptr(),
        mid.data_ptr(),
    )
    fc2(
        mid.data_ptr(),
        w2.data_ptr(),
        sf2.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        shared_out.data_ptr(),
        num_valid_tokens.data_ptr(),
        out.data_ptr(),
    )


@_cute_small_m_mxfp8_op.register_fake
def _cute_small_m_mxfp8_fake(
    hidden, w13, sf13_up, sf13_gt, w2, sf2, topk_ids, topk_weights,
    shared_out, num_valid_tokens, mid, out,
    k_top, sf13_stride_e, sf2_stride_e, swiglu_limit, has_shared, has_valid,
):
    pass


def run_cute_small_m_mxfp8(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w13_sf_swizzled: torch.Tensor,
    w2: torch.Tensor,
    w2_sf_swizzled: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute 100% Pure-CuTeDSL 2-launch zero-SMEM W8A16 MXFP8 MoE (``H=4096, I=160, K in {4, 8}``)."""
    tokens, h = hidden.shape
    k_top = topk_ids.shape[1]
    assert h == 4096 and w2.shape[2] == 160 and k_top in (4, 8)
    limit = 0.0 if not swiglu_limit else float(swiglu_limit)
    has_shared = shared_out is not None
    has_valid = num_valid_tokens is not None
    if out is None:
        out = torch.empty_like(hidden)
    mid = torch.empty((tokens * k_top, 160), dtype=torch.bfloat16, device=hidden.device)
    sf13_up = w13_sf_swizzled[0].view(torch.uint8)
    sf13_gt = w13_sf_swizzled[1].view(torch.uint8)
    sf2_u8 = w2_sf_swizzled.view(torch.uint8)
    sf13_stride_e = sf13_up.numel() // sf13_up.shape[0]
    sf2_stride_e = sf2_u8.numel() // sf2_u8.shape[0]
    dummy_valid = num_valid_tokens if has_valid else torch.empty((1,), dtype=torch.int32, device=hidden.device)
    dummy_shared = shared_out if has_shared else out
    _cute_small_m_mxfp8_op(
        hidden,
        w13.view(torch.uint8),
        sf13_up,
        sf13_gt,
        w2.view(torch.uint8),
        sf2_u8,
        topk_ids,
        topk_weights,
        dummy_shared,
        dummy_valid,
        mid,
        out,
        k_top,
        sf13_stride_e,
        sf2_stride_e,
        limit,
        has_shared,
        has_valid,
    )
    return out


# =============================================================================
# 2. Pure-CuTeDSL TP=8 RO Fused AllReduce (+ Addend) + Residual + RMSNorm (H=4096)
# =============================================================================

class _TP8RoResNorm4096Launch:
    """Single-launch TP=8 PCIe Relaxed-Ordering AllReduce (+ optional addend) + concurrent
    residual/norm preload + optional live_rows clamping + optional rank-1 WARMIND DUO steering
    (exact 0-ULP bypass when scale == 0.0) + Residual Add + RMSNorm for ``H=4096``.
    """

    def __init__(
        self,
        rank: int,
        rows: int,
        ab: int,
        ar_threads: int,
        transport: str,
        device_slot_selection: bool,
        slot_bias: int,
        has_addend: bool,
        has_live_rows: bool = False,
        has_steering: bool = False,
    ):
        self._rank = int(rank)
        self._rows = int(rows)
        self._ab = int(ab)
        self._ar_threads = int(ar_threads)
        self._transport = str(transport)
        self._device_slot_selection = bool(device_slot_selection)
        self._slot_bias = int(slot_bias) & 1
        self._has_addend = bool(has_addend)
        self._has_live_rows = bool(has_live_rows)
        self._has_steering = bool(has_steering)
        self._threads = max(256, self._ar_threads)

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        inp_ptr: cute.Pointer,
        add_ptr: cute.Pointer,
        full_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        res_out_ptr: cute.Pointer,
        norm_out_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        basis_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
        res_s: Int64,
        rout_s: Int64,
        nout_s: Int64,
        eps: Float32,
        steer_strength: Float32,
        eager_slot: Int32,
        stream: object,
    ):
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            inp_ptr,
            add_ptr,
            full_ptr,
            res_ptr,
            weight_ptr,
            res_out_ptr,
            norm_out_ptr,
            live_rows_ptr,
            basis_ptr,
            scale_ptr,
            plain_region_packs,
            plain_capacity_packs,
            res_s,
            rout_s,
            nout_s,
            eps,
            steer_strength,
            eager_slot,
        ).launch(
            grid=(self._ab + self._rows, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        inp_ptr: cute.Pointer,
        add_ptr: cute.Pointer,
        full_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        res_out_ptr: cute.Pointer,
        norm_out_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        basis_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
        res_s: Int64,
        rout_s: Int64,
        nout_s: Int64,
        eps: Float32,
        steer_strength: Float32,
        eager_slot: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        self_signal = Int64(signal_ptrs[self._rank])

        seq = ld_relaxed_gpu_u32(self_signal + Int64(_FUSED_CALL_SEQ_OFFSET))
        call_no = seq + Uint32(1)
        gen = Uint32(0)
        slot = Uint32(eager_slot)
        if cutlass.const_expr(self._device_slot_selection):
            gen = ld_relaxed_gpu_u32(self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET))
            slot = (gen + Uint32(self._slot_bias)) % Uint32(2)

        active_rows = Int32(self._rows)
        if cutlass.const_expr(self._has_live_rows):
            lv = live_rows_ptr[0]
            if lv < active_rows:
                active_rows = lv
            if active_rows < Int32(1):
                active_rows = Int32(1)

        if bidx < Int32(self._ab):
            active_packs = active_rows * Int32(512)
            if cutlass.const_expr(self._ar_threads == self._threads):
                _tp8_ro_allreduce_phase(
                    peer_ptrs,
                    Int64(inp_ptr.toint()),
                    Int64(add_ptr.toint()),
                    Int64(full_ptr.toint()),
                    active_packs,
                    plain_region_packs,
                    plain_capacity_packs,
                    bidx,
                    tidx,
                    slot,
                    self._rank,
                    self._ab,
                    self._ar_threads,
                    self._transport,
                    self._has_addend,
                )
            elif tidx < Int32(self._ar_threads):
                _tp8_ro_allreduce_phase(
                    peer_ptrs,
                    Int64(inp_ptr.toint()),
                    Int64(add_ptr.toint()),
                    Int64(full_ptr.toint()),
                    active_packs,
                    plain_region_packs,
                    plain_capacity_packs,
                    bidx,
                    tidx,
                    slot,
                    self._rank,
                    self._ab,
                    self._ar_threads,
                    self._transport,
                    self._has_addend,
                )
            cute.arch.sync_threads()
            if tidx == Int32(0):
                acnt = self_signal + Int64(_FUSED_BAR_CNT_OFFSET)
                adone = self_signal + Int64(_FUSED_BAR_DONE_OFFSET)
                old = _atom_acqrel_gpu_add_u32(acnt, Uint32(1))
                if old == Uint32(self._ab - 1):
                    _store_relaxed_gpu_u32(acnt, Uint32(0))
                    _store_release_gpu_u32(adone, call_no)
        else:
            row = Int64(bidx - Int32(self._ab))
            smem = cutlass.utils.SmemAllocator()
            sh_red = smem.allocate_tensor(
                Float32, cute.make_layout((20,)), byte_alignment=16
            )
            if row < Int64(active_rows):
                red_addr = Int64(full_ptr.toint()) + row * Int64(4096 * 2)
                res_addr = Int64(res_ptr.toint()) + row * res_s * Int64(2)
                rout_addr = Int64(res_out_ptr.toint()) + row * rout_s * Int64(2)
                nout_addr = Int64(norm_out_ptr.toint()) + row * nout_s * Int64(2)
                w_addr = Int64(weight_ptr.toint())

                # Preload residual and norm weight into registers while PCIe AR is in flight!
                # H=4096 = 512 16B packs = EXACTLY 2 packs per thread for 256 threads (0 tail!)
                rs_w = cute.make_rmem_tensor((8,), Uint32)
                wt_w = cute.make_rmem_tensor((8,), Uint32)
                for k in cutlass.range_constexpr(8):
                    rs_w[k] = Uint32(0)
                    wt_w[k] = Uint32(0)
                if tidx < Int32(256):
                    for seg in cutlass.range_constexpr(2):
                        pidx = tidx + Int32(seg * 256)
                        rv = ld_global_v4_u32(res_addr + Int64(pidx) * Int64(16))
                        wv = ld_global_v4_u32(w_addr + Int64(pidx) * Int64(16))
                        for j in cutlass.range_constexpr(4):
                            rs_w[seg * 4 + j] = rv[j]
                            wt_w[seg * 4 + j] = wv[j]

                if tidx == Int32(0):
                    adone = self_signal + Int64(_FUSED_BAR_DONE_OFFSET)
                    obs = _load_acquire_gpu_u32(adone)
                    while Int32(obs - call_no) < Int32(0):
                        obs = _load_acquire_gpu_u32(adone)
                cute.arch.barrier()

                row_scale = Float32(0.0)
                if cutlass.const_expr(self._has_steering):
                    row_scale = scale_ptr[row]

                u = cute.make_rmem_tensor((16,), Float32)
                for k in cutlass.range_constexpr(16):
                    u[k] = Float32(0.0)
                if tidx < Int32(256):
                    for seg in cutlass.range_constexpr(2):
                        pidx = tidx + Int32(seg * 256)
                        rd = _ld_cg_v4_u32(red_addr + Int64(pidx) * Int64(16))
                        pk = []
                        for j in cutlass.range_constexpr(4):
                            rl, rh = unpack_bf16x2(rd[j])
                            sl, sh = unpack_bf16x2(rs_w[seg * 4 + j])
                            p = pack_f32x2_to_bf16x2(_add_rn_f32(sl, rl), _add_rn_f32(sh, rh))
                            pk.append(p)
                            ul, uh = unpack_bf16x2(p)
                            u[seg * 8 + j * 2] = ul
                            u[seg * 8 + j * 2 + 1] = uh
                        if cutlass.const_expr(not self._has_steering):
                            st_global_v4_u32(
                                rout_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3]
                            )
                        else:
                            if row_scale == Float32(0.0):
                                st_global_v4_u32(
                                    rout_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3]
                                )

                # Optional rank-1 WARMIND DUO steering (exact 0-ULP bypass when row_scale == 0.0!)
                if cutlass.const_expr(self._has_steering):
                    if row_scale != Float32(0.0):
                        b_v = cute.make_rmem_tensor((16,), Float32)
                        for k in cutlass.range_constexpr(16):
                            b_v[k] = Float32(0.0)
                        if tidx < Int32(256):
                            for seg in cutlass.range_constexpr(2):
                                pidx = tidx + Int32(seg * 256)
                                col_base = Int64(pidx) * Int64(8)
                                for k in cutlass.range_constexpr(8):
                                    b_v[seg * 8 + k] = basis_ptr[col_base + Int64(k)]
                        dot_local = _pair_tree_dot_fma_f32(u, b_v, 16)
                        proj = _triton_bfly_reduce_8warps(dot_local, sh_red, tidx)
                        cute.arch.barrier()
                        coeff = _mul_rn_f32(proj, _mul_rn_f32(row_scale, steer_strength))
                        if tidx < Int32(256):
                            for seg in cutlass.range_constexpr(2):
                                pidx = tidx + Int32(seg * 256)
                                pk = []
                                for j in cutlass.range_constexpr(4):
                                    i0 = seg * 8 + j * 2
                                    i1 = i0 + 1
                                    s0 = _add_rn_f32(u[i0], Float32(-1.0) * _mul_rn_f32(coeff, b_v[i0]))
                                    s1 = _add_rn_f32(u[i1], Float32(-1.0) * _mul_rn_f32(coeff, b_v[i1]))
                                    p = pack_f32x2_to_bf16x2(s0, s1)
                                    pk.append(p)
                                    ul, uh = unpack_bf16x2(p)
                                    u[i0] = ul
                                    u[i1] = uh
                                st_global_v4_u32(
                                    rout_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3]
                                )

                ss = _pair_tree_dot_fma_f32(u, u, 16)
                tot = _triton_bfly_reduce_8warps(ss, sh_red, tidx)
                rstd = _rsqrt_4096_f32(tot, eps)

                if tidx < Int32(256):
                    for seg in cutlass.range_constexpr(2):
                        pidx = tidx + Int32(seg * 256)
                        ow = []
                        for j in cutlass.range_constexpr(4):
                            wl, wh = unpack_bf16x2(wt_w[seg * 4 + j])
                            np = pack_f32x2_to_bf16x2(
                                _mul_rn_f32(u[seg * 8 + j * 2], rstd),
                                _mul_rn_f32(u[seg * 8 + j * 2 + 1], rstd),
                            )
                            nl, nh = unpack_bf16x2(np)
                            ow.append(
                                pack_f32x2_to_bf16x2(_mul_rn_f32(nl, wl), _mul_rn_f32(nh, wh))
                            )
                        st_global_v4_u32(
                            nout_addr + Int64(pidx) * Int64(16), ow[0], ow[1], ow[2], ow[3]
                        )

        _tp8_grid_exit_advance(
            self_signal,
            tidx,
            self._ab + self._rows,
            call_no,
            gen,
            self._device_slot_selection,
        )


@program_cache
def get_tp8_ro_resnorm4096_launcher(
    rank: int,
    rows: int,
    ab: int,
    ar_threads: int,
    transport: str,
    device_slot_selection: bool,
    slot_bias: int,
    has_addend: bool,
    has_live_rows: bool,
    has_steering: bool,
    device_index: int,
) -> Callable[..., None]:
    del device_index
    launch = _TP8RoResNorm4096Launch(
        rank, rows, ab, ar_threads, transport, device_slot_selection, slot_bias,
        has_addend, has_live_rows, has_steering,
    )
    u64_ph = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=16)
    bf_ph = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    i32_ph = make_ptr(Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    f32_ph = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    raw = b12x_compile(
        launch,
        u64_ph, u64_ph, bf_ph, bf_ph, bf_ph, bf_ph, bf_ph, bf_ph, bf_ph,
        i32_ph, f32_ph, f32_ph,
        Int64(1), Int64(1), Int64(1), Int64(1), Int64(1),
        Float32(1e-6), Float32(1.0), Int32(0),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "ling33.tp8_ro_resnorm4096.bf16",
            2,
            (
                int(rank), int(rows), int(ab), int(ar_threads), str(transport),
                bool(device_slot_selection), int(slot_bias) & 1, bool(has_addend),
                bool(has_live_rows), bool(has_steering),
            ),
        ),
    )

    def run(
        peer_table_addr, sig_table_addr, inp_addr, add_addr, full_addr,
        res_addr, weight_addr, res_out_addr, norm_out_addr,
        live_rows_addr, basis_addr, scale_addr,
        plain_region_packs, plain_capacity_packs, res_s, rout_s, nout_s,
        eps, steer_strength, eager_slot, stream=None,
    ):
        launch_stream = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
        require_min_compute_sms(int(ab) + int(rows), stream=launch_stream, owner="PCIe ling33 tp8_ro_resnorm4096")
        raw(
            make_ptr(Uint64, int(peer_table_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint64, int(sig_table_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(inp_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(add_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(full_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(res_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(weight_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(res_out_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, int(norm_out_addr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(live_rows_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, int(basis_addr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, int(scale_addr), cute.AddressSpace.gmem, assumed_align=4),
            Int64(int(plain_region_packs)),
            Int64(int(plain_capacity_packs)),
            Int64(int(res_s)),
            Int64(int(rout_s)),
            Int64(int(nout_s)),
            Float32(float(eps)),
            Float32(float(steer_strength)),
            Int32(int(eager_slot)),
            launch_stream,
        )

    return attach_programs(run, raw)


_TP8_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_TP8_HANDLES = itertools.count()


@torch.library.custom_op("flare::ling33_tp8_ro_resnorm4096", mutates_args=("full", "residual", "norm_out"))
def _tp8_ro_resnorm4096_op(
    source: torch.Tensor,
    addend: torch.Tensor,
    full: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    norm_out: torch.Tensor,
    live_rows: torch.Tensor,
    basis: torch.Tensor,
    token_scale: torch.Tensor,
    eps: float,
    steer_strength: float,
    has_addend: bool,
    has_live_rows: bool,
    has_steering: bool,
    handle: int,
) -> None:
    holder = _TP8_OWNERS[handle]
    owner = holder.owner
    state = owner._ext._state(owner._ptr)
    capturing = torch.cuda.is_current_stream_capturing()
    if state.device_slot_selection or capturing:
        if not state.device_slot_selection:
            state.slot_bias = state.eager_slot & 1
            state.device_slot_selection = True
        dev_sel, bias, eager_slot = True, int(state.slot_bias) & 1, 0
    else:
        dev_sel, bias, eager_slot = False, 0, int(state.eager_slot) & 1
        state.eager_slot ^= 1
    peer_tbl = int(state.eager_tables[0])
    sig_tbl = int(state.signal_table_address)
    dev_idx = owner.device.index or 0
    launcher = get_tp8_ro_resnorm4096_launcher(
        owner.rank, holder.rows, holder.ar_blocks, holder.ar_threads,
        holder.transport, dev_sel, bias, has_addend, has_live_rows, has_steering, dev_idx,
    )
    if not dev_sel:
        # Pre-compile graph-capture variants (bias=0 and bias=1) during eager warmup so ModuleImages captures them!
        for gb in (0, 1):
            get_tp8_ro_resnorm4096_launcher(
                owner.rank, holder.rows, holder.ar_blocks, holder.ar_threads,
                holder.transport, True, gb, has_addend, has_live_rows, has_steering, dev_idx,
            )
    launcher(
        peer_tbl,
        sig_tbl,
        source.data_ptr(),
        addend.data_ptr(),
        full.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        residual.data_ptr(),
        norm_out.data_ptr(),
        live_rows.data_ptr(),
        basis.data_ptr(),
        token_scale.data_ptr(),
        holder.plain_region_packs,
        holder.plain_capacity_packs,
        residual.stride(0),
        residual.stride(0),
        norm_out.stride(0),
        float(eps),
        float(steer_strength),
        eager_slot,
    )


@_tp8_ro_resnorm4096_op.register_fake
def _tp8_ro_resnorm4096_fake(
    source, addend, full, residual, weight, norm_out, live_rows, basis, token_scale,
    eps, steer_strength, has_addend, has_live_rows, has_steering, handle,
):
    pass


def select_tp8_ro_config(rows: int) -> tuple[str, int, int]:
    """Return hardware-measured SM120 TP=8 PCIe winner ``(transport, ar_blocks, ar_threads)`` for ``H=4096``."""
    r = int(rows)
    if r == 1:
        return ("remote_push_full", 4, 256)
    if r == 2:
        return ("remote_push_rsag", 4, 256)
    if r <= 16:
        return ("remote_push_rsag", 8, 256)
    if r < 48:
        return ("remote_push_rsag", 16, 256)
    return ("remote_push_rsag", 24, 256)


class PreparedTP8RoResNorm4096:
    """Zero-extra-VRAM Pure-CuTeDSL TP=8 RO fused AllReduce (+ optional addend) + optional live_rows
    clamping + optional rank-1 WARMIND DUO steering + Residual + RMSNorm (H=4096).

    Reuses ``PCIeOneshotAllReduce``'s existing Lamport payload-ready IPC slabs for ``1 <= rows <= 96``
    (zero extra IPC VRAM, 0 .cu/.so). Uses the dedicated ``_LAMPORT_GRAPH_EPOCH_OFFSET`` slot counter
    so it safely coexists with any standalone ``PreparedAllReduce`` calls on the same channel.
    """

    def __init__(
        self,
        ar_runtime,
        rows: int,
        *,
        session,
        has_addend: bool = False,
        has_live_rows: bool = False,
        has_steering: bool = False,
    ) -> None:
        from ignition.preparation.tuning import register_finalizer

        self.ar_runtime = ar_runtime
        self.rows = int(rows)
        self.has_addend = bool(has_addend)
        self.has_live_rows = bool(has_live_rows)
        self.has_steering = bool(has_steering)
        self.active = False
        self.owner = None
        self.transport = ""
        self.ar_blocks = 0
        self.ar_threads = 0
        self.plain_region_packs = 0
        self.plain_capacity_packs = 0
        self.handle = next(_TP8_HANDLES)
        _TP8_OWNERS[self.handle] = self
        register_finalizer(session, self._finalize)

    def _finalize(self) -> None:
        from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce

        if self.ar_runtime is None or not 1 <= self.rows <= 96:
            return
        if getattr(self.ar_runtime, "algorithm", None) != "oneshot" or not getattr(
            self.ar_runtime, "single_channel", False
        ):
            return
        owner = self.ar_runtime.for_stream()
        if not isinstance(owner, PCIeOneshotAllReduce) or owner.world_size != 8:
            return
        native = owner._ext._state(owner._ptr)
        if native.eager_tables is None or not native.eager_buffer_bytes:
            return
        plain_capacity_packs = int(native.eager_buffer_bytes) // 16
        if self.rows * 512 > plain_capacity_packs:
            return
        plain_region_packs = int(native.plain_payload_ready_region_packs)
        if plain_region_packs == 0:
            base_shards = 8 if native.sharded_eager_storage else 1
            tagged = 2 * 7 if native.transport_policy[2] else 0
            plain_region_packs = (base_shards + tagged) * plain_capacity_packs
        transport, ar_blocks, ar_threads = select_tp8_ro_config(self.rows)
        self.owner = owner
        self.transport = transport
        self.ar_blocks = ar_blocks
        self.ar_threads = ar_threads
        self.plain_region_packs = plain_region_packs
        self.plain_capacity_packs = plain_capacity_packs
        self.active = True

    def __call__(
        self,
        source: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
        addend: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        steering_basis: torch.Tensor | None = None,
        steering_strength: float = 0.0,
        token_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        full = torch.empty_like(source)
        norm_out = torch.empty_like(source)
        has_add = addend is not None and self.has_addend
        add_t = addend if has_add else source
        has_live = live_rows is not None and self.has_live_rows
        live_t = live_rows if has_live else source
        has_steer = (
            self.has_steering
            and steering_basis is not None
            and token_scale is not None
        )
        basis_t = steering_basis if has_steer else source
        scale_t = token_scale.reshape(-1) if has_steer else source
        _tp8_ro_resnorm4096_op(
            source, add_t, full, residual, weight, norm_out, live_t, basis_t, scale_t,
            float(eps), float(steering_strength), has_add, has_live, has_steer, self.handle,
        )
        return norm_out


__all__ = [
    "PreparedTP8RoResNorm4096",
    "get_tp8_ro_resnorm4096_launcher",
    "run_cute_small_m_mxfp8",
]
