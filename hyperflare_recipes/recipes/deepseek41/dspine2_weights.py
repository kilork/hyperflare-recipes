# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DSpine2-b8 geometry, checkpoint dequantization, and standalone weight store."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .dspine2_config import (
    DSPINE2_TARGET_LAYERS,
    DSPINE2_WEIGHT_BYTES,
    DSpine2Config,
)

E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class DSpine2Geometry:
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    vocab_size: int = 129280
    rms_norm_eps: float = 1e-20
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    stages: int = 3
    block_size: int = 8
    num_routed_experts: int = 128
    num_experts_per_tok: int = 3
    moe_intermediate_size: int = 2304
    shared_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 1.5
    sliding_window: int = 128
    sparse_topk: int = 768
    window_layers: int = 3
    compress_rope_theta: float = 160000.0
    rope_original_seq_len: int = 65536
    rope_factor: float = 16.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    max_position_embeddings: int = 1048576
    aux_layers: int = 4
    aux_rank: int = 1024
    ctx_rank: int = 512
    spine_dim: int = 512
    spine_heads: int = 8
    spine_translator_rank: int = 512
    spine_top_m: int = 16
    spine_core_k: int = 8192
    qsp_num_hops: int = 2
    qsp_hop_stages: tuple[int, ...] = (1, 2)
    tail_intermediate_size: int = 5120
    pass1_topk_cand: int = 1024
    noise_token: int = 128799
    target_layers: tuple[int, ...] = DSPINE2_TARGET_LAYERS

    @property
    def rope_head_dim(self) -> int:
        return self.qk_rope_head_dim

    @property
    def heads_per_group(self) -> int:
        return self.num_attention_heads // self.o_groups

    @property
    def group_width(self) -> int:
        return self.heads_per_group * self.head_dim

    @property
    def spine_head_dim(self) -> int:
        return self.spine_dim // self.spine_heads

    @classmethod
    def from_target_text(cls, text: dict, draft: DSpine2Config | None = None, **overrides) -> "DSpine2Geometry":
        draft = draft or DSpine2Config()
        scaling = text.get("rope_scaling") or {}
        values = dict(
            hidden_size=int(text["hidden_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            head_dim=int(text["head_dim"]),
            qk_rope_head_dim=int(text["qk_rope_head_dim"]),
            q_lora_rank=int(text["q_lora_rank"]),
            o_lora_rank=int(text["o_lora_rank"]),
            o_groups=int(text["o_groups"]),
            vocab_size=int(text["vocab_size"]),
            rms_norm_eps=float(text["rms_norm_eps"]),
            hc_mult=int(text.get("hc_mult", 4)),
            hc_eps=float(text.get("hc_eps", 1e-6)),
            hc_sinkhorn_iters=int(text.get("hc_sinkhorn_iters", 20)),
            stages=draft.stages,
            block_size=draft.block_size,
            num_routed_experts=int(text.get("dspark_n_routed_experts", 128)),
            num_experts_per_tok=int(text.get("dspark_num_experts_per_tok", 3)),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            shared_intermediate_size=int(text["moe_intermediate_size"]),
            swiglu_limit=float(text.get("swiglu_limit", 10.0)),
            routed_scaling_factor=float(text["routed_scaling_factor"]),
            sliding_window=int(draft.sliding_window),
            sparse_topk=int(draft.sparse_topk),
            window_layers=len(draft.window_kv_layers),
            compress_rope_theta=float(text["compress_rope_theta"]),
            rope_original_seq_len=int(scaling.get("original_max_position_embeddings", 65536)),
            rope_factor=float(scaling.get("factor", 1.0)),
            rope_beta_fast=float(scaling.get("beta_fast", 32)),
            rope_beta_slow=float(scaling.get("beta_slow", 1)),
            max_position_embeddings=int(text.get("max_position_embeddings", 1048576)),
            aux_rank=draft.aux_fusion_rank,
            ctx_rank=draft.ctx_slot_rank,
            spine_dim=draft.qsp_spine_dim,
            spine_heads=draft.qsp_spine_heads,
            spine_translator_rank=draft.qsp_translator_rank,
            spine_top_m=draft.qsp_top_m,
            spine_core_k=draft.qsp_core_k,
            qsp_num_hops=draft.qsp_num_hops,
            qsp_hop_stages=draft.qsp_hop_stages,
            tail_intermediate_size=draft.tail_intermediate_size,
            pass1_topk_cand=draft.pass1_topk_cand,
            noise_token=draft.noise_token,
            target_layers=draft.target_layers,
        )
        values.update(overrides)
        return cls(**values)

    def validate(self) -> None:
        if self.num_attention_heads % self.o_groups:
            raise ValueError("DSpine2 heads must divide evenly across o_groups")
        if self.spine_dim % self.spine_heads:
            raise ValueError("DSpine2 spine dimension must divide across spine heads")
        if self.head_dim % 2 or self.qk_rope_head_dim % 2 or self.qk_rope_head_dim > self.head_dim:
            raise ValueError("DSpine2 head/RoPE dimensions must be even and compatible")
        if self.block_size < 2 or self.window_layers != self.stages:
            raise ValueError("DSpine2 requires one window KV layer per stage and block_size >= 2")
        if len(self.qsp_hop_stages) != self.qsp_num_hops:
            raise ValueError("DSpine2 qsp_hop_stages must have one stage per spine hop")
        if any(stage < 0 or stage >= self.stages for stage in self.qsp_hop_stages):
            raise ValueError("DSpine2 qsp_hop_stages must index valid draft stages")


def _scale_to_float32(scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.float32:
        return scale
    if scale.dtype == torch.bfloat16 or scale.dtype == torch.float16:
        return scale.float()
    if scale.dtype == torch.float8_e8m0fnu:
        try:
            return scale.to(torch.float32)
        except Exception:
            raw = scale.view(torch.uint8).to(torch.int32)
            return torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw - 127)
    if scale.dtype == torch.uint8:
        raw = scale.to(torch.int32)
        return torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw - 127)
    return scale.to(torch.float32)


def dequantize_fp8_block(
    weight: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    rows, cols = weight.shape
    s = _scale_to_float32(scale).to(weight.device)
    s = s.repeat_interleave(32, dim=0)[:rows].repeat_interleave(32, dim=1)[:, :cols]
    return (weight.float() * s).to(dtype)


def dequantize_mxfp4(
    packed: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    u8 = packed.view(torch.uint8)
    rows, half = u8.shape
    cols = half * 2
    codes = torch.empty((rows, cols), dtype=torch.uint8, device=u8.device)
    codes[:, 0::2] = u8 & 0x0F
    codes[:, 1::2] = u8 >> 4
    mag = (codes & 0x07).to(torch.int32)
    table = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=u8.device)
    vals = table[mag]
    vals = torch.where((codes & 0x08) != 0, -vals, vals)
    sc = _scale_to_float32(scale).to(u8.device)
    values = (vals.view(rows, cols // 32, 32) * sc.unsqueeze(-1)).reshape(rows, cols)
    return values.to(dtype)


def expected_shapes(geometry: DSpine2Geometry) -> dict[str, tuple[int, ...]]:
    geometry.validate()
    h = geometry.hidden_size
    hc = geometry.hc_mult
    mix = (2 + hc) * hc
    shapes: dict[str, tuple[int, ...]] = {
        "aux_hidden_fusion.l40_norm.weight": (h,),
        "aux_hidden_fusion.down.weight": (geometry.aux_rank, geometry.aux_layers * h),
        "aux_hidden_fusion.gate.weight": (geometry.aux_rank, h),
        "aux_hidden_fusion.gate.bias": (geometry.aux_rank,),
        "aux_hidden_fusion.up.weight": (h, geometry.aux_rank),
        "selected_prefix_bridge.core_ids": (geometry.spine_core_k,),
        "selected_prefix_bridge.spine_pfx_q.weight": (geometry.spine_dim, h),
        "selected_prefix_bridge.spine_pfx_k.weight": (geometry.spine_dim, h),
        "selected_prefix_bridge.spine_pfx_v.weight": (geometry.spine_dim, h),
        "selected_prefix_bridge.tail_h_norm.weight": (h,),
        "selected_prefix_bridge.tail_embed_norm.weight": (h,),
        "selected_prefix_bridge.tail_gate_proj.weight": (
            geometry.tail_intermediate_size, 2 * h),
        "selected_prefix_bridge.tail_up_proj.weight": (
            geometry.tail_intermediate_size, 2 * h),
        "selected_prefix_bridge.tail_down_proj.weight": (h, geometry.tail_intermediate_size),
        "selected_prefix_bridge.fp32_controls.read_res_scales": (geometry.qsp_num_hops,),
        "selected_prefix_bridge.fp32_controls.raw_inv_temp": (geometry.qsp_num_hops,),
        "selected_prefix_bridge.fp32_controls.write_scales": (geometry.qsp_num_hops,),
        "selected_prefix_bridge.fp32_controls.rec_gate_biases": (1, geometry.spine_dim),
        "selected_prefix_bridge.fp32_controls.tail_scales": (3,),
    }
    for i in range(geometry.aux_layers):
        shapes[f"aux_hidden_fusion.aux_norms.{i}.weight"] = (h,)
    for i in range(geometry.qsp_num_hops):
        shapes[f"selected_prefix_bridge.emb_norms.{i}.weight"] = (h,)
        shapes[f"selected_prefix_bridge.state_norms.{i}.weight"] = (h,)
        shapes[f"selected_prefix_bridge.read_norms.{i}.weight"] = (h,)
        shapes[f"selected_prefix_bridge.read_down.{i}.weight"] = (
            geometry.spine_translator_rank, h)
        shapes[f"selected_prefix_bridge.read_gate.{i}.weight"] = (
            geometry.spine_translator_rank, h)
        shapes[f"selected_prefix_bridge.read_up.{i}.weight"] = (
            h, geometry.spine_translator_rank)
        shapes[f"selected_prefix_bridge.write_projs.{i}.weight"] = (h, geometry.spine_dim)
    for s in range(geometry.stages):
        p = f"mtp.{s}."
        shapes.update({
            p + "attn_norm.weight": (h,),
            p + "ffn_norm.weight": (h,),
            p + "hc_attn_fn": (mix, hc * h),
            p + "hc_attn_base": (mix,),
            p + "hc_attn_scale": (3,),
            p + "hc_ffn_fn": (mix, hc * h),
            p + "hc_ffn_base": (mix,),
            p + "hc_ffn_scale": (3,),
            p + "attn.wq_a.weight": (geometry.q_lora_rank, h),
            p + "attn.wq_b.weight": (geometry.num_attention_heads * geometry.head_dim,
                                     geometry.q_lora_rank),
            p + "attn.wkv.weight": (geometry.head_dim, h),
            p + "attn.wo_a.weight": (geometry.o_groups * geometry.o_lora_rank,
                                     geometry.group_width),
            p + "attn.wo_b.weight": (h, geometry.o_groups * geometry.o_lora_rank),
            p + "attn.q_norm.weight": (geometry.q_lora_rank,),
            p + "attn.kv_norm.weight": (geometry.head_dim,),
            p + "attn.attn_sink": (geometry.num_attention_heads,),
            p + "attn.swa_in_norm.weight": (h,),
            p + "attn.swa_wkv.weight": (geometry.head_dim, h),
            p + "attn.swa_kv_norm.weight": (geometry.head_dim,),
            p + "attn.swa_gate": (geometry.head_dim,),
            p + "ffn.gate.weight": (geometry.num_routed_experts, h),
            p + "ffn.gate.bias": (geometry.num_routed_experts,),
            p + "ffn.shared_experts.w1.weight": (
                geometry.shared_intermediate_size, h),
            p + "ffn.shared_experts.w2.weight": (
                h, geometry.shared_intermediate_size),
            p + "ffn.shared_experts.w3.weight": (
                geometry.shared_intermediate_size, h),
        })
        for e in range(geometry.num_routed_experts):
            ep = p + f"ffn.experts.{e}."
            shapes[ep + "w1.weight"] = (geometry.moe_intermediate_size, h)
            shapes[ep + "w2.weight"] = (h, geometry.moe_intermediate_size)
            shapes[ep + "w3.weight"] = (geometry.moe_intermediate_size, h)
    shapes.update({
        "mtp.0.mtp_fusion.enorm.weight": (h,),
        "mtp.0.mtp_fusion.hnorm.weight": (h,),
        "mtp.0.mtp_fusion.eh_proj.weight": (h, 2 * h),
        "mtp.0.mtp_fusion.gate": (h,),
        "mtp.0.slot_conv.slot_embed": (h, geometry.block_size - 1),
        "mtp.0.ctx_slot_init.enorm.weight": (h,),
        "mtp.0.ctx_slot_init.hnorm.weight": (h,),
        "mtp.0.ctx_slot_init.down.weight": (
            (geometry.block_size - 1) * geometry.ctx_rank, 2 * h),
    })
    for j in range(geometry.block_size - 1):
        shapes[f"mtp.0.ctx_slot_init.up.{j}.weight"] = (h, geometry.ctx_rank)
    shapes[f"mtp.{geometry.stages - 1}.norm.weight"] = (h,)
    return shapes


@dataclass
class DSpine2Weights:
    tensors: dict[str, torch.Tensor]
    geometry: DSpine2Geometry
    stored_bytes: int | None = None

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]

    def get(self, name: str, default=None):
        return self.tensors.get(name, default)

    def validate(self) -> None:
        shapes = expected_shapes(self.geometry)
        missing = sorted(set(shapes) - set(self.tensors))
        extra = sorted(set(self.tensors) - set(shapes))
        if missing or extra:
            raise ValueError(f"DSpine2 weight key mismatch: missing={missing[:8]} extra={extra[:8]}")
        for name, shape in shapes.items():
            if tuple(self.tensors[name].shape) != shape:
                raise ValueError(
                    f"DSpine2 {name}: expected shape {shape}, got {tuple(self.tensors[name].shape)}"
                )

    @classmethod
    def from_checkpoint(
        cls, checkpoint, geometry: DSpine2Geometry, *, device="cpu",
        dtype: torch.dtype = torch.bfloat16, expected_bytes: int | None = None,
    ) -> "DSpine2Weights":
        from contextlib import ExitStack

        from safetensors import safe_open

        root = Path(checkpoint)
        index = json.loads((root / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        shapes = expected_shapes(geometry)
        tensors: dict[str, torch.Tensor] = {}
        stored_bytes = 0
        with ExitStack() as stack:
            handles: dict[str, object] = {}

            def load_tensor(key: str) -> torch.Tensor:
                filename = weight_map[key]
                if filename not in handles:
                    handles[filename] = stack.enter_context(
                        safe_open(str(root / filename), framework="pt", device="cpu")
                    )
                return handles[filename].get_tensor(key)

            for name in weight_map:
                if name.endswith(".scale"):
                    continue
                raw = load_tensor(name)
                stored_bytes += raw.numel() * raw.element_size()
                scale_name = name[:-len(".weight")] + ".scale" if name.endswith(".weight") else ""
                if scale_name and scale_name in weight_map:
                    scale = load_tensor(scale_name)
                    stored_bytes += scale.numel() * scale.element_size()
                    if raw.dtype == torch.int8:
                        value = dequantize_mxfp4(raw, scale, dtype=dtype)
                    elif raw.dtype == torch.float8_e4m3fn:
                        value = dequantize_fp8_block(raw, scale, dtype=dtype)
                    else:
                        value = raw.to(dtype)
                elif raw.dtype in (torch.float32, torch.int64, torch.int32):
                    value = raw
                else:
                    value = raw.to(dtype)
                tensors[name] = value.to(device)
        if expected_bytes is not None and stored_bytes != expected_bytes:
            raise ValueError(
                f"DSpine2 checkpoint stored bytes {stored_bytes} != expected {expected_bytes}"
            )
        result = cls(tensors, geometry, stored_bytes=stored_bytes)
        result.validate()
        return result

    @classmethod
    def random(
        cls, geometry: DSpine2Geometry, *, seed: int = 0, device="cpu",
        dtype: torch.dtype = torch.float32, scale: float = 0.02,
    ) -> "DSpine2Weights":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        tensors: dict[str, torch.Tensor] = {}
        for name, shape in expected_shapes(geometry).items():
            if name.endswith(("hc_attn_scale", "hc_ffn_scale")):
                t = torch.tensor([0.1, 0.1, 0.1])
            elif name.endswith("fp32_controls.read_res_scales"):
                t = torch.full(shape, 0.25)
            elif name.endswith("fp32_controls.raw_inv_temp"):
                t = torch.full(shape, -1.897)
            elif name.endswith("fp32_controls.write_scales"):
                t = torch.full(shape, 0.25)
            elif name.endswith("fp32_controls.rec_gate_biases"):
                t = torch.zeros(shape)
            elif name.endswith("fp32_controls.tail_scales"):
                t = torch.full(shape, 0.1)
            elif name == "selected_prefix_bridge.core_ids":
                t = torch.arange(shape[0], dtype=torch.int64)
            elif name.endswith("attn_sink"):
                t = torch.zeros(shape)
            elif name.endswith("norm.weight") or "norms." in name:
                t = torch.ones(shape)
            elif name.endswith(("hc_attn_fn", "hc_ffn_fn")):
                t = torch.randn(shape, generator=gen) * scale
            elif name.endswith("_base") or ".bias" in name or name.endswith("_scale"):
                t = torch.randn(shape, generator=gen) * scale
            else:
                t = (torch.rand(shape, generator=gen) * 2 - 1) * scale
            tensors[name] = t.to(device=device, dtype=(torch.int64 if t.dtype == torch.int64 else dtype))
        return cls(tensors, geometry)
