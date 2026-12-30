# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native TP4/SM121 weight loading for the DSpine2-b8 draft model."""

from __future__ import annotations

from dataclasses import replace

import torch

from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
from hyperflare_recipes.components.dense_epilogues import should_pack_unpadded_k64
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_cat,
    persistent_copy,
    persistent_empty,
)
from ignition.preparation.rebuild_manifest import weight_container

from .dspine2_config import DSpine2Config
from .dspine2_weights import DSpine2Geometry
from .weights import ExpertWeights, LayerWeights


@weight_container(("attention", "experts", "residual", "swa"))
class _StageWeights:
    """Stage weights: target-compatible LayerWeights plus DSpine2 own-SWA tensors."""

    def __init__(self, attention, experts, residual, swa):
        self.attention = attention
        self.experts = experts
        self.residual = residual
        self.swa = swa

    def layer_weights(self) -> LayerWeights:
        return LayerWeights(self.attention, self.experts, self.residual, None)


@weight_container(("stages", "slot0", "aux_fusion", "bridge", "shared", "embed_weight", "head_full"))
class DSpine2DraftWeights:
    """Prepared operand store for all three DSpine2 stages, bridge, and tail."""

    def __init__(self, config, geometry, stages, slot0, aux_fusion, bridge, shared, embed_weight, head_full, allocated_bytes):
        self.config = config
        self.geometry = geometry
        self.stages = tuple(stages)
        self.slot0 = slot0
        self.aux_fusion = aux_fusion
        self.bridge = bridge
        self.shared = shared
        self.embed_weight = embed_weight
        self.head_full = head_full
        self.allocated_bytes = int(allocated_bytes)

    def validate(self) -> None:
        if len(self.stages) != self.geometry.stages:
            raise ValueError("DSpine2 stage count does not match geometry")
        if tuple(self.embed_weight.shape) != (self.geometry.vocab_size, self.geometry.hidden_size):
            raise ValueError("DSpine2 embed_weight shape mismatch")
        if tuple(self.head_full.shape) != (self.geometry.vocab_size, self.geometry.hidden_size):
            raise ValueError("DSpine2 full LM head shape mismatch")


class _DSpine2Loader(BlockFP8WeightLoader):
    """The target's block-FP8 loader pointed at the DSpine2 draft checkpoint manifest."""

    def __init__(self, manifest, device, *, config, shard, progress=None):
        self.config = config
        self.shard = shard
        super().__init__(
            manifest, device, progress=progress, progress_label="Load DSpine2 draft weights"
        )


def _load_stage(loader, stage, geometry, text, shard, scale_scratch, expert_scale_compression):
    prefix = f"mtp.{stage}"
    attn = prefix + ".attn"
    first_g, last_g = shard.padded_partition(geometry.o_groups)
    heads = (first_g * geometry.heads_per_group * geometry.head_dim,
             last_g * geometry.heads_per_group * geometry.head_dim)
    groups = (first_g * geometry.o_lora_rank, last_g * geometry.o_lora_rank)
    interval = shard.partition(geometry.moe_intermediate_size, alignment=32)

    qkv_a = loader.load_linear_group((attn + ".wq_a", attn + ".wkv"))
    q_b = loader.load_linear_group((attn + ".wq_b",), row_ranges=(heads,), pad=True)
    output = loader.load_attention_output(attn, groups, pad=True, retain_scale_rows=False)
    attention = {
        "qkv_a": qkv_a,
        "q_b": q_b,
        "output": output,
        "q_norm": loader.load_tensor(attn + ".q_norm.weight"),
        "kv_norm": loader.load_tensor(attn + ".kv_norm.weight"),
        "sink": loader.load_padded_tensor(
            attn + ".attn_sink", rows=(first_g * geometry.heads_per_group, last_g * geometry.heads_per_group)
        ),
    }
    ffn = prefix + ".ffn"
    experts = loader.load_mxfp4_experts(
        [f"{ffn}.experts.{i}" for i in range(geometry.num_routed_experts)],
        hidden_size=geometry.hidden_size,
        intermediate_size=geometry.moe_intermediate_size,
        intermediate_range=interval,
        swiglu_limit=geometry.swiglu_limit,
        scale_name="scale",
        projection_names=("w3", "w1", "w2"),
        scale_compression=expert_scale_compression,
        scale_scratch=scale_scratch,
    )
    shared_w1 = loader.load_linear_group(
        (ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"),
        row_ranges=(interval, interval),
    )
    if should_pack_unpadded_k64(interval[1] - interval[0], loader.device):
        shared_w2 = loader.load_linear_group(
            (ffn + ".shared_experts.w2",), column_range=interval, k_alignment=64
        )
    else:
        shared_w2 = loader.load_linear(ffn + ".shared_experts.w2", columns=interval)
    shared = MLPWeights(shared_w1, shared_w2)
    routed = ExpertWeights(
        loader.load_tensor(ffn + ".gate.weight"),
        loader.load_tensor(ffn + ".gate.bias"),
        experts,
        shared,
    )
    residual = {
        name: loader.load_tensor(f"{prefix}.{name}")
        for name in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
            "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            "attn_norm.weight", "ffn_norm.weight",
        )
    }
    swa = {
        "in_norm": loader.load_tensor(attn + ".swa_in_norm.weight"),
        "wkv": loader.load_tensor(attn + ".swa_wkv.weight"),
        "kv_norm": loader.load_tensor(attn + ".swa_kv_norm.weight"),
        "gate": loader.load_tensor(attn + ".swa_gate"),
    }
    return _StageWeights(attention, routed, residual, swa)


def _load_slot0(loader, geometry):
    p = "mtp.0."
    slot0 = {
        "enorm": loader.load_tensor(p + "mtp_fusion.enorm.weight"),
        "hnorm": loader.load_tensor(p + "mtp_fusion.hnorm.weight"),
        "eh_proj": loader.load_tensor(p + "mtp_fusion.eh_proj.weight"),
        "gate": loader.load_tensor(p + "mtp_fusion.gate"),
        "slot_embed": loader.load_tensor(p + "slot_conv.slot_embed"),
        "ctx_enorm": loader.load_tensor(p + "ctx_slot_init.enorm.weight"),
        "ctx_hnorm": loader.load_tensor(p + "ctx_slot_init.hnorm.weight"),
        "ctx_down": loader.load_tensor(p + "ctx_slot_init.down.weight"),
        "ctx_up": persistent_cat(
            [
                loader.load_tensor(p + f"ctx_slot_init.up.{j}.weight").t().contiguous().unsqueeze(0)
                for j in range(geometry.block_size - 1)
            ],
            dim=0,
        ),
        "final_norm": loader.load_tensor(f"mtp.{geometry.stages - 1}.norm.weight"),
    }
    return slot0


def _load_aux_fusion(loader, geometry):
    return {
        "l40_norm": loader.load_tensor("aux_hidden_fusion.l40_norm.weight"),
        "aux_norms": tuple(
            loader.load_tensor(f"aux_hidden_fusion.aux_norms.{i}.weight")
            for i in range(geometry.aux_layers)
        ),
        "down": loader.load_tensor("aux_hidden_fusion.down.weight"),
        "gate": loader.load_tensor("aux_hidden_fusion.gate.weight"),
        "gate_bias": loader.load_tensor("aux_hidden_fusion.gate.bias"),
        "up": loader.load_tensor("aux_hidden_fusion.up.weight"),
    }


def _load_bridge(loader, geometry):
    p = "selected_prefix_bridge."
    controls = "selected_prefix_bridge.fp32_controls."
    bridge = {
        "core_ids": loader.load_tensor(p + "core_ids"),
        "pfx_q": loader.load_tensor(p + "spine_pfx_q.weight"),
        "pfx_k": loader.load_tensor(p + "spine_pfx_k.weight"),
        "pfx_v": loader.load_tensor(p + "spine_pfx_v.weight"),
        "tail_h_norm": loader.load_tensor(p + "tail_h_norm.weight"),
        "tail_embed_norm": loader.load_tensor(p + "tail_embed_norm.weight"),
        "tail_gate_proj": loader.load_tensor(p + "tail_gate_proj.weight"),
        "tail_up_proj": loader.load_tensor(p + "tail_up_proj.weight"),
        "tail_down_proj": loader.load_tensor(p + "tail_down_proj.weight"),
        "read_res_scales": loader.load_tensor(controls + "read_res_scales"),
        "raw_inv_temp": loader.load_tensor(controls + "raw_inv_temp"),
        "write_scales": loader.load_tensor(controls + "write_scales"),
        "rec_gate_biases": loader.load_tensor(controls + "rec_gate_biases"),
        "tail_scales": loader.load_tensor(controls + "tail_scales"),
        "emb_norms": tuple(loader.load_tensor(p + f"emb_norms.{i}.weight") for i in range(geometry.qsp_num_hops)),
        "state_norms": tuple(loader.load_tensor(p + f"state_norms.{i}.weight") for i in range(geometry.qsp_num_hops)),
        "read_norms": tuple(loader.load_tensor(p + f"read_norms.{i}.weight") for i in range(geometry.qsp_num_hops)),
        "read_down": tuple(loader.load_tensor(p + f"read_down.{i}.weight") for i in range(geometry.qsp_num_hops)),
        "read_gate": tuple(loader.load_tensor(p + f"read_gate.{i}.weight") for i in range(geometry.qsp_num_hops)),
        "read_up": tuple(loader.load_tensor(p + f"read_up.{i}.weight") for i in range(geometry.qsp_num_hops)),
        "write_projs": tuple(loader.load_tensor(p + f"write_projs.{i}.weight") for i in range(geometry.qsp_num_hops)),
    }
    return bridge


def load_dspine2_head_full(target_manifest, device, *, progress=None) -> torch.Tensor:
    """Load the replicated BF16 target LM head required by the DSpine2 tail walk."""
    with DirectWeightLoader(
        target_manifest, device, prefixes=("head",), progress=progress,
        progress_label="Load DSpine2 shared LM head",
    ) as head_loader:
        return head_loader.load_tensor("head.weight")


def load_dspine2_draft_weights(
    snapshot,
    target_config,
    target_weights,
    *,
    device,
    shard,
    progress=None,
    expert_scale_compression=None,
    geometry: DSpine2Geometry | None = None,
    head_full: torch.Tensor | None = None,
    target_manifest=None,
) -> DSpine2DraftWeights:
    """Load the DSpine2 checkpoint as native b12x/MXFP4 stage weights and bridge tables."""
    config = DSpine2Config.load(snapshot, target_config)
    config.validate_target(target_config.text)
    geometry = geometry or DSpine2Geometry.from_target_text(target_config.text, config)
    geometry.validate()
    manifest = inspect_indexed_checkpoint(snapshot)
    text = target_config.text
    before = allocated_tensor_bytes(device)
    scale_scratch: dict = {}
    stages = []
    with _DSpine2Loader(manifest, device, config=target_config, shard=shard, progress=progress) as loader:
        for stage in range(geometry.stages):
            stages.append(_load_stage(
                loader, stage, geometry, text, shard, scale_scratch, expert_scale_compression
            ))
        slot0 = _load_slot0(loader, geometry)
        aux_fusion = _load_aux_fusion(loader, geometry)
        bridge = _load_bridge(loader, geometry)
    if head_full is None:
        if target_manifest is None:
            raise ValueError("DSpine2 weight loading needs head_full or target_manifest")
        head_full = load_dspine2_head_full(target_manifest, device, progress=progress)
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    def _mxfp8_tail(name, tensor):
        if (tensor.ndim != 2 or tensor.dtype != torch.bfloat16
                or tensor.shape[0] % 64 or tensor.shape[1] % 128):
            raise ValueError(
                f"DSpine2 {name} shape {tuple(tensor.shape)} is not MXFP8 aligned"
            )
        return mxfp8_draft_head(tensor.contiguous())

    embed = target_weights.embedding
    hidden = int(text["hidden_size"])
    core_ids = bridge["core_ids"].to(device=device, dtype=torch.long)
    emb_core = persistent_copy(embed.index_select(0, core_ids))
    lm_core = _mxfp8_tail("spine_lm_core", head_full.index_select(0, core_ids))
    swa_fused = persistent_copy(torch.cat([
        (stage.swa["wkv"].float() * stage.swa["in_norm"].float()).to(torch.bfloat16).contiguous()
        for stage in stages
    ], dim=0))
    swa_kv_scale = persistent_copy(torch.stack([
        (stage.swa["kv_norm"].float() * stage.swa["gate"].float()).to(torch.bfloat16).contiguous()
        for stage in stages
    ]).contiguous())
    # Quantize the small spine projections once; they are read every draft round.
    for key in ("pfx_q", "pfx_k", "pfx_v"):
        bridge[key] = _mxfp8_tail("spine_" + key, bridge[key])
    for key in ("read_gate", "read_down", "read_up", "write_projs"):
        bridge[key] = tuple(
            _mxfp8_tail(f"spine_{key}_{i}", tensor)
            for i, tensor in enumerate(bridge[key])
        )

    gate_proj = bridge["tail_gate_proj"]
    up_proj = bridge["tail_up_proj"]

    tail_gu_h = _mxfp8_tail(
        "tail_gu_h", torch.cat((gate_proj[:, :hidden], up_proj[:, :hidden]), dim=0)
    )
    tail_gu_e = _mxfp8_tail(
        "tail_gu_e", torch.cat((gate_proj[:, hidden:], up_proj[:, hidden:]), dim=0)
    )
    tail_down = _mxfp8_tail("tail_down", bridge["tail_down_proj"])
    target_head = getattr(target_weights, "head", None)
    head_local = None
    if (isinstance(target_head, torch.Tensor) and target_head.ndim == 2
            and target_head.shape[1] == hidden and target_head.shape[0] % 64 == 0
            and hidden % 128 == 0 and target_head.dtype == torch.bfloat16):
        head_local = mxfp8_draft_head(target_head.contiguous())

    # Row-wise FP8 cache for the replicated tail candidate scorer.
    rows, cols = int(head_full.shape[0]), int(head_full.shape[1])
    head_fp8 = persistent_empty((rows, cols), dtype=torch.float8_e4m3fn, device=head_full.device)
    head_scale = persistent_empty((rows,), dtype=torch.float32, device=head_full.device)
    step = max(1, min(rows, 2048))
    for start in range(0, rows, step):
        end = min(start + step, rows)
        block = head_full[start:end].float()
        scale = block.abs().amax(dim=1).clamp_min(1e-12) * (1.0 / 448.0)
        head_fp8[start:end].copy_(
            (block / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        head_scale[start:end].copy_(scale)

    shared = {
        "emb_core": emb_core,
        "lm_core": lm_core,
        "swa_fused": swa_fused,
        "swa_kv_scale": swa_kv_scale,
        "tail_gu_h": tail_gu_h,
        "tail_gu_e": tail_gu_e,
        "tail_down": tail_down,
        "head_fp8": head_fp8,
        "head_scale": head_scale,
    }
    if head_local is not None:
        shared["head_local"] = head_local
    for tensor in shared.values():
        if isinstance(tensor, torch.Tensor):
            record_numeric_tensor(tensor)
    allocated = allocated_tensor_bytes(device) - before
    result = DSpine2DraftWeights(
        config, geometry, stages, slot0, aux_fusion, bridge, shared, embed, head_full, allocated
    )
    result.validate()
    return result
