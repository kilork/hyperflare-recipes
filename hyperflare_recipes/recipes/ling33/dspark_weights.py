# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP-sharded weight loader for inclusionAI/Ling-3.3-flash-dspark (3L MLA SWA-2048 + 128E MoE + Markov + Confidence)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.rebuild_manifest import weight_container

from .dspark_config import Ling33DSparkConfig
from .weights import DenseMLPWeights, MoEWeights, quantize_fp32_to_mxfp8_k32


def _persist_mxfp8_experts(prepared, copy_fn):
    """Move b12x's internally allocated MXFP8 runtime tensors into CoreStorage."""
    from b12x.moe.fused_moe._impl import _get_activation_kernel_spec, _resolve_w8a8_weight_views

    impl = prepared._impl
    representation = impl.representation
    if representation is None or representation.quant_mode != "w8a8_mx":
        return prepared
    value = representation.value
    copied = {
        "w1_blockscale": copy_fn(impl.w1_blockscale),
        "w2_blockscale": copy_fn(impl.w2_blockscale),
        "w1_alphas": copy_fn(impl.w1_alphas),
        "w2_alphas": copy_fn(impl.w2_alphas),
    }
    a1 = impl.a1_gscale
    a2 = impl.a2_gscale
    if isinstance(a1, torch.Tensor):
        a1 = copy_fn(a1)
    if isinstance(a2, torch.Tensor):
        a2 = copy_fn(a2)
    new_value = replace(
        value,
        w13_sf_swizzled=copied["w1_blockscale"],
        w2_sf_swizzled=copied["w2_blockscale"],
        w13_alpha=copied["w1_alphas"],
        w2_alpha=copied["w2_alphas"],
        launch_views=None,
    )
    new_value = replace(
        new_value,
        launch_views=_resolve_w8a8_weight_views(
            new_value.w13_values,
            new_value.w13_sf_swizzled,
            new_value.w2_values,
            new_value.w2_sf_swizzled,
            new_value.w13_alpha,
            new_value.w2_alpha,
            new_value.intermediate_size,
            new_value.hidden_size,
            activation_spec=_get_activation_kernel_spec(impl.plan.activation, quant_mode="w8a8_mx"),
        ),
    )
    new_impl = replace(
        impl,
        a1_gscale=a1,
        a2_gscale=a2,
        w1_blockscale=copied["w1_blockscale"],
        w2_blockscale=copied["w2_blockscale"],
        w1_alphas=copied["w1_alphas"],
        w2_alphas=copied["w2_alphas"],
        representation=replace(representation, value=new_value),
    )
    return type(prepared)(plan=prepared.plan, _impl=new_impl)


@weight_container(("attention", "mlp", "input_layernorm", "post_attention_layernorm"))
@dataclass(frozen=True)
class DraftLayerWeights:
    layer_idx: int
    attention: dict[str, object]
    mlp: MoEWeights
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@weight_container((
    "target_proj",
    "target_norm",
    "context_kv",
    "kv_a_layernorms",
    "final_layernorm",
    "markov_embedding",
    "markov_head",
    "confidence_weight",
    "confidence_bias",
    "layers",
))
@dataclass(frozen=True)
class Ling33DraftWeights:
    """One TP rank's weights for ``inclusionAI/Ling-3.3-flash-dspark`` (shares target embedding & LM head)."""

    config: Ling33DSparkConfig
    target_proj: object                # [4096, 12288] MXFP8 (or BF16 on CPU) replicated -> 0 TP comm in context
    target_norm: torch.Tensor          # [4096] BF16
    context_kv: object                 # [3 * 576, 4096] MXFP8 (or BF16 on CPU) stacked kv_a_proj_with_mqa
    kv_a_layernorms: torch.Tensor      # [3, 512] BF16 stacked kv_a_layernorm for 1-launch 3L context kernel
    final_layernorm: torch.Tensor      # [4096] BF16
    markov_embedding: torch.Tensor     # [157184, 256] BF16 (replicated)
    markov_head: object                # RowScaledFP8MarkovWeight (TP-sharded 5.1 MiB/rank for VP sampling!)
    confidence_weight: torch.Tensor    # [1, 4352] BF16
    confidence_bias: torch.Tensor      # [1] BF16
    layers: tuple[DraftLayerWeights, ...]
    allocated_bytes: int = 0

    @property
    def confidence_head(self) -> torch.Tensor:
        return self.confidence_weight


def load_ling33_dspark_weights(
    draft_dir: str | Path,
    shard: TensorParallelShard,
    device: torch.device | str,
    *,
    online_mxfp8_experts: bool = True,
    fp8_markov: bool = True,
    sharded_markov: bool = True,
    use_persistent: bool = True,
) -> Ling33DraftWeights:
    """Load and TP-shard ``inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors`` onto ``device``."""
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.source import PackedSourceFormat
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from ignition.preparation.persistent import active_core_storage, persistent_copy, persistent_empty
    from safetensors import safe_open

    root = Path(draft_dir)
    cfg = Ling33DSparkConfig.from_checkpoint(root)
    sf_path = root / "draft_model.safetensors"
    if not sf_path.is_file():
        sf_path = root / "model.safetensors"
    if not sf_path.is_file():
        raise FileNotFoundError(f"DSpark safetensors file not found in {root}")

    dev = torch.device(device)
    rank, world = shard.rank, shard.world_size
    use_p = bool(use_persistent and active_core_storage() is not None and dev.type == "cuda")

    def copy_fn(t: torch.Tensor) -> torch.Tensor:
        t_dev = t.to(device=dev, non_blocking=False).contiguous()
        return persistent_copy(t_dev) if use_p else t_dev

    alloc = persistent_empty if use_p else (lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    def to_mxfp8_linear(bf16_w: torch.Tensor):
        chunk = bf16_w.shape[0] if (bf16_w.shape[0] % 64 == 0 and bf16_w.shape[1] % 128 == 0) else None
        return quantize_bf16_linear_as_mxfp8(
            bf16_w, retain_scale_rows=False, allocate=alloc, rows_per_chunk=chunk
        )

    local_heads = cfg.num_attention_heads // world
    h0, h1 = rank * local_heads, (rank + 1) * local_heads
    local_moe_i = cfg.moe_intermediate_size // world
    m0, m1 = rank * local_moe_i, (rank + 1) * local_moe_i
    local_sh_i = cfg.shared_expert_intermediate_size // world
    s0, s1 = rank * local_sh_i, (rank + 1) * local_sh_i
    v_local = cfg.vocab_size // world

    moe_src = fused_moe.PackedSource(format=PackedSourceFormat.MXFP8_E8M0_K32, w13_layout="w13")
    moe_geom = fused_moe.MoEGeometry(
        num_experts=cfg.num_experts, hidden_size=cfg.hidden_size, intermediate_size=local_moe_i
    )

    alloc_before = int(torch.cuda.memory_allocated(dev)) if dev.type == "cuda" else 0
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        tp_bf16 = f.get_tensor("dspark.target_proj.weight").to(dev, dtype=torch.bfloat16).contiguous()
        target_proj: object = (
            to_mxfp8_linear(tp_bf16)
            if (online_mxfp8_experts and dev.type == "cuda")
            else copy_fn(tp_bf16)
        )
        del tp_bf16
        target_norm = copy_fn(f.get_tensor("dspark.target_norm.weight").to(torch.bfloat16))
        final_ln = copy_fn(f.get_tensor("dspark.final_layernorm.weight").to(torch.bfloat16))
        conf_w = copy_fn(f.get_tensor("dspark.confidence_head.proj.weight").to(torch.bfloat16))
        conf_b = copy_fn(f.get_tensor("dspark.confidence_head.proj.bias").to(torch.bfloat16))

        markov_emb = copy_fn(f.get_tensor("dspark.markov_head.markov_w1.weight").to(torch.bfloat16))
        mk_src = (
            f.get_slice("dspark.markov_head.markov_w2.weight")[rank * v_local : (rank + 1) * v_local, :]
            if sharded_markov and world > 1
            else f.get_tensor("dspark.markov_head.markov_w2.weight")
        )
        if fp8_markov and dev.type == "cuda":
            mk_w2_bf16 = mk_src.to(dev, dtype=torch.bfloat16).contiguous()
            markov_head: object = fp8_markov_head(mk_w2_bf16)
            del mk_w2_bf16
        else:
            markov_head = copy_fn(mk_src.to(torch.bfloat16))

        ctx_kv_parts = []
        kv_ln_parts = []
        layers_out: list[DraftLayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
            pfx = f"dspark.layers.{idx}"
            in_norm = copy_fn(f.get_tensor(f"{pfx}.input_layernorm.weight").to(torch.bfloat16))
            post_norm = copy_fn(f.get_tensor(f"{pfx}.post_attention_layernorm.weight").to(torch.bfloat16))

            # MLA Attention (fused q_a + kv_a + g_proj, absorbed w_kc/w_vc, online MXFP8 dense)
            ap = f"{pfx}.attention"
            q_a = f.get_tensor(f"{ap}.q_a_proj.weight").to(dev, dtype=torch.bfloat16)
            kv_a = f.get_tensor(f"{ap}.kv_a_proj_with_mqa.weight").to(dev, dtype=torch.bfloat16)
            ctx_kv_parts.append(kv_a)
            g_p = f.get_slice(f"{ap}.g_proj.weight")[h0:h1, :].to(dev, dtype=torch.bfloat16)
            fused_qkvg = copy_fn(torch.cat([q_a, kv_a, g_p], dim=0))
            del q_a, g_p

            qb = f.get_slice(f"{ap}.q_b_proj.weight")[h0 * cfg.qk_head_dim : h1 * cfg.qk_head_dim, :].to(dev, dtype=torch.bfloat16)
            kv_b = f.get_slice(f"{ap}.kv_b_proj.weight")[
                h0 * (cfg.qk_nope_head_dim + cfg.v_head_dim) : h1 * (cfg.qk_nope_head_dim + cfg.v_head_dim), :
            ].to(dev, dtype=torch.bfloat16).view(local_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank)
            w_kc = copy_fn(kv_b[:, : cfg.qk_nope_head_dim, :].contiguous())
            w_vc = copy_fn(kv_b[:, cfg.qk_nope_head_dim :, :].transpose(1, 2).contiguous())
            del kv_b

            dense_bf16 = f.get_slice(f"{ap}.dense.weight")[:, h0 * cfg.v_head_dim : h1 * cfg.v_head_dim].to(dev, dtype=torch.bfloat16).contiguous()
            dense_w = (
                to_mxfp8_linear(dense_bf16)
                if (online_mxfp8_experts and dev.type == "cuda")
                else copy_fn(dense_bf16)
            )
            del dense_bf16

            kv_ln_t = copy_fn(f.get_tensor(f"{ap}.kv_a_layernorm.weight").to(torch.bfloat16))
            kv_ln_parts.append(kv_ln_t)
            attn_w = {
                "qkv_a_g": fused_qkvg,
                "q_a_layernorm": copy_fn(f.get_tensor(f"{ap}.q_a_layernorm.weight").to(torch.bfloat16)),
                "kv_a_layernorm": kv_ln_t,
                "q_b_proj": copy_fn(qb),
                "w_kc": w_kc,
                "w_vc": w_vc,
                "dense": dense_w,
            }
            del qb

            # 128-expert MoE (BF16 -> MXFP8 E8M0 K=32) + BF16 shared expert
            mp = f"{pfx}.mlp"
            sh_g = f.get_slice(f"{mp}.shared_experts.gate_proj.weight")[s0:s1, :].to(dev, dtype=torch.bfloat16)
            sh_u = f.get_slice(f"{mp}.shared_experts.up_proj.weight")[s0:s1, :].to(dev, dtype=torch.bfloat16)
            sh_d = f.get_slice(f"{mp}.shared_experts.down_proj.weight")[:, s0:s1].to(dev, dtype=torch.bfloat16)
            shared_w = DenseMLPWeights(
                gate=copy_fn(torch.cat([sh_g, sh_u], dim=0)),
                up=None,
                down=copy_fn(sh_d),
                swiglu_limit=None,
            )
            del sh_g, sh_u, sh_d

            w13_q = alloc((cfg.num_experts, 2 * local_moe_i, cfg.hidden_size), dtype=torch.float8_e4m3fn, device=dev)
            w13_sf = alloc((cfg.num_experts, 2 * local_moe_i, cfg.hidden_size // 32), dtype=torch.uint8, device=dev)
            w2_q = alloc((cfg.num_experts, cfg.hidden_size, local_moe_i), dtype=torch.float8_e4m3fn, device=dev)
            w2_sf = alloc((cfg.num_experts, cfg.hidden_size, local_moe_i // 32), dtype=torch.uint8, device=dev)
            batch_e = 32
            for e0 in range(0, cfg.num_experts, batch_e):
                e1 = min(e0 + batch_e, cfg.num_experts)
                u_b = torch.stack([f.get_slice(f"{mp}.experts.{e}.up_proj.weight")[m0:m1, :] for e in range(e0, e1)], dim=0).to(dev, dtype=torch.float32)
                g_b = torch.stack([f.get_slice(f"{mp}.experts.{e}.gate_proj.weight")[m0:m1, :] for e in range(e0, e1)], dim=0).to(dev, dtype=torch.float32)
                d_b = torch.stack([f.get_slice(f"{mp}.experts.{e}.down_proj.weight")[:, m0:m1] for e in range(e0, e1)], dim=0).to(dev, dtype=torch.float32)
                qu, sfu = quantize_fp32_to_mxfp8_k32(u_b)
                qg, sfg = quantize_fp32_to_mxfp8_k32(g_b)
                qd, sfd = quantize_fp32_to_mxfp8_k32(d_b)
                w13_q[e0:e1, :local_moe_i].copy_(qu)
                w13_q[e0:e1, local_moe_i:].copy_(qg)
                w13_sf[e0:e1, :local_moe_i].copy_(sfu)
                w13_sf[e0:e1, local_moe_i:].copy_(sfg)
                w2_q[e0:e1].copy_(qd)
                w2_sf[e0:e1].copy_(sfd)
                del u_b, g_b, d_b, qu, sfu, qg, sfg, qd, sfd

            act_spec = fused_moe.ActivationSpec(
                mode="a8",
                nonlinearity="silu",
                io_dtype=torch.bfloat16,
            )
            wp = fused_moe.plan_weights(source=moe_src, activation=act_spec, geometry=moe_geom)
            prepared_experts = fused_moe.prepare_weights(
                plan=wp,
                weights=fused_moe.PackedWeights(
                    w13=w13_q, w2=w2_q, w13_block_scales=w13_sf, w2_block_scales=w2_sf
                ),
                allocate=alloc,
            )
            prepared_experts = _persist_mxfp8_experts(prepared_experts, copy_fn)
            del w13_q, w13_sf, w2_q, w2_sf

            mlp_w = MoEWeights(
                router=copy_fn(f.get_tensor(f"{mp}.gate.weight").to(torch.bfloat16)),
                expert_bias=copy_fn(f.get_tensor(f"{mp}.gate.expert_bias").to(torch.float32)),
                experts=prepared_experts,
                shared=shared_w,
                expert_swiglu_limit=None,
            )
            layers_out.append(
                DraftLayerWeights(
                    layer_idx=idx,
                    attention=attn_w,
                    mlp=mlp_w,
                    input_layernorm=in_norm,
                    post_attention_layernorm=post_norm,
                )
            )

        ctx_kv_bf16 = torch.cat(ctx_kv_parts, dim=0).contiguous()
        context_kv: object = (
            to_mxfp8_linear(ctx_kv_bf16)
            if (online_mxfp8_experts and dev.type == "cuda")
            else copy_fn(ctx_kv_bf16)
        )
        del ctx_kv_parts, ctx_kv_bf16
        kv_a_layernorms = copy_fn(torch.stack(kv_ln_parts, dim=0))
        del kv_ln_parts
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    for shard in root.glob("*.safetensors"):
        try:
            fd = os.open(shard, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (AttributeError, OSError):
            pass
    alloc_after = int(torch.cuda.memory_allocated(dev)) if dev.type == "cuda" else 0
    return Ling33DraftWeights(
        config=cfg,
        target_proj=target_proj,
        target_norm=target_norm,
        context_kv=context_kv,
        kv_a_layernorms=kv_a_layernorms,
        final_layernorm=final_ln,
        markov_embedding=markov_emb,
        markov_head=markov_head,
        confidence_weight=conf_w,
        confidence_bias=conf_b,
        layers=tuple(layers_out),
        allocated_bytes=max(0, alloc_after - alloc_before),
    )


__all__ = ["DraftLayerWeights", "Ling33DraftWeights", "load_ling33_dspark_weights"]
