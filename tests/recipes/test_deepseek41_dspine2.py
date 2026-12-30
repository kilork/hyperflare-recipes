# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Config, reference-math, and standalone forward tests for DSpine2-b8."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.planning import Gpu

from hyperflare_recipes.parameters import DraftQuantizationParameters, TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.config import (
    ModelConfig, QUALIFIED_ENCODER_SCHEDULE, TEXT_GEOMETRY,
)
from hyperflare_recipes.recipes.deepseek41.dspine2 import DSpine2DraftModel
from hyperflare_recipes.recipes.deepseek41.dspine2_config import (
    DSPINE2_REPOSITORY, DSPINE2_REVISION, DSPINE2_WEIGHT_BYTES, DSpine2Config,
)
from hyperflare_recipes.recipes.deepseek41.dspine2_math import (
    clamped_swiglu,
    hc_head_collapse,
    mhc_combine,
    mhc_mixes,
    mhc_post,
    shared_kv_attention,
    sqrtsoftplus_topk,
    union_l36_l32_indices,
)
from hyperflare_recipes.recipes.deepseek41.dspine2_weights import (
    DSpine2Geometry,
    DSpine2Weights,
    dequantize_fp8_block,
    dequantize_mxfp4,
    expected_shapes,
)
from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE, DeepSeek41SpeculationParameters,
)


def _target_text():
    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "compress_ratios": QUALIFIED_ENCODER_SCHEDULE["compress_ratios"] + [0, 0, 0],
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "compress_rope_theta": 160000.0,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
            "type": "yarn",
        },
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 7,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    return text


def _sample_target_config():
    text = _target_text()
    quant = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
        "activation_scheme": "dynamic",
    }
    return ModelConfig(text, quant, None)


def _raw_draft_config():
    text = _target_text()
    text["dspine2_config"] = None
    dspine2 = {
        "arch": "deepseek_v4_dspine2",
        "num_stages": 3,
        "block_size": 8,
        "gamma": 8,
        "verify_num_draft_tokens": 9,
        "sample_from_anchor": True,
        "target_layer_ids": [21, 37, 38, 39],
        "window_kv_layers": [37, 38, 39],
        "global_kv_layer": 20,
        "multi_index": "union_l32_l36",
        "sliding_window": 128,
        "sparse_topk": 768,
        "block_attention_mode": "causal",
        "hybrid_swa": "residual",
        "mtp_fusion": "slot0",
        "aux_hidden_fusion": True,
        "aux_fusion_rank": 1024,
        "slot_embed_only": True,
        "ctx_slot_init": True,
        "ctx_slot_rank": 512,
        "qsp_num_hops": 2,
        "qsp_hop_stages": [1, 2],
        "qsp_core_k": 8192,
        "qsp_top_m": 16,
        "qsp_translator_rank": 512,
        "qsp_spine_dim": 512,
        "qsp_spine_heads": 8,
        "protect_slot0": True,
        "tail_intermediate_size": 5120,
        "tail_protect_slot0": True,
        "pass1_topk_cand": 1024,
        "fp8_expert_stages": [],
    }
    text["dspine2_config"] = dspine2
    return {
        "architectures": ["DeepseekV4DSpine2DraftModel"],
        "model_type": "deepseek_v41",
        "text_config": text,
        "dspine2_config": dspine2,
        "dflash_config": {
            "block_size": 9,
            "target_layer_ids": [21, 37, 38, 39],
            "zero_draft_kv": True,
        },
    }


def _write_draft_snapshot(tmp_path, raw):
    root = tmp_path / "dspine2"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(raw))
    return root


def test_dspine2_config_loads_and_resource_estimate(tmp_path):
    raw = _raw_draft_config()
    root = _write_draft_snapshot(tmp_path, raw)
    cfg = DSpine2Config.load(root, _sample_target_config())
    assert cfg.stages == 3 and cfg.block_size == 8 and cfg.verify_num_draft_tokens == 9
    assert cfg.target_layers == (21, 37, 38, 39)
    assert cfg.target_kv_layers == (37, 38, 39)
    assert cfg.target_index_layers == (32, 36)
    assert cfg.width == 9 and cfg.max_block_slots == 8
    estimate = cfg.resource_estimate(4, target_device_bytes=1000)
    assert estimate["draft_bytes"] == DSPINE2_WEIGHT_BYTES
    assert estimate["draft_rank_bytes"] == -(-DSPINE2_WEIGHT_BYTES // 4)
    assert estimate["total_device_bytes"] == 1000 + estimate["draft_rank_bytes"]
    assert estimate["verify_width"] == 9
    meta = cfg.manifest_metadata()
    assert meta["repository"] == DSPINE2_REPOSITORY
    assert meta["revision"] == DSPINE2_REVISION
    assert meta["tensor_count"] == 2456
    assert meta["hc_pre_from_prev_sublayer"] is True


@pytest.mark.parametrize("path,value,match", [
    (("dspine2_config", "block_size"), 6, "block_size"),
    (("dspine2_config", "block_attention_mode"), "bidirectional", "block_attention_mode"),
    (("dspine2_config", "extra_unknown"), 1, "unsupported DSpine2-b8 config keys"),
    (("dflash_config", "block_size"), 8, "dflash_config"),
    (("text_config", "hidden_size"), 4096, "hidden size"),
    (("text_config", "compress_ratios"), [0] * 43, "must match the target model"),
    (("text_config", "index_source_layer_ids"), [2, 8, 14, 20, 24, 28, 36],
     "must match the target model"),
])
def test_dspine2_config_rejects_draft_drift(tmp_path, path, value, match):
    raw = _raw_draft_config()
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    root = _write_draft_snapshot(tmp_path, raw)
    with pytest.raises(ValueError, match=match):
        DSpine2Config.load(root, _sample_target_config())


@pytest.mark.parametrize("mutate,match", [
    (lambda t: t.update(compress_ratios=[0] * 43), "ratio-1"),
    (lambda t: t.update(index_source_layer_ids=[2, 8, 14, 20, 24, 28, 36]),
     "index source"),
    (lambda t: t.update(compress_ratios=[0, 0] + [2] * 18 + [2] + [1] * 19 + [0, 0, 0]),
     "ratio-1"),
])
def test_dspine2_config_rejects_target_drift(tmp_path, mutate, match):
    raw = _raw_draft_config()
    root = _write_draft_snapshot(tmp_path, raw)
    text = _target_text()
    mutate(text)
    target = _sample_target_config()
    target = replace(target, text=text)
    # Draft text_config must match target text config before target validation;
    # align it so the target schedule check itself is exercised.
    draft_text = raw["text_config"]
    mutate(draft_text)
    (root / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=match):
        DSpine2Config.load(root, target)


def test_dspine2_pinned_snapshot_if_present():
    snapshots = Path("/mnt/nas/ai/huggingface/hub/models--tencent--DeepSeek-V4.1-Flash-1214-DSpine2-b8/snapshots")
    draft = snapshots / DSPINE2_REVISION
    target = Path("/mnt/nas/ai/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe")
    if not (draft / "config.json").is_file() or not (target / "config.json").is_file():
        pytest.skip("pinned DSpine2/target snapshots are not mounted locally")
    cfg = DSpine2Config.load(draft, ModelConfig.load(target))
    assert cfg.manifest_metadata()["draft_bytes"] == DSPINE2_WEIGHT_BYTES
    text = json.loads((target / "config.json").read_text())["text_config"]
    geometry = DSpine2Geometry.from_target_text(text, cfg)
    shapes = expected_shapes(geometry)
    index = json.loads((draft / "model.safetensors.index.json").read_text())["weight_map"]
    non_scale = {name for name in index if not name.endswith(".scale")}
    assert len(shapes) == len(non_scale) == 1280
    assert set(shapes) == non_scale


def _dspine2_params(*, draft_tokens=8, max_draft_tokens=8, vps=False,
                    body=None, head=None, markov=None, tiered=False, dcp=False,
                    draft_block=None):
    return replace(
        RECIPE.parameters,
        max_concurrency=32,
        speculation=DeepSeek41SpeculationParameters(
            draft_tokens=draft_tokens,
            max_draft_tokens=max_draft_tokens,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            method="dspine2",
            dspine2_draft_block=draft_block,
        ),
        vocabulary_parallel_sampling=vps,
        draft_quantization=DraftQuantizationParameters(
            draft_body_quantization=body,
            draft_head_quantization=head,
            markov_head_quantization=markov,
        ),
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=tiered),
        dcp=dcp,
    )


def test_dspine2_recipe_and_preparation_plumbing():
    method = RECIPE.speculative_methods["dspine2"]
    assert method.draft_bytes == DSPINE2_WEIGHT_BYTES
    assert method.label == "DSpine2"
    params = _dspine2_params()
    gpus = tuple(Gpu(i, "DGX Spark", f"GPU-{i}", 128 << 30, 128 << 30, (12, 1)) for i in range(4))
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[1], root=params,
                               gpus=gpus, world_size=4)
    params.validate(context)
    manifest = dict((name, value) for name, _, value in params.manifest_parameters(context))
    assert manifest["deepseek41.dspine2.repository"] == DSPINE2_REPOSITORY
    assert manifest["deepseek41.dspine2.revision"] == DSPINE2_REVISION
    assert manifest["deepseek41.dspine2.draft_bytes"] == DSPINE2_WEIGHT_BYTES
    assert manifest["deepseek41.dspine2.draft_tokens"] == 8
    assert manifest["deepseek41.dspine2.verify_width"] == 9

    _dspine2_params(vps=True).validate(context)
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dspine2")
    assert cfg.is_dspine2 and not cfg.is_dfly2
    assert cfg.draft_tokens == 8 and cfg.draft_block_size == 8
    assert cfg.all_reduce_tokens == max(cfg.request_capacity * 8,
                                        *(c for c in cfg.prefill_capacities if c < 512))

    narrower = _dspine2_params(draft_tokens=3, max_draft_tokens=3)
    narrower.validate(context)
    narrower_manifest = dict((name, value) for name, _, value in narrower.manifest_parameters(context))
    assert narrower_manifest["deepseek41.dspine2.draft_tokens"] == 3
    assert narrower_manifest["deepseek41.dspine2.verify_width"] == 4
    narrow_cfg = PreparationConfig(parameters=narrower, devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dspine2")
    assert narrow_cfg.draft_tokens == 3 and narrow_cfg.draft_block_size == 3
    shared = _dspine2_params(draft_tokens=4, max_draft_tokens=4, draft_block=1)
    shared.validate(context)
    shared_manifest = dict((name, value) for name, _, value in shared.manifest_parameters(context))
    assert shared_manifest["deepseek41.dspine2.draft_tokens"] == 4
    assert shared_manifest["deepseek41.dspine2.draft_block"] == 1
    shared_cfg = PreparationConfig(parameters=shared, devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dspine2")
    assert shared_cfg.draft_tokens == 4 and shared_cfg.draft_block_size == 1
    with pytest.raises(UsageError, match="draft block"):
        _dspine2_params(draft_tokens=4, max_draft_tokens=4, draft_block=5).validate(context)
    with pytest.raises(ValueError, match="draft block"):
        PreparationConfig(
            parameters=_dspine2_params(draft_tokens=4, max_draft_tokens=4, draft_block=5),
            devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dspine2",
        )
    for kwargs, match in [
        ({"draft_tokens": 9, "max_draft_tokens": 9}, "one to eight draft tokens"),
        ({"body": "mxfp8"}, "draft-body-quantization|draft precision overrides"),
        ({"tiered": True}, "--enable-offload"),
        ({"dcp": True}, "DCP|--dcp"),
    ]:
        bad = _dspine2_params(**kwargs)
        with pytest.raises(UsageError, match=match):
            bad.validate(context)
    bad = _dspine2_params(draft_tokens=9, max_draft_tokens=9)
    with pytest.raises(ValueError, match="one to eight draft tokens"):
        PreparationConfig(parameters=bad, devices=(0, 1, 2, 3), draft_checkpoint="/tmp/dspine2")
    with pytest.raises(ValueError, match="resolved draft checkpoint"):
        PreparationConfig(parameters=params, devices=(0, 1, 2, 3))


def test_dspine2_reference_math_invariants():
    torch.manual_seed(0)
    streams = torch.randn(5, 4, 8)
    fn = torch.randn(24, 32) * 0.05
    scale = torch.tensor([0.2, 0.3, 0.4])
    base = torch.randn(24) * 0.05
    pre, post, comb = mhc_mixes(streams, fn, scale, base, hc_mult=4, rms_eps=1e-6,
                                eps=1e-6, sinkhorn_iters=5)
    assert torch.allclose(comb.sum(-1), torch.ones(5, 4), atol=2e-5)
    assert torch.allclose(comb.sum(-2), torch.ones(5, 4), atol=2e-5)
    assert torch.all((pre > 1e-6) & (pre < 1.0001)) and torch.all((post > 0) & (post < 2.0001))
    manual_comb = (streams.float() * pre.unsqueeze(-1)).sum(-2)
    assert torch.allclose(mhc_combine(streams, pre), manual_comb, atol=1e-5)
    sub = torch.randn(5, 8)
    out = mhc_post(sub, streams, post, comb)
    for t in range(5):
        for i in range(4):
            expected = post[t, i] * sub[t] + sum(comb[t, j, i] * streams[t, j] for j in range(4))
            assert torch.allclose(out[t, i], expected, atol=1e-5)
    xf = streams.reshape(5, 32).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
    mixes = (xf @ fn.T) * rsqrt
    pre_ref = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + 1e-6
    post_ref = 2 * torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
    comb_ref = (mixes[:, 8:].view(5, 4, 4) * scale[2] + base[8:].view(4, 4)).softmax(-1) + 1e-6
    comb_ref = comb_ref / (comb_ref.sum(-2, keepdim=True) + 1e-6)
    for _ in range(4):
        comb_ref = comb_ref / (comb_ref.sum(-1, keepdim=True) + 1e-6)
        comb_ref = comb_ref / (comb_ref.sum(-2, keepdim=True) + 1e-6)
    assert torch.allclose(pre, pre_ref, atol=1e-6)
    assert torch.allclose(post, post_ref, atol=1e-6)
    assert torch.allclose(comb, comb_ref, atol=1e-5)
    collapsed = hc_head_collapse(streams, fn[:4], scale[:1], base[:4], hc_mult=4,
                                 norm_eps=1e-6, eps=1e-6)
    assert collapsed.shape == (5, 8)

    logits = torch.randn(3, 7)
    gate_w = torch.randn(5, 7) * 0.1
    gate_b = torch.randn(5)
    weights, ids = sqrtsoftplus_topk(logits, gate_w, gate_b, top_k=2,
                                     routed_scaling_factor=1.5)
    scores = torch.nn.functional.softplus(torch.nn.functional.linear(logits, gate_w)).sqrt()
    chosen_ids = torch.topk(scores + gate_b, 2, dim=-1, sorted=False).indices
    chosen = scores.gather(-1, chosen_ids)
    expected_w = 1.5 * chosen / (chosen.sum(-1, keepdim=True) + 1e-20)
    assert torch.equal(torch.sort(ids, dim=-1).values, torch.sort(chosen_ids, dim=-1).values)
    assert torch.allclose(weights.sum(-1), torch.tensor(1.5), atol=1e-5)
    assert torch.allclose(torch.sort(weights, dim=-1).values, torch.sort(expected_w, dim=-1).values, atol=1e-5)
    g = torch.tensor([[-20.0, 2.0], [20.0, -20.0]])
    u = torch.tensor([[-20.0, 2.0], [20.0, 3.0]])
    act = clamped_swiglu(g, u, 10.0)
    expected = torch.nn.functional.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)
    assert torch.allclose(act, expected)

    l36 = torch.tensor([[5, 1, 3], [2, 2, 0]])
    l32 = torch.tensor([[3, 5, 9, 8], [1, 0, 7, 6]])
    union = union_l36_l32_indices(l36, l32, 6)
    assert union.shape == (2, 6)
    assert union[:, :3].tolist() == l36.tolist()
    assert union[0, 3:].tolist() == [9, 8, -1]
    assert union[1, 3:].tolist() == [1, 7, 6]


def test_dspine2_shared_kv_attention_parity():
    torch.manual_seed(3)
    bs, block, heads, dim, win_w, glob_w = 2, 3, 2, 4, 2, 3
    q = torch.randn(bs, block, heads, dim)
    win = torch.randn(bs, win_w, dim)
    glob = torch.randn(bs, glob_w, dim)
    draft = torch.randn(bs, block, dim)
    sinks = torch.randn(heads)
    win_vis = torch.tensor([[True, False], [False, True]])
    glob_vis = torch.tensor([[True, True, False], [False, True, True]])
    out = shared_kv_attention(q, win, win_vis, glob, glob_vis, draft, sinks)
    for b in range(bs):
        keys = torch.cat((win[b], glob[b], draft[b]), dim=0)
        for j in range(block):
            for h in range(heads):
                scores = (q[b, j, h] @ keys.T) / (dim ** 0.5)
                mask = torch.cat((win_vis[b], glob_vis[b], torch.arange(block) <= j))
                scores = scores.masked_fill(~mask, float("-inf"))
                probs = torch.cat((scores, sinks[h:h + 1])).softmax(-1)
                expected = (probs[:-1] @ keys).to(q.dtype)
                assert torch.allclose(out[b * block + j, h], expected, atol=1e-5)
    assert torch.isfinite(out).all()


def test_dspine2_dequantization_layouts():
    w = torch.tensor([[2.0, -1.0, 0.0, 1.0]], dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[0.5]], dtype=torch.float32)
    deq = dequantize_fp8_block(w, scale, dtype=torch.float32)
    assert torch.allclose(deq, w.float() * 0.5)
    # E2M1 codes: low nibble 0x2 (1.0), high nibble 0xA (-1.0); build one 32-nibble block.
    codes = [0x2, 0xA] + [0x0] * 30
    raw = bytearray(16)
    for i, c in enumerate(codes):
        if i % 2 == 0:
            raw[i // 2] |= c & 0xF
        else:
            raw[i // 2] |= c << 4
    packed = torch.tensor([list(raw)], dtype=torch.uint8).view(torch.int8)
    out = dequantize_mxfp4(packed, torch.tensor([[2.0]]), dtype=torch.float32)
    assert out.shape == (1, 32)
    assert torch.allclose(out[0, :2], torch.tensor([2.0, -2.0]))
    assert torch.count_nonzero(out[0, 2:]) == 0


def _tiny_geometry():
    return DSpine2Geometry(
        hidden_size=32, num_hidden_layers=40, num_attention_heads=2, head_dim=16,
        qk_rope_head_dim=4, q_lora_rank=8, o_lora_rank=8, o_groups=2, vocab_size=64,
        rms_norm_eps=1e-6, stages=3, block_size=8, num_routed_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=8, shared_intermediate_size=8,
        swiglu_limit=10.0, routed_scaling_factor=1.5, sliding_window=4, sparse_topk=4,
        window_layers=3, compress_rope_theta=10000.0, rope_original_seq_len=64,
        rope_factor=1.0, rope_beta_fast=32.0, rope_beta_slow=1.0,
        max_position_embeddings=128, aux_layers=4, aux_rank=4, ctx_rank=4,
        spine_dim=8, spine_heads=2, spine_translator_rank=8, spine_top_m=2,
        spine_core_k=16, tail_intermediate_size=8, pass1_topk_cand=8, noise_token=63,
    )


def _tiny_model():
    g = _tiny_geometry()
    weights = DSpine2Weights.random(g, seed=1)
    torch.manual_seed(2)
    embed = torch.randn(g.vocab_size, g.hidden_size) * 0.02
    lm_head = torch.randn(g.vocab_size, g.hidden_size) * 0.02
    return g, DSpine2DraftModel(weights, full_embed_weight=embed, full_lm_head_weight=lm_head)


def test_dspine2_standalone_forward_and_masking():
    g, model = _tiny_model()
    bs = 2
    anchor = torch.tensor([1, 2])
    positions = torch.arange(8).unsqueeze(0).expand(bs, -1) + 10
    anchor_prev = torch.randn(bs, g.hidden_size) * 0.02
    window = torch.randn(g.stages, bs, g.sliding_window, g.head_dim) * 0.02
    glob = torch.randn(bs, g.sparse_topk, g.head_dim) * 0.02
    kwargs = dict(anchor_ids=anchor, positions=positions, anchor_prev_hidden=anchor_prev,
                  window_kv=window, global_kv=glob)
    out = model.forward(**kwargs)
    assert out.draft_tokens.shape == (bs, 8)
    assert out.verify_ids.shape == (bs, 9)
    assert torch.equal(out.verify_ids[:, 0], anchor)
    assert torch.equal(out.verify_ids[:, 1:], out.draft_tokens)
    assert out.topk_ids.shape == (bs, 8, 8)
    assert out.topk_logits.shape == (bs, 8, 8)
    assert out.streams.shape == (bs, 8, 4, g.hidden_size)
    again = model.forward(**kwargs)
    assert torch.equal(out.draft_tokens, again.draft_tokens)
    assert torch.allclose(out.h_base, again.h_base)
    # Visibility masks must actually gate the shared target KV context.
    mask_window = torch.zeros(window.shape[:3], dtype=torch.bool)
    mask_glob = torch.zeros(glob.shape[:2], dtype=torch.bool)
    hidden_same = model.forward(**kwargs)
    masked = model.forward(**kwargs, window_visible=mask_window, global_visible=mask_glob)
    assert not torch.allclose(hidden_same.h_base, masked.h_base)
    assert torch.isfinite(masked.topk_logits).all()
    # Auxiliary hidden fusion and own-SWA projection are wired to real weights.
    aux = torch.randn(bs, 4, g.hidden_size) * 0.02
    fused = model.fuse_aux_hidden(anchor_prev, aux)
    assert fused.shape == anchor_prev.shape and not torch.allclose(fused, anchor_prev)
    projected = model.project_hybrid_swa(anchor_prev, torch.arange(bs))
    assert projected.shape == (g.stages, bs, g.head_dim)


def test_dspine2_geometry_hop_stages_and_text_derivation():
    g = replace(_tiny_geometry(), stages=2, window_layers=2, qsp_num_hops=1,
                qsp_hop_stages=(1,))
    weights = DSpine2Weights.random(g, seed=5)
    torch.manual_seed(6)
    model = DSpine2DraftModel(
        weights,
        full_embed_weight=torch.randn(g.vocab_size, g.hidden_size) * 0.02,
        full_lm_head_weight=torch.randn(g.vocab_size, g.hidden_size) * 0.02,
    )
    bs = 1
    out = model.forward(
        anchor_ids=torch.tensor([4]), positions=torch.arange(8).unsqueeze(0),
        anchor_prev_hidden=torch.randn(bs, g.hidden_size) * 0.02,
        window_kv=torch.randn(g.stages, bs, g.sliding_window, g.head_dim) * 0.02,
        global_kv=torch.randn(bs, g.sparse_topk, g.head_dim) * 0.02,
    )
    assert out.draft_tokens.shape == (bs, 8)
    assert len(out.spine_states) == 1
    text = _target_text()
    text.update(hc_mult=3, hc_eps=2e-6, hc_sinkhorn_iters=7,
                dspark_n_routed_experts=6, dspark_num_experts_per_tok=2)
    derived = DSpine2Geometry.from_target_text(text, DSpine2Config())
    assert derived.hc_mult == 3 and derived.hc_eps == 2e-6
    assert derived.hc_sinkhorn_iters == 7
    assert derived.num_routed_experts == 6 and derived.num_experts_per_tok == 2
    assert derived.qsp_hop_stages == (1, 2)


def test_dspine2_spine_and_tail_reference_invariants():
    g, model = _tiny_model()
    bs = 2
    h_pre = torch.randn(bs, 8, g.hidden_size) * 0.02
    anchor = torch.tensor([3, 4])
    h_post0, u0 = model.forward_hop_reference(h_pre, anchor, 0)
    assert torch.equal(h_post0[:, 0], h_pre[:, 0])
    assert u0.shape == (bs, 8, g.spine_dim)
    with pytest.raises(ValueError, match="hop 1 requires u_prev"):
        model.forward_hop_reference(h_pre, anchor, 1)
    h_post1, u1 = model.forward_hop_reference(h_pre, anchor, 1, u_prev=u0)
    assert torch.equal(h_post1[:, 0], h_pre[:, 0])
    assert u1.shape == u0.shape and not torch.allclose(u1, u0)

    h_base = torch.randn(bs, 8, g.hidden_size) * 0.02
    prev_tokens = torch.randint(0, g.vocab_size, (bs, 7))
    corrected = model.forward_tail_parallel_reference(h_base, prev_tokens)
    assert torch.equal(corrected[:, 0], h_base[:, 0])
    assert corrected.shape == h_base.shape
    rms_base = h_base[:, 1:].float().square().mean(-1).sqrt()
    rms_corr = corrected[:, 1:].float().square().mean(-1).sqrt()
    assert torch.allclose(rms_base, rms_corr, atol=2e-6)

    # Tail walk output shape and verify sequence ordering.
    p1 = torch.randint(0, g.vocab_size, (bs, 7, 8))
    s0 = torch.randint(0, g.vocab_size, (bs, 8))
    s0_vals = torch.arange(8, dtype=torch.float32).expand(bs, -1)
    tokens, scores = model.walk_tail_reference(h_base, p1, s0, s0_vals)
    assert tokens.shape == (bs, 8) and scores.shape == (bs, 8, 8)
    assert torch.equal(tokens[:, 0], s0[:, 0])
    assert torch.allclose(scores[:, 0], s0_vals)
