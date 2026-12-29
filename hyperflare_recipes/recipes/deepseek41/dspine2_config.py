# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pinned DSpine2-b8 draft configuration, validation, and resource metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

DSPINE2_REPOSITORY = "tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8"
DSPINE2_REVISION = "2cb6d68d0533f9c227490f6c9a4f9cbe1023f364"
DSPINE2_DRAFT_DIRECTORY = "dspine2"
DSPINE2_ALLOW_PATTERNS = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)
DSPINE2_WEIGHT_BYTES = 8_335_528_876
DSPINE2_TENSOR_COUNT = 2_456
DSPINE2_TARGET_LAYERS = (21, 37, 38, 39)
DSPINE2_WINDOW_KV_LAYERS = (37, 38, 39)
DSPINE2_GLOBAL_KV_LAYER = 20
DSPINE2_INDEX_LAYERS = (32, 36)
DSPINE2_MULTI_INDEX = "union_l32_l36"
DSPINE2_ARCHITECTURE = "DeepseekV4DSpine2DraftModel"


@dataclass(frozen=True)
class DSpine2Config:
    """Validated DSpine2-b8 draft geometry (checkpoint ``dspine2_config``)."""

    stages: int = 3
    block_size: int = 8
    gamma: int = 8
    verify_num_draft_tokens: int = 9
    target_layers: tuple[int, ...] = DSPINE2_TARGET_LAYERS
    window_kv_layers: tuple[int, ...] = DSPINE2_WINDOW_KV_LAYERS
    global_kv_layer: int = DSPINE2_GLOBAL_KV_LAYER
    index_layers: tuple[int, ...] = DSPINE2_INDEX_LAYERS
    multi_index: str = DSPINE2_MULTI_INDEX
    sliding_window: int = 128
    sparse_topk: int = 768
    aux_fusion_rank: int = 1024
    ctx_slot_rank: int = 512
    qsp_num_hops: int = 2
    qsp_hop_stages: tuple[int, ...] = (1, 2)
    qsp_core_k: int = 8192
    qsp_top_m: int = 16
    qsp_translator_rank: int = 512
    qsp_spine_dim: int = 512
    qsp_spine_heads: int = 8
    tail_intermediate_size: int = 5120
    pass1_topk_cand: int = 1024
    noise_token: int = 128799
    fp8_expert_stages: tuple[int, ...] = ()
    hc_pre_from_prev_sublayer: bool = True

    @property
    def layers(self) -> int:
        return self.stages

    @property
    def target_kv_layers(self) -> tuple[int, ...]:
        return self.window_kv_layers

    @property
    def target_index_layers(self) -> tuple[int, ...]:
        return self.index_layers

    @property
    def index_topk(self) -> int:
        return 512

    @property
    def experts(self) -> int:
        return 128

    @property
    def top_k(self) -> int:
        return 3

    @property
    def max_block_slots(self) -> int:
        return self.block_size

    @property
    def width(self) -> int:
        """Verification width fed to the target model for one draft block."""
        return self.verify_num_draft_tokens

    @property
    def draft_weight_bytes(self) -> int:
        return DSPINE2_WEIGHT_BYTES

    def resource_estimate(self, world_size: int = 1, *, target_device_bytes: int | None = None) -> dict:
        if world_size < 1:
            raise ValueError("world_size must be positive")
        per_rank = -(-DSPINE2_WEIGHT_BYTES // world_size)
        result = {
            "draft_bytes": DSPINE2_WEIGHT_BYTES,
            "draft_rank_bytes": per_rank,
            "draft_tensor_count": DSPINE2_TENSOR_COUNT,
            "verify_width": self.verify_num_draft_tokens,
            "draft_tokens": self.block_size,
            "stages": self.stages,
            "experts_per_stage": 128,
            "top_k": 3,
            "graph_tokens_per_sequence": self.verify_num_draft_tokens,
        }
        if target_device_bytes is not None:
            result["total_device_bytes"] = int(target_device_bytes) + per_rank
        return result

    def manifest_metadata(self) -> dict:
        return {
            "repository": DSPINE2_REPOSITORY,
            "revision": DSPINE2_REVISION,
            "architecture": DSPINE2_ARCHITECTURE,
            **asdict(self),
            "target_layers": list(self.target_layers),
            "window_kv_layers": list(self.window_kv_layers),
            "index_layers": list(self.index_layers),
            "qsp_hop_stages": list(self.qsp_hop_stages),
            "fp8_expert_stages": list(self.fp8_expert_stages),
            "draft_bytes": DSPINE2_WEIGHT_BYTES,
            "tensor_count": DSPINE2_TENSOR_COUNT,
            "verify_width": self.verify_num_draft_tokens,
        }

    @classmethod
    def from_mapping(cls, raw: dict, *, text: dict | None = None) -> "DSpine2Config":
        if not isinstance(raw, dict):
            raise ValueError("DSpine2 checkpoint requires a dspine2_config mapping")
        expected = {
            "arch": "deepseek_v4_dspine2",
            "num_stages": 3,
            "block_size": 8,
            "gamma": 8,
            "verify_num_draft_tokens": 9,
            "sample_from_anchor": True,
            "target_layer_ids": list(DSPINE2_TARGET_LAYERS),
            "window_kv_layers": list(DSPINE2_WINDOW_KV_LAYERS),
            "global_kv_layer": DSPINE2_GLOBAL_KV_LAYER,
            "multi_index": DSPINE2_MULTI_INDEX,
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
        for key, value in expected.items():
            if raw.get(key) != value:
                raise ValueError(
                    f"unsupported DSpine2-b8 {key}: expected {value!r}, got {raw.get(key)!r}"
                )
        raw_pre = raw.get("hc_pre_from_prev_sublayer")
        if raw_pre is not None and raw_pre is not True:
            raise ValueError("unsupported DSpine2-b8 hc_pre_from_prev_sublayer: expected True")
        extra = set(raw) - set(expected) - {"hc_pre_from_prev_sublayer"}
        if extra:
            raise ValueError(f"unsupported DSpine2-b8 config keys: {sorted(extra)}")
        noise = None
        if text is not None:
            noise = text.get("dspark_noise_token_id", text.get("dspine_noise_token_id"))
        if noise is None:
            raise ValueError("DSpine2 checkpoint text config requires dspark_noise_token_id")
        noise = int(noise)
        if not 0 <= noise < int(text.get("vocab_size", 0)):
            raise ValueError(f"unsupported DSpine2 noise token: {noise}")
        return cls(noise_token=noise)

    @classmethod
    def load(cls, checkpoint, target_config) -> "DSpine2Config":
        path = Path(checkpoint)
        raw = json.loads((path / "config.json").read_text())
        if raw.get("architectures") != [DSPINE2_ARCHITECTURE] or "dspine2_config" not in raw:
            raise ValueError(
                "DeepSeek V4.1 DSpine2 checkpoint requires DeepseekV4DSpine2DraftModel "
                "with dspine2_config"
            )
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError("DeepSeek V4.1 DSpine2 checkpoint requires model_type deepseek_v41")
        text = raw.get("text_config") or target_config.text
        target_text = target_config.text
        if int(text.get("hidden_size", 0)) != int(target_text["hidden_size"]):
            raise ValueError("DSpine2 draft hidden size must match the target model")
        if int(text.get("vocab_size", 0)) != int(target_text["vocab_size"]):
            raise ValueError("DSpine2 draft vocabulary must match the target model")
        for key in ("num_hidden_layers", "num_attention_heads", "head_dim", "q_lora_rank",
                    "o_lora_rank", "o_groups", "qk_rope_head_dim", "compress_ratios",
                    "kv_source_layer_ids", "index_source_layer_ids"):
            if text.get(key) != target_text.get(key):
                raise ValueError(f"DSpine2 draft text_config.{key} must match the target model")
        result = cls.from_mapping(raw["dspine2_config"], text=text)
        dflash = raw.get("dflash_config")
        if not isinstance(dflash, dict):
            raise ValueError("DSpine2 checkpoint requires dflash_config")
        if (dflash.get("block_size") != result.verify_num_draft_tokens
                or tuple(dflash.get("target_layer_ids", ())) != result.target_layers
                or dflash.get("zero_draft_kv") is not True):
            raise ValueError("unsupported DSpine2 dflash_config")
        result.validate_target(target_text)
        return result

    def validate_target(self, text: dict) -> None:
        layers = int(text["num_hidden_layers"])
        ratios = text["compress_ratios"]
        if layers <= max(self.target_layers):
            raise ValueError("DSpine2 target layers outside the target model")
        if self.global_kv_layer not in text["index_source_layer_ids"]:
            raise ValueError("DSpine2 global_kv_layer must be a target index source")
        if any(layer not in text["index_source_layer_ids"] for layer in self.index_layers):
            raise ValueError("DSpine2 multi-index layers must be target index sources")
        if self.window_kv_layers != tuple(sorted(set(self.window_kv_layers))):
            raise ValueError("DSpine2 window KV layers must be ordered and unique")
        if any(layer >= layers or ratios[layer] != 1 for layer in self.window_kv_layers):
            raise ValueError("DSpine2 window KV layers require ratio-1 target layers")
        if ratios[self.global_kv_layer] != 1:
            raise ValueError("DSpine2 global KV layer requires a ratio-1 target layer")
        if self.multi_index != DSPINE2_MULTI_INDEX:
            raise ValueError("DSpine2 supports only union_l32_l36 multi-index selection")
        if self.target_layers != (self.target_layers[0], *self.window_kv_layers):
            raise ValueError("DSpine2 target layers must be the anchor layer plus window KV layers")


def load_dspine2_config(checkpoint, target_config) -> DSpine2Config:
    return DSpine2Config.load(checkpoint, target_config)
