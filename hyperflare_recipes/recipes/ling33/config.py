# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parsed model configuration and architecture constants for inclusionAI/Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

# Ling-3.3-flash canonical text & vision constants.
VOCAB_SIZE = 157_184
HIDDEN_SIZE = 4_096
NUM_LAYERS = 72
FIRST_K_DENSE_REPLACE = 4
DENSE_INTERMEDIATE_SIZE = 10_240
MOE_INTERMEDIATE_SIZE = 1_280
SHARED_EXPERT_INTERMEDIATE_SIZE = 1_280
NUM_EXPERTS = 512
NUM_EXPERTS_PER_TOK = 8
NUM_SHARED_EXPERTS = 1
N_GROUP = 8
TOPK_GROUP = 4
ROUTED_SCALING_FACTOR = 2.5

NUM_ATTENTION_HEADS = 64
KDA_HEAD_DIM = 128
KDA_SHORT_CONV_KERNEL = 4
KDA_LOWER_BOUND = -5.0

Q_LORA_RANK = 1_536
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM  # 192
V_HEAD_DIM = 128

INDEX_N_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2_048
INDEX_COMPRESS_RATIO = 4
INDEX_TOPK_BLOCKS = INDEX_TOPK // INDEX_COMPRESS_RATIO  # 512
INDEX_K_NORM_EPS = 1e-6

RMS_NORM_EPS = 1e-6
ROPE_THETA = 20_000_000.0
MROPE_SECTION = (8, 12, 12)
MAX_POSITION_EMBEDDINGS = 1_048_576

# Special tokens (from config.json & generation_config.json).
BOS_TOKEN_ID = 156_891
PAD_TOKEN_ID = 156_892
EOS_TOKEN_IDS = (156_892, 156_895)
IMAGE_TOKEN_ID = 157_157
VIDEO_TOKEN_ID = 156_909
VISION_START_TOKEN_ID = 157_158
VISION_END_TOKEN_ID = 157_159
VIDEO_START_TOKEN_ID = 157_160
VIDEO_END_TOKEN_ID = 157_161

# Vision tower (qwen3_moe_vit + 2-layer GELU linear_proj).
VISION_DEPTH = 27
VISION_HIDDEN_SIZE = 1_152
VISION_INTERMEDIATE_SIZE = 4_304
VISION_NUM_HEADS = 16
VISION_PATCH_SIZE = 16
VISION_SPATIAL_MERGE_SIZE = 2
VISION_TEMPORAL_PATCH_SIZE = 2
VISION_NUM_POS_EMBEDDINGS = 2_304  # 48 x 48
VISION_OUT_HIDDEN_SIZE = 4_608
VISION_MIN_PIXELS = 4_096
VISION_MAX_PIXELS = 4_194_304
VISION_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
VISION_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class Ling33VisionConfig:
    depth: int = VISION_DEPTH
    hidden_size: int = VISION_HIDDEN_SIZE
    intermediate_size: int = VISION_INTERMEDIATE_SIZE
    num_heads: int = VISION_NUM_HEADS
    in_channels: int = 3
    patch_size: int = VISION_PATCH_SIZE
    spatial_merge_size: int = VISION_SPATIAL_MERGE_SIZE
    temporal_patch_size: int = VISION_TEMPORAL_PATCH_SIZE
    num_position_embeddings: int = VISION_NUM_POS_EMBEDDINGS
    out_hidden_size: int = VISION_OUT_HIDDEN_SIZE
    disable_merger_proj: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def position_side(self) -> int:
        side = int(round(self.num_position_embeddings ** 0.5))
        if side * side != self.num_position_embeddings:
            raise ValueError(f"num_position_embeddings must be a square, got {self.num_position_embeddings}")
        return side

    @property
    def merger_dim(self) -> int:
        return self.hidden_size * (self.spatial_merge_size ** 2)


@dataclass(frozen=True)
class Ling33Config:
    """Validated text + vision configuration for inclusionAI/Ling-3.3-flash."""

    hidden_size: int = HIDDEN_SIZE
    vocab_size: int = VOCAB_SIZE
    num_hidden_layers: int = NUM_LAYERS
    first_k_dense_replace: int = FIRST_K_DENSE_REPLACE
    intermediate_size: int = DENSE_INTERMEDIATE_SIZE
    moe_intermediate_size: int = MOE_INTERMEDIATE_SIZE
    moe_shared_expert_intermediate_size: int = SHARED_EXPERT_INTERMEDIATE_SIZE
    num_experts: int = NUM_EXPERTS
    num_experts_per_tok: int = NUM_EXPERTS_PER_TOK
    num_shared_experts: int = NUM_SHARED_EXPERTS
    n_group: int = N_GROUP
    topk_group: int = TOPK_GROUP
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR
    norm_topk_prob: bool = True

    num_attention_heads: int = NUM_ATTENTION_HEADS
    head_dim: int = KDA_HEAD_DIM
    short_conv_kernel_size: int = KDA_SHORT_CONV_KERNEL
    no_kda_lora: bool = True
    kda_safe_gate: bool = True
    kda_lower_bound: float = KDA_LOWER_BOUND
    gated_attention_proj_granularity_type: str = "head_wise"

    q_lora_rank: int = Q_LORA_RANK
    kv_lora_rank: int = KV_LORA_RANK
    qk_nope_head_dim: int = QK_NOPE_HEAD_DIM
    qk_rope_head_dim: int = QK_ROPE_HEAD_DIM
    v_head_dim: int = V_HEAD_DIM

    index_n_heads: int = INDEX_N_HEADS
    index_head_dim: int = INDEX_HEAD_DIM
    index_topk: int = INDEX_TOPK
    index_compress_ratio: int = INDEX_COMPRESS_RATIO
    index_weighted_pooling: bool = True
    index_k_norm_type: str = "LayerNorm"
    index_k_norm_eps: float = INDEX_K_NORM_EPS
    indexer_rope_interleave: bool = True

    rms_norm_eps: float = RMS_NORM_EPS
    rope_theta: float = ROPE_THETA
    rope_interleave: bool = True
    mrope_section: tuple[int, int, int] = MROPE_SECTION
    max_position_embeddings: int = MAX_POSITION_EMBEDDINGS

    layer_types: tuple[str, ...] = tuple(
        "csa" if (i % 8 == 7) else "kda" for i in range(NUM_LAYERS)
    )
    expert_swiglu_limits: tuple[float | None, ...] = tuple(
        10.0 if i >= 64 else None for i in range(NUM_LAYERS)
    )
    shared_expert_swiglu_limits: tuple[float | None, ...] = tuple(
        10.0 if i >= 64 else None for i in range(NUM_LAYERS)
    )

    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID
    video_start_token_id: int = VIDEO_START_TOKEN_ID
    video_end_token_id: int = VIDEO_END_TOKEN_ID
    eos_token_ids: tuple[int, ...] = EOS_TOKEN_IDS

    vision: Ling33VisionConfig = Ling33VisionConfig()
    fp8_block_size: int | None = 128
    routed_experts_mxfp4: bool = False
    routed_experts_group_size: int | None = None
    draft: Any = None

    @property
    def vocabulary(self) -> int:
        return self.vocab_size

    @property
    def text(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "rms_norm_eps": self.rms_norm_eps,
        }

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kda_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == "kda")

    @property
    def csa_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == "csa")

    @property
    def index_topk_blocks(self) -> int:
        if self.index_topk % self.index_compress_ratio != 0:
            raise ValueError(
                f"index_topk ({self.index_topk}) must be divisible by index_compress_ratio ({self.index_compress_ratio})"
            )
        return self.index_topk // self.index_compress_ratio

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.first_k_dense_replace

    def is_csa_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "csa"

    def is_kda_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "kda"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Ling33Config:
        if raw.get("model_type") != "bailing_moe_v3_vl":
            raise ValueError(f"expected model_type='bailing_moe_v3_vl', got {raw.get('model_type')!r}")
        text = raw["text_config"]
        vis_raw = raw.get("vision_config", {})
        qcfg = raw.get("quantization_config") or {}

        layer_group = text["layer_group_size"]
        num_layers = int(text["num_hidden_layers"])
        if len(layer_group) != num_layers:
            raise ValueError(f"layer_group_size length {len(layer_group)} != num_hidden_layers {num_layers}")
        # In BailingMoeV3Config, 1 = linear_attention (KDA), 0 = attention (CSA).
        layer_types = tuple("kda" if int(v) == 1 else "csa" for v in layer_group)

        def _parse_limits(key: str) -> tuple[float | None, ...]:
            vals = text.get(key)
            if not vals:
                return tuple(None for _ in range(num_layers))
            if len(vals) != num_layers:
                raise ValueError(f"{key} length {len(vals)} != num_hidden_layers {num_layers}")
            return tuple(float(v) if v and float(v) > 0.0 else None for v in vals)

        fp8_block = None
        if qcfg.get("quant_method") == "fp8":
            wb = qcfg.get("weight_block_size")
            if isinstance(wb, (list, tuple)) and len(wb) == 2 and wb[0] == wb[1]:
                fp8_block = int(wb[0])
        routed_mxfp4 = qcfg.get("routed_experts_quant_method") == "mxfp4"
        routed_group = None
        if routed_mxfp4:
            routed_group = int(qcfg.get("routed_experts_group_size", 32))
            if routed_group != 32:
                raise ValueError(f"Ling-3.3 routed MXFP4 requires group size 32, got {routed_group}")
            if qcfg.get("routed_experts_weight_dtype") not in (None, "e2m1"):
                raise ValueError(f"unsupported routed expert dtype {qcfg.get('routed_experts_weight_dtype')!r}")
            if qcfg.get("routed_experts_scale_dtype") not in (None, "e8m0"):
                raise ValueError(f"unsupported routed expert scale dtype {qcfg.get('routed_experts_scale_dtype')!r}")

        mrope = tuple(int(x) for x in text.get("mrope_section", MROPE_SECTION))
        if len(mrope) != 3:
            raise ValueError(f"expected 3-element mrope_section, got {mrope!r}")

        vision = Ling33VisionConfig(
            depth=int(vis_raw.get("depth", VISION_DEPTH)),
            hidden_size=int(vis_raw.get("hidden_size", VISION_HIDDEN_SIZE)),
            intermediate_size=int(vis_raw.get("intermediate_size", VISION_INTERMEDIATE_SIZE)),
            num_heads=int(vis_raw.get("num_heads", VISION_NUM_HEADS)),
            in_channels=int(vis_raw.get("in_channels", 3)),
            patch_size=int(vis_raw.get("patch_size", VISION_PATCH_SIZE)),
            spatial_merge_size=int(vis_raw.get("spatial_merge_size", VISION_SPATIAL_MERGE_SIZE)),
            temporal_patch_size=int(vis_raw.get("temporal_patch_size", VISION_TEMPORAL_PATCH_SIZE)),
            num_position_embeddings=int(vis_raw.get("num_position_embeddings", VISION_NUM_POS_EMBEDDINGS)),
            out_hidden_size=int(vis_raw.get("out_hidden_size", VISION_OUT_HIDDEN_SIZE)),
            disable_merger_proj=bool(vis_raw.get("disable_merger_proj", True)),
        )

        return cls(
            hidden_size=int(text["hidden_size"]),
            vocab_size=int(text["vocab_size"]),
            num_hidden_layers=num_layers,
            first_k_dense_replace=int(text["first_k_dense_replace"]),
            intermediate_size=int(text["intermediate_size"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            moe_shared_expert_intermediate_size=int(text["moe_shared_expert_intermediate_size"]),
            num_experts=int(text["num_experts"]),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            num_shared_experts=int(text.get("num_shared_experts", 1)),
            n_group=int(text.get("n_group", 8)),
            topk_group=int(text.get("topk_group", 4)),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 2.5)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            num_attention_heads=int(text["num_attention_heads"]),
            head_dim=int(text["head_dim"]),
            short_conv_kernel_size=int(text.get("short_conv_kernel_size", 4)),
            no_kda_lora=bool(text.get("no_kda_lora", True)),
            kda_safe_gate=bool(text.get("kda_safe_gate", True)),
            kda_lower_bound=float(text.get("kda_lower_bound", -5.0)),
            gated_attention_proj_granularity_type=str(
                text.get("gated_attention_proj_granularity_type", "head_wise")
            ),
            q_lora_rank=int(text["q_lora_rank"]),
            kv_lora_rank=int(text["kv_lora_rank"]),
            qk_nope_head_dim=int(text["qk_nope_head_dim"]),
            qk_rope_head_dim=int(text["qk_rope_head_dim"]),
            v_head_dim=int(text["v_head_dim"]),
            index_n_heads=int(text["index_n_heads"]),
            index_head_dim=int(text["index_head_dim"]),
            index_topk=int(text["index_topk"]),
            index_compress_ratio=int(text["index_compress_ratio"]),
            index_weighted_pooling=bool(text.get("index_weighted_pooling", True)),
            index_k_norm_type=str(text.get("index_k_norm_type", "LayerNorm")),
            index_k_norm_eps=float(text.get("index_k_norm_eps", 1e-6)),
            indexer_rope_interleave=bool(text.get("indexer_rope_interleave", True)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            rope_theta=float(text.get("rope_theta", ROPE_THETA)),
            rope_interleave=bool(text.get("rope_interleave", True)),
            mrope_section=mrope,
            max_position_embeddings=int(text.get("max_position_embeddings", MAX_POSITION_EMBEDDINGS)),
            layer_types=layer_types,
            expert_swiglu_limits=_parse_limits("expert_swiglu_limit_list"),
            shared_expert_swiglu_limits=_parse_limits("share_expert_swiglu_limit_list"),
            image_token_id=int(raw.get("image_token_id", IMAGE_TOKEN_ID)),
            video_token_id=int(raw.get("video_token_id", VIDEO_TOKEN_ID)),
            vision_start_token_id=int(raw.get("vision_start_token_id", VISION_START_TOKEN_ID)),
            vision_end_token_id=int(raw.get("vision_end_token_id", VISION_END_TOKEN_ID)),
            video_start_token_id=int(raw.get("video_start_token_id", VIDEO_START_TOKEN_ID)),
            video_end_token_id=int(raw.get("video_end_token_id", VIDEO_END_TOKEN_ID)),
            vision=vision,
            fp8_block_size=fp8_block,
            routed_experts_mxfp4=routed_mxfp4,
            routed_experts_group_size=routed_group,
        )

    @classmethod
    def from_checkpoint(cls, snapshot: str | Path) -> Ling33Config:
        raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def load(cls, snapshot: str | Path) -> Ling33Config:
        return cls.from_checkpoint(snapshot)
