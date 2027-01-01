# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DSpark MLA speculative draft configuration for inclusionAI/Ling-3.3-flash-dspark."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .config import (
    DENSE_INTERMEDIATE_SIZE,
    HIDDEN_SIZE,
    MOE_INTERMEDIATE_SIZE,
    NUM_ATTENTION_HEADS,
    NUM_LAYERS,
    RMS_NORM_EPS,
    ROPE_THETA,
    ROUTED_SCALING_FACTOR,
    SHARED_EXPERT_INTERMEDIATE_SIZE,
    VOCAB_SIZE,
)

DSPARK_REPOSITORY = "inclusionAI/Ling-3.3-flash-dspark"
DSPARK_REVISION = "75169994ab632375fed7c84011b090390ab04abc"
DSPARK_MASK_TOKEN_ID = 156_894


@dataclass(frozen=True)
class Ling33DSparkConfig:
    """Validated DSpark MLA drafter configuration parsed from ``inclusionAI/Ling-3.3-flash-dspark/config.json``."""

    num_hidden_layers: int = 3
    hidden_size: int = HIDDEN_SIZE
    vocab_size: int = VOCAB_SIZE
    num_attention_heads: int = NUM_ATTENTION_HEADS
    num_key_value_heads: int = NUM_ATTENTION_HEADS
    q_lora_rank: int = 1_536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    num_experts: int = 128
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = MOE_INTERMEDIATE_SIZE
    shared_expert_intermediate_size: int = SHARED_EXPERT_INTERMEDIATE_SIZE
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR
    n_group: int = 8
    topk_group: int = 4
    tap_layers: tuple[int, ...] = (55, 63, 71)
    block_size: int = 5
    num_draft_tokens: int = 5
    mask_token_id: int = DSPARK_MASK_TOKEN_ID
    markov_rank: int = 256
    markov_head_type: str = "vanilla"
    has_confidence_head: bool = True
    confidence_head_with_markov: bool = True
    confidence_head_pre_norm: bool = True
    swa_window_size: int = 2_048
    rope_theta: float = ROPE_THETA
    rms_norm_eps: float = RMS_NORM_EPS

    @property
    def layers(self) -> int:
        return self.num_hidden_layers

    @property
    def heads(self) -> int:
        return self.num_attention_heads

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def auxiliary_layers(self) -> tuple[int, ...]:
        return self.tap_layers

    @property
    def window(self) -> int:
        return self.swa_window_size

    @property
    def noise_token(self) -> int:
        return self.mask_token_id

    @property
    def experts(self) -> int:
        return self.num_experts

    @property
    def top_k(self) -> int:
        return self.num_experts_per_tok

    @classmethod
    def from_checkpoint(cls, draft_path: str | Path) -> Ling33DSparkConfig:
        root = Path(draft_path)
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            cfg_path = root / "dspark_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"DSpark checkpoint missing config.json: {root}")
        raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        dc = raw.get("dspark_config", raw)
        tc = raw.get("text_config", raw)

        arch = dc.get("architectures")
        if arch is not None and arch != ["LingV3ForCausalLMDSparkMLA"]:
            raise ValueError(f"unsupported Ling-3.3 DSpark architecture: {arch!r}")
        if dc.get("attention_type", "mla") != "mla":
            raise ValueError(f"Ling-3.3 DSpark requires attention_type='mla', got {dc.get('attention_type')!r}")
        taps = tuple(int(x) for x in dc.get("target_layer_ids", dc.get("tap_layers", (55, 63, 71))))
        if len(taps) != 3 or any(not 0 <= t < NUM_LAYERS for t in taps):
            raise ValueError(f"invalid Ling-3.3 DSpark target_layer_ids: {taps!r}")

        return cls(
            num_hidden_layers=int(dc.get("num_hidden_layers", 3)),
            hidden_size=int(tc.get("hidden_size", HIDDEN_SIZE)),
            vocab_size=int(tc.get("vocab_size", VOCAB_SIZE)),
            num_attention_heads=int(dc.get("num_attention_heads", NUM_ATTENTION_HEADS)),
            num_key_value_heads=int(dc.get("num_key_value_heads", NUM_ATTENTION_HEADS)),
            q_lora_rank=int(dc.get("q_lora_rank", 1_536)),
            kv_lora_rank=int(dc.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(dc.get("qk_nope_head_dim", 128)),
            qk_rope_head_dim=int(dc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(dc.get("v_head_dim", 128)),
            num_experts=int(dc.get("num_experts", 128)),
            num_experts_per_tok=int(dc.get("num_experts_per_tok", 4)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", MOE_INTERMEDIATE_SIZE)),
            shared_expert_intermediate_size=int(
                tc.get("moe_shared_expert_intermediate_size", SHARED_EXPERT_INTERMEDIATE_SIZE)
            ),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", ROUTED_SCALING_FACTOR)),
            n_group=int(tc.get("n_group", 8)),
            topk_group=int(tc.get("topk_group", 4)),
            tap_layers=taps,
            block_size=int(dc.get("block_size", 5)),
            num_draft_tokens=int(dc.get("num_draft_tokens", dc.get("block_size", 5))),
            mask_token_id=int(dc.get("mask_token_id", DSPARK_MASK_TOKEN_ID)),
            markov_rank=int(dc.get("markov_rank", 256)),
            markov_head_type=str(dc.get("markov_head_type", "vanilla")),
            has_confidence_head=bool(dc.get("has_confidence_head", True)),
            confidence_head_with_markov=bool(dc.get("confidence_head_with_markov", True)),
            confidence_head_pre_norm=bool(dc.get("confidence_head_pre_norm", True)),
            swa_window_size=int(dc.get("swa_window_size", 2_048)),
            rope_theta=float(tc.get("rope_theta", ROPE_THETA)),
            rms_norm_eps=float(tc.get("rms_norm_eps", RMS_NORM_EPS)),
        )


__all__ = ["DSPARK_MASK_TOKEN_ID", "DSPARK_REPOSITORY", "DSPARK_REVISION", "Ling33DSparkConfig"]
