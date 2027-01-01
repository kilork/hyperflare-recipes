# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph contract, paged CSA+indexer storage, and frontend syntax for Ling-3.3-flash."""

from __future__ import annotations

import math

import torch

from hyperflare_recipes.components.steering import bind_steering_contract
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    IMAGE_TOKEN_ID,
    INDEX_COMPRESS_RATIO,
    VIDEO_END_TOKEN_ID,
    VIDEO_START_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_TOKEN_ID,
    VISION_START_TOKEN_ID,
    VOCAB_SIZE,
)
from .dcp import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_COMPRESSED_BLOCKS, PAGE_RECORDS

VOCABULARY = VOCAB_SIZE
INPUT_VOCABULARY = VOCAB_SIZE

VISION = dict(
    features_per_request=8192,
    max_images=16,
    patches_per_feature=4,
    patch_capacities=[256, 1024, 4096, 16384],
)


def frontend(*, vision: bool = True) -> dict:
    """Native Helios frontend contract for Ling-3.3-flash (GLM XML tool calls, <think>, Qwen-ViT image+video)."""
    rejected = () if vision else (
        IMAGE_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VISION_START_TOKEN_ID,
        VISION_END_TOKEN_ID,
        VIDEO_START_TOKEN_ID,
        VIDEO_END_TOKEN_ID,
    )
    vision_kwargs = (
        dict(
            image_preparation=p.QWEN_IMAGE_PREPARATION,
            image_layout=p.QWEN_IMAGE_LAYOUT,
            position_dimensions=3,
            image_tokens=dict(
                feature_token=IMAGE_TOKEN_ID,
                video_feature_token=VIDEO_TOKEN_ID,
                span=dict(
                    start_token=VISION_START_TOKEN_ID,
                    end_token=VISION_END_TOKEN_ID,
                    max_tokens=VISION["features_per_request"],
                ),
            ),
        )
        if vision
        else {}
    )
    result = c.frontend(
        tools=p.GLM_ARGUMENT_TAGS,
        assistant_marker="<role>ASSISTANT</role>",
        message_end_markers=["<|role_end|>"],
        rejected_tokens=rejected,
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<role>SYSTEM</role>",
            required_end="<|role_end|>",
        ),
        **vision_kwargs,
    )
    result["reasoning"] = dict(
        kind=p.THINK_TAGS,
        open="<think>",
        close="</think>",
        wrapping_newlines=0,
        terminal_markers=[],
    )
    return result


def checkpoint_encoding(name: str, dtype, shape):
    """Lossless KV codec encoding for Ling-3.3 paged latent and 4x-compressed indexer fields."""
    if str(dtype) == "torch.uint8":
        dims = tuple(shape)
        if (
            name.endswith(".latent")
            and len(dims) >= 2
            and dims[-1] == LATENT_RECORD_BYTES
            and dims[-2] > 0
            and dims[-2] % PAGE_RECORDS == 0
        ):
            latent_656 = getattr(c.CodecEncoding, "LATENT_656", None)
            nbytes = math.prod(dims)
            if latent_656 is not None and nbytes > 0 and nbytes % latent_656.block_bytes == 0:
                return latent_656
            return c.CodecEncoding.BYTES
        if (
            name.endswith(".indexer")
            and len(dims) >= 2
            and dims[-2:] == (PAGE_COMPRESSED_BLOCKS, INDEX_RECORD_BYTES)
        ):
            nbytes = math.prod(dims)
            if nbytes > 0 and nbytes % c.CodecEncoding.INDEX_132.block_bytes == 0:
                return c.CodecEncoding.INDEX_132
    return c.default_field_encoding(name, dtype, shape)


def csa_history_regions(
    buffers: dict[str, torch.Tensor],
    csa_layers: tuple[int, ...],
    latent_caches: dict[int, torch.Tensor],
    index_caches: dict[int, torch.Tensor],
    *,
    page_tokens: int,
    dcp_world: int = 4,
) -> list[dict]:
    """Register the 9 CSA layers' paged latent ``(64, 656)`` and 4x-compressed indexer ``(16, 132)`` planes."""
    page_unit = PAGE_RECORDS * int(dcp_world)
    if page_tokens <= 0 or page_tokens % page_unit != 0:
        raise ValueError(f"Ling-3.3 page_tokens must be a positive multiple of {page_unit}, got {page_tokens}")
    replicated = dcp_world == 1
    regions: list[dict] = []
    for layer_idx in csa_layers:
        lat = latent_caches[layer_idx]
        idx = index_caches[layer_idx]
        regions.append(
            c.history_region(
                buffers,
                f"layer{layer_idx}.latent",
                lat,
                p.PAGED_LATENT,
                tokens_per_record=1,
                replicated=replicated,
            )
        )
        regions.append(
            c.history_region(
                buffers,
                f"layer{layer_idx}.indexer",
                idx,
                p.PAGED_LATENT,
                tokens_per_record=INDEX_COMPRESS_RATIO,
                replicated=replicated,
            )
        )
    return regions


def prepare(
    signatures,
    buffers,
    pool,
    *,
    image_slots: int = 16,
    vocabulary: int = VOCABULARY,
    page_tokens: int = PAGE_RECORDS * 4,
    draft_lag: int | None = None,
    vision: bool = True,
    replicated: bool = False,
    steering: bool = False,
) -> dict:
    """Build the complete Helios runtime model contract for Ling-3.3-flash."""
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    if any(s.kind == "vision" for s in signatures.values()):
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    core_parameters = bind_steering_contract(inputs, enabled=steering)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(
            buffers,
            f"cache.{name}",
            tensor,
            p.PAGED_LATENT,
            tokens_per_record=INDEX_COMPRESS_RATIO if name.endswith(".indexer") else 1,
            replicated=replicated,
        )
        for name, tensor in pool.pages.items()
    ]
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=page_tokens,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=cursor),
        vision={**VISION, "feature_slots": image_slots} if vision else None,
        frontend=frontend(vision=vision),
        core_parameters=core_parameters,
    )


__all__ = [
    "INPUT_VOCABULARY",
    "VISION",
    "VOCABULARY",
    "bind_steering_contract",
    "checkpoint_encoding",
    "csa_history_regions",
    "frontend",
    "prepare",
]
