# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint declaration, CLI parameters, RankCosts, and serving defaults for inclusionAI/Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SpeculativeMethod
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)

from hyperflare_recipes.parameters import (
    ContextParallelParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
)

from .config import (
    HIDDEN_SIZE,
    MAX_POSITION_EMBEDDINGS,
)
from .dcp import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_COMPRESSED_BLOCKS, PAGE_RECORDS
from .frontend import SAMPLING_DEFAULTS
from .weights import estimate_rank_weight_bytes

# Exact stored footprint on disk (53 safetensors shards, MIT license).
_STORED_BYTES = 309_829_402_720
_DSPARK_WEIGHT_BYTES = 12_857_353_806
_CSAS = 9
_KDAS = 63

# Per-rank KV page bytes (9 CSA layers x (64 x 656 B latent + 16 x 132 B 4x-compressed indexer)).
_PAGE_BYTES = _CSAS * (PAGE_RECORDS * LATENT_RECORD_BYTES + PAGE_COMPRESSED_BLOCKS * INDEX_RECORD_BYTES)  # 396,864 B

# Vision upload buffer (16,384 patches x 1536 f32) + per-slot BF16 feature arena (8,192 x 4096 x 2 B = 64 MiB).
_VISION_INPUT_BYTES = 16_384 * 1_536 * 4 + 16_384 * 4 * 12 + 16_384 * 2 * 8 + 64
_VISION_SLOT_BYTES = 8_192 * HIDDEN_SIZE * 2
_BASE_GRAPH_BYTES = 6_656 << 20  # 6.5 GiB CUDA graphs + workspace + collectives headroom


def _state_row_bytes(world_size: int, speculative_tokens: int = 0) -> int:
    """Exact continuation state row bytes per rank (63 KDA states + 9 CSA pending buffers + optional 3L DSpark ring + partial pages)."""
    local_heads = 64 // world_size
    conv_hist = 3 + speculative_tokens
    kda_row = _KDAS * (3 * local_heads * 128 * conv_hist * 2 + local_heads * 128 * 128 * 4)
    csa_pending = _CSAS * (2 * 3 * 128 * 2 + 2 * 64 * 2)
    draft_ring = (3 * 2048 * 576 * 2) if speculative_tokens > 0 else 0
    return kda_row + csa_pending + draft_ring + _PAGE_BYTES + HIDDEN_SIZE * 2 + 8


def _costs(world_size: int, *, speculative_tokens: int = 0, dcp_world: int = 1) -> RankCosts:
    return RankCosts(
        _state_row_bytes(world_size, speculative_tokens=speculative_tokens),
        _PAGE_BYTES,
        _BASE_GRAPH_BYTES,
        page_tokens=PAGE_RECORDS * dcp_world,
        vision_bytes=_VISION_INPUT_BYTES,
        vision_slot_bytes=_VISION_SLOT_BYTES,
    )


@dataclass(frozen=True)
class Ling33Parameters(RecipeParameters):
    """Preparation parameters for Ling-3.3-flash (TP=8, DCP=4, DSpark, Vision, WARMIND DUO)."""

    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(default_scope="all")
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: ContextParallelParameters = ContextParallelParameters(size=1)
    host_embedding: bool = param(
        True,
        flag="--host-embedding",
        group="memory options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="host-mapped embeddings",
        help="keep word_embeddings in mapped host memory to expand GPU KV cache",
        status_label=lambda v: "host-embedding" if v else None,
    )
    expert_parallel_size: int = param(
        4,
        flag="--expert-parallel-size",
        group="parallelism options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="EP4xTP2 MoE (I=640)",
        help="routed MoE expert-parallel factor (1=TP8 I=160, 4=EP4xTP2 I=640, 8=EP8 I=1280)",
        status_label=lambda v: f"ep{v}-moe" if int(v) > 1 else "tp8-moe",
    )
    dma_wire_mode: str = param(
        "i8_ring",
        flag="--dma-wire-mode",
        group="parallelism options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="i8_ring",
        help="prefill PCIe DMA all-reduce wire mode (i8_ring, i8_a2a, island_bf16, i8_island, or off)",
    )
    kv_cache_dtype: str = param(
        "fp8",
        flag="--kv-cache-dtype",
        group="memory options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="fp8",
        help="CSA latent + indexer KV cache dtype ('fp8' or 'bf16')",
        status_label=lambda v: f"kv={v}" if v != "fp8" else None,
    )
    lm_head_quantization: str = param(
        "bf16",
        flag="--lm-head-quantization",
        group="memory options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="bf16",
        help="LM head weight representation ('bf12' or 'bf16')",
        status_label=lambda v: f"lm_head={v}" if v != "bf16" else None,
    )
    steering_sidecar: Path | None = param(
        None,
        flag="--steering-sidecar",
        group="steering options",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="none",
        help="path to a flare-runtime-steering-v2 WARMIND DUO safetensors sidecar",
        status_label=lambda v: f"duo={Path(v).name}" if v else None,
    )
    draft_checkpoint: Path | None = param(
        None,
        flag="--draft-checkpoint",
        group="speculation options",
        scope=ParameterScope.DRAFT_WEIGHT,
        default_label="none",
        help="path to inclusionAI/Ling-3.3-flash-dspark draft checkpoint",
        status_label=lambda v: f"dspark={Path(v).name}" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.kv_cache_dtype not in ("fp8", "bf16"):
            raise UsageError(f"--kv-cache-dtype must be 'fp8' or 'bf16', got {self.kv_cache_dtype!r}")
        if self.lm_head_quantization not in ("bf16", "bf12"):
            raise UsageError(
                f"--lm-head-quantization must be 'bf16' or 'bf12', got {self.lm_head_quantization!r}"
            )
        if self.steering_sidecar is not None and not Path(self.steering_sidecar).is_file():
            raise UsageError(f"--steering-sidecar not found: {self.steering_sidecar}")
        if self.draft_checkpoint is not None and not Path(self.draft_checkpoint).is_dir():
            raise UsageError(f"--draft-checkpoint not found: {self.draft_checkpoint}")


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards=True,
    kernel_cache=None,
    progress=None,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Entry point invoked by ``ignition export`` for Ling-3.3-flash TP=8 + DCP=4 preparation."""
    from ignition.preparation.bootstrap import common_preparation_kwargs
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank

    prep_kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=(
            tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size
        ),
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        target_pages=getattr(plan, "pages", None),
        graph_reserve_bytes=int(getattr(plan, "graph_bytes", 0)),
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


_TP4_DEVICE_BYTES = estimate_rank_weight_bytes(
    4, vision=True, host_embedding=True, routed_mxfp4=True
)["total"] * 4

CHECKPOINT = Checkpoint(
    alias="ling-3.3-flash",
    repository="inclusionAI/Ling-3.3-flash-mxfp4",
    revision="c2e02f51c399ed6bca641dc784f7b7ea19f12217",
    architecture="BailingMoeV3VLForConditionalGeneration",
    stored_bytes=_STORED_BYTES,
    device_bytes=_TP4_DEVICE_BYTES,
    draft_bytes=0,
)

RECIPE = Recipe(
    name="ling33",
    served_model_name="Ling-3.3-Flash",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(CHECKPOINT,),
    context=MAX_POSITION_EMBEDDINGS,
    page_tokens=PAGE_RECORDS,
    parameters=Ling33Parameters(
        max_concurrency=64,
        max_concurrency_limit=64,
        prefill_chunk=16384,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=5, token_capacity=96),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=16,
    image_bytes=32 << 20,
    b12x_environment=MappingProxyType({
        "B12X_MLA_DECODE_PDL": "1",
        "B12X_MXFP8_TC_GEMV_PDL": "1",
    }),
    ranks=MappingProxyType({
        4: _costs(4, speculative_tokens=0, dcp_world=1),
    }),
    plain_ranks=MappingProxyType({
        4: _costs(4, speculative_tokens=0, dcp_world=1),
    }),
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(
            MappingProxyType({
                4: _costs(4, speculative_tokens=5, dcp_world=1),
            }),
            draft_bytes=_DSPARK_WEIGHT_BYTES,
            label="DSpark",
            mixed_prefill=False,
        ),
    }),
)


__all__ = ["CHECKPOINT", "Ling33Parameters", "RECIPE", "_costs", "_state_row_bytes"]
