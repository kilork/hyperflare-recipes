# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Ling-3.3-flash TP=8 + DCP=4 text, vision, and WARMIND DUO graphs for Helios serving."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import triton

from hyperflare_recipes.components.bf12_csr import BF12CSRProjection, is_bf12_csr_weight
from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
)
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.kda_speculation import KDARecords, PreparedKDAReplay
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.recurrent import _commit_convolution
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    packed_speculative_shapes,
    prefill_capacities,
    request_capacity,
)
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import (
    HIDDEN_SIZE,
    IMAGE_TOKEN_ID,
    INDEX_TOPK_BLOCKS,
    MAX_POSITION_EMBEDDINGS,
    VIDEO_TOKEN_ID,
    VOCAB_SIZE,
    Ling33Config,
)
from .contract import VISION, prepare as prepare_contract
from .dcp import Block4DCPShards, DCPContext, PAGE_RECORDS
from .decoder import WIRE_MXFP8_MAX_TOKENS
from .dspark import (
    DraftScratch,
    LING33_SPECULATION_POLICY,
    PreparedLing33Draft,
    PreparedLing33DraftContext,
)
from .frontend import SAMPLING_DEFAULTS, prepare as prepare_frontend, runtime_assets
from .indexer import triton_csa_commit_pending_verify, triton_csa_commit_pending_verify_batched
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import Ling33Parameters
from .stack import Ling33StepInputs, PreparedLing33Stack
from .vision import PreparedLing33Vision
from .weights import load_ling33_weights

PATCH_CAPACITIES = tuple(VISION["patch_capacities"])
FEATURES = int(VISION["features_per_request"])


def _default_parameters() -> Ling33Parameters:
    from ignition.parameters import PromptLogprobsParameters, VisionParameters

    return Ling33Parameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=8192,
        speculation=None,
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    return min(max_drafts, packed_tokens - 1)


def target_tuning_identity(
    config: Ling33Config,
    headers: list[str],
    world_size: int,
    *,
    dcp_world: int = 4,
    lm_head_quantization: str = "bf12",
    host_embedding: bool = True,
    expert_parallel_size: int = 1,
    dma_wire_mode: str = "i8_ring",
    replicated_dcp_heads: bool = True,
    steering_sha256: str | None = None,
    draft_tokens: int = 0,
) -> str:
    """Stable SHA-256 identity scoping kernel tuning caches and Helios core artifacts."""
    payload = {
        "contract": "ling33.graph-inputs.v3" if (expert_parallel_size > 1 or replicated_dcp_heads) else "ling33.graph-inputs.v2",
        "hidden_size": config.hidden_size,
        "num_layers": config.num_hidden_layers,
        "world_size": world_size,
        "dcp_world": dcp_world,
        "lm_head_quantization": lm_head_quantization,
        "host_embedding": host_embedding,
        "expert_parallel_size": int(expert_parallel_size),
        "replicated_dcp_heads": bool(replicated_dcp_heads),
        "dma_wire_mode": str(dma_wire_mode),
        "draft_tokens": int(draft_tokens),
        "headers": headers,
    }
    if steering_sha256 is not None:
        payload["steering_sha256"] = steering_sha256
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Rank-level preparation configuration for Ling-3.3-flash (TP=8, intra-switch DCP=4)."""

    parameters: Ling33Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = tuple(range(8))
    hosts: tuple[str, ...] | None = None
    context: int = MAX_POSITION_EMBEDDINGS
    minimum_pages: int | None = None
    target_pages: int | None = None
    graph_reserve_bytes: int = 0
    sampling_defaults: dict | None = None

    @property
    def host_embedding(self) -> bool:
        return self.parameters.host_embedding

    @property
    def expert_parallel_size(self) -> int:
        return int(self.parameters.expert_parallel_size)

    @property
    def dma_wire_mode(self) -> str:
        return self.parameters.dma_wire_mode

    @property
    def lm_head_quantization(self) -> str:
        return self.parameters.lm_head_quantization

    @property
    def steering_sidecar(self) -> Path | None:
        return self.parameters.steering_sidecar

    @property
    def draft_checkpoint(self) -> Path | None:
        return self.parameters.draft_checkpoint

    @property
    def dspark(self) -> bool:
        return (
            self.draft_checkpoint is not None
            and self.speculation is not None
            and int(self.speculation.draft_tokens) > 0
        )

    @property
    def draft_tokens(self) -> int:
        return int(self.speculation.draft_tokens) if self.dspark else 0

    @property
    def packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.dspark:
            return ()
        cap = self.speculative_token_capacity or 96
        return tuple(packed_speculative_shapes(self.max_active, self.draft_tokens + 1, cap))

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.dspark:
            return ()
        return tuple((b, 1) for b in batch_capacities(self.max_active))

    @property
    def context_parallel(self) -> bool:
        return self.parameters.context_parallel.enabled

    @property
    def context_parallel_size(self) -> int:
        if not self.context_parallel:
            return 1
        return int(self.parameters.context_parallel.effective_size(len(self.devices)))

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def vision(self) -> bool:
        return self.parameters.vision is not None and not self.parameters.vision.language_model_only

    @property
    def page_tokens(self) -> int:
        return PAGE_RECORDS * self.context_parallel_size

    @property
    def preparation_pages(self) -> int:
        return -(-self.prefill_chunk_size // self.page_tokens) + 2 * request_capacity(self.max_active)

    @property
    def tuning_state_rows(self) -> int:
        return max(3, 1 + request_capacity(self.max_active))

    @property
    def decode_tokens(self) -> int:
        return max(
            request_capacity(self.max_active),
            max((t for _, t in self.packed_speculative_shapes), default=1),
        )

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def token_capacity(self) -> int:
        return max(self.prefill_chunk_size, self.request_capacity)

    @property
    def decode_samples(self) -> int:
        return request_capacity(self.max_active)

    @property
    def verification_samples(self) -> int:
        if not self.dspark:
            return self.decode_samples
        return max(
            self.decode_samples,
            max((b * (self.draft_tokens + 1) for b, _ in self.packed_speculative_shapes), default=1),
        )

    @property
    def completion_token_capacity(self) -> int:
        return (self.draft_tokens + 1) if self.dspark else 1

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Ling33Parameters):
            raise TypeError("Ling-3.3 PreparationConfig requires Ling33Parameters")
        if (
            len(self.devices) not in (4, 8)
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("Ling-3.3 preparation requires 4 or 8 CUDA device entries")
        if self.context_parallel_size not in (1, 4):
            raise ValueError("Ling-3.3 supports DCP=4 (intra-switch) or replicated DCP=1")
        request_capacity(self.max_active)
        if not self.page_tokens <= self.context <= MAX_POSITION_EMBEDDINGS or self.context % self.page_tokens:
            raise ValueError(
                f"Ling-3.3 context must be {self.page_tokens}-aligned in [{self.page_tokens},{MAX_POSITION_EMBEDDINGS}]"
            )
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Ling-3.3 prefill chunk size must be 128-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


def _build_kda_metadata_from_batch(metadata: Metadata, *, mode: str, tokens: int):
    """Translate ``PreparedBatch`` packed ``Metadata`` into ``DeltaMetadata`` for ``PreparedLingKDA``."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    sequences = int(metadata.starts.numel())
    dev = metadata.token_ids.device
    vcols = 8 if mode == "verify" else 1
    d = DeltaMetadata.allocate(sequences, dev, verification_columns=vcols)
    active = metadata.lengths > 0
    d.query_start_loc.copy_(metadata.query_start_loc)
    d.convolution_slots.copy_(torch.where(active, metadata.state_rows, -1))
    d.fresh.copy_(metadata.starts == 0)
    d.state_indices[:, 0].copy_(metadata.state_rows)
    if mode == "prefill":
        d.initial_state_indices.copy_(torch.where(metadata.starts > 0, metadata.state_rows, 0))
        d.final_state_indices.copy_(metadata.state_rows)
        d.checkpoint_offsets.fill_(-1)
    d.num_tokens.copy_(metadata.live_counts[0:1])
    d.num_seqs.copy_(metadata.live_counts[1:2])
    return d


@torch.library.custom_op("flare::ling33_commit_convolution", mutates_args=("backing_bf16",))
def _commit_convolution_op(
    backing_bf16: torch.Tensor,
    convolution_offsets: torch.Tensor,
    state_rows: torch.Tensor,
    counts: torch.Tensor,
    row_elems: int,
    channels: int,
    columns: int,
) -> None:
    with torch.cuda.device(backing_bf16.device):
        _commit_convolution[(convolution_offsets.numel(), counts.numel(), triton.cdiv(channels, 128))](
            backing_bf16,
            convolution_offsets,
            state_rows,
            counts,
            row_elems,
            channels,
            columns,
            128,
        )


@_commit_convolution_op.register_fake
def _commit_convolution_fake(backing_bf16, convolution_offsets, state_rows, counts, row_elems, channels, columns):
    pass


class _Ling33DecoderAdapter:
    """Adapts ``PreparedLing33Stack`` to ``PreparedGeneration`` & ``PreparedParallelDraftRound``
    (VP sampling, compact logits, 3-tap DSpark feedback, KDA+CSA speculative commit, vision merge, DUO steering)."""

    def __init__(
        self,
        stack: PreparedLing33Stack,
        *,
        mode: str,
        rows: int,
        tokens: int,
        vocabulary_runtime,
        coordinator,
        session,
        workspace,
        name: str,
        vision_state: VisionState | None = None,
        scoring: PromptScoring | None = None,
        sample: bool = True,
        steering: bool = False,
        vocabulary_parallel: bool = False,
        compact_logits: bool = False,
        kda_records: KDARecords | None = None,
    ) -> None:
        self.stack = stack
        self.weights = stack.weights
        self.pool = stack.pool
        self.mode = mode
        self.rows = rows
        self.tokens = tokens
        self.vision_state = vision_state
        self.scoring = scoring
        self.sample = bool(sample)
        self.steering = bool(steering)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.compact_logits = bool(compact_logits and vocabulary_parallel)
        dev = stack.device
        self.auxiliary = (
            torch.empty((tokens, len(stack.capture_tap_layers) * HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
            if stack.capture_tap_layers
            else None
        )
        head_rows = tokens if self.compact_logits else rows
        self.local_logits = torch.empty((head_rows, stack.v_local), dtype=torch.bfloat16, device=dev)
        sample_hidden = torch.empty((head_rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
        if self.vocabulary_parallel:
            self.scratch = SimpleNamespace(logits=self.local_logits)
            lm_w = stack.weights.lm_head
            if is_bf12_csr_weight(lm_w):
                self.head = BF12CSRProjection(
                    sample_hidden, lm_w, self.local_logits, session=session, name=f"{name}.head"
                ).functional(session=session)
            else:
                self.head = UnquantizedProjection(
                    sample_hidden, lm_w, self.local_logits, session=session, name=f"{name}.head"
                ).functional(session=session)
        else:
            self.scratch = SimpleNamespace(
                logits=torch.empty((rows, VOCAB_SIZE), dtype=torch.bfloat16, device=dev),
            )
            self.head = PreparedVocabularyProjection(
                sample_hidden,
                stack.weights.lm_head,
                self.local_logits,
                self.scratch.logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.head",
                activation_mode="a16",
                workspace=workspace,
            ).functional(session=session)

        # Speculative verify commit hooks (63L KDA replay + 63L KDA conv rollback + 9L CSA pending commit)
        self.replay = None
        self.csa_pendings = ()
        if mode == "verify" and kda_records is not None:
            indices = kda_records.layers
            states = [stack.pool.recurrent(i).recurrent[: kda_records.corrections.shape[1]] for i in indices]
            self.record_layers = indices
            self.record_shapes = (
                tuple(kda_records.corrections.shape),
                tuple(kda_records.keys_and_gates.shape),
            )
            self.record_constants = (kda_records.A_log, kda_records.dt_bias)
            first_kda_layer = next(l for l in stack.layers if l.kind == "kda")
            self.replay = PreparedKDAReplay(
                stack.pool.backing, states, kda_records, first_kda_layer.attention.plan, session=session
            ).functional()
            regions = [stack.pool.layout.region(f"layer{i}.convolution") for i in indices]
            self.convolution_offsets = persistent_copy(
                torch.tensor([r.offset // 2 for r in regions], dtype=torch.int64, device=dev)
            )
            record_numeric_tensor(self.convolution_offsets)
            self.convolution_shape = regions[0].shape
            self.csa_pendings = tuple(stack.pool.pending_indexer(i) for i in stack.csa_layer_indices)
            if stack.csa_layer_indices:
                csa_raw_offs = [stack.pool.layout.region(f"layer{i}.pending_raw_k").offset // 2 for i in stack.csa_layer_indices]
                csa_gate_offs = [stack.pool.layout.region(f"layer{i}.pending_gate_k").offset // 2 for i in stack.csa_layer_indices]
                csa_cs_offs = [stack.pool.layout.region(f"layer{i}.pending_cos_sin0").offset // 2 for i in stack.csa_layer_indices]
                self.csa_raw_offsets = persistent_copy(torch.tensor(csa_raw_offs, dtype=torch.int64, device=dev))
                self.csa_gate_offsets = persistent_copy(torch.tensor(csa_gate_offs, dtype=torch.int64, device=dev))
                self.csa_cossin_offsets = persistent_copy(torch.tensor(csa_cs_offs, dtype=torch.int64, device=dev))
                record_numeric_tensor(self.csa_raw_offsets)
                record_numeric_tensor(self.csa_gate_offsets)
                record_numeric_tensor(self.csa_cossin_offsets)
            else:
                self.csa_raw_offsets = self.csa_gate_offsets = self.csa_cossin_offsets = None

    def release_outputs(self) -> None:
        self.scratch = None
        self.auxiliary = None
        self.local_logits = None

    def commit(self, counts: torch.Tensor, verification, metadata: Metadata) -> None:
        if self.replay is None or verification is None:
            return
        records_kda, kda_meta, csa_verify = verification
        self.replay(counts, records_kda, kda_meta)
        channels, columns = self.convolution_shape
        _commit_convolution_op(
            self.pool.backing.view(torch.bfloat16),
            self.convolution_offsets,
            metadata.state_rows,
            counts,
            int(self.pool.layout.row_bytes // 2),
            int(channels),
            int(columns),
        )
        csa_rk_gk, cos, sin = csa_verify
        if self.csa_raw_offsets is not None and csa_rk_gk:
            triton_csa_commit_pending_verify_batched(
                csa_rk_gk,
                cos,
                sin,
                metadata.query_start_loc,
                metadata.starts,
                counts,
                metadata.state_rows,
                self.pool.backing.view(torch.bfloat16),
                self.csa_raw_offsets,
                self.csa_gate_offsets,
                self.csa_cossin_offsets,
                int(self.pool.layout.row_bytes // 2),
            )
        else:
            for pending, (raw_k, gate_k) in zip(self.csa_pendings, csa_rk_gk, strict=True):
                triton_csa_commit_pending_verify(
                    raw_k,
                    gate_k,
                    cos,
                    sin,
                    metadata.query_start_loc,
                    metadata.starts,
                    counts,
                    metadata.state_rows,
                    pending,
                )

    def __call__(self, metadata: Metadata):
        hidden_in = self.stack.embed_tokens(metadata.token_ids, num_valid_tokens=metadata.live_counts[0:1])
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(metadata, hidden_in)
        pos_in = metadata.positions
        pos_1d = pos_in[0] if pos_in.ndim == 2 else pos_in
        seq_lens = (pos_1d + 1).clamp_min(0).to(torch.int32)
        reqs = metadata.requests.to(torch.int32)
        state_slots = metadata.state_rows[metadata.requests.clamp(0, metadata.state_rows.shape[0] - 1)]
        kda_meta = _build_kda_metadata_from_batch(metadata, mode=self.mode, tokens=self.tokens)
        token_scale = (
            metadata.steering_scale.unsqueeze(1)
            if (self.steering and getattr(metadata, "steering_scale", None) is not None)
            else None
        )
        step = Ling33StepInputs(
            token_ids=metadata.token_ids,
            positions=pos_in,
            seq_lens=seq_lens,
            block_table=metadata.page_table,
            requests=reqs,
            state_slots=state_slots,
            kda_metadata=kda_meta,
            num_valid_tokens=metadata.live_counts[0:1],
            token_scale=token_scale,
        )
        records_kda = None
        if self.replay is not None:
            dev = metadata.token_ids.device
            # All active slots are written before commit reads [0..counts[req]-1]; skip 268 MB zero-fill!
            records_kda = KDARecords(
                self.record_layers,
                torch.empty(self.record_shapes[0], dtype=torch.float32, device=dev),
                torch.empty(self.record_shapes[1], dtype=torch.bfloat16, device=dev),
                *self.record_constants,
            )
        if self.mode == "verify":
            final_normed, auxiliary, csa_verify = self.stack.forward_hidden(
                hidden_in, step, kda_records=records_kda, collect_csa_verify=True
            )
            verification = (records_kda, kda_meta, csa_verify)
        else:
            out_hidden = self.stack.forward_hidden(hidden_in, step)
            if isinstance(out_hidden, tuple):
                final_normed, auxiliary = out_hidden
            else:
                final_normed, auxiliary = out_hidden, None
            verification = None
        if self.scoring is not None:
            self.scoring.score(final_normed, metadata)
        if self.compact_logits:
            logits = self.head(final_normed) if self.sample else None
            return final_normed, logits, auxiliary, verification
        sample_hidden = final_normed.index_select(0, metadata.sample_indices)
        logits = self.head(sample_hidden) if self.sample else None
        return sample_hidden, logits, auxiliary, verification


class _Ling33VisionInputs:
    """Host-uploaded Qwen-ViT patch inputs matching Helios ``QWEN_IMAGE_LAYOUT``."""

    def __init__(self, device: torch.device, max_patches: int) -> None:
        self.vision_pixel_values = torch.zeros((max_patches, 1536), dtype=torch.float32, device=device)
        self.vision_interpolation_indices = torch.zeros((max_patches, 4), dtype=torch.int64, device=device)
        self.vision_interpolation_weights = torch.zeros((max_patches, 4), dtype=torch.float32, device=device)
        self.vision_position_ids = torch.zeros((max_patches, 2), dtype=torch.int64, device=device)
        self.vision_cu_seqlens = torch.zeros((2,), dtype=torch.int32, device=device)
        self.vision_num_patches = torch.zeros((1,), dtype=torch.int32, device=device)
        self.vision_slot = torch.full((1,), -1, dtype=torch.int32, device=device)
        self.vision_generation = torch.zeros((1,), dtype=torch.int64, device=device)
        self.vision_feature_offset = torch.zeros((1,), dtype=torch.int32, device=device)

    def buffers(self) -> dict[str, torch.Tensor]:
        return dict(vars(self))


class _Ling33VisionGraph:
    """Prepared CUDA-graph vision forward for one patch capacity in ``PATCH_CAPACITIES``."""

    def __init__(self, weights, vision_inputs: _Ling33VisionInputs, capacity: int, state: VisionState, completion, frame, sequence, *, session, workspace, name: str):
        self.encoder = PreparedLing33Vision(
            weights, capacity, max_images=1, session=session, workspace=workspace, name=name
        )
        self.inputs = vision_inputs
        self.capacity = int(capacity)
        self.state = state
        self.publish = PreparedFeaturePublication(state, vision_inputs, completion, frame, sequence)

    def __call__(self):
        i, s, r = self.inputs, self.state, self.state.requests
        cap = self.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= cap) & (count % 4 == 0)
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(cap, device=count.device) < count
        pixels = i.vision_pixel_values[:cap]
        indices = i.vision_interpolation_indices[:cap]
        weights = i.vision_interpolation_weights[:cap]
        positions = i.vision_position_ids[:cap]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < 2304))).all()
        valid &= (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < PATCH_CAPACITIES[-1]))).all()
        errors = (~valid).to(torch.int32)
        out = self.encoder(
            torch.where(valid & live[:, None], pixels, 0.0),
            torch.where(valid & live[:, None], indices, 0),
            torch.where(valid & live[:, None], weights, 0.0),
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
        )
        live_features = torch.where(valid, features, 0)
        feature_live = torch.arange(cap // 4, device=count.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(out)).all()
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(out, live_features, errors)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress=None,
    core_storage,
) -> PreparedModel:
    """Load, tune, compile, and capture all Ling-3.3-flash TP=8 + DCP=4 serving graphs on one rank."""
    from b12x.comm.pcie import DcpAllToAll
    from hyperflare_recipes.components.model import validate_max_position_embeddings

    snapshot = Path(snapshot).resolve()
    model_config = Ling33Config.from_checkpoint(snapshot)
    validate_max_position_embeddings(snapshot, config.context, recipe="Ling-3.3")

    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [s.header_sha256 for s in manifest.shards]

    host_allocator = None if core_storage is None else core_storage.host_allocate
    with transient_storage_context(core_storage):
        weights = load_ling33_weights(
            snapshot,
            shard,
            device,
            group=group,
            host_embedding=config.host_embedding,
            host_allocator=host_allocator,
            vision=config.vision,
            lm_head_quantization=config.lm_head_quantization,
            steering_sidecar=config.steering_sidecar,
            draft_checkpoint=config.draft_checkpoint if config.dspark else None,
            use_persistent=core_storage is not None,
            expert_parallel_size=config.expert_parallel_size,
            dcp_world=config.context_parallel_size,
        )
        del manifest
        release_unused()

    has_steering = weights.steering is not None
    drafting = bool(config.dspark and weights.draft is not None)
    draft_tokens = config.draft_tokens if drafting else 0
    draft_layers = weights.draft.config.num_hidden_layers if drafting else 0
    draft_window = weights.draft.config.swa_window_size if drafting else 2048
    tap_layers = weights.draft.config.tap_layers if drafting else ()
    steering_sha = None if weights.steering is None else weights.steering.sha256.hex()
    layout = continuation_layout(
        weights.config,
        shard.world_size,
        speculative_tokens=draft_tokens,
        draft_layers=draft_layers,
        draft_window=draft_window,
    )
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Ling-3.3 continuation row")

    slots = request_capacity(config.max_active)
    blocks = config.context // config.page_tokens
    state_rows = slots + snapshots
    capture_state_rows = min(state_rows + 1, 1 + 2 * slots)
    initial_pages = config.preparation_pages
    pages = initial_pages
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    max_pages = total_memory // page_bytes(weights.config)
    target_pages = None
    if core_storage is not None and config.target_pages is not None:
        target_pages = max(int(config.target_pages), config.minimum_pages or initial_pages)
        target_pages = min(target_pages, max_pages)

    with phase(progress, "Allocate model state and collectives"):
        pool = ContinuationPool.for_model(
            weights.config,
            shard.world_size,
            state_rows + 1,
            pages,
            device,
            speculative_tokens=draft_tokens,
            draft_layers=draft_layers,
            draft_window=draft_window,
            storage=core_storage,
            maximum_pages=max_pages,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(capture_state_rows, config.tuning_state_rows),
        )
        requests = DeviceRequestState.allocate(
            device, vocab_size=VOCAB_SIZE, capacity=slots, host_allocator=host_allocator
        )
        for req_tensor in (
            requests.generation,
            requests.consumed_tokens,
            requests.generated_tokens,
            requests.status,
            requests.error_code,
            requests.seed,
            requests.rng_counter,
            requests.histogram,
            requests.top_k,
            requests.max_new_tokens,
            requests.eos_token_ids,
            requests.eos_count,
            requests.grammar_enabled,
        ):
            record_numeric_tensor(req_tensor)
        inputs = BatchInputs.allocate(
            max(config.prefill_chunk_size, config.decode_tokens),
            blocks,
            device,
            capacity=slots,
            steering=has_steering,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCAB_SIZE, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion, frame=frame, shard=shard
        )

        coordinator = CollectivePreparation(group)
        spans_hosts = bool(getattr(coordinator, "spans_hosts", False))
        ipc = None if (core_storage is None or spans_hosts) else core_storage.peer_storage
        sampling_collective = logprob_collective = result_collective = None
        if spans_hosts:
            sample_rows = config.request_capacity
            local_vocab = VOCAB_SIZE // shard.world_size
            collective = create_roce_runtime(
                group,
                device,
                max_tokens=sample_rows,
                pipe_tokens=config.token_capacity,
                hidden_size=HIDDEN_SIZE,
                gather_bytes=sample_rows * local_vocab * 2,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
            )
            wire_runtime = None
            dma_runtime = None
            vocabulary_collective = collective
            if drafting and shard.world_size > 1:
                sampling_collective = collective
                logprob_collective = collective
                result_collective = collective
        else:
            collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=max(512, config.decode_tokens, slots * max(1, draft_tokens)),
                hidden_size=HIDDEN_SIZE,
                ipc=ipc,
                include_tagged_storage=False,
            )
            wire_runtime = None
            # Size DMA ring to half-chunk when 2 x half prefill ping-pong is active (0 extra slab VRAM at 16K!)
            dma_max_tokens = (
                max(8192, config.prefill_chunk_size // 2)
                if (config.stream_overlap and config.prefill_chunk_size >= 8192)
                else config.prefill_chunk_size
            )
            dma_fp8_arg = None if config.dma_wire_mode in ("", "off", "bf16", "none") else config.dma_wire_mode
            dma_runtime = create_dma_all_reduce_runtime(
                group,
                device,
                max_tokens=dma_max_tokens,
                hidden_size=HIDDEN_SIZE,
                ipc=ipc,
                fp8=dma_fp8_arg,
                use_memop_sync=True,
            )
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=config.decode_samples,
                columns=VOCAB_SIZE,
                ipc=ipc,
            )
            if drafting and shard.world_size > 1:
                ver_samples = config.verification_samples
                sampling_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=ver_samples,
                    columns=64 * shard.world_size,
                    ipc=ipc,
                )
                logprob_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=ver_samples,
                    columns=512 * shard.world_size,
                    ipc=ipc,
                )
                result_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=max(8, slots),
                    columns=256 * shard.world_size,
                    ipc=ipc,
                )

        dcp_world = config.context_parallel_size
        dcp_groups = ()
        if dcp_world > 1:
            dcp_groups = tuple(
                dist.new_group(ranks=list(range(start, start + dcp_world)), backend=dist.get_backend(group))
                for start in range(0, shard.world_size, dcp_world)
            )
            for start, subgroup in zip(range(0, shard.world_size, dcp_world), dcp_groups, strict=True):
                coordinator.register_group(tuple(range(start, start + dcp_world)), subgroup)
            dcp_group = dcp_groups[rank // dcp_world]
            dcp_rank = rank % dcp_world
            dcp_ipc = None if ipc is None else ipc.for_group(dcp_group)
            dcp_chunk_cap = max(2048, config.decode_tokens)
            head_exchange = DcpAllToAll.from_exchange_group(
                exchange_group=dcp_group,
                device=device,
                max_batch_size=dcp_chunk_cap,
                total_heads=(weights.config.num_attention_heads // shard.world_size) * dcp_world,
                head_dim=128,
                query_head_dim=128,
                stream_affine=False,
                ipc=dcp_ipc,
            )
            candidate_gather = create_all_gather_runtime(
                dcp_group,
                device,
                max_rows=dcp_chunk_cap,
                columns=dcp_world * INDEX_TOPK_BLOCKS * 4,
                ipc=dcp_ipc,
            )
            shards = Block4DCPShards.on(dcp_rank, dcp_world, device)
            dcp_context = DCPContext(
                shards=shards,
                head_exchange=head_exchange,
                candidate_gather=candidate_gather,
                coordinator=coordinator,
                group=dcp_group,
            )
        else:
            shards = Block4DCPShards.on(0, 1, device)
            dcp_context = None

        identity = target_tuning_identity(
            weights.config,
            headers,
            shard.world_size,
            dcp_world=dcp_world,
            lm_head_quantization=config.lm_head_quantization,
            host_embedding=config.host_embedding,
            expert_parallel_size=config.expert_parallel_size,
            replicated_dcp_heads=(dcp_world > 1),
            dma_wire_mode=config.dma_wire_mode,
            steering_sha256=steering_sha,
            draft_tokens=draft_tokens,
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema=f"ling33-tp8-dcp4-ep{config.expert_parallel_size}-v3",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        if config.stream_overlap:
            from hyperflare_recipes.components import side_streams

            session.add_auxiliary_streams([side_streams.side_stream(device, "ling33-aux")])

        vision_inputs = vision_prefill = vision_state = None
        patches = PATCH_CAPACITIES if (config.vision and weights.vision is not None) else ()
        if patches:
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_inputs = _Ling33VisionInputs(device, max_patches=patches[-1])
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_slots=config.image_concurrency,
                image_token=IMAGE_TOKEN_ID,
                video_token=VIDEO_TOKEN_ID,
                features=FEATURES,
                hidden=HIDDEN_SIZE,
            )

        vision_buffers = {} if not patches else {**vision_inputs.buffers(), **vision_prefill.buffers()}
        buffers = dict(
            inputs.buffers(),
            **vision_buffers,
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=group,
        ipc=ipc,
        runtime=collective,
        coordinator=coordinator,
    )
    prefill_sizes = prefill_capacities(config.prefill_chunk_size)
    batch_sizes = batch_capacities(config.max_active)
    terminal_capacities = set(
        terminal_prefill_capacities(prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )
    serving_modes = ((True,) if config.mtp_only else (True, False)) if drafting else (False,)
    count = (
        len(serving_modes) * (prefill_graph_count(prefill_sizes, scoring, terminal=terminal_capacities) + 4 * len(batch_sizes))
        + (len(batch_sizes) if False in serving_modes else 0)
        + len(config.speculative_shapes)
        + len(config.packed_speculative_shapes)
        + len(patches)
    )

    kda_records = None
    decoder_scratch = None
    speculation = None
    confidence = None
    if drafting:
        from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation
        from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
        from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

        kda_attn_map = {lw.layer_idx: lw.attention for lw in weights.layers if lw.kind == "kda"}
        local_heads = weights.config.num_attention_heads // shard.world_size
        kda_records = KDARecords.allocate(kda_attn_map, slots + 1, local_heads, device, window=draft_tokens + 3)

        def _spec_decoder_factory(
            w_mod, tables, scratch, meta, p_pool, *, mode, session, name, workspace,
            runtime=None, vocabulary_runtime=None, coordinator=None,
            vocabulary_parallel=False, compact_logits=False, **_extra,
        ):
            tok_cap = int(meta.token_ids.numel())
            row_cap = int(meta.sample_indices.numel())
            kda_ex = _build_kda_metadata_from_batch(meta, mode=mode, tokens=tok_cap)
            st = PreparedLing33Stack(
                w_mod,
                p_pool,
                tokens=tok_cap,
                mode=mode,
                kda_metadata_example=kda_ex,
                shards=shards,
                dcp_context=dcp_context,
                ar_runtime=collective,
                wire_runtime=wire_runtime,
                dma_runtime=dma_runtime,
                coordinator=coordinator,
                session=session,
                workspace=workspace,
                name=name,
                num_valid_tokens=meta.live_counts[0:1],
                include_lm_head=False,
                kda_records=kda_records if mode == "verify" else None,
                capture_tap_layers=tap_layers,
            )
            return _Ling33DecoderAdapter(
                st,
                mode=mode,
                rows=row_cap,
                tokens=tok_cap,
                vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                workspace=workspace,
                name=name,
                sample=True,
                steering=has_steering,
                vocabulary_parallel=vocabulary_parallel,
                compact_logits=compact_logits,
                kda_records=kda_records if mode == "verify" else None,
            )

        use_vp = shard.world_size > 1
        decoder_scratch = DraftScratch.allocate(
            config.decode_tokens, config.verification_samples, shard.world_size, device, vocab_size=VOCAB_SIZE
        )
        speculation = SpeculativePreparation(
            weights,
            None,
            pool,
            requests,
            inputs,
            decoder_scratch,
            draft_tokens=draft_tokens,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=arena,
            runtime=collective,
            vocabulary_runtime=vocabulary_collective,
            markov_runtime=None,
            coordinator=coordinator,
            result_runtime=result_collective,
            block_proposal_broadcast=True,
            vocabulary_parallel_sampling=use_vp,
            vocabulary_filter_targets=True,
            sampling_runtime=sampling_collective,
            logprob_runtime=logprob_collective,
            share_vocabulary_columns=True,
            stage_markov_rows=use_vp,
            logprob_single_exchange=True,
            policy=LING33_SPECULATION_POLICY,
            forwards=DSparkForwards(
                _spec_decoder_factory,
                DraftScratch,
                PreparedLing33DraftContext,
                PreparedLing33Draft,
                None,
            ),
            page_tokens=config.page_tokens,
        )

    forwards, signatures, metadata = {}, {}, {}
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")

    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_toks=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
                draft_tokens=draft_toks,
                confidence_width=draft_toks if ("speculative_prefix_limits" in fields and draft_toks) else 0,
            )
            stage.update(advance=1)

        if patches:
            for cap in reversed(patches):
                vname = f"vision{cap}"
                vgraph = _Ling33VisionGraph(
                    weights.vision,
                    vision_inputs,
                    cap,
                    vision_state,
                    completion,
                    frame,
                    sequence,
                    session=session,
                    workspace=arena,
                    name=vname,
                )
                add(vname, vgraph, "vision", 1, cap, (*vision_inputs.buffers(), "vision_feature_slot"))

        for enabled in serving_modes:
            suffix = "-no-mtp" if (drafting and not enabled) else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            mode_batches = () if enabled else reversed(batch_sizes)
            for kind, mode, sizes in prefill_modes(prefill_sizes, mode_batches, scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = metadata[name] = Metadata.allocate(
                            capacity, rows, blocks, device, steering=has_steering
                        )
                        kda_ex = _build_kda_metadata_from_batch(m, mode=mode, tokens=capacity)
                        prefill_reserve_sms = (
                            16 if (mode == "prefill" and capacity >= 8192 and config.stream_overlap) else 0
                        )
                        stack = PreparedLing33Stack(
                            mode_weights,
                            pool,
                            tokens=capacity,
                            mode=mode,
                            kda_metadata_example=kda_ex,
                            shards=shards,
                            dcp_context=dcp_context,
                            ar_runtime=collective,
                            wire_runtime=wire_runtime,
                            dma_runtime=dma_runtime,
                            coordinator=coordinator,
                            session=session,
                            workspace=arena,
                            name=name,
                            num_valid_tokens=m.live_counts[0:1],
                            reserve_sms=prefill_reserve_sms,
                            include_lm_head=False,
                            capture_tap_layers=tap_layers if (enabled and mode == "prefill") else (),
                        )
                        adapter = _Ling33DecoderAdapter(
                            stack,
                            mode=mode,
                            rows=rows,
                            tokens=capacity,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator,
                            session=session,
                            workspace=arena,
                            name=name,
                            vision_state=vision_state if mode == "prefill" else None,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            sample=sample,
                            steering=has_steering,
                        )
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            m,
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            page_tokens=config.page_tokens,
                            validate_prefill=vision_state.validate_prefill if mode == "prefill" and patches else None,
                            functional_validation=True,
                            fuse_decode_prologue=True,
                        )
                        gen = PreparedGeneration(
                            adapter,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.generation",
                            workspace=arena,
                            context_factory=PreparedLing33DraftContext if (enabled and mode == "prefill") else None,
                            sample=sample,
                            absorb_context=bool(enabled and mode == "prefill"),
                        )
                        fields = (
                            (*forward_inputs, "vision_token_indices", "vision_feature_slot")
                            if mode == "prefill" and patches
                            else forward_inputs
                        )
                        add(
                            name,
                            gen,
                            graph_kind,
                            rows,
                            capacity if mode == "prefill" else 1,
                            fields,
                            enabled=(enabled if drafting else None),
                        )

            row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
            resume_inputs = (*row_inputs, *(("steering_scales",) if has_steering else ()), "sampling_grammar_mask")
            for capacity in reversed(batch_sizes):
                rname = f"resume{capacity}{suffix}"
                resume = PreparedResume(
                    mode_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=rname,
                    activation_mode="a16",
                    workspace=arena,
                )
                add(
                    rname,
                    resume,
                    "resume",
                    capacity,
                    1,
                    resume_inputs,
                    enabled=(enabled if drafting else None),
                )
                for mmode in ("init", "restore", "snapshot"):
                    mname = f"{mmode}{capacity}{suffix}"
                    maint = PreparedMaintenance(
                        mmode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=mname,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=config.page_tokens,
                    )
                    mfields = row_inputs if mmode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        mname,
                        maint,
                        mmode,
                        capacity,
                        1,
                        (*mfields, "page_tables", *commands.buffers()),
                        enabled=(enabled if drafting else None),
                    )

        if drafting and speculation is not None:
            if host_allocator is not None:
                confidence = host_allocator("proposal_confidence", (2, slots, draft_tokens), torch.float32)
                conf_dev = confidence.device_view
            else:
                from ignition.preparation.storage_views import MappedHostAllocation

                confidence = MappedHostAllocation((2, slots, draft_tokens), torch.float32, device)
                conf_dev = confidence.device_view
            buffers["proposal_confidence"] = conf_dev
            prefix_limits = persistent_zeros((slots,), torch.int32, device)
            buffers["speculative_prefix_limits"] = prefix_limits
            packed_inputs = (
                *(f for f in forward_inputs if f != "query_lengths"),
                "speculative_prefix_limits",
            )
            logical_width = draft_tokens + 1
            packed_batches = {b for b, _ in config.packed_speculative_shapes}
            proposals = {}
            for batch_sz in sorted(packed_batches, reverse=True):
                depths = sorted(
                    {
                        _packed_proposal_depth(batch_sz, ptoks, draft_tokens)
                        for b, ptoks in config.packed_speculative_shapes
                        if b == batch_sz
                    },
                    reverse=True,
                )
                widest = depths[0]
                src = PreparedParallelDraftRound(
                    speculation, batch_sz, widest + 1, f"proposal{batch_sz}x{widest + 1}", proposal_only=True
                )
                src.validator.functional_validation = True
                src.prepare()
                proposals[(batch_sz, widest)] = src
                backbone = getattr(src, "draft", None)
                for eff_d in depths[1:]:
                    narrower = PreparedParallelDraftRound(
                        speculation,
                        batch_sz,
                        eff_d + 1,
                        f"proposal{batch_sz}x{eff_d + 1}",
                        proposal_only=True,
                        draft_backbone=backbone,
                    )
                    narrower.validator.functional_validation = True
                    narrower.prepare()
                    proposals[(batch_sz, eff_d)] = narrower

            packed_rounds = []
            for batch_sz, ptoks in sorted(
                config.packed_speculative_shapes, key=lambda s: (s[1], s[0]), reverse=True
            ):
                eff_d = _packed_proposal_depth(batch_sz, ptoks, draft_tokens)
                eff_w = eff_d + 1
                tgt = PreparedParallelDraftRound(
                    speculation,
                    batch_sz,
                    eff_w,
                    f"verification{batch_sz}x{eff_w}-tokens{ptoks}",
                    generate_proposals=False,
                    target_token_capacity=ptoks,
                    reported_verification_width=logical_width,
                )
                tgt.validator.functional_validation = True
                tgt.prepare()
                pname = f"packed-speculative{batch_sz}x{logical_width}-drafts{eff_d}-tokens{ptoks}"
                pround = PreparedPackedSpeculativeRound(
                    proposals[(batch_sz, eff_d)],
                    tgt,
                    prefix_limits,
                    conf_dev,
                    name=pname,
                    fuse_decode_prologue=True,
                )
                packed_rounds.append((pname, pround, batch_sz, logical_width, ptoks, eff_d))

            for batch_sz, _ in reversed(config.speculative_shapes):
                sname = f"speculative{batch_sz}x1"
                sround = PreparedParallelDraftRound(speculation, batch_sz, 1, sname)
                sround.validator.functional_validation = True
                sround.prepare()
                add(sname, sround, "speculative", batch_sz, 1, forward_inputs, enabled=True)

            for pname, pround, batch_sz, lwidth, ptoks, eff_d in packed_rounds:
                add(
                    pname,
                    pround,
                    "speculative",
                    batch_sz,
                    lwidth,
                    packed_inputs,
                    enabled=True,
                    packed_tokens=ptoks,
                    draft_toks=eff_d,
                )
            speculation.release_examples()

    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)

    metadata.clear()
    if hasattr(session, "release_example_owners"):
        session.release_example_owners()
    if hasattr(session, "reclaim_programs"):
        session.reclaim_programs()
    arena.release_preparation()
    gc.collect()
    torch.cuda.empty_cache()

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    def materialize() -> None:
        nonlocal pages
        if core_storage is not None:
            if target_pages is not None:
                import os
                import subprocess

                drop = ["sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]
                if os.geteuid() != 0:
                    drop = ["sudo", "-n", *drop]
                try:
                    subprocess.run(drop, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=15, check=False)
                except (OSError, subprocess.SubprocessError):
                    pass
                gc.collect()
                torch.cuda.empty_cache()
                per_page = page_bytes(weights.config)
                free_now = torch.cuda.mem_get_info(device)[0]
                available = free_now - config.headroom_bytes
                if group is not None:
                    available = minimum_across_ranks(available, group)
                safe_pages = max(1, available // per_page)
                context_pages = -(-config.context // config.page_tokens)
                required = max(config.minimum_pages or initial_pages, context_pages)
                if safe_pages < required:
                    raise MemoryError(
                        "insufficient device memory for Ling-3.3 KV pages "
                        f"(need {required}, safe {safe_pages}, target {target_pages})"
                    )
                pages = max(required, min(target_pages, safe_pages, max_pages))
            core_storage.grow("KV_PAGES", pages)
            core_storage.grow("STATE_ROWS", capture_state_rows)
        else:
            pages = initial_pages
        pool.memory_capacity[0] = capture_state_rows
        pool.memory_capacity[1] = pages
        if hasattr(pool, "page_capacity"):
            pool.page_capacity = pages
        if vision_inputs is not None:
            vision_inputs.vision_slot.fill_(-1)
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "resume", "vision"),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    sampling_defaults = (
        SAMPLING_DEFAULTS.as_dict() if config.sampling_defaults is None else config.sampling_defaults
    )
    frontend = prepare_frontend(snapshot, vision=bool(patches))
    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=config.page_tokens,
        frontend=frontend,
        sampling_defaults=sampling_defaults,
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            image_slots=config.image_concurrency,
            vocabulary=VOCAB_SIZE,
            page_tokens=config.page_tokens,
            draft_lag=0 if drafting else None,
            vision=bool(patches),
            replicated=(dcp_world == 1),
            steering=has_steering,
        ),
    )

    if drafting:
        from ignition.components.capacity import speculative_token_capacity as _spec_token_capacity

        server_config.update(
            speculative_widths=(1, draft_tokens + 1),
            speculative_token_capacity=_spec_token_capacity(
                config.max_active, draft_tokens + 1, config.speculative_token_capacity or 96
            ),
            speculative_fixed_width=None,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank,
        world_size=shard.world_size,
        device=config.devices[rank],
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0 if weights.host_embedding_owner is None else weights.embedding.nbytes,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        pages=pages,
        page_bytes=page_bytes(weights.config),
        page_tokens=config.page_tokens,
        kv_bytes=pages * page_bytes(weights.config),
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.tensor.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
        steering=has_steering,
        dspark=drafting,
    )
    if scoring is not None:
        memory.update(scoring.memory_report())

    disposable: list[object] = []
    if patches and vision_state is not None:
        disposable.append(vision_state.arena)
    if arena.tensor.numel() > 0:
        disposable.append(arena.tensor)
    if kda_records is not None:
        disposable.extend((kda_records.corrections, kda_records.keys_and_gates))
    if decoder_scratch is not None:
        disposable.append(decoder_scratch.local_logits)
    for forward in forwards.values():
        inner = forward
        while hasattr(inner, "forward"):
            inner = inner.forward
        if hasattr(inner, "completion") and hasattr(inner.completion, "scratch_tensors"):
            disposable.append(inner.completion.scratch_tensors)
        for sub_attr in ("proposal", "target"):
            sub = getattr(inner, sub_attr, None)
            if sub is not None and hasattr(sub, "completion") and hasattr(sub.completion, "scratch_tensors"):
                disposable.append(sub.completion.scratch_tensors)

    dcp_closers = () if dcp_context is None else (dcp_context.head_exchange, dcp_context.candidate_gather)
    close_resources = tuple(
        dict.fromkeys(
            res
            for res in (
                scoring,
                dma_runtime,
                collective,
                vocabulary_collective,
                sampling_collective,
                logprob_collective,
                result_collective,
                *dcp_closers,
            )
            if res is not None
        )
    )

    model = PreparedModel(
        rebuild_weights=declare_weights(
            weights, components=("embedding", "norm", "lm_head", "vision", "steering", "draft")
        ),
        device=config.devices[rank],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=close_resources,
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *(() if grammar_delivery is None else grammar_delivery.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
        ),
        resources=(
            scoring,
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            dcp_context,
            dcp_groups,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            collective,
            wire_runtime,
            dma_runtime,
            vocabulary_collective,
            sampling_collective,
            logprob_collective,
            result_collective,
            kda_records,
            decoder_scratch,
            speculation,
            confidence,
            vision_inputs,
            vision_prefill,
            vision_state,
        ),
    )
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    return model


__all__ = ["PreparationConfig", "prepare_rank", "target_tuning_identity"]
