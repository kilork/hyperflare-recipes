# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer DFlash2 composition and single-GPU speculative preparation."""

from functools import partial

from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k
from hyperflare_recipes.recipes.muse_spark.pool import PAGE_TOKENS

from .decoder import PreparedDecoder
from .recipe import RECIPE


class SpeculativePreparation(DFlash2Preparation):
    """The shared DFlash2 owner at TP1, over the target's raw mask embedding and ``lm_head``.

    Each draft layer runs a two-tap grouped convolution before its attention and
    another before its MLP; the rank-256 top-16 candidate selector traces the block
    once the layers are done. The draft head applies the target's ``output_multiplier``
    and ``final_logit_softcapping`` from ``dflash_config``, so proposal logits sit on
    the target's own scale. The proposal block is the drafter's sixteen tokens at
    every verification width.
    """

    def __init__(self, weights, pool, requests, inputs, scratch, *, completion, frame, sequence,
                 session, workspace, examples):
        def decoder(weights, tables, scratch, metadata, pool, **kwargs):
            return PreparedDecoder(weights, scratch, metadata, pool, embedding_runtime=None, examples=examples,
                                   **kwargs)

        options = weights.config.draft.text.get("dflash_config", {})
        draft_output_multiplier = float(options.get("output_multiplier", 1.0))
        draft_final_logit_softcapping = options.get("final_logit_softcapping")
        use_sparse = weights.shard.world_size == 1
        vocab_top_k = bounded_vocabulary_top_k(RECIPE.sampling_defaults, capacity=64) if use_sparse else None
        super().__init__(weights, pool, requests, inputs, scratch, decoder=decoder,
            embedding=weights.embedding, head=weights.head, page_tokens=PAGE_TOKENS,
            completion=completion, frame=frame, sequence=sequence, session=session, workspace=workspace,
            verification_width=weights.config.draft.block_size, examples=examples,
            block_proposal_broadcast=use_sparse and vocab_top_k is not None,
            shortlist_only=True, vocabulary_top_k=vocab_top_k,
            valid_vocabulary=weights.config.vocabulary,
            embedding_norm_weight=None, output_multiplier=draft_output_multiplier,
            final_logit_softcapping=draft_final_logit_softcapping,
            head_activation_mode="a16")
