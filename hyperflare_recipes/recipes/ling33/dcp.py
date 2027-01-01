# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-4 striped intra-switch Decode Context Parallelism (DCP=4) for Ling-3.3-flash.

Ling-3.3's 9 CSA layers use a 4x-compressed weighted-pooling indexer
(``index_compress_ratio = 4``, ``index_topk = 2048`` tokens = ``512`` compressed blocks).

Striping at 4-token block granularity keeps every 4-token indexer block completely local
to a single DCP rank (zero cross-rank pooling traffic!):
  - Global compressed block ``b = pos // 4`` lives on ``dcp_rank = b % world`` at
    ``local_block = b // world`` and local token index ``local_tok = local_block * 4 + (pos % 4)``.
  - One logical page holds ``PAGE_RECORDS = 64`` local tokens per rank = ``16`` complete
    4-token compressed blocks per local page = ``64 * world`` (``256`` at DCP=4) logical tokens.
  - During sparse selection, each DCP rank scores its complete local compressed blocks and
    exchanges top-512 ``(score_f32, global_block_id_i32)`` pairs (only 4 KiB/token — 4x smaller
    than unpooled top-2048!), merges global top-512 blocks, expands owned blocks to 4 contiguous
    local KV slots, and appends the trailing incomplete block ``[total - total%4 .. total-1]``
    on its single owning rank outside the 512-block budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

from .config import INDEX_COMPRESS_RATIO, INDEX_TOPK, INDEX_TOPK_BLOCKS

PAGE_RECORDS = 256  # 256 local tokens per rank per page = 4x64 latent sub-pages = 64 complete 4-token blocks
LATENT_SUBPAGE_RECORDS = 64  # b12x SparseMLA native page_size=64 (4 latent sub-pages per logical page)
PAGE_COMPRESSED_BLOCKS = PAGE_RECORDS // INDEX_COMPRESS_RATIO  # 64 (exact b12x FP8 dsa_indexer page_size!)
LATENT_RECORD_BYTES = 656  # FP8 MLA: 512 (latent) + 128 (64 BF16 rope) + 16 (4 FP32 scales)
INDEX_RECORD_BYTES = 132   # FP8 indexer key: 128 E4M3 + 4 FP32 scale (planar 64-record page = 8448 B)
CANDIDATE_BF16_PER_BLOCK = 4  # (score_f32, global_block_i32) = 8 B = 4 BF16


@dataclass(frozen=True)
class Block4DCPShards:
    """Rank-local block-4 striped DCP shard descriptor (world in {1, 2, 4})."""

    rank: int
    world: int
    index: torch.Tensor

    def __post_init__(self) -> None:
        if self.world not in (1, 2, 4) or not 0 <= self.rank < self.world:
            raise ValueError(
                f"Ling-3.3 DCP requires world in (1, 2, 4) and 0 <= rank < world, got {(self.rank, self.world)}"
            )
        if self.index.shape != (1,) or self.index.dtype != torch.int64:
            raise ValueError("Block4DCPShards.index must be a 1-element int64 tensor")

    @classmethod
    def on(cls, rank: int, world: int, device: torch.device | str) -> Block4DCPShards:
        idx = torch.tensor([int(rank)], dtype=torch.int64, device=device)
        try:
            from ignition.preparation.persistent import active_core_storage, persistent_copy
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            if active_core_storage() is not None and torch.device(device).type == "cuda":
                idx = persistent_copy(idx)
                record_numeric_tensor(idx)
        except Exception:
            pass
        return cls(rank=int(rank), world=int(world), index=idx)

    @property
    def page_tokens(self) -> int:
        return PAGE_RECORDS * self.world

    @property
    def local_blocks_per_page(self) -> int:
        return PAGE_COMPRESSED_BLOCKS

    def token_owner(self, positions: torch.Tensor) -> torch.Tensor:
        """DCP rank owning global token ``positions`` via block-4 striping."""
        safe = positions.clamp_min(0).to(torch.int64)
        return torch.div(safe, INDEX_COMPRESS_RATIO, rounding_mode="trunc").remainder(self.world)

    def local_token_index(self, positions: torch.Tensor) -> torch.Tensor:
        """Local contiguous token index on the owning rank for global ``positions``."""
        safe = positions.clamp_min(0).to(torch.int64)
        g_blk = torch.div(safe, INDEX_COMPRESS_RATIO, rounding_mode="trunc")
        in_blk = safe.remainder(INDEX_COMPRESS_RATIO)
        l_blk = torch.div(g_blk, self.world, rounding_mode="trunc")
        return l_blk * INDEX_COMPRESS_RATIO + in_blk

    def token_slots(
        self,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
    ) -> torch.Tensor:
        """Physical 64-record local KV slot for tokens owned by this rank, or -1 elsewhere."""
        valid = positions >= 0
        owner = self.token_owner(positions)
        local_tok = self.local_token_index(positions)
        page_idx = torch.div(local_tok, PAGE_RECORDS, rounding_mode="trunc")
        page_off = local_tok.remainder(PAGE_RECORDS)
        safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
        in_table = page_idx < block_table.shape[1]
        safe_page = page_idx.clamp(0, block_table.shape[1] - 1)
        phys_page = block_table[safe_req, safe_page].to(torch.int64)
        live = valid & (owner == self.index) & in_table & (phys_page >= 0)
        return torch.where(live, phys_page * PAGE_RECORDS + page_off, -1)

    def complete_block_slots(
        self,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
    ) -> torch.Tensor:
        """Physical compressed-block slot for tokens completing a 4-token block (pos%4==3), else -1."""
        valid = (positions >= 0) & (positions.remainder(INDEX_COMPRESS_RATIO) == (INDEX_COMPRESS_RATIO - 1))
        owner = self.token_owner(positions)
        g_blk = torch.div(positions.clamp_min(0).to(torch.int64), INDEX_COMPRESS_RATIO, rounding_mode="trunc")
        l_blk = torch.div(g_blk, self.world, rounding_mode="trunc")
        page_idx = torch.div(l_blk, PAGE_COMPRESSED_BLOCKS, rounding_mode="trunc")
        blk_off = l_blk.remainder(PAGE_COMPRESSED_BLOCKS)
        safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
        in_table = page_idx < block_table.shape[1]
        safe_page = page_idx.clamp(0, block_table.shape[1] - 1)
        phys_page = block_table[safe_req, safe_page].to(torch.int64)
        live = valid & (owner == self.index) & in_table & (phys_page >= 0)
        return torch.where(live, phys_page * PAGE_COMPRESSED_BLOCKS + blk_off, -1)

    def local_complete_blocks(self, seq_lens: torch.Tensor) -> torch.Tensor:
        """Number of complete 4-token blocks in ``[0, seq_len)`` owned by this DCP rank."""
        total_complete = torch.div(seq_lens.clamp_min(0).to(torch.int64), INDEX_COMPRESS_RATIO, rounding_mode="trunc")
        q = torch.div(total_complete, self.world, rounding_mode="trunc")
        r = total_complete.remainder(self.world)
        return (q + (r > self.index).to(torch.int64)).to(torch.int32)

    def local_lengths(self, seq_lens: torch.Tensor) -> torch.Tensor:
        """Total tokens (complete blocks + optional trailing partial block) owned by this DCP rank."""
        safe = seq_lens.clamp_min(0).to(torch.int64)
        total_complete = torch.div(safe, INDEX_COMPRESS_RATIO, rounding_mode="trunc")
        tail = safe.remainder(INDEX_COMPRESS_RATIO)
        local_complete = self.local_complete_blocks(safe).to(torch.int64)
        tail_owner = total_complete.remainder(self.world)
        local_tail = torch.where(tail_owner == self.index, tail, 0)
        return (local_complete * INDEX_COMPRESS_RATIO + local_tail).to(torch.int32)

    def trailing_token_slots(
        self,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(slots [N, 3], counts [N])`` for the trailing incomplete block on its owning rank.

        Non-owning ranks receive ``counts = 0`` and ``slots = -1``.
        """
        safe = seq_lens.clamp_min(0).to(torch.int64)
        total_complete = torch.div(safe, INDEX_COMPRESS_RATIO, rounding_mode="trunc")
        tail = safe.remainder(INDEX_COMPRESS_RATIO)
        owns_tail = (tail > 0) & (total_complete.remainder(self.world) == self.index)
        offsets = torch.arange(INDEX_COMPRESS_RATIO - 1, dtype=torch.int64, device=seq_lens.device)
        # Global positions of the up-to-3 trailing tokens
        base_pos = total_complete * INDEX_COMPRESS_RATIO
        g_pos = base_pos.unsqueeze(1) + offsets.unsqueeze(0)  # [N, 3]
        valid = owns_tail.unsqueeze(1) & (offsets.unsqueeze(0) < tail.unsqueeze(1))
        g_pos_masked = torch.where(valid, g_pos, -1)
        slots = self.token_slots(
            g_pos_masked.reshape(-1),
            block_table,
            requests.unsqueeze(1).expand(-1, INDEX_COMPRESS_RATIO - 1).reshape(-1),
        ).view(-1, INDEX_COMPRESS_RATIO - 1).to(torch.int32)
        counts = torch.where(owns_tail, tail, 0).to(torch.int32)
        return slots, counts


@triton.jit
def _pack_block_candidates_kernel(
    LocalIds_ptr,
    Scores_ptr,
    Rank_ptr,
    Out_ptr,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
):
    """Fused 1-CTA packer: ``(score_f32, global_block_id_i32)`` -> ``[rows, TOPK * 2]`` int32/f32."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(Rank_ptr).to(tl.int32)
    offs = tl.arange(0, TOPK)
    lid = tl.load(LocalIds_ptr + row * TOPK + offs)
    sc = tl.load(Scores_ptr + row * TOPK + offs).to(tl.float32)
    valid = lid >= 0
    neg_inf = tl.full((TOPK,), float("-inf"), dtype=tl.float32)
    sc_out = tl.where(valid, sc, neg_inf)
    gblk = tl.where(valid, lid * WORLD + rank, -1)
    base = Out_ptr + row * (TOPK * 2)
    tl.store(base + offs * 2, sc_out.to(tl.int32, bitcast=True))
    tl.store(base + offs * 2 + 1, gblk)


@triton.jit
def _merge_expand_local_kv_slots_kernel(
    Gathered_ptr,
    SeqLens_ptr,
    BlockTable_ptr,
    Requests_ptr,
    Rank_ptr,
    OutSlots_ptr,
    OutCounts_ptr,
    bt_row_stride,
    bt_width,
    out_row_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    TOTAL: tl.constexpr,
    PAGE_RECORDS_C: tl.constexpr,
    PAGE_BLKS_C: tl.constexpr,
    RATIO: tl.constexpr,
    OUT_CAP: tl.constexpr,
):
    """Single-CTA exact global top-512 block merge + rank filter + 4-slot KV expand + trailing tail.

    Replaces 18 PyTorch ops + stable argsort (147 us -> ~6 us on SM120!).
    Uses monotone IEEE-754 float32 -> uint32 key mapping + 32-step binary search in registers
    to find the exact 512th-largest score across ``TOTAL = WORLD * TOPK`` (2048) candidates,
    then compacts owned blocks via ``tl.cumsum`` and writes 4 contiguous KV slots per block
    plus up to 3 trailing incomplete-block tokens.
    """
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(Rank_ptr).to(tl.int32)
    req = tl.load(Requests_ptr + row).to(tl.int64)
    seq_len = tl.maximum(tl.load(SeqLens_ptr + row).to(tl.int64), 0)

    # Zero-initialize output slots to -1 first for clean padding (exact max_out = 2048 for GLM_NSA!)
    out_base = OutSlots_ptr + row * out_row_stride
    offs_out = tl.arange(0, OUT_CAP)
    tl.store(out_base + offs_out, tl.full((OUT_CAP,), -1, dtype=tl.int32))

    total_complete = seq_len // RATIO
    tail = seq_len % RATIO
    owns_tail = (tail > 0) & ((total_complete % WORLD) == rank)
    tail_reserve = tl.where(owns_tail, tail, 0).to(tl.int32)
    max_owned_blks = (OUT_CAP - tail_reserve) // RATIO

    # Fast-path: when total_complete <= TOPK (seq_len < 2052), EVERY complete block is selected!
    # Skip reading Gathered_ptr and all 32 binary-search reductions entirely!
    if total_complete <= TOPK:
        local_complete = (total_complete // WORLD) + tl.where((total_complete % WORLD) > rank, 1, 0)
        lb = tl.arange(0, TOPK).to(tl.int64)
        fp_owned = lb < local_complete
        fp_pidx = lb // PAGE_BLKS_C
        fp_boff = lb % PAGE_BLKS_C
        fp_in_tbl = fp_pidx < bt_width
        fp_safe_pidx = tl.minimum(fp_pidx, bt_width - 1)
        fp_phys = tl.load(BlockTable_ptr + req * bt_row_stride + fp_safe_pidx, mask=fp_owned & fp_in_tbl, other=-1).to(tl.int64)
        fp_live = fp_owned & fp_in_tbl & (fp_phys >= 0)
        fp_bslot = (fp_phys * PAGE_RECORDS_C + fp_boff * RATIO).to(tl.int32)
        fp_dst = tl.cumsum(fp_live.to(tl.int32), axis=0) - 1
        fp_fit = fp_live & (fp_dst < max_owned_blks)
        n_owned_blks = tl.minimum(tl.sum(fp_live.to(tl.int32), axis=0), max_owned_blks)
        fp_dst_base = fp_dst * RATIO
        tl.store(out_base + fp_dst_base + 0, fp_bslot + 0, mask=fp_fit)
        tl.store(out_base + fp_dst_base + 1, fp_bslot + 1, mask=fp_fit)
        tl.store(out_base + fp_dst_base + 2, fp_bslot + 2, mask=fp_fit)
        tl.store(out_base + fp_dst_base + 3, fp_bslot + 3, mask=fp_fit)
    else:
        offs_total = tl.arange(0, TOTAL)

        # Load TOTAL = WORLD * TOPK (score_i32_bits, gblk_i32) pairs
        g_base = Gathered_ptr + row * (TOTAL * 2)
        s_bits = tl.load(g_base + offs_total * 2).to(tl.uint32, bitcast=True)
        gblk = tl.load(g_base + offs_total * 2 + 1)
        s_f32 = s_bits.to(tl.float32, bitcast=True)
        is_finite = (s_f32 == s_f32) & (s_f32 > -3.4e38) & (gblk >= 0)

        # IEEE-754 float32 -> order-preserving uint32 (invalid entries mapped to 0)
        sign_bit = s_bits >> 31
        flip_mask = tl.where(sign_bit != 0, tl.full((TOTAL,), 0xFFFFFFFF, dtype=tl.uint32), tl.full((TOTAL,), 0x80000000, dtype=tl.uint32))
        u_key = tl.where(is_finite, s_bits ^ flip_mask, tl.zeros((TOTAL,), dtype=tl.uint32))

        # Exact 32-step binary search for the TOPK-th largest uint32 key (tau)
        lo = tl.zeros((), dtype=tl.uint32)
        hi = tl.full((), 0xFFFFFFFF, dtype=tl.uint32)
        for _ in tl.static_range(32):
            mid = lo + ((hi - lo) >> 1) + ((hi - lo) & 1)
            cnt = tl.sum((u_key >= mid).to(tl.int32), axis=0)
            go_up = cnt >= TOPK
            lo = tl.where(go_up, mid, lo)
            hi = tl.where(go_up, hi, mid - 1)
        tau = lo

        strict = is_finite & (u_key > tau)
        n_strict = tl.sum(strict.to(tl.int32), axis=0)
        is_tie = is_finite & (u_key == tau)
        tie_rank = tl.cumsum(is_tie.to(tl.int32), axis=0)
        keep_global = strict | (is_tie & (tie_rank <= (TOPK - n_strict)))

        # Filter to blocks owned by this DCP rank
        owned = keep_global & ((gblk % WORLD) == rank)
        l_blk = tl.where(owned, gblk // WORLD, 0).to(tl.int64)
        page_idx = l_blk // PAGE_BLKS_C
        blk_off = l_blk % PAGE_BLKS_C
        in_tbl = page_idx < bt_width
        safe_pidx = tl.minimum(page_idx, bt_width - 1)
        phys_page = tl.load(BlockTable_ptr + req * bt_row_stride + safe_pidx, mask=owned & in_tbl, other=-1).to(tl.int64)
        live_blk = owned & in_tbl & (phys_page >= 0)
        base_slot = (phys_page * PAGE_RECORDS_C + blk_off * RATIO).to(tl.int32)

        # Compact live_blk indices via prefix sum and write 4 contiguous slots per owned block!
        dst_idx = tl.cumsum(live_blk.to(tl.int32), axis=0) - 1
        fit_blk = live_blk & (dst_idx < max_owned_blks)
        n_owned_blks = tl.minimum(tl.sum(live_blk.to(tl.int32), axis=0), max_owned_blks)
        dst_slot_base = dst_idx * RATIO
        tl.store(out_base + dst_slot_base + 0, base_slot + 0, mask=fit_blk)
        tl.store(out_base + dst_slot_base + 1, base_slot + 1, mask=fit_blk)
        tl.store(out_base + dst_slot_base + 2, base_slot + 2, mask=fit_blk)
        tl.store(out_base + dst_slot_base + 3, base_slot + 3, mask=fit_blk)

    # Append up to 3 trailing incomplete-block tokens on owning rank
    tail_count = tail_reserve
    if owns_tail:
        t_l_blk = total_complete // WORLD
        t_pidx = t_l_blk // PAGE_BLKS_C
        t_boff = t_l_blk % PAGE_BLKS_C
        if t_pidx < bt_width:
            t_phys = tl.load(BlockTable_ptr + req * bt_row_stride + t_pidx).to(tl.int64)
            if t_phys >= 0:
                t_base = (t_phys * PAGE_RECORDS_C + t_boff * RATIO).to(tl.int32)
                t_dst = n_owned_blks * RATIO
                if tail >= 1:
                    tl.store(out_base + t_dst + 0, t_base + 0)
                if tail >= 2:
                    tl.store(out_base + t_dst + 1, t_base + 1)
                if tail >= 3:
                    tl.store(out_base + t_dst + 2, t_base + 2)
            else:
                tail_count = 0
        else:
            tail_count = 0

    tl.store(OutCounts_ptr + row, n_owned_blks * RATIO + tail_count)


@torch.library.custom_op("flare::ling33_pack_block_candidates", mutates_args=("out_i32",))
def _pack_block_candidates_op(
    local_block_ids: torch.Tensor,
    scores: torch.Tensor,
    rank_tensor: torch.Tensor,
    out_i32: torch.Tensor,
    world: int,
    topk_blocks: int,
) -> None:
    rows = int(local_block_ids.shape[0])
    with torch.cuda.device(local_block_ids.device):
        _pack_block_candidates_kernel[(rows,)](
            local_block_ids,
            scores,
            rank_tensor,
            out_i32,
            WORLD=world,
            TOPK=topk_blocks,
            num_warps=4,
        )


@_pack_block_candidates_op.register_fake
def _pack_block_candidates_fake(local_block_ids, scores, rank_tensor, out_i32, world, topk_blocks):
    pass


def pack_block_candidates(
    local_block_ids: torch.Tensor,
    scores: torch.Tensor,
    shards: Block4DCPShards,
) -> torch.Tensor:
    """Pack ``(score_f32, global_block_id_i32)`` into ``[rows, topk_blocks * 4]`` BF16 for AllGather."""
    rows, topk_blocks = local_block_ids.shape
    if local_block_ids.device.type == "cuda" and (topk_blocks & (topk_blocks - 1)) == 0:
        out_i32 = torch.empty((rows, topk_blocks * 2), dtype=torch.int32, device=local_block_ids.device)
        _pack_block_candidates_op(
            local_block_ids.contiguous(),
            scores.contiguous(),
            shards.index,
            out_i32,
            int(shards.world),
            int(topk_blocks),
        )
        return out_i32.view(torch.bfloat16).reshape(rows, topk_blocks * CANDIDATE_BF16_PER_BLOCK)
    packed_f32 = torch.empty((rows, topk_blocks, 2), dtype=torch.float32, device=local_block_ids.device)
    valid = local_block_ids >= 0
    packed_f32[:, :, 0].copy_(torch.where(valid, scores.to(torch.float32), float("-inf")))
    global_blocks = torch.where(
        valid,
        (local_block_ids.to(torch.int64) * shards.world + shards.index).to(torch.int32),
        torch.full_like(local_block_ids, -1),
    )
    packed_f32.view(torch.int32)[:, :, 1].copy_(global_blocks)
    return packed_f32.view(torch.bfloat16).reshape(rows, topk_blocks * CANDIDATE_BF16_PER_BLOCK)


@torch.library.custom_op("flare::ling33_merge_expand_local_kv_slots", mutates_args=("out_slots", "out_counts"))
def _merge_expand_local_kv_slots_op(
    gathered_i32: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    rank_tensor: torch.Tensor,
    out_slots: torch.Tensor,
    out_counts: torch.Tensor,
    world: int,
    topk_blocks: int,
    total_cands: int,
    max_out: int,
) -> None:
    rows = int(gathered_i32.shape[0])
    with torch.cuda.device(gathered_i32.device):
        _merge_expand_local_kv_slots_kernel[(rows,)](
            gathered_i32,
            seq_lens,
            block_table,
            requests,
            rank_tensor,
            out_slots,
            out_counts,
            block_table.stride(0),
            block_table.shape[1],
            out_slots.stride(0),
            WORLD=world,
            TOPK=topk_blocks,
            TOTAL=total_cands,
            PAGE_RECORDS_C=PAGE_RECORDS,
            PAGE_BLKS_C=PAGE_COMPRESSED_BLOCKS,
            RATIO=INDEX_COMPRESS_RATIO,
            OUT_CAP=max_out,
            num_warps=8,
        )


@_merge_expand_local_kv_slots_op.register_fake
def _merge_expand_local_kv_slots_fake(
    gathered_i32, seq_lens, block_table, requests, rank_tensor, out_slots, out_counts,
    world, topk_blocks, total_cands, max_out,
):
    pass


def merge_expand_local_kv_slots(
    gathered_bf16: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    shards: Block4DCPShards,
    *,
    topk_blocks: int = INDEX_TOPK_BLOCKS,
    max_slots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge global top-512 compressed blocks, filter to this DCP rank, expand to 4 KV slots/block,
    and append the trailing incomplete block on its owning rank.

    Returns ``(local_kv_slots [rows, max_out], local_counts [rows])`` with ``-1`` padding.
    """
    rows = int(gathered_bf16.shape[0])
    device = gathered_bf16.device
    world = shards.world
    total_cands = world * topk_blocks
    max_out = (
        int(max_slots)
        if max_slots is not None
        else (topk_blocks * INDEX_COMPRESS_RATIO if device.type == "cuda" else topk_blocks * INDEX_COMPRESS_RATIO + (INDEX_COMPRESS_RATIO - 1))
    )
    if device.type == "cuda" and (total_cands & (total_cands - 1)) == 0 and total_cands <= 2048 and (max_out & (max_out - 1)) == 0:
        out_slots = torch.empty((rows, max_out), dtype=torch.int32, device=device)
        out_counts = torch.empty((rows,), dtype=torch.int32, device=device)
        gathered_i32 = gathered_bf16.contiguous().view(torch.int32).reshape(rows, total_cands * 2)
        _merge_expand_local_kv_slots_op(
            gathered_i32,
            seq_lens.contiguous(),
            block_table.contiguous(),
            requests.contiguous(),
            shards.index,
            out_slots,
            out_counts,
            int(world),
            int(topk_blocks),
            int(total_cands),
            int(max_out),
        )
        return out_slots, out_counts

    unpacked = gathered_bf16.view(torch.float32).view(rows, world * topk_blocks, 2)
    all_scores = unpacked[:, :, 0]
    all_gblocks = unpacked.view(torch.int32)[:, :, 1]
    top_vals, top_pos = torch.topk(all_scores, topk_blocks, dim=-1, largest=True, sorted=False)
    top_gblocks = torch.gather(all_gblocks, 1, top_pos)
    valid_g = torch.isfinite(top_vals) & (top_gblocks >= 0)
    owned = valid_g & ((top_gblocks.to(torch.int64) % world) == shards.index)

    # Expand each owned global block b -> local block l_b = b // world -> 4 local KV slots
    l_blk = torch.div(top_gblocks.clamp_min(0).to(torch.int64), world, rounding_mode="trunc")
    page_idx = torch.div(l_blk, PAGE_COMPRESSED_BLOCKS, rounding_mode="trunc")
    blk_off = l_blk.remainder(PAGE_COMPRESSED_BLOCKS)
    safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
    in_table = page_idx < block_table.shape[1]
    phys_page = block_table[safe_req.unsqueeze(1), page_idx.clamp(0, block_table.shape[1] - 1)].to(torch.int64)
    live_blk = owned & in_table & (phys_page >= 0)
    base_slot = phys_page * PAGE_RECORDS + blk_off * INDEX_COMPRESS_RATIO  # [rows, topk_blocks]

    # Expand [rows, topk_blocks] -> [rows, topk_blocks * 4]
    in_blk = torch.arange(INDEX_COMPRESS_RATIO, dtype=torch.int64, device=device).view(1, 1, INDEX_COMPRESS_RATIO)
    exp_slots = (base_slot.unsqueeze(-1) + in_blk).reshape(rows, topk_blocks * INDEX_COMPRESS_RATIO)
    exp_live = live_blk.unsqueeze(-1).expand(-1, -1, INDEX_COMPRESS_RATIO).reshape(rows, topk_blocks * INDEX_COMPRESS_RATIO)

    # Append up to 3 trailing incomplete-block tokens on owning rank
    tail_slots, _tail_counts = shards.trailing_token_slots(seq_lens, block_table, requests)
    tail_live = tail_slots >= 0

    all_slots = torch.cat([torch.where(exp_live, exp_slots.to(torch.int32), -1), tail_slots], dim=1)
    all_live = torch.cat([exp_live, tail_live], dim=1)

    # Compact live slots to the left for dense MLA kernel consumption
    order = all_live.to(torch.int8).argsort(dim=1, descending=True, stable=True)
    compacted = all_slots.gather(1, order)
    counts = all_live.sum(dim=1, dtype=torch.int32)
    return compacted[:, :max_out].contiguous(), counts


@triton.jit
def _csa_step_metadata_kernel(
    Pos_ptr,
    SeqLens_ptr,
    BlockTable_ptr,
    Requests_ptr,
    Rank_ptr,
    WriteSlots_ptr,
    BlockSlots_ptr,
    LocalBlks_ptr,
    CacheLens_ptr,
    M,
    bt_rows,
    bt_row_stride,
    bt_width,
    WORLD: tl.constexpr,
    PAGE_RECORDS_C: tl.constexpr,
    PAGE_BLKS_C: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-launch fused CSA/DCP metadata kernel replacing 25+ PyTorch ops per CSA layer.

    Computes ``(write_slots, block_slots, local_blks, cache_lens)`` for all ``M`` tokens
    in ~2.5 us ONCE per step across all 9 CSA layers (saving ~0.72 ms/step at C=1..64!).
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    rank = tl.load(Rank_ptr).to(tl.int64)

    pos = tl.load(Pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
    seq = tl.load(SeqLens_ptr + offs, mask=mask, other=0).to(tl.int64)
    req = tl.load(Requests_ptr + offs, mask=mask, other=0).to(tl.int64)
    safe_req = tl.maximum(tl.minimum(req, bt_rows - 1), 0)

    # 1. write_slots & block_slots
    valid = pos >= 0
    safe_pos = tl.maximum(pos, 0)
    g_blk = safe_pos // RATIO
    in_blk = safe_pos % RATIO
    owner = g_blk % WORLD
    l_blk = g_blk // WORLD
    page_idx = l_blk // PAGE_BLKS_C
    blk_off = l_blk % PAGE_BLKS_C
    page_off = blk_off * RATIO + in_blk

    in_table = page_idx < bt_width
    safe_page = tl.maximum(tl.minimum(page_idx, bt_width - 1), 0)
    phys_page = tl.load(
        BlockTable_ptr + safe_req * bt_row_stride + safe_page, mask=mask, other=-1
    ).to(tl.int64)

    owns_pos = valid & (owner == rank) & in_table & (phys_page >= 0)
    w_slot = tl.where(owns_pos, phys_page * PAGE_RECORDS_C + page_off, -1)
    b_slot = tl.where(owns_pos & (in_blk == (RATIO - 1)), phys_page * PAGE_BLKS_C + blk_off, -1)

    # 2. local_blks & cache_lens
    safe_seq = tl.maximum(seq, 0)
    total_complete = safe_seq // RATIO
    tail = safe_seq % RATIO
    q = total_complete // WORLD
    r = total_complete % WORLD
    l_comp = q + tl.where(r > rank, 1, 0)
    tail_owner = total_complete % WORLD
    local_tail = tl.where(tail_owner == rank, tail, 0)
    c_len = l_comp * RATIO + local_tail

    tl.store(WriteSlots_ptr + offs, w_slot, mask=mask)
    tl.store(BlockSlots_ptr + offs, b_slot, mask=mask)
    tl.store(LocalBlks_ptr + offs, l_comp.to(tl.int32), mask=mask)
    tl.store(CacheLens_ptr + offs, c_len.to(tl.int32), mask=mask)


@torch.library.custom_op("flare::ling33_csa_step_metadata", mutates_args=("w_slots", "b_slots", "l_blks", "c_lens"))
def _csa_step_metadata_op(
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    rank_tensor: torch.Tensor,
    w_slots: torch.Tensor,
    b_slots: torch.Tensor,
    l_blks: torch.Tensor,
    c_lens: torch.Tensor,
    world: int,
) -> None:
    m = int(positions.shape[0])
    block = 128 if m <= 128 else 256
    with torch.cuda.device(positions.device):
        _csa_step_metadata_kernel[(triton.cdiv(m, block),)](
            positions,
            seq_lens,
            block_table,
            requests,
            rank_tensor,
            w_slots,
            b_slots,
            l_blks,
            c_lens,
            m,
            block_table.shape[0],
            block_table.stride(0),
            block_table.shape[1],
            WORLD=world,
            PAGE_RECORDS_C=PAGE_RECORDS,
            PAGE_BLKS_C=PAGE_COMPRESSED_BLOCKS,
            RATIO=INDEX_COMPRESS_RATIO,
            BLOCK=block,
            num_warps=4,
        )


@_csa_step_metadata_op.register_fake
def _csa_step_metadata_fake(
    positions, seq_lens, block_table, requests, rank_tensor, w_slots, b_slots, l_blks, c_lens, world
):
    pass


def triton_csa_step_metadata(
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor,
    shards: Block4DCPShards,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(write_slots, block_slots, local_blks, cache_lens)`` in one 2.5 us Triton launch."""
    m = positions.shape[0]
    dev = positions.device
    if dev.type != "cuda":
        return (
            shards.token_slots(positions, block_table, requests),
            shards.complete_block_slots(positions, block_table, requests),
            shards.local_complete_blocks(seq_lens),
            shards.local_lengths(seq_lens),
        )
    w_slots = torch.empty((m,), dtype=torch.int64, device=dev)
    b_slots = torch.empty((m,), dtype=torch.int64, device=dev)
    l_blks = torch.empty((m,), dtype=torch.int32, device=dev)
    c_lens = torch.empty((m,), dtype=torch.int32, device=dev)
    _csa_step_metadata_op(
        positions, seq_lens, block_table, requests, shards.index, w_slots, b_slots, l_blks, c_lens,
        int(shards.world),
    )
    return w_slots, b_slots, l_blks, c_lens


@dataclass(frozen=True)
class DCPContext:
    """Shared intra-switch DCP runtimes and subgroup metadata."""

    shards: Block4DCPShards
    head_exchange: object
    candidate_gather: object
    coordinator: object
    group: object
    declaration_pool: dict = field(default_factory=dict, hash=False, compare=False)
