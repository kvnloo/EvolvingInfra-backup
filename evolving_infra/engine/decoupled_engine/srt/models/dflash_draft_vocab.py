# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""A draft-only candidate head over a ranked subset of the vocabulary.

DFlash2 drafts take their candidates from the target's LM head: every drafted hidden state is
projected over the whole vocabulary and the top-k ids are kept. With
SGLANG_PEAR_DRAFT_VOCAB_SIZE=S the projection and the top-k run over S rows of the head only. The
subset is the first S ids of a ranking: the tokenizer's added tokens, then the ids seen in the
deployment's outputs by count, then every other id in ascending order (byte-pair merge order). Its
ids, sorted, are cut into tp equal chunks and tensor-parallel rank r keeps the head rows of chunk r,
so every rank projects S / tp rows whatever shard of the head an id lives on. Rows that live on
another rank's shard are broadcast once, when the head is attached, before graph capture. Each rank
takes its local top-k, maps it to full-vocabulary ids, and the ranks merge their candidates as the
whole-vocabulary path does (all-gather of k values per rank, then a top-k).

With SGLANG_PEAR_DRAFT_FP8_HEAD=1 the kept rows are stored as block-scaled FP8 (128 x 128 weight
blocks) and projected with the engine's block-FP8 GEMM.

The target's verify keeps its own head over the whole vocabulary. The drafts reach the output only
through the acceptance test, so the output keeps the target's distribution.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Callable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

DEFAULT_RANKING = os.path.join(os.path.dirname(__file__), "dflash_draft_vocab_pear.json")
# Rows broadcast per collective while the head is gathered; bounds the temporary buffer.
_GATHER_ROWS = 8192


def load_ranking(path: str) -> Tuple[List[int], List[int]]:
    """(always_ids, ranked_ids) of a ranking file."""
    with open(path) as f:
        data = json.load(f)
    return [int(i) for i in data.get("always_ids", [])], [int(i) for i in data["ranked_ids"]]


def subset_ids(
    size: int, num_ids: int, always_ids: Sequence[int], ranked_ids: Sequence[int]
) -> torch.Tensor:
    """The first `size` ids of the ranking over [0, num_ids), sorted ascending (int64, CPU).

    The ranking is always_ids, then ranked_ids, then every remaining id in ascending order.
    """
    size = min(int(size), int(num_ids))
    chosen = torch.zeros(int(num_ids), dtype=torch.bool)
    have = 0
    for i in list(always_ids) + list(ranked_ids):
        if have >= size:
            break
        if 0 <= i < num_ids and not bool(chosen[i]):
            chosen[i] = True
            have += 1
    if have < size:
        free = torch.nonzero(~chosen, as_tuple=False).reshape(-1)[: size - have]
        chosen[free] = True
    return torch.nonzero(chosen, as_tuple=False).reshape(-1)


def shard_ranges(lm_head: torch.nn.Module, tp_size: int) -> Tuple[List[int], List[int]]:
    """(first id, number of ids) of every rank's shard of a vocab-parallel head."""
    starts, sizes = [], []
    for r in range(tp_size):
        s = lm_head._get_indices(
            lm_head.num_embeddings_padded,
            lm_head.org_vocab_size_padded,
            lm_head.num_embeddings,
            lm_head.org_vocab_size,
            r,
            tp_size,
        )
        starts.append(int(s.org_vocab_start_index))
        sizes.append(int(s.num_org_elements))
    return starts, sizes


def rows_per_rank(vocab_rows: int, num_ids: int, tp_size: int) -> int:
    """Rows each rank keeps for SGLANG_PEAR_DRAFT_VOCAB_SIZE=vocab_rows (0: no subset)."""
    if vocab_rows <= 0:
        return 0
    total = min(int(vocab_rows), int(num_ids))
    return (total - total % tp_size) // tp_size


def rank_chunk(ids: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """Chunk `rank` of `world` equal chunks of the sorted ids."""
    per = ids.numel() // world
    return ids[rank * per : (rank + 1) * per]


def gather_head_rows(
    shard_weight: torch.Tensor,
    shard_starts: Sequence[int],
    shard_sizes: Sequence[int],
    chunk_ids: Sequence[torch.Tensor],
    rank: int,
    broadcast: Callable[[torch.Tensor, int], torch.Tensor],
    piece_rows: int = _GATHER_ROWS,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rows of the full head for this rank's chunk, gathered from the vocab-parallel shards
    (into `out` when it is given).

    shard_weight holds this rank's shard (row i is id shard_starts[rank] + i). Rows a rank owns
    are copied locally. Every rank calls this with the same chunks, so the ranks run the same
    broadcasts in the same order: for each shard owner, the ids of its shard that other ranks'
    chunks hold, in pieces of piece_rows rows.
    """
    world = len(shard_starts)
    device = shard_weight.device
    mine = chunk_ids[rank].to(device)
    if out is None:
        out = shard_weight.new_empty((mine.numel(), shard_weight.shape[1]))
    lo, hi = shard_starts[rank], shard_starts[rank] + shard_sizes[rank]
    own = (mine >= lo) & (mine < hi)
    if bool(own.any()):
        out[own] = shard_weight.index_select(0, mine[own] - lo)
    for owner in range(world):
        lo, hi = shard_starts[owner], shard_starts[owner] + shard_sizes[owner]
        others = [c for r, c in enumerate(chunk_ids) if r != owner]
        wanted = torch.cat(others) if others else chunk_ids[0][:0]
        held = wanted[(wanted >= lo) & (wanted < hi)]
        for p0 in range(0, held.numel(), piece_rows):
            piece = held[p0 : p0 + piece_rows].to(device)
            if owner == rank:
                buf = shard_weight.index_select(0, piece - lo).contiguous()
            else:
                buf = shard_weight.new_empty((piece.numel(), shard_weight.shape[1]))
            buf = broadcast(buf, owner)
            if owner == rank:
                continue
            keep = torch.isin(piece, mine)
            if bool(keep.any()):
                dest = torch.searchsorted(mine, piece[keep])
                out.index_copy_(0, dest, buf[keep])
    return out


class DraftVocabHead:
    """This rank's rows of the draft-only head: `topk(hidden, k)` -> full-vocabulary ids and logits."""

    def __init__(
        self,
        rows: torch.Tensor,
        ids: torch.Tensor,
        *,
        fp8: bool,
    ) -> None:
        self.ids = ids.to(rows.device, torch.int64).contiguous()
        self.size = int(rows.shape[0])
        self.weight: Optional[torch.Tensor] = None
        self.fp8_weight: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if fp8:
            from decoupled_engine.srt.models.dflash_draft_fp8 import quantize_block_fp8

            self.fp8_weight = quantize_block_fp8(rows)
        else:
            self.weight = rows.contiguous()
        self.dtype = rows.dtype

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.fp8_weight is not None:
            from decoupled_engine.srt.models.dflash_draft_fp8 import block_fp8_linear

            return block_fp8_linear(hidden.to(self.dtype), *self.fp8_weight)
        return torch.matmul(hidden.to(self.dtype), self.weight.T)

    def topk(
        self, hidden: torch.Tensor, k: int, topk_fn: Callable
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(full-vocabulary ids [N, k] int64, logits [N, k]) of this rank's rows."""
        vals, sub = topk_fn(self.project(hidden).contiguous(), k)
        return self.ids[sub.long()], vals

    def nbytes(self) -> int:
        tensors = [self.ids] + (
            list(self.fp8_weight) if self.fp8_weight is not None else [self.weight]
        )
        return sum(t.numel() * t.element_size() for t in tensors)


def build_draft_vocab_head(
    lm_head: torch.nn.Module,
    *,
    vocab_rows: int,
    fp8: bool,
    ranking_path: str,
    tp_rank: int,
    tp_size: int,
    broadcast: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[DraftVocabHead]:
    """The draft-only head of this rank, or None when it would equal the target's head.

    vocab_rows: rows kept over all ranks (0 keeps the whole vocabulary, for an FP8 copy of it).
    out: a buffer reserved for this rank's rows (rows_per_rank(...) x hidden, the head's dtype),
    so that the rows take no memory beyond what was reserved; ignored when it does not fit.
    """
    weight = lm_head.weight
    num_ids = int(lm_head.org_vocab_size)
    if tp_size == 1:
        starts, sizes = [0], [num_ids]
    else:
        starts, sizes = shard_ranges(lm_head, tp_size)
        shard = lm_head.shard_indices
        if (starts[tp_rank], sizes[tp_rank]) != (
            int(shard.org_vocab_start_index),
            int(shard.num_org_elements),
        ):
            raise RuntimeError(
                "DFlash draft vocabulary head: the LM head is not sharded over the "
                f"tensor-parallel group of size {tp_size}"
            )
    total = num_ids if vocab_rows <= 0 else min(int(vocab_rows), num_ids)
    total -= total % tp_size
    if fp8 and ((total // tp_size) % 128 or weight.shape[1] % 128):
        if tp_rank == 0:
            logger.warning(
                "DFlash draft vocabulary head: FP8 needs a multiple of 128 rows per rank "
                "and a hidden size divisible by 128 (rows per rank %d, hidden %d); keeping BF16.",
                total // tp_size,
                weight.shape[1],
            )
        fp8 = False
    if total >= num_ids and not fp8:
        return None
    always_ids, ranked_ids = load_ranking(ranking_path) if total < num_ids else ([], [])
    ids = subset_ids(total, num_ids, always_ids, ranked_ids)
    chunks = [rank_chunk(ids, r, tp_size) for r in range(tp_size)]
    if out is not None and (
        tuple(out.shape) != (chunks[tp_rank].numel(), weight.shape[1]) or out.dtype != weight.dtype
    ):
        out = None
    if tp_size == 1:
        local = chunks[0].to(weight.device)
        rows = torch.index_select(weight, 0, local, out=out) if out is not None else weight.index_select(0, local)
    else:
        assert broadcast is not None, "a tensor-parallel head needs the group's broadcast"
        rows = gather_head_rows(weight, starts, sizes, chunks, tp_rank, broadcast, out=out)
    with torch.no_grad():
        head = DraftVocabHead(rows, chunks[tp_rank], fp8=fp8)
    del rows
    if tp_rank == 0:
        logger.info(
            "DFlash draft vocabulary head: %d of %d ids, %d rows per rank (%s), %.1f MiB per rank",
            total,
            num_ids,
            head.size,
            "block FP8" if fp8 else str(head.dtype).replace("torch.", ""),
            head.nbytes() / 2**20,
        )
    return head


def build_ranking(texts: Sequence[str], tokenizer, vocab_size: int) -> dict:
    """A ranking file's content from output texts: their token ids by count, then id."""
    import collections

    counts = collections.Counter()
    for text in texts:
        counts.update(tokenizer(text, add_special_tokens=False)["input_ids"])
    ranked = [i for i, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    always = sorted(int(i) for i in tokenizer.added_tokens_decoder if int(i) < vocab_size)
    return {
        "rule": "ranked_ids: count descending, then id ascending; always_ids: the tokenizer's added tokens",
        "vocab_size": vocab_size,
        "tokens": sum(counts.values()),
        "always_ids": always,
        "ranked_ids": ranked,
        "counts": [counts[i] for i in ranked],
    }


def main(argv=None) -> None:
    """python -m decoupled_engine.srt.models.dflash_draft_vocab --requests R.jsonl --tokenizer DIR --out F.json

    Ranks the token ids of the requests' recorded outputs (the "output_text" of each line).
    """
    import argparse
    import hashlib

    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("--requests", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--source", default="")
    args = parser.parse_args(argv)
    with open(args.requests, "rb") as f:
        raw = f.read()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    data = build_ranking(
        [r["output_text"] for r in rows],
        AutoTokenizer.from_pretrained(args.tokenizer),
        args.vocab_size,
    )
    data = {"source": args.source, "requests_sha256": hashlib.sha256(raw).hexdigest(), **data}
    with open(args.out, "w") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
