# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The DFlash2 draft vocabulary head (srt/models/dflash_draft_vocab.py), on CPU.

The module is loaded from its source file. A tensor-parallel group is simulated with one thread
per rank and a broadcast that passes tensors between them.
"""
import importlib.util
import json
from pathlib import Path
import threading

import pytest

torch = pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")

MODELS = Path(__file__).resolve().parents[2] / "evolving_infra/engine/decoupled_engine/srt/models"


def load():
    spec = importlib.util.spec_from_file_location("dflash_draft_vocab", MODELS / "dflash_draft_vocab.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dv = load()


class FakeGroup:
    """Broadcast between the threads of `world` simulated ranks."""

    def __init__(self, world):
        self.barrier = threading.Barrier(world)
        self.slot = None

    def broadcast(self, rank):
        def run(tensor, src):
            if rank == src:
                self.slot = tensor.clone()
            self.barrier.wait()
            if rank != src:
                tensor.copy_(self.slot)
            self.barrier.wait()
            return tensor

        return run


def run_ranks(world, fn):
    results, errors = [None] * world, []

    def target(rank):
        try:
            results[rank] = fn(rank)
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=target, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def test_subset_takes_always_then_ranked_then_ascending_ids():
    ids = dv.subset_ids(8, 100, always_ids=[99, 98], ranked_ids=[50, 7, 50, 3])
    assert ids.tolist() == [0, 1, 2, 3, 7, 50, 98, 99]
    assert dv.subset_ids(3, 100, [99], [50, 7]).tolist() == [7, 50, 99]
    assert dv.subset_ids(200, 10, [], [3]).tolist() == list(range(10))


def test_chunks_split_the_sorted_subset_evenly():
    ids = torch.arange(0, 40, 2)
    chunks = [dv.rank_chunk(ids, r, 4) for r in range(4)]
    assert [c.numel() for c in chunks] == [5] * 4
    assert torch.equal(torch.cat(chunks), ids)


@pytest.mark.parametrize("world", [2, 4])
def test_each_rank_gathers_its_chunk_rows_from_the_shards(world):
    vocab, hidden = 64 * world, 16
    full = torch.randn(vocab, hidden)
    per = vocab // world
    starts, sizes = [r * per for r in range(world)], [per] * world
    # A subset concentrated in the first shard, as a real ranking is.
    ids = dv.subset_ids(8 * world, vocab, [vocab - 1], list(range(0, per, 3)))
    chunks = [dv.rank_chunk(ids, r, world) for r in range(world)]
    group = FakeGroup(world)
    rows = run_ranks(
        world,
        lambda r: dv.gather_head_rows(
            full[starts[r] : starts[r] + per].clone(), starts, sizes, chunks, r,
            group.broadcast(r), piece_rows=5,
        ),
    )
    for r in range(world):
        assert torch.equal(rows[r], full[chunks[r]])


def test_merged_rank_topk_equals_the_topk_over_the_subset():
    torch.manual_seed(0)
    vocab, hidden, world, k = 256, 32, 4, 8
    full = torch.randn(vocab, hidden)
    hidden_states = torch.randn(5, hidden)
    ids = dv.subset_ids(96, vocab, [255], list(range(100, 140)))
    per_rank = []
    for r in range(world):
        chunk = dv.rank_chunk(ids, r, world)
        head = dv.DraftVocabHead(full[chunk], chunk, fp8=False)
        per_rank.append(head.topk(hidden_states, k, lambda x, k: torch.topk(x, k, dim=-1)))
    gathered_ids = torch.cat([i for i, _ in per_rank], dim=-1)
    gathered_vals = torch.cat([v.float() for _, v in per_rank], dim=-1)
    top_vals, sel = torch.topk(gathered_vals, k, dim=-1)
    merged = torch.gather(gathered_ids, -1, sel)
    logits = hidden_states @ full.T
    masked = torch.full_like(logits, float("-inf"))
    masked[:, ids] = logits[:, ids]
    ref_vals, ref_ids = torch.topk(masked, k, dim=-1)
    assert torch.equal(merged, ref_ids)
    assert torch.allclose(top_vals, ref_vals)


class FakeHead(torch.nn.Module):
    """A vocab-parallel LM head shard with the attributes build_draft_vocab_head reads."""

    def __init__(self, full, rank, world):
        super().__init__()
        vocab = full.shape[0]
        self.org_vocab_size = self.num_embeddings = vocab
        self.org_vocab_size_padded = self.num_embeddings_padded = vocab
        self.world = world
        start, size = self._range(rank)
        self.weight = torch.nn.Parameter(full[start : start + size].clone(), requires_grad=False)
        self.shard_indices = type("S", (), {"org_vocab_start_index": start, "num_org_elements": size})()

    def _range(self, rank):
        per = self.org_vocab_size // self.world
        return rank * per, per

    def _get_indices(self, _padded, _org_padded, _vocab, _org, rank, _world):
        start, size = self._range(rank)
        return type("S", (), {"org_vocab_start_index": start, "num_org_elements": size})()


def test_build_spreads_the_subset_over_the_ranks(tmp_path):
    vocab, hidden, world = 512, 16, 4
    full = torch.randn(vocab, hidden)
    ranking = tmp_path / "rank.json"
    ranking.write_text(json.dumps({"always_ids": [511], "ranked_ids": [3, 200, 300, 400]}))
    group = FakeGroup(world)
    heads = run_ranks(
        world,
        lambda r: dv.build_draft_vocab_head(
            FakeHead(full, r, world), vocab_rows=64, fp8=False, ranking_path=str(ranking),
            tp_rank=r, tp_size=world, broadcast=group.broadcast(r),
        ),
    )
    ids = dv.subset_ids(64, vocab, [511], [3, 200, 300, 400])
    assert {3, 200, 300, 400, 511} <= set(ids.tolist())
    for r, head in enumerate(heads):
        chunk = dv.rank_chunk(ids, r, world)
        assert head.size == 16
        assert torch.equal(head.ids, chunk)
        assert torch.equal(head.weight, full[chunk])


@pytest.mark.parametrize("world", [1, 4])
def test_build_fills_the_reserved_buffer(tmp_path, world):
    vocab, hidden = 512, 16
    full = torch.randn(vocab, hidden)
    ranking = tmp_path / "rank.json"
    ranking.write_text(json.dumps({"always_ids": [511], "ranked_ids": [3, 200, 300, 400]}))
    rows = dv.rows_per_rank(64, vocab, world)
    buffers = [torch.empty(rows, hidden) for _ in range(world)]
    group = FakeGroup(world)
    heads = run_ranks(
        world,
        lambda r: dv.build_draft_vocab_head(
            FakeHead(full, r, world), vocab_rows=64, fp8=False, ranking_path=str(ranking),
            tp_rank=r, tp_size=world, broadcast=group.broadcast(r), out=buffers[r],
        ),
    )
    ids = dv.subset_ids(64, vocab, [511], [3, 200, 300, 400])
    for r, head in enumerate(heads):
        assert head.weight.data_ptr() == buffers[r].data_ptr()
        assert torch.equal(head.weight, full[dv.rank_chunk(ids, r, world)])


def test_build_keeps_the_target_head_without_a_subset_or_fp8(tmp_path):
    full = torch.randn(64, 8)
    head = dv.build_draft_vocab_head(
        FakeHead(full, 0, 1), vocab_rows=0, fp8=False, ranking_path=str(tmp_path / "unused"),
        tp_rank=0, tp_size=1,
    )
    assert head is None


def test_bundled_ranking_is_pear_explore_outputs():
    data = json.loads(Path(dv.DEFAULT_RANKING).read_text())
    ranked, counts = data["ranked_ids"], data["counts"]
    assert data["requests_sha256"] == "bb1425346dc44b1119caa42d11003a36a35a70c575daaa5e3cd15e08d129dd25"
    assert len(set(ranked)) == len(ranked) == len(counts)
    assert all(0 <= i < data["vocab_size"] for i in ranked)
    assert all((-a, i) < (-b, j) for (a, i), (b, j) in zip(zip(counts, ranked), zip(counts[1:], ranked[1:])))
    assert sum(counts) == data["tokens"]
    # The tokenizer's added tokens: chat, think and stop tokens.
    assert data["always_ids"] == list(range(248044, 248077))
