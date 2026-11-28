# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Exercise the symmetric import walk with different allocator capacities on four TP ranks."""

from array import array
from datetime import timedelta
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation import decode
from decoupled_engine.srt.disaggregation.late_d import (
    ADMITTED,
    HELD,
    LateDConfig,
    LateDDecode,
)
from decoupled_engine.srt.disaggregation.symmetric.consensus import RankConsensus
from decoupled_engine.srt.disaggregation.symmetric.import_queue import ImportQueue
from decoupled_engine.srt.disaggregation.symmetric.late_d_sym import SymReaderPort
from decoupled_engine.srt.managers.schedule_batch import Req
from decoupled_engine.srt.sampling.sampling_params import SamplingParams


def _run_walk(rank, init_file):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=8),
    )
    try:
        _check_walk(rank)
    finally:
        dist.destroy_process_group()


def _check_walk(rank):
    capacities = {"kv": 130048 if rank >= 2 else 65536, "row": 2}
    begun = []
    consensus = RankConsensus(dist.group.WORLD, 4)
    queue = ImportQueue(
        SimpleNamespace(begin_import=lambda mark, rid, pages: begun.append(rid)),
        num_active_reqs=lambda: 0,
        stream_output=lambda *args: None,
        req_to_token_pool=SimpleNamespace(
            available_size=lambda: capacities["row"], req_to_token=torch.empty(0)
        ),
        token_to_kv_pool_allocator=SimpleNamespace(
            available_size=lambda: capacities["kv"]
        ),
        tree_cache=SimpleNamespace(evictable_size=lambda: 0),
        metadata_buffers=None,
        req_to_metadata_buffer_idx_allocator=None,
        num_reserved_decode_tokens=0,
        max_total_num_tokens=140000,
        page_size=256,
        rank_consensus=consensus,
        prefix_reuse=False,
        budget_fraction=0,
        swa_tail_import=False,
    )
    port = SymReaderPort(queue, is_leader=rank == 0)
    late = LateDDecode(port, LateDConfig(claim_iters=1))
    queue.enable_late_d(late, port, aux_reserve=0)

    def request(room, length):
        req = Req(
            rid=f"import-{room}",
            origin_input_text="",
            origin_input_ids=array("q", [1]) * length,
            sampling_params=SamplingParams(temperature=0, max_new_tokens=4),
        )
        req.import_mark = SimpleNamespace(
            transfer_id=room, expected_tokens=length, owner_addr="P"
        )
        return req

    long = request(1, 73984)
    queue.add(long)
    assert queue.admit_pending() == 0 and consensus.stats_rounds == 0  # all DEFERRED
    queue.pending[0].late_d_state = ADMITTED
    queue.pending[0].late_d_admit_order = 1

    # Cross the ordinary next-tick request broadcast after each fit decision. Without
    # group admission, ranks 2/3 enter _reserve_state_slots and ranks 0/1 reach this broadcast.
    def tick(expected):
        admitted = queue.admit_pending()
        dist.broadcast(torch.tensor([0], dtype=torch.int32), src=0)
        assert admitted == expected

    tick(0)
    assert queue.pending[0].late_d_state == HELD and not begun
    tick(0)
    assert late.claim is queue.pending[0] and late.claim_memory_blocked

    capacities["kv"] = 130048
    capacities["row"] = int(rank >= 2)
    tick(0)
    assert queue.stats_late_gate["no_req_slot"] == 1 and not begun

    # The advertised capacity can be adequate, yet allocating the fresh suffix can
    # fail. No BEGIN is visible and every rank must release its row and any new pages.
    capacities["row"] = 2
    queue.export_aux_reserve = 1
    queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
        available_size=lambda: 1 if rank < 2 else 2
    )
    tick(0)
    assert queue.stats_late_gate["no_aux"] == 1 and not begun
    queue.req_to_metadata_buffer_idx_allocator = None
    rows, pages, states = set(), set(), set()

    def alloc_row(reqs):
        [req] = reqs
        assert not rows and req.req_pool_idx is None
        assert not states
        rows.add(1)
        states.add(1)
        req.kv.mamba_pool_idx = torch.tensor(1)
        req.req_pool_idx = 1
        return [1]

    def free_row(req):
        rows.remove(req.req_pool_idx)
        req.req_pool_idx = None

    def free_mamba(req):
        states.remove(req.kv.mamba_pool_idx.item())
        req.kv.mamba_pool_idx = None

    def allocate(allocator, *, req, **kwargs):
        if rank < 2 and not allow_everywhere:
            return None
        pages.add(1)
        return torch.tensor([1])

    def free_pages(loc):
        pages.remove(int(loc.item()))

    queue.req_to_token_pool.alloc = alloc_row
    queue.req_to_token_pool.free = free_row
    queue.req_to_token_pool.free_mamba_cache = free_mamba
    queue.req_to_token_pool.write = lambda *_: None
    queue.token_to_kv_pool_allocator.free = free_pages
    queue._local_state_indices = lambda *_: {}
    allow_everywhere = False
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(decode, "alloc_for_decode_prealloc", allocate)
        tick(0)
        assert not rows and not pages and not states and not begun
        assert long.req_pool_idx is None and not long.kv.holds_mamba
        assert long.kv_committed_len == long.kv.kv_allocated_len == 0
        assert queue.stats_prealloc_retries == 1
        allow_everywhere = True
        tick(1)
    assert rows == pages == states == {1}
    assert not queue.pending and set(queue.active) == {1} and begun == ["import-1"]
    rounds = consensus.stats_rounds
    tick(0)
    assert consensus.stats_rounds == rounds

    # Several held entries consume one budget vote until the allocator changes.
    capacities["kv"] = 0
    for room in (2, 3):
        queue.add(request(room, 2048))
        queue.pending[-1].late_d_state = ADMITTED
        queue.pending[-1].late_d_admit_order = room
    tick(0)
    assert consensus.stats_rounds == rounds + 1
    assert all(entry.late_d_state == HELD for entry in queue.pending)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU TP requires Gloo")
def test_four_ranks_retry_and_commit_the_same_import(tmp_path):
    torch.multiprocessing.start_processes(
        _run_walk,
        args=(str(tmp_path / "store"),),
        nprocs=4,
        join=True,
        start_method="fork",
    )
