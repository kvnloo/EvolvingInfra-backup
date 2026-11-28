# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Four native TP schedulers make one PEAR decode retraction decision under skew."""

from datetime import timedelta
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.symmetric.consensus import RankConsensus
from decoupled_engine.srt.managers import schedule_batch as sb
from decoupled_engine.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from decoupled_engine.srt.speculative.spec_info import SpeculativeAlgorithm


def exercise(rank, rendezvous, original=False):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=6),
    )
    try:
        run_cases(rank, original)
    finally:
        dist.destroy_process_group()


def run_cases(rank, original):
    from unittest.mock import patch

    peers = RankConsensus(dist.group.WORLD, 4)
    alloc = PagedTokenToKVPoolAllocator(4096, 256, torch.float16, "cpu", None, False)

    def free(n):
        alloc.free_pages = torch.arange(n // 256)

    reclaim, discarded = [], []
    tree = SimpleNamespace(
        token_to_kv_pool_allocator=alloc,
        tree_core=SimpleNamespace(pear_gdn=True),
        supports_prefix_sharing=lambda: True,
        evict_for_alloc=lambda params: reclaim.append(params.num_tokens),
        discard_kv_cache_backup=discarded.append,
    )

    def batch_for(count, committed, allocated, saved=True):
        reqs = [
            SimpleNamespace(
                backup_fails=not saved and rank == 2,
                reset_for_retract=lambda: None,
                rid=f"r{i}",
                priority=0,
                beam_group=None,
                output_ids=[7],
                origin_input_ids=[3],
                sampling_params=SimpleNamespace(max_new_tokens=40),
                kv=SimpleNamespace(
                    kv_committed_len=committed,
                    kv_allocated_len=allocated,
                    retraction_backup=None,
                ),
            )
            for i in range(count)
        ]
        batch = sb.ScheduleBatch(
            reqs=reqs,
            tree_cache=tree,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            token_to_kv_pool_allocator=alloc,
        )
        batch.filter_batch = lambda *, keep_indices: setattr(
            batch, "reqs", [reqs[i] for i in keep_indices]
        )
        return batch

    def backup(req, *args):
        if req.backup_fails:
            return False
        req.kv.retraction_backup = f"host-{req.rid}"
        return True

    def release(req, cache, *, checkpoint):
        free(alloc.available_size() + 256)

    algo = SpeculativeAlgorithm.DFLASH
    config = SimpleNamespace(
        disaggregation_mode="symmetric",
        disaggregation_decode_retraction_backup="host_pool",
    )
    if not original:
        from decoupled_engine.srt.disaggregation.symmetric import decode_capacity as dc

        dc.PagedDecodeCapacity.attach(tree, alloc, algo, peers)
        assert tree.symmetric_decode_capacity.consensus is peers
        dc.get_alloc_reserve_per_decode = lambda: 16
    # Fault-inject the local physical page release and host allocation.
    # Exercise the production capacity, retraction, backup, rollback and
    # abort/requeue decisions, including the eager eviction following release.
    with (
        patch.object(sb, "get_alloc_reserve_per_decode", return_value=16),
        patch.object(
            sb, "get_schedule", return_value=SimpleNamespace(retraction_policy="length")
        ),
        patch.object(sb, "get_disagg", return_value=config),
        patch.object(sb, "backup_kv_cache", side_effect=backup),
        patch.object(sb, "prepare_window_retraction", return_value=False),
        patch.object(sb, "release_kv_cache", side_effect=release),
    ):
        if not original:
            free(0 if rank < 2 else 2048)
            batch = batch_for(4, 100, 100 if rank < 2 else 256)
            assert batch.check_decode_mem()
            assert peers.stats_rounds == 0 and not reclaim

        # The first rank pair has no free pages; the second pair already has
        # spare pages reserved per request. A local zero is not a TP-wide fit.
        free(0 if rank < 2 else 2048)
        batch = batch_for(4, 250, 250 if rank < 2 else 512)
        if not batch.check_decode_mem():
            victims, _, aborted = batch.retract_decode()
            if not original:
                assert [r.rid for r in victims] == ["r3", "r2"] and not aborted
                assert [r.rid for r in batch.reqs] == ["r0", "r1"]
                assert reclaim == [1024, 512]
            for req in victims:
                peers.agree([1])  # symmetric image materialization, followed by recv
        dist.broadcast(torch.tensor([1]), src=0)
        if original:
            return

        # Even the sole remaining request must abort on every rank if one
        # rank still cannot satisfy it.
        free(0 if rank == 0 else 2048)
        batch = batch_for(1, 250, 250)
        assert not batch.check_decode_mem()
        victims, _, aborted = batch.retract_decode()
        assert not victims and [r.rid for r in aborted] == ["r0"] and not batch.reqs

        # A switched worker using host-pool backups can fail on just one rank.
        # All ranks abort; only ranks actually holding a partial backup free it.
        config.disaggregation_mode = "decode"
        free(0 if rank < 2 else 2048)
        batch = batch_for(2, 250, 250, saved=False)
        assert not batch.check_decode_mem()
        victims, _, aborted = batch.retract_decode()
        assert not victims and [r.rid for r in aborted] == ["r1"]
        assert aborted[0].kv.retraction_backup is None
        assert discarded == ([] if rank == 2 else ["host-r1"])
        dist.broadcast(torch.tensor([1]), src=0)


def test_four_ranks_agree_decode_retraction_and_backup(tmp_path):
    torch.multiprocessing.start_processes(
        exercise,
        args=(str(tmp_path / "gloo"),),
        nprocs=4,
        join=True,
        start_method="fork",
    )
