# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_SYMMETRIC_SHM_CONSENSUS: TP votes through shared memory give the gloo MIN result."""

import random
import socket

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

WORLD = 4


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _vote(round_, rank):
    rng = random.Random(round_)
    n = rng.choice([1, 2, 7, 33, 300])
    rng = random.Random(round_ * 1000 + rank)
    return [rng.randint(-(2**31), 2**31 - 1) for _ in range(n)]


def _run(rank, port, scenario, out):
    import torch.distributed as dist

    from decoupled_engine.srt.disaggregation.symmetric import shm_consensus
    from decoupled_engine.srt.disaggregation.symmetric.consensus import (
        RankConsensus,
        _torch_min_all_reduce,
    )

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    group = dist.new_group(list(range(WORLD)), backend="gloo")
    try:
        if scenario == "other_host":
            shm_consensus.socket.gethostname = lambda: f"host-{rank}"
        reducer = shm_consensus.ShmMinReducer.create(group, WORLD, _torch_min_all_reduce)
        if scenario == "other_host":
            out.put((rank, "reducer", reducer is None))
            return
        consensus = RankConsensus(group, WORLD, reduce_fn=reducer)
        if scenario == "votes":
            mismatches = 0
            for r in range(400):
                if r % 50 == 49:
                    # Longer than the shared buffers: every rank takes the gloo path.
                    mine = [rank * 10 + r] * (shm_consensus.CAPACITY + 1)
                    want = [r] * (shm_consensus.CAPACITY + 1)
                else:
                    mine = _vote(r, rank)
                    want = [min(c) for c in zip(*(_vote(r, k) for k in range(WORLD)))]
                mismatches += consensus.agree(mine) != want
            out.put((rank, "mismatches", mismatches))
        elif scenario == "lengths":
            try:
                consensus.agree([1, 2] if rank == 0 else [1, 2, 3])
                out.put((rank, "raised", False))
            except RuntimeError as e:
                out.put((rank, "raised", "lengths" in str(e)))
    finally:
        dist.destroy_process_group()


def _spawn(scenario):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _port()
    procs = [ctx.Process(target=_run, args=(r, port, scenario, out)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = sorted(out.get(timeout=300) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    return results


def test_votes_match_the_gloo_min_on_every_rank():
    results = _spawn("votes")
    assert results == [(r, "mismatches", 0) for r in range(WORLD)]


def test_votes_of_different_lengths_raise_on_every_rank():
    results = _spawn("lengths")
    assert results == [(r, "raised", True) for r in range(WORLD)]


def test_ranks_on_different_hosts_keep_gloo():
    results = _spawn("other_host")
    assert results == [(r, "reducer", True) for r in range(WORLD)]
