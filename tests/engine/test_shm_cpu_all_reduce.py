# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_SHM_CPU_ALL_REDUCE: integer MIN/MAX all-reduces through shared memory give gloo's
results without calling gloo; every other all-reduce still goes to gloo."""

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


def _run(rank, port, out):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    group = dist.new_group(list(range(WORLD)), backend="gloo")
    gloo_calls = []
    original = dist.all_reduce

    def gloo(*args, **kwargs):
        gloo_calls.append(1)
        return original(*args, **kwargs)

    dist.all_reduce = gloo
    from decoupled_engine.srt.distributed import shm_cpu_all_reduce

    shm_cpu_all_reduce.install()
    MIN, MAX = dist.ReduceOp.MIN, dist.ReduceOp.MAX
    try:
        results = []

        def reduce(t, *args, **kwargs):
            work = dist.all_reduce(t, *args, **kwargs)
            if work is not None:
                work.wait()
            results.append(t.tolist())

        reduce(torch.tensor([rank, -rank, 7], dtype=torch.int64), MIN, group)
        reduce(torch.tensor([[rank, 10 - rank], [3, 2 * rank]], dtype=torch.int32), op=MAX, group=group)
        reduce(torch.tensor([rank != 2, True]), op=MIN, group=group)
        reduce(torch.tensor([rank]), op=MAX)  # the default group
        through_shm = len(gloo_calls)
        reduce(torch.tensor([rank]), group=group)  # SUM
        reduce(torch.tensor([float(rank)]), op=MIN, group=group)
        reduce(torch.tensor([rank]), op=MIN, group=group, async_op=True)
        reduce(torch.full((8193,), rank), op=MAX, group=group)
        results[-1] = sorted(set(results[-1]))
        out.put((rank, results, through_shm, len(gloo_calls) - through_shm))
    finally:
        dist.destroy_process_group()


def test_integer_min_max_skip_gloo_and_other_reduces_keep_it():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _port()
    procs = [ctx.Process(target=_run, args=(r, port, out)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = sorted(out.get(timeout=300) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    want = [[0, -3, 7], [[3, 10], [3, 6]], [False, True], [3], [6], [0.0], [0], [3]]
    assert results == [(r, want, 0, 4) for r in range(WORLD)]
