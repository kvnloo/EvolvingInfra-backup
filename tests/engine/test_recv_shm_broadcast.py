# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_SCHED_RECV_SHM_BROADCAST: the TP group's shared-memory message queue carries the
scheduler's received requests (with the step-sync flag) to every TP rank unchanged."""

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


def _payload(i):
    """What the TP leader sends in pass i: no requests, a few, or one larger than a ring chunk."""
    if i % 5 == 0:
        return [], bool(i % 2)
    size = 6 << 20 if i % 17 == 3 else 100 * i
    return [{"rid": f"r{i}-{k}", "ids": list(range(k)), "body": bytes([i % 251]) * size} for k in range(3)], bool(i % 2)


def _run(rank, port, out):
    import torch.distributed as dist

    from decoupled_engine.srt.distributed.device_communicators.shm_broadcast import MessageQueue

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    group = dist.new_group(list(range(WORLD)), backend="gloo")
    try:
        mq = MessageQueue.create_from_process_group(group, 1 << 22, 6)
        wrong = 0
        for i in range(60):
            got = mq.broadcast_object(_payload(i) if rank == 0 else None)
            wrong += got != _payload(i)
        out.put((rank, wrong))
    finally:
        dist.destroy_process_group()


def test_message_queue_carries_requests_and_flag_to_every_rank():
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
    assert results == [(r, 0) for r in range(WORLD)]
