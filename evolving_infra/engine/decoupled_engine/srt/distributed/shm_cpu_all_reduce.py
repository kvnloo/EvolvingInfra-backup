# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""SGLANG_SHM_CPU_ALL_REDUCE: synchronous MIN/MAX all-reduces of small CPU integer tensors go
through memory shared by the ranks of their group instead of gloo.

The scheduler's lockstep checks (HiCache acknowledgements and storage queues, import, mirror
and transfer states) MIN- or MAX-reduce small integer vectors over a TP gloo group several times
per scheduler pass. Inside a gVisor container a gloo all-reduce is a chain of TCP messages
between the rank processes that takes about a millisecond.

``install()`` replaces ``torch.distributed.all_reduce`` in the calling process. A call with
``async_op=False``, a CPU integer or bool tensor of 1 to CAPACITY elements and ReduceOp.MIN or
MAX goes through the ShmMinReducer of its group; every other call goes to the replaced function.
A group gets its reducer at its first such call, which every rank makes at the same point of its
program, as gloo requires; a group whose ranks are not all on one x86-64 host keeps gloo.
Callers that bound ``all_reduce`` before ``install()`` keep gloo.
"""

from __future__ import annotations

import threading

import torch
import torch.distributed as dist

from decoupled_engine.srt.disaggregation.symmetric.shm_consensus import CAPACITY, ShmMinReducer
from decoupled_engine.srt.managers.scheduler_components import phase_timers

_reducers: dict = {}
_creating = threading.local()


def _unreachable(states, group):
    raise AssertionError("vectors longer than CAPACITY never reach the shared-memory path")


def _reducer(group):
    key = group if group is not None else dist.group.WORLD
    if key not in _reducers:
        size = dist.get_world_size(key)
        _creating.active = True
        try:
            _reducers[key] = (
                ShmMinReducer.create(key, size, _unreachable) if size > 1 else None
            )
        finally:
            _creating.active = False
    return _reducers[key]


def install() -> None:
    original = dist.all_reduce
    if getattr(original, "_shm_cpu_all_reduce", False):
        return

    def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        kind = "min" if op == dist.ReduceOp.MIN else "max" if op == dist.ReduceOp.MAX else None
        if (
            kind is None
            or async_op
            or getattr(_creating, "active", False)
            or not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.is_floating_point()
            or tensor.is_complex()
            or not 0 < tensor.numel() <= CAPACITY
        ):
            return original(tensor, op=op, group=group, async_op=async_op)
        reducer = _reducer(group)
        if reducer is None:
            return original(tensor, op=op, group=group, async_op=async_op)
        timers = phase_timers.PHASES
        if timers.enabled:
            with phase_timers.phase(f"shm.all_reduce@{phase_timers._callers()}"):
                out = reducer(tensor.reshape(-1).tolist(), group, kind)
        else:
            out = reducer(tensor.reshape(-1).tolist(), group, kind)
        tensor.copy_(torch.tensor(out, dtype=tensor.dtype).view(tensor.shape))
        return None

    all_reduce._shm_cpu_all_reduce = True
    dist.all_reduce = all_reduce
