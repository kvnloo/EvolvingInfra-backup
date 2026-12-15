# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""MIN all-reduce of small integer vectors through memory shared by the TP ranks of one host.

The TP ranks of a scheduler agree on symmetric P/D state transitions several times per
scheduler pass (RankConsensus). Over gloo each vote is a chain of TCP messages between the
rank processes; through a mapping shared by the ranks it is a few memory reads and writes.

Every rank calls in the same order, as with gloo, and each call is one round. In round r a
rank writes its vector into buffer r % 2 and then publishes r in its sequence word; it reads
the other vectors once every sequence word shows at least r. A rank writes buffer r % 2 again
in round r + 2, which starts only after every rank has published round r + 1, that is after
every rank has finished reading round r.

The ordering argument needs x86-64 memory ordering (stores become visible in program order,
loads are not reordered with older loads); `create` returns None on other machines and when
the ranks are not on one host, and the caller keeps gloo.
"""

from __future__ import annotations

import logging
import mmap
import os
import platform
import socket
import threading
import time
import uuid
from typing import Callable, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# int64 values per rank and buffer; a longer vote goes through the gloo group.
CAPACITY = 8192
# One 64-byte line per rank sequence word.
_SEQ_STRIDE = 8
# Busy polls (holding the GIL) before each further poll yields the CPU and the GIL. Only the main
# thread polls busily; another thread (e.g. a storage thread) yields from the first poll on, so it
# does not hold the GIL while the scheduler loop needs it.
_SPIN_POLLS = 200


class ShmMinReducer:
    """`reduce_fn` for RankConsensus: `reducer(states, group)` returns the elementwise MIN of
    `states` over the ranks, like the gloo all-reduce it replaces; `op="max"` gives the MAX."""

    def __init__(
        self,
        mapping: mmap.mmap,
        rank: int,
        size: int,
        fallback: Callable[[Sequence[int], object], List[int]],
        timeout_s: float,
    ):
        self._mapping = mapping
        self._rank = rank
        self._size = size
        self._fallback = fallback
        self._timeout_s = timeout_s
        self._round = 0
        words = np.frombuffer(mapping, dtype=np.int64)
        seq_words = size * _SEQ_STRIDE
        self._seq = words[:seq_words:_SEQ_STRIDE]
        self._own_seq = words[rank * _SEQ_STRIDE : rank * _SEQ_STRIDE + 1]
        per_buffer = size * (CAPACITY + 1)
        self._buffers = [
            words[seq_words + i * per_buffer : seq_words + (i + 1) * per_buffer].reshape(
                size, CAPACITY + 1
            )
            for i in range(2)
        ]

    @staticmethod
    def nbytes(size: int) -> int:
        return 8 * (size * _SEQ_STRIDE + 2 * size * (CAPACITY + 1))

    @classmethod
    def create(
        cls,
        group,
        size: int,
        fallback: Callable[[Sequence[int], object], List[int]],
        timeout_s: float = 1800.0,
    ) -> Optional["ShmMinReducer"]:
        """Collective over `group` (gloo): every rank must call it. Returns None on every rank
        when the ranks are not all on this host or the machine is not x86-64."""
        import torch.distributed as dist

        rank = dist.get_rank(group)
        here = (socket.gethostname(), platform.machine())
        hosts = [None] * size
        dist.all_gather_object(hosts, here, group=group)
        if any(h != hosts[0] for h in hosts) or hosts[0][1] not in ("x86_64", "AMD64"):
            return None
        src = dist.get_global_rank(group, 0)
        path = [None]
        if rank == 0:
            path[0] = f"/dev/shm/sglang-consensus-{uuid.uuid4().hex}"
            with open(path[0], "wb") as f:
                f.truncate(cls.nbytes(size))
        dist.broadcast_object_list(path, src=src, group=group)
        with open(path[0], "r+b") as f:
            mapping = mmap.mmap(f.fileno(), cls.nbytes(size))
        dist.barrier(group=group)
        if rank == 0:
            os.unlink(path[0])  # the mappings stay valid
        return cls(mapping, rank, size, fallback, timeout_s)

    def __call__(self, states: Sequence[int], group, op: str = "min") -> List[int]:
        n = len(states)
        if n > CAPACITY:
            # Every rank has the same length, so every rank takes the gloo path.
            return self._fallback(states, group)
        self._round += 1
        r = self._round
        buf = self._buffers[r & 1]
        mine = buf[self._rank]
        mine[0] = n
        mine[1 : n + 1] = states
        self._own_seq[0] = r
        self._wait(r)
        lengths = buf[:, 0]
        if (lengths != n).any():
            raise RuntimeError(
                f"symmetric vote round {r}: the TP ranks voted vectors of lengths "
                f"{lengths.tolist()}"
            )
        rows = buf[:, 1 : n + 1]
        return (rows.max(axis=0) if op == "max" else rows.min(axis=0)).tolist()

    def _wait(self, r: int) -> None:
        seq = self._seq
        polls = 0
        spin = _SPIN_POLLS if threading.current_thread() is threading.main_thread() else 0
        deadline = None
        while seq.min() < r:
            polls += 1
            if polls <= spin:
                continue
            os.sched_yield()  # releases the GIL
            if polls % 4096 == 0:
                now = time.monotonic()
                if deadline is None:
                    deadline = now + self._timeout_s
                elif now > deadline:
                    raise RuntimeError(
                        f"symmetric vote round {r}: ranks {np.flatnonzero(seq < r).tolist()} "
                        f"did not vote within {self._timeout_s:.0f} s"
                    )
