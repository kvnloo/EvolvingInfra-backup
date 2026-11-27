# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The park gate's refusal log of late D: a refusal repeats on every scheduler pass while its
request waits, so TP rank 0 writes at most one line per reason every 10 seconds, with the number of
refusals since its previous line and the latest refusal's values. The gate decides as before."""
import logging
from collections import Counter
from types import SimpleNamespace

import pytest

late_d_need = pytest.importorskip("decoupled_engine.srt.disaggregation.late_d_need")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_every_interval_counts_the_events_between_lines():
    clock = Clock()
    every = late_d_need.EveryInterval(10.0, clock)
    assert every.due("a") == 1  # the first event writes at once
    for _ in range(5):
        clock.t += 1.0
        assert every.due("a") == 0
    assert every.due("b") == 1  # each reason has its own interval
    clock.t = 10.0
    assert every.due("a") == 6  # the five in between and this one


class Scheduler(late_d_need.NeedAdmissionMixin):
    """The admission state the gate reads: the park cap refuses any further unbound request."""

    def __init__(self, clock):
        self._late_d_need_enabled = True
        self._late_d_need_counts = Counter()
        self._late_d_chunk_tokens = 8192
        self.max_total_num_tokens = 100_000
        self._late_d_need_unbound = 90_000
        self._late_d_need_reserve = 16_384
        self._late_d_aging = False
        self.tp_rank = 0
        self._late_d_gate_skip_every = late_d_need.EveryInterval(late_d_need.GATE_SKIP_LOG_S, clock)


def test_a_refusal_repeated_every_pass_writes_one_line_per_interval(caplog):
    clock = Clock()
    sched = Scheduler(clock)
    req = SimpleNamespace(rid="r-1", pending_bootstrap=True, launched_unbound=False, late_d_start_ok=True,
                          late_d_hold=False, prefix_len=0, origin_input_ids=list(range(5000)),
                          host_hit_length=0, last_node=None)
    adder = SimpleNamespace(rem_total_tokens=50_000)
    caplog.set_level(logging.INFO, logger=late_d_need.__name__)
    for i in range(100):  # 100 passes within the first 10 s
        clock.t = i * 0.099
        assert sched.late_d_need_skip(req, adder) is True
    sched._late_d_need_reserve = 20_000
    clock.t = 10.5
    assert sched.late_d_need_skip(req, adder) is True
    lines = [r.getMessage() for r in caplog.records if "gate_skip" in r.getMessage()]
    assert len(lines) == 2
    assert "count=1 " in lines[0] and "reserve=16384" in lines[0]
    assert "count=100 " in lines[1] and "need=5000" in lines[1] and "reserve=20000" in lines[1]
    assert sched._late_d_need_counts["gate_skip"] == 101 and req.late_d_gate_skips == 101
