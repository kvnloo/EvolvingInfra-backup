# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
import json
from unittest.mock import patch

import pytest
from planner_support import WORK, measured_workers
from test_planner_manager import Env

from evolving_infra.planner.observability.cache_feedback import CacheTraceReader
from evolving_infra.planner.observability.trace_server import serve_traces
from evolving_infra.planner.policy.cache_history import CacheHistory, candidate_work
from evolving_infra.planner.policy.capacity import capacities
from evolving_infra.planner.policy.split_policy import decide


def test_gain_floor_and_standard_error_are_independent():
    workers = {n: {} for n in "abcd"}
    roles = {n: ("prefill" if n == "a" else "decode") for n in workers}

    def predict(workers, roles, work, **kwargs):
        rate = 100.0 + (work["gain"] if list(roles.values()).count("prefill") == 2 else 0.0)
        return {"system_rps": rate, "prefill_rps": rate, "decode_rr_rps": rate}

    def result(gains, floor):
        minutes = [{"work": {"gain": g}, "decode_population": 8} for g in gains]
        with patch("evolving_infra.planner.policy.split_policy.capacities", side_effect=predict):
            return decide(
                workers, roles, {"gain": 2.0}, minutes=minutes, experts=1, top_k=1, min_relative_gain=floor
            )

    assert result([1.0, 1.0, 1.0], 0.0)["action"] == "switch"
    assert result([1.0, 1.0, 1.0], 0.02)["action"] == "hold"
    assert result([2.0, 2.0, 2.0], 0.02)["action"] == "switch"
    assert result([-5.0, 3.0, 10.0], 0.02)["action"] == "hold"


def observation(t, revision=0, pool=("a", "b"), epoch="e"):
    roles = {u: "prefill" if u in pool else "decode" for u in "abcd"}
    return {
        "wall": t,
        "at": t,
        "snapshot": {
            "assignment": {"epoch": epoch, "revision": revision, "roles": roles},
            "decode_population": {
                "fields": ["p_completed", "p_pending", "unknown"],
                "workers": {"d": [80, 40, 0]},
            },
        },
    }


def test_cohort_uses_admission_assignment_matching_worker_and_closed_minute():
    h = CacheHistory({n: n for n in "abcd"}, 15)
    for t in range(120, 188, 3):
        h.observe(observation(t))
    admissions = [(str(i), "a" if i % 2 else "b", 132.0, 1000, str(i)) for i in range(20)]
    # Data after the first complete minute must be visible; a racy cross-revision admission is excluded.
    admissions += [("clock", "a", 181.0, 1000, "0"), ("race", "a", 188.0, 1000, "1")]
    replies = [(rid, node, 1000, 800) for rid, node, _, _, _ in admissions[:20]]
    h.ingest(admissions, replies[:10] + [("10", "d", 1000, 0)], 188)
    assert h.estimate(("a", "b"), 1000, 120) is None
    for t in range(189, 202, 3):
        h.observe(observation(t, revision=1, pool=("a",)))
    # 10 original completions, including the old P which now serves D.
    assert h.ingest([], replies[10:] + [("race", "a", 1000, 0)], 201) == 10
    e = h.estimate(("a", "b"), 1000, 120)
    assert e["requests"] == 20 and e["cached_fraction"] == 0.8
    assert h.estimate(("a",), 1000, 120) is None
    assert h.estimate(("c", "d"), 1000, 120) is None
    assert h.estimate(("a", "b"), 5000, 120) is None
    assert h.estimate(("a", "b"), 1000, 30) is None
    # Keep prompt and population fixed. A markedly different session distribution excludes this minute.
    owners = h.session_owners
    h.session_owners = {sid: (ts, "a") for sid, (ts, _) in owners.items()}
    assert h.estimate(("a", "b"), 1000, 120) is None
    h.session_owners = owners
    assert h.ingest(admissions, replies, 202) == 0
    assert h.estimate(("a", "b"), 1000, 120)["requests"] == 20
    h.observe(observation(204, epoch="new"))
    assert h.estimate(("a", "b"), 1000, 120) is None


def test_distinct_physical_pools_do_not_share_a_cached_prefill_cost():
    class Evidence:
        def estimate(self, pool, prompt, population):
            return {"cached_fraction": 0.1 if "2" in pool else 0.9}

    w = measured_workers()
    roles1 = {"0": "prefill", "1": "prefill", "2": "decode", "3": "decode"}
    roles2 = dict(roles1, **{"1": "decode", "2": "prefill"})
    terms = {}
    kw = {"experts": 256, "top_k": 8, "cache_history": Evidence(), "decode_population": 24}
    one = capacities(w, roles1, WORK, terms=terms, **kw)
    two = capacities(w, roles2, WORK, terms=terms, **kw)
    assert two == capacities(w, roles2, WORK, **kw)
    assert two["workers"]["0"]["seconds"] > one["workers"]["0"]["seconds"]
    updated = candidate_work(dict(WORK, image_pairs=10.0), {"cached_fraction": 1.0})
    assert updated["uncached"] == 0 and updated["pairs"] >= 10.0
    assert updated["output"] == WORK["output"] and updated["context"] == WORK["context"]


def test_trace_reader_reads_once_and_waits_for_a_complete_record(tmp_path):
    root = tmp_path / "trace"
    (root / "w").mkdir(parents=True)
    path = root / "w/req_trace.dp0_pp0.pid1.jsonl"
    placement = tmp_path / "placement.jsonl"
    event = {
        "event": "reserve",
        "ts_unix_s": 10.0,
        "entry": {"rid": "x", "worker_url": "url", "input_tokens": 100},
        "session_move": {"session_key": "agent"},
    }
    row = {
        "rid": "x",
        "input_len": 100,
        "cached_tokens": 20,
        "finish_reason": {"type": "length"},
        "num_prefill_chunks": 1,
    }
    placement.write_text(json.dumps(event))
    path.write_text(json.dumps(row))
    server = serve_traces(str(root), 0, host="127.0.0.1")
    try:
        w = {"node": "a", "name": "w", "trace_url": f"http://127.0.0.1:{server.server_port}"}
        reader = CacheTraceReader(placement, [w])
        assert reader.read() == ([], [], {})
        with placement.open("a") as f:
            f.write("\n")
        with path.open("a") as f:
            f.write("\n" + json.dumps(dict(row, rid="decode", num_prefill_chunks=0)) + "\n")
        assert reader.read() == ([("x", "url", 10.0, 100, "agent")], [("x", "a", 100, 20)], {})
        assert reader.read() == ([], [], {})
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("ambiguous", [False, True])
def test_early_recovery_uses_one_cas_and_waits_for_safe_loads(tmp_path, monkeypatch, ambiguous):
    env = Env(tmp_path, monkeypatch)
    loop = env.loop
    env.drive(stop=lambda: loop.controller is not None and len(env.router.puts) > 0)
    env.drive(until=env.clock.m + 180)
    before = env.router.snapshot()
    node_roles = {n: before["assignment"]["roles"][u] for n, u in loop.node_urls.items()}
    node_roles[next(n for n in node_roles if node_roles[n] == "prefill")] = "decode"
    loop.apply(
        before, {"action": "switch", "selected": {"roles": node_roles}, "before": before["assignment"]}
    )
    assert loop.recovery.baseline is not None
    puts = len(env.router.puts)
    shrink = env.router.assignment
    snapshot = env.router.snapshot

    def degraded():
        while env.router.second < int(env.clock.time()):
            env.router.work["requests"] += 1
            env.router.work["input_tokens"] += 46000
            env.router.work["uncached_tokens"] += 16000
            env.router.second += 1
        s = snapshot()
        if s["assignment"] == shrink:
            for u in s["decode_population"]["workers"]:
                s["decode_population"]["workers"][u] = [2, 10, 0]
        return s

    env.router.snapshot = degraded
    env.loads_down = True
    env.drive(until=env.clock.m + 75)
    assert len(env.router.puts) == puts
    attempted = []
    delegate = loop.client.request

    def request(body=None):
        if body is not None:
            attempted.append(body)
            if ambiguous:
                raise TimeoutError("lost answer")
        return delegate(body)

    loop.client.request = request
    env.loads_down = False
    env.drive(until=env.clock.m + 90)
    assert len(attempted) == 1
    assert attempted[0]["expected"] == shrink["roles"]
    assert attempted[0]["desired"] == before["assignment"]["roles"]
    assert env.router.assignment["roles"] == (shrink if ambiguous else before["assignment"])["roles"]
    assert env.events().count("shrink_recovery_triggered") == 1
