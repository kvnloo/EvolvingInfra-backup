# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The executor's moves, drain check and one role switch against a fake gateway, engine and worker
manager (standard library only)."""
from __future__ import annotations

from datetime import datetime, timezone
import asyncio
import json
import types
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import executor  # noqa: E402
import settings  # noqa: E402


class RoleMoves(unittest.TestCase):
    ROLES = {0: "prefill", 1: "prefill", 2: "decode", 3: "decode"}

    def test_p_to_d_moves_the_highest_prefill(self):
        self.assertEqual(executor.role_moves(self.ROLES, 1, 3), [(1, "decode")])

    def test_d_to_p_moves_the_lowest_decode(self):
        self.assertEqual(executor.role_moves(self.ROLES, 3, 1), [(2, "prefill")])
        self.assertEqual(executor.role_moves({0: "prefill", 1: "decode", 2: "decode", 3: "decode"}, 2, 2), [(1, "prefill")])

    def test_no_change(self):
        self.assertEqual(executor.role_moves(self.ROLES, 2, 2), [])

    def test_invalid_targets(self):
        for p, d in ((0, 4), (4, 0), (2, 3), (-1, 5), (2.0, 2)):
            with self.assertRaises(ValueError):
                executor.role_moves(self.ROLES, p, d)


def loads(now: float, role: str, busy: int = 0, envelope: float | None = None) -> dict:
    disagg = dict(mode=role, prefill_bootstrap_queue_reqs=0, prefill_inflight_queue_reqs=busy if role == "prefill" else 0,
                  decode_prealloc_queue_reqs=0, decode_transfer_queue_reqs=busy if role == "decode" else 0,
                  decode_retracted_queue_reqs=0)
    stamp = datetime.fromtimestamp(now if envelope is None else envelope, tz=timezone.utc).isoformat()
    return dict(timestamp=stamp, loads=[dict(timestamp=now, dp_rank=0, num_running_reqs=0, num_waiting_reqs=0,
                                             disaggregation=disagg)])


class Drain(unittest.TestCase):
    def test_idle_only_when_every_queue_is_empty_and_fresh(self):
        self.assertTrue(executor.queue_idle(loads(100.0, "prefill"), "prefill", 101.0))
        self.assertFalse(executor.queue_idle(loads(100.0, "prefill", busy=1), "prefill", 101.0))
        self.assertFalse(executor.queue_idle(loads(100.0, "decode", busy=2), "decode", 101.0))
        self.assertFalse(executor.queue_idle(loads(100.0, "prefill"), "prefill", 120.0), "stale snapshot")

    def test_envelope_time_and_round_trip_count(self):
        snap = loads(100.0, "decode", envelope=101.0)
        self.assertTrue(executor.response_idle(snap, "decode", 0.5))
        self.assertFalse(executor.response_idle(snap, "decode", 11.0))
        snap["timestamp"] = datetime.fromtimestamp(101.0).isoformat()  # no timezone
        with self.assertRaises(ValueError):
            executor.response_idle(snap, "decode", 0.5)


class FakeDeployment:
    """The gateway's /workers API, each engine's /v1/loads and /flush_cache, and each node's manager."""

    def __init__(self, ips, roles):
        self.ips, self.ws = ips, settings.workers(len(ips))
        self.registry = {f"id-{i}": dict(id=f"id-{i}", url=settings.worker_url(self.ws[i], ips), worker_type=r,
                                         is_healthy=True, **({"bootstrap_port": self.ws[i]["bootstrap"]} if r == "prefill" else {}))
                         for i, r in roles.items()}
        self.slots = {i: dict(role=r, generation=0, pid=100 + i, bridge=dict(registered=True, role=r)) for i, r in roles.items()}
        self.busy = {i: 2 for i in roles}  # queued requests left on each engine
        self.calls = []
        self.now = 1000.0

    def idx_of(self, url):
        return next(i for i, w in enumerate(self.ws) if url.startswith(settings.worker_url(w, self.ips)))

    def manager_idx(self, url, body):
        node = next(n for n, ip in enumerate(self.ips) if url.startswith(f"http://{ip}:{settings.MANAGER_PORT}"))
        slot = int(body["slot"]) if body else None
        return node, slot

    def request(self, url, *, method="GET", body=None, timeout=15, headers=None):
        self.calls.append((method, url.split("?")[0]))
        gw = f"http://127.0.0.1:{settings.SMG_PORT}"
        if url == gw + "/workers" and method == "GET":
            rows = list(self.registry.values())
            return dict(workers=rows, total=len(rows))
        if url.startswith(gw + "/workers/") and method == "DELETE":
            self.registry.pop(url.rsplit("/", 1)[1])
            return dict(status="accepted")
        if url == gw + "/workers" and method == "POST":
            wid = f"id-new-{len(self.calls)}"
            self.registry[wid] = dict(id=wid, url=body["url"], worker_type=body["worker_type"], is_healthy=True,
                                      **({"bootstrap_port": body["bootstrap_port"]} if "bootstrap_port" in body else {}))
            return dict(worker_id=wid, status="accepted")
        if url.startswith(gw + "/workers/"):
            return self.registry[url.rsplit("/", 1)[1]]
        if "/v1/loads" in url:
            i = self.idx_of(url)
            self.busy[i] = max(0, self.busy[i] - 1)
            return loads(self.now, self.slots[i]["role"], busy=self.busy[i])
        if "/flush_cache" in url:
            return "Cache flushed.\n"
        if f":{settings.MANAGER_PORT}/status" in url:
            node, _ = self.manager_idx(url, None)
            return dict(slots={str(w["slot"]): self.slots[w["idx"]] for w in self.ws if w["node"] == node})
        if f":{settings.MANAGER_PORT}/stop" in url:
            node, slot = self.manager_idx(url, body)
            i = 2 * node + slot
            self.slots[i] = dict(self.slots[i], pid=None)
            return dict(stopped=True, forced_kill=False, engine_group_left=True, seconds=31.0, gpus=dict(seconds=4.0))
        if f":{settings.MANAGER_PORT}/start" in url:
            node, slot = self.manager_idx(url, body)
            i = 2 * node + slot
            self.slots[i] = dict(role=body["role"], generation=body["generation"], pid=200 + i,
                                 bridge=dict(registered=True, role=body["role"]))
            return self.slots[i]
        raise AssertionError(f"unexpected request {method} {url}")


class Decisions(unittest.TestCase):
    class Client:
        """VirtualConnectorClient: get() returns the stored decision; wait() returns at the next change."""
        def __init__(self, states):
            self.states, self.i = list(states), 0

        async def get(self):
            return self.states[min(self.i, len(self.states) - 1)]

        async def wait(self):
            self.i += 1

    @staticmethod
    def state(p, d, decision_id):
        return types.SimpleNamespace(num_prefill_workers=p, num_decode_workers=d, decision_id=decision_id)

    def test_a_planner_numbering_from_0_again_is_new(self):
        # The scripted planner's decision 3 was handled; it exits and its keys vanish (-1); the Dynamo
        # planner then publishes its decision 0.
        client = self.Client([self.state(2, 2, 3), self.state(-1, -1, -1), self.state(3, 1, 0)])
        d = asyncio.run(executor.next_decision(client, 3, asyncio.Event(), settle_s=0))
        self.assertEqual((d.num_prefill_workers, d.num_decode_workers, d.decision_id), (3, 1, 0))

    def test_quiesce_returns_none(self):
        async def run():
            quiesce = asyncio.Event()
            quiesce.set()
            return await executor.next_decision(self.Client([self.state(2, 2, 3)]), 3, quiesce, settle_s=0)
        self.assertIsNone(asyncio.run(run()))


class Switch(unittest.TestCase):
    def test_p_to_d_follows_the_paper_sequence(self):
        ips = ["10.0.0.1", "10.0.0.2"]
        roles = settings.initial_roles(4, 2)
        fake = FakeDeployment(ips, roles)
        with tempfile.TemporaryDirectory() as d:
            ex = executor.Executor(dict(ips=ips, rundir=d, token="t", namespace="ns", roles=roles),
                                   request=fake.request, sleep=lambda s: None, clock=lambda: fake.now)
            ex.switch(1, "decode", decision_id=7)
            self.assertEqual(ex.roles[1], "decode")
            self.assertEqual(fake.slots[1]["generation"], 1)
            self.assertEqual(fake.slots[1]["role"], "decode")
            self.assertTrue(ex.verify_registry())
            events = [json.loads(line)["event"] for line in Path(d, "role-transitions.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["switch_begin", "remove_requested", "removed_from_gateway", "engine_drain_wait",
                                      "queues_idle", "scheduler_flush_ack", "old_engine_stopped", "new_engine_wait",
                                      "new_engine_registered", "switch_complete"])
            rows = [json.loads(line) for line in Path(d, "role-transitions.jsonl").read_text().splitlines()]
            phases = executor.switch_phases(rows)
            self.assertEqual(len(phases), 1)
            self.assertEqual((phases[0]["worker"], phases[0]["old_role"], phases[0]["new_role"]), (1, "prefill", "decode"))
            self.assertEqual(sorted(phases[0]["seconds"]), ["add", "drain", "flush", "remove", "restart", "stop"])
            self.assertEqual(phases[0]["stop"], dict(stopped=True, forced_kill=False, engine_group_left=True,
                                                     seconds=31.0, gpus=dict(seconds=4.0)))
            self.assertEqual(json.loads(Path(d, "role-state.json").read_text())["roles"]["1"], "decode")
        order = [(m, u.split("/")[-1] if "/workers/" not in u else "workers/<id>") for m, u in fake.calls]
        delete = order.index(("DELETE", "workers/<id>"))
        flush = order.index(("POST", "flush_cache"))
        stop = order.index(("POST", "stop"))
        start = order.index(("POST", "start"))
        add = max(i for i, c in enumerate(order) if c == ("POST", "workers"))
        self.assertLess(delete, flush)
        self.assertLess(flush, stop)
        self.assertLess(stop, start)
        self.assertLess(start, add)

    def test_prefill_registration_carries_the_bootstrap_port(self):
        ips = ["10.0.0.1", "10.0.0.2"]
        roles = {0: "prefill", 1: "decode", 2: "decode", 3: "decode"}
        fake = FakeDeployment(ips, roles)
        with tempfile.TemporaryDirectory() as d:
            ex = executor.Executor(dict(ips=ips, rundir=d, token="t", namespace="ns", roles=roles),
                                   request=fake.request, sleep=lambda s: None, clock=lambda: fake.now)
            ex.switch(1, "prefill", decision_id=8)
        new = [r for r in fake.registry.values() if r["url"] == "http://10.0.0.1:31000"]
        self.assertEqual(len(new), 1)
        self.assertEqual((new[0]["worker_type"], new[0]["bootstrap_port"]), ("prefill", 9998))

    def test_refuses_a_worker_whose_gateway_role_differs(self):
        ips = ["10.0.0.1"]
        roles = {0: "prefill", 1: "decode"}
        fake = FakeDeployment(ips, roles)
        fake.registry["id-1"]["worker_type"] = "prefill"
        with tempfile.TemporaryDirectory() as d:
            ex = executor.Executor(dict(ips=ips, rundir=d, token="t", namespace="ns", roles=roles),
                                   request=fake.request, sleep=lambda s: None, clock=lambda: fake.now)
            with self.assertRaises(RuntimeError):
                ex.switch(1, "prefill", decision_id=9)


if __name__ == "__main__":
    unittest.main()
