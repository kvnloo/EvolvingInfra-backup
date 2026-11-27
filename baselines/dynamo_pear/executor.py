# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Apply the Dynamo planner's P/D decisions to the deployment, as the paper's baseline did.

The planner publishes each decision (number of prefill and decode workers) through Dynamo's virtual
connector; this process takes it with VirtualConnectorClient, moves workers to reach it and
acknowledges it. D -> P moves the lowest-index decode workers, P -> D the highest-index prefill
workers. Moving one worker:

  1. remove it from the SGLang Model Gateway (DELETE /workers/<id>);
  2. wait until its queues are idle (/v1/loads), then flush its cache (/flush_cache, which checks
     that the scheduler is fully idle);
  3. stop the engine and start the next generation in the new role (the node's worker manager);
  4. wait until the bridge has registered the new engine in Dynamo's discovery;
  5. add it to the gateway (POST /workers) and wait until the gateway lists it healthy.

The planner is acknowledged only when the gateway lists every worker in its role and Dynamo's
discovery counts match the decision. Removal, drain, restart and cold caches all happen inside the
replay clock.

  python executor.py --config executor.json      (Dynamo's interpreter, DYN_* environment)

executor.json: {"ips", "rundir", "token", "namespace", "roles": {idx: role}, "drain_timeout_s",
"startup_timeout_s"}. SIGUSR1 stops taking new decisions; a move already running finishes.

With Dynamo's runtime 1.4.0 a decision is read only once it is stable (settled_decision) and a decision
stored while the previous one was being applied is not missed (next_decision); see their docstrings.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import signal
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings  # noqa: E402


def role_moves(roles: dict, target_p, target_d) -> list:
    """Map a decided fixed-budget target to deterministic worker moves."""
    if (type(target_p) is not int or type(target_d) is not int
            or min(target_p, target_d) < 1 or target_p + target_d != len(roles)
            or any(role not in ("prefill", "decode") for role in roles.values())):
        raise ValueError(f"planner target {target_p}P{target_d}D is not a valid fixed-allocation P/D split")
    delta = target_p - sum(role == "prefill" for role in roles.values())
    if delta > 0:
        return [(idx, "prefill") for idx in sorted(roles) if roles[idx] == "decode"][:delta]
    return [(idx, "decode") for idx in sorted(roles, reverse=True) if roles[idx] == "prefill"][:-delta] if delta else []


def http(url: str, *, method: str = "GET", body=None, timeout: float = 15, headers: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as reply:
        raw = reply.read().decode()
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def queue_idle(snapshot: dict, role: str, now: float, max_age: float = 10) -> bool:
    """Queue evidence of one DP rank, fresher than max_age seconds (not a claim that every TP rank is
    idle: /flush_cache checks that)."""
    rows = snapshot.get("loads", [])
    if len(rows) != 1:  # DP 1, TP 4
        raise ValueError("require exactly one DP load snapshot")
    row = rows[0]
    if not -1 <= now - row["timestamp"] <= max_age:
        return False
    fields = (["prefill_bootstrap_queue_reqs", "prefill_inflight_queue_reqs"] if role == "prefill" else
              ["decode_prealloc_queue_reqs", "decode_transfer_queue_reqs", "decode_retracted_queue_reqs"])
    counts = [row["num_running_reqs"], row["num_waiting_reqs"]] + [row["disaggregation"][k] for k in fields]
    if any(type(v) is not int or v < 0 for v in counts):
        raise ValueError("malformed queue snapshot")
    return all(v == 0 for v in counts)


def response_idle(snapshot: dict, role: str, elapsed: float, max_age: float = 10) -> bool:
    """queue_idle against the envelope time of the same response (the engine stamps it after reading
    the scheduler snapshot); the whole measured round trip counts against freshness."""
    if not 0 <= elapsed <= max_age:
        return False
    server_time = datetime.fromisoformat(snapshot["timestamp"])
    if server_time.utcoffset() is None:
        raise ValueError("load envelope needs an explicit timezone")
    return queue_idle(snapshot, role, server_time.timestamp(), max_age - elapsed)


class Executor:
    def __init__(self, cfg: dict, *, request=http, sleep=time.sleep, clock=time.monotonic):
        self.cfg = cfg
        self.request, self.sleep, self.clock = request, sleep, clock
        self.root = Path(cfg["rundir"])
        self.workers = settings.workers(len(cfg["ips"]))
        self.gateway = cfg.get("gateway", f"http://127.0.0.1:{settings.SMG_PORT}")
        self.state_path = self.root / "role-state.json"
        if self.state_path.exists():
            self.roles = {int(k): v for k, v in json.loads(self.state_path.read_text())["roles"].items()}
        else:
            self.roles = {int(k): v for k, v in cfg["roles"].items()}
        self.generations: dict[int, int] = {}

    # ------------------------------------------------------------------ helpers
    def url(self, idx: int) -> str:
        return settings.worker_url(self.workers[idx], self.cfg["ips"])

    def manager(self, idx: int) -> str:
        return f"http://{self.cfg['ips'][self.workers[idx]['node']]}:{settings.MANAGER_PORT}"

    def remote(self, idx: int, action: str, **body):
        w = self.workers[idx]
        if action == "status":
            return self.request(self.manager(idx) + "/status", timeout=15)["slots"][str(w["slot"])]
        headers = {"X-Experiment-Token": self.cfg["token"]}
        # A stop waits for the bridge (worker_manager.STOP_TIMEOUT_S), a SIGKILL and the GPUs' release.
        timeout = 450 if action == "stop" else 30
        return self.request(self.manager(idx) + "/" + action, method="POST", body=dict(slot=w["slot"], **body),
                            timeout=timeout, headers=headers)

    def log(self, event: str, **fields) -> dict:
        row = dict(event=event, wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), **fields)
        with (self.root / "role-transitions.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def registry(self) -> list:
        reply = self.request(self.gateway + "/workers")
        workers = reply["workers"]
        if reply["total"] != len(workers):
            raise RuntimeError("inconsistent gateway registry response")
        return workers

    def wait(self, predicate, timeout: float, label: str):
        deadline = self.clock() + timeout
        while True:
            result = predicate()
            if result:
                return result
            if self.clock() >= deadline:
                raise TimeoutError(label)
            self.sleep(1)

    def verify_registry(self) -> bool:
        expected = {self.url(idx): role for idx, role in self.roles.items()}
        rows = self.registry()
        actual = {w["url"]: w["worker_type"] for w in rows}
        return len(rows) == len(expected) and actual == expected and all(w["is_healthy"] for w in rows)

    def transition_state(self, idx: int, decision_id, *, active: bool):
        path = self.root / "transition-state.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(worker=idx, decision_id=decision_id, active=active, at=time.time())) + "\n")
        tmp.replace(path)

    def save_roles(self, decision_id):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(roles=self.roles, last_decision_id=decision_id)) + "\n")
        tmp.replace(self.state_path)

    # ------------------------------------------------------------------ one move
    def switch(self, idx: int, new_role: str, decision_id) -> None:
        url, old_role = self.url(idx), self.roles[idx]
        matches = [w for w in self.registry() if w["url"] == url]
        if len(matches) != 1 or matches[0]["worker_type"] != old_role:
            raise RuntimeError(f"gateway entry of worker {idx} does not match its role {old_role}")
        old = self.remote(idx, "status")
        if old["role"] != old_role or not old["pid"]:
            raise RuntimeError(f"worker {idx}: engine ownership mismatch {old}")
        generation = old["generation"] + 1
        self.log("switch_begin", worker=idx, old_role=old_role, new_role=new_role, generation=generation,
                 decision_id=decision_id)
        self.transition_state(idx, decision_id, active=True)
        result = self.request(self.gateway + "/workers/" + matches[0]["id"], method="DELETE")
        self.log("remove_requested", worker=idx, result=result)
        self.wait(lambda: not any(w["url"] == url for w in self.registry()), 120, "gateway removal")
        self.log("removed_from_gateway", worker=idx)
        last = {}

        def drained():
            started = self.clock()
            snapshot = self.request(url + "/v1/loads?include=all", timeout=10)
            last["snapshot"] = snapshot
            return response_idle(snapshot, old_role, self.clock() - started)

        drain_timeout = self.cfg.get("drain_timeout_s", settings.DRAIN_TIMEOUT_S)
        self.log("engine_drain_wait", worker=idx, timeout_s=drain_timeout)
        self.wait(drained, drain_timeout, "engine queues did not drain")
        self.log("queues_idle", worker=idx, **last)
        # /flush_cache checks scheduler.is_fully_idle, including chunked, overlapped and host-cache work
        # that the queue snapshot does not show.
        result = self.request(url + "/flush_cache?timeout=120", method="POST", body={}, timeout=135)
        if not isinstance(result, str) or not result.startswith("Cache flushed"):
            raise RuntimeError(f"flush did not confirm idle: {result!r}")
        self.log("scheduler_flush_ack", worker=idx, result=result)
        result = self.remote(idx, "stop")
        self.log("old_engine_stopped", worker=idx, result=result)
        self.remote(idx, "start", role=new_role, generation=generation)

        def registered():
            status = self.remote(idx, "status")
            if status["pid"] is None:
                raise RuntimeError(f"worker {idx}: new engine or bridge exited: {status}")
            bridge = status.get("bridge") or {}
            return status if bridge.get("registered") and bridge.get("role") == new_role else None

        startup_timeout = self.cfg.get("startup_timeout_s", settings.ENGINE_STARTUP_TIMEOUT_S)
        self.log("new_engine_wait", worker=idx, generation=generation, timeout_s=startup_timeout)
        status = self.wait(registered, startup_timeout, "new engine registration timeout")
        self.log("new_engine_registered", worker=idx, generation=generation)
        body = dict(url=url, worker_type=new_role)
        if new_role == "prefill":
            body["bootstrap_port"] = self.workers[idx]["bootstrap"]
        added = self.request(self.gateway + "/workers", method="POST", body=body)
        added_id = added["worker_id"]

        def addition_complete():
            row = self.request(self.gateway + "/workers/" + added_id)
            job = row.get("job_status")
            if job is not None:
                if "fail" in str(job).lower():
                    raise RuntimeError("gateway registration job failed: " + repr(job))
                return False
            return (row["url"] == url and row["worker_type"] == new_role and row["is_healthy"]
                    and (new_role != "prefill" or row.get("bootstrap_port") == self.workers[idx]["bootstrap"]))

        self.wait(addition_complete, 120, "gateway worker activation")
        self.roles[idx] = new_role
        self.wait(self.verify_registry, 120, "gateway registry not healthy")
        self.save_roles(decision_id)
        self.log("switch_complete", worker=idx, new_role=new_role, bridge=status.get("bridge"))
        self.transition_state(idx, decision_id, active=False)


def switch_phases(rows: list) -> list:
    """Per completed switch in role-transitions.jsonl rows: the worker, its roles, the seconds each step
    took (gateway removal, drain, flush, stop, restart until registered, gateway addition) and what the
    worker manager reported for the stop (forced kill, leftover engine processes, GPU release time)."""
    steps = [("remove", "switch_begin", "removed_from_gateway"), ("drain", "removed_from_gateway", "queues_idle"),
             ("flush", "queues_idle", "scheduler_flush_ack"), ("stop", "scheduler_flush_ack", "old_engine_stopped"),
             ("restart", "old_engine_stopped", "new_engine_registered"), ("add", "new_engine_registered", "switch_complete")]
    out, current = [], None
    for row in rows:
        ev = row.get("event")
        if ev == "switch_begin":
            current = dict(worker=row["worker"], old_role=row["old_role"], new_role=row["new_role"],
                           decision_id=row.get("decision_id"), at={ev: row["wall_ns"]})
        elif current is not None and ev in ("removed_from_gateway", "queues_idle", "scheduler_flush_ack",
                                            "old_engine_stopped", "new_engine_registered", "switch_complete"):
            current["at"][ev] = row["wall_ns"]
            if ev == "old_engine_stopped":
                current["stop"] = row.get("result")
            if ev == "switch_complete":
                at = current.pop("at")
                current["seconds"] = {name: round((at[b] - at[a]) / 1e9, 1) for name, a, b in steps if a in at and b in at}
                current["total_s"] = round((at["switch_complete"] - at["switch_begin"]) / 1e9, 1)
                out.append(current)
                current = None
    return out


# ---------------------------------------------------------------------- planner loop

def decision_key(d) -> tuple:
    return (d.num_prefill_workers, d.num_decode_workers, d.decision_id)


async def settled_decision(client, settle_s: float = 1.0, give_up_s: float = 60):
    """The planner's current decision once two reads settle_s apart agree. Dynamo 1.4.0's coordinator
    writes the prefill count, the decode count and the decision id as three etcd puts, and a client
    woken by the first put can read a mix of the old and the new decision."""
    d = await client.get()
    deadline = time.monotonic() + give_up_s
    while True:
        await asyncio.sleep(settle_s)
        again = await client.get()
        if decision_key(again) == decision_key(d):
            return again
        if time.monotonic() > deadline:
            raise RuntimeError(f"planner decision did not settle: {decision_key(d)} -> {decision_key(again)}")
        d = again


async def next_decision(client, handled: int, quiesce: asyncio.Event, settle_s: float = 1.0):
    """The next decision other than decision id `handled`, or None on quiesce. Dynamo 1.4.0's
    VirtualConnectorClient.wait watches only for changes after it is called, so a decision published
    while the previous one was being applied is read from the stored state first. Any stored id other
    than `handled` is a new decision, not only a larger one: a coordinator's decisions live under its
    runtime's lease, so when one planner exits they vanish (id -1, none stored) and the next planner
    numbers its decisions from 0 again (B4: the Dynamo planner after the scripted one)."""
    while not quiesce.is_set():
        d = await settled_decision(client, settle_s)
        if d.decision_id >= 0 and d.decision_id != handled:
            return d
        waiter = asyncio.ensure_future(client.wait())
        stopper = asyncio.create_task(quiesce.wait())
        try:
            done, _ = await asyncio.wait((waiter, stopper), return_when=asyncio.FIRST_COMPLETED)
            if waiter in done:
                await waiter  # discovery errors surface here
        finally:
            for task in (waiter, stopper):
                if not task.done():
                    task.cancel()
            await asyncio.gather(waiter, stopper, return_exceptions=True)
    return None


async def serve(cfg: dict) -> None:
    from dynamo._core import VirtualConnectorClient
    from dynamo.runtime import DistributedRuntime

    executor = Executor(cfg)
    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(loop, "etcd", "tcp")
    namespace = cfg["namespace"]
    client = VirtualConnectorClient(runtime, namespace)
    discoveries = [await runtime.endpoint(f"{namespace}.{component}.generate").client()
                   for component in ("prefill", "backend")]
    quiesce = asyncio.Event()
    loop.add_signal_handler(signal.SIGUSR1, quiesce.set)
    # Decisions stored before this executor started are not ours to apply.
    handled = (await settled_decision(client)).decision_id
    executor.log("executor_ready", roles=executor.roles, stored_decision_id=handled)
    try:
        while (decision := await next_decision(client, handled, quiesce)) is not None:
            target = (decision.num_prefill_workers, decision.num_decode_workers)
            executor.log("planner_decision", decision_id=decision.decision_id, target_prefill=target[0],
                         target_decode=target[1])
            for idx, role in role_moves(executor.roles, *target):
                await asyncio.to_thread(executor.switch, idx, role, decision.decision_id)
            if not await asyncio.to_thread(executor.verify_registry):
                raise RuntimeError("gateway registry differs from the completed planner target")
            deadline = time.monotonic() + 120
            while tuple(len(d.instance_ids()) for d in discoveries) != target:
                if time.monotonic() > deadline:
                    raise RuntimeError("Dynamo discovery does not match the completed target")
                await asyncio.sleep(1)
            handled = decision.decision_id
            if quiesce.is_set():  # the planner may be gone; there is nobody left to acknowledge
                break
            if (await settled_decision(client)).decision_id != decision.decision_id:
                raise RuntimeError("planner superseded a transition in progress")
            await client.complete(decision)
            executor.log("planner_ack", decision_id=decision.decision_id, roles=executor.roles)
    except Exception as e:  # noqa: BLE001 - the journal names why the executor stopped, then it exits
        executor.log("executor_error", error=repr(e)[:2000])
        raise
    finally:
        executor.log("executor_stopped", roles=executor.roles)
        loop.remove_signal_handler(signal.SIGUSR1)
        runtime.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    asyncio.run(serve(json.loads(Path(ap.parse_args().config).read_text())))


if __name__ == "__main__":
    main()
