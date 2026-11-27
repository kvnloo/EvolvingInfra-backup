# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Dynamo's virtual connector against a real etcd, without engines: how the executor reads the
planner's decisions.

The coordinator side publishes decisions as the planner and scripted_planner.py do: each one only
after the previous one is acknowledged, every one a valid fixed-budget split of 4 workers. Two
clients take and acknowledge them:

- old: the read of the paper's executor, VirtualConnectorClient.wait() then get() at once;
- new: executor.py's read (settled_decision / next_decision); one decision is published while this
  client is busy after an acknowledgement, which a client that only waits would miss.

A read is torn when its (prefill, decode, decision id) is not a published decision. Dynamo 1.4.0's
coordinator writes the three values as separate etcd puts, so the old read can see new counts with an
old decision id. Prints one JSON line per phase; exits 0 when the new read got every decision, in
order and never torn.

  python connector_check.py [--decisions N]    (Dynamo's interpreter; ETCD_ENDPOINTS reachable)
"""
import argparse
import asyncio
import json
import sys
import time

SPLITS = [(1, 3), (2, 2), (3, 1)]


def out(**fields):
    print(json.dumps(fields), flush=True)


async def acknowledged(coord, t0, limit=60):
    while not await coord.is_scaling_ready():
        if time.time() - t0 > limit:
            return False
        await asyncio.sleep(0.2)
    return True


async def phase(runtime, name: str, n: int) -> dict:
    from dynamo._core import VirtualConnectorClient, VirtualConnectorCoordinator

    import executor

    ns = f"connector-check-{name}-{time.time_ns()}"
    coord = VirtualConnectorCoordinator(runtime, ns, 1, 60, 60)
    await coord.async_init()
    client = VirtualConnectorClient(runtime, ns)
    published, reads, torn, stalls = [], [], [], 0
    quiesce = asyncio.Event()

    async def old_client():
        while True:
            await client.wait()
            d = await client.get()
            reads.append(executor.decision_key(d))
            # Keep the test going after a torn read: acknowledge the decision actually stored.
            real = await executor.settled_decision(client, settle_s=0.2)
            await client.complete(real)

    async def new_client():
        handled = (await executor.settled_decision(client, settle_s=0.2)).decision_id
        for i in range(n):
            d = await executor.next_decision(client, handled, quiesce)
            reads.append(executor.decision_key(d))
            handled = d.decision_id
            await client.complete(d)
            if i == n // 2:  # busy after an acknowledgement: the next decision is stored before the next wait
                await asyncio.sleep(3)

    task = asyncio.ensure_future(old_client() if name == "old" else new_client())
    await asyncio.sleep(0.5)  # the client is waiting before the first decision
    previous = None
    for i in range(n):
        split = SPLITS[i % len(SPLITS)]
        if split == previous:  # the coordinator skips a decision equal to the stored one
            split = SPLITS[(i + 1) % len(SPLITS)]
        t0 = time.time()
        await coord.update_scaling_decision(*split)
        published.append((*split, coord.read_state().decision_id))
        previous = split
        if not await acknowledged(coord, t0):
            stalls += 1
            break
    await asyncio.sleep(1)
    if name == "new":
        await asyncio.wait_for(task, 30)
    else:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    torn = [r for r in reads if r not in published]
    return dict(phase=name, published=len(published), reads=len(reads), torn=len(torn), torn_examples=torn[:5],
                stalls=stalls, in_order=[r for r in reads if r in published] == published)


async def main(n: int) -> int:
    from dynamo.runtime import DistributedRuntime

    runtime = DistributedRuntime(asyncio.get_running_loop(), "etcd", "tcp")
    try:
        old = await phase(runtime, "old", n)
        out(**old)
        new = await phase(runtime, "new", n)
        out(**new)
    finally:
        runtime.shutdown()
    passed = new["torn"] == 0 and new["in_order"] and new["reads"] == new["published"] == n and not new["stalls"]
    out(phase="result", passed=passed, old_torn=old["torn"], new_torn=new["torn"])
    return 0 if passed else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decisions", type=int, default=30)
    sys.exit(asyncio.run(main(ap.parse_args().decisions)))
