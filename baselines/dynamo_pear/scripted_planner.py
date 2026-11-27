# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Publish scripted P/D decisions the way the Dynamo planner does in a virtual environment, so the
executor's role switches can be tested on a schedule.

The planner's VirtualConnector hands each decision to Dynamo's VirtualConnectorCoordinator
(update_scaling_decision); the deployment acknowledges it through VirtualConnectorClient.complete.
This process publishes each scripted step [delay_s, num_prefill, num_decode] in order and waits
until the coordinator reports the step acknowledged (is_scaling_ready; Dynamo 1.4.0's
wait_for_scaling_completion returns at once after the first acknowledgement), logging both times.

  python scripted_planner.py --config script.json    (Dynamo's interpreter, DYN_* environment)

script.json: {"namespace", "script": [[delay_s, p, d], ...], "out": "<jsonl>"}.
"""
import argparse
import asyncio
import json
from pathlib import Path
import time

# The planner's own values (dynamo/planner/connectors/virtual.py): check every 10 s, give up after 30 min.
CHECK_INTERVAL_S, MAX_WAIT_S = 10, 1800


def record(path: Path, event: str, **fields) -> None:
    with path.open("a") as f:
        f.write(json.dumps(dict(event=event, wall=time.time(), **fields)) + "\n")


async def main(cfg: dict) -> None:
    from dynamo._core import VirtualConnectorCoordinator
    from dynamo.runtime import DistributedRuntime

    out = Path(cfg["out"])
    runtime = DistributedRuntime(asyncio.get_running_loop(), "etcd", "tcp")
    coord = VirtualConnectorCoordinator(runtime, cfg["namespace"], CHECK_INTERVAL_S, MAX_WAIT_S,
                                        MAX_WAIT_S // CHECK_INTERVAL_S)
    await coord.async_init()
    try:
        for delay, p, d in cfg["script"]:
            await asyncio.sleep(delay)
            t0 = time.time()
            await coord.update_scaling_decision(int(p), int(d))
            state = coord.read_state()
            record(out, "decision_published", target_prefill=p, target_decode=d,
                   decision_id=getattr(state, "decision_id", None))
            while not await coord.is_scaling_ready():
                if time.time() - t0 > MAX_WAIT_S:
                    raise TimeoutError(f"decision {state.decision_id} not acknowledged in {MAX_WAIT_S} s")
                await asyncio.sleep(2)
            record(out, "decision_acknowledged", target_prefill=p, target_decode=d,
                   decision_id=getattr(state, "decision_id", None), seconds=round(time.time() - t0, 1))
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    asyncio.run(main(json.loads(Path(ap.parse_args().config).read_text())))
