# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Read-only subscriber that records the forward-pass metrics every worker generation publishes to
Dynamo's event plane, the input the planner scales on.

  python fpm_monitor.py --out DIR      (Dynamo's interpreter, DYN_* environment)

Every 5 s it appends a row to DIR/fpm-observations.jsonl and rewrites DIR/FPM_LATEST.json: per role
and worker id, the samples seen, the samples with requests scheduled, and the latest sample.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import threading
import time

import msgspec


def save(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


async def main(out: Path) -> None:
    from dynamo.llm import FpmEventSubscriber
    from dynamo.runtime import DistributedRuntime

    ns = os.environ["DYN_NAMESPACE"]
    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(loop, "etcd", "tcp")
    stop = asyncio.Event()
    lock, seen, errors = threading.Lock(), {}, []
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    subscribers = {role: FpmEventSubscriber(runtime.endpoint(f"{ns}.{component}.generate"))
                   for role, component in (("prefill", "prefill"), ("decode", "backend"))}

    def receive(role, sub):
        try:
            while not stop.is_set():
                raw = sub.recv()
                if raw is None:
                    return
                value = msgspec.msgpack.decode(raw)
                worker = str(value["worker_id"])
                with lock:
                    row = seen.setdefault(role, {}).setdefault(worker, dict(samples=0, nonzero_samples=0))
                    row.update(samples=row["samples"] + 1, last_received_at=time.time(), latest=value)
                    scheduled = value["scheduled_requests"]
                    if scheduled["num_prefill_requests"] + scheduled["num_decode_requests"] > 0:
                        row.update(nonzero_samples=row["nonzero_samples"] + 1, last_nonzero_at=time.time(),
                                   last_nonzero=value)
        except BaseException as error:  # noqa: BLE001 - recorded and fails the monitor
            if not stop.is_set():
                with lock:
                    errors.append(dict(role=role, error=repr(error)))

    for role, sub in subscribers.items():
        threading.Thread(target=receive, args=(role, sub), daemon=True).start()
    out.mkdir(parents=True, exist_ok=True)
    try:
        with (out / "fpm-observations.jsonl").open("a") as log:
            while not stop.is_set():
                with lock:
                    row = dict(at=time.time(), roles=json.loads(json.dumps(seen)), errors=list(errors))
                log.write(json.dumps(row) + "\n")
                log.flush()
                save(out / "FPM_LATEST.json", row)
                if row["errors"]:
                    raise RuntimeError(row["errors"])
                try:
                    await asyncio.wait_for(stop.wait(), 5)
                except asyncio.TimeoutError:
                    pass
    finally:
        stop.set()
        for sub in subscribers.values():
            sub.shutdown()
        runtime.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    asyncio.run(main(Path(ap.parse_args().out)))
