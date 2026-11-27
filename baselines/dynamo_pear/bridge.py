# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""One SGLang HTTP server (upstream native P/D role) made visible to Dynamo's planner the way Dynamo's
own SGLang worker (dynamo.sglang) registers itself:

- an endpoint instance at `<ns>.prefill.generate` (prefill) or `<ns>.backend.generate` (decode) under
  this process's runtime; its handler is never called (requests come through the SGLang Model
  Gateway), the planner only counts the instances;
- a model card with the engine's context length and KV capacity (`total_kv_blocks` pages of
  `kv_cache_block_size` tokens), which the planner's thresholds divide by;
- the engine's forward-pass metrics relayed to Dynamo's event plane. SGLang stamps them with
  `--forward-pass-metrics-worker-id`, which equals this runtime's instance id (the planner keeps only
  metrics whose worker id is a registered instance).

  python bridge.py --role prefill --port 30000 --ipc ipc:///tmp/fpm-w00-g0 \
      --model-path M --served-model-name S -- python3 -m sglang.launch_server ...

Runs with Dynamo's interpreter; the engine runs as a child in its own process group with this
environment minus PYTHONPATH (Dynamo's source tree stays out of the engine's imports). SIGTERM: leave
discovery, then SIGTERM the engine, SIGKILL its process group after --grace-s, and SIGKILL whatever of
the group is left once the engine has exited (a process can hang in Mooncake's transfer engine
destructor after its transfers are done). The bridge exits when the engine does.
"""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def log(msg: str):
    print(f"[bridge {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(url: str, timeout: float = 10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def capacity(port: int) -> dict:
    """Context length, page size, KV tokens and batch limits from the running server."""
    base = f"http://127.0.0.1:{port}"
    info = http_json(base + "/server_info", timeout=30)
    states = info.get("internal_states") or [{}]
    max_total = info.get("max_total_num_tokens") or states[0].get("max_total_num_tokens")
    if not max_total:
        max_total = http_json(base + "/v1/loads?include=core", timeout=30)["loads"][0].get("max_total_num_tokens")
    models = http_json(base + "/v1/models", timeout=30).get("data") or [{}]
    context = info.get("context_length") or models[0].get("max_model_len")
    page = info.get("page_size")
    if not (max_total and context and page):
        raise RuntimeError(f"capacity not found: max_total_num_tokens={max_total} context={context} page={page}")
    return {"context_length": int(context), "page_size": int(page), "max_total_num_tokens": int(max_total),
            "max_running_requests": info.get("max_running_requests"),
            "max_prefill_tokens": info.get("max_prefill_tokens")}


async def connect_runtime(runtime_cls, loop, timeout_s: float):
    """etcd and NATS run on rank 0, which stops answering while an engine with pinned host memory on
    it exits (the container freezes for up to a minute), so a failed connect is retried."""
    deadline = time.time() + timeout_s
    while True:
        try:
            return runtime_cls(loop, "etcd", "tcp")
        except Exception as e:  # noqa: BLE001 - the binding raises a bare Exception
            if time.time() > deadline:
                raise
            log(f"control plane unreachable ({e}); retrying in 10 s")
            await asyncio.sleep(10)


async def wait_registration(registration, stopping, engine, timeout_s):
    """A stalled directory registration must not swallow process shutdown."""
    async def engine_exit():
        while engine.poll() is None:
            await asyncio.sleep(.2)

    tasks = [asyncio.ensure_future(registration),
             asyncio.create_task(stopping.wait()), asyncio.create_task(engine_exit())]
    try:
        done, _ = await asyncio.wait(tasks, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if stopping.is_set():
            return False
        if engine.poll() is not None:
            raise RuntimeError("engine exited during directory registration")
        if tasks[0] not in done:
            raise TimeoutError("directory registration did not complete")
        await tasks[0]
        return True
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["prefill", "decode"], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ipc", required=True, help="SGLang FPM IPC base; DP rank r binds <ipc>.<r>")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--served-model-name", required=True)
    ap.add_argument("--grace-s", type=float, default=120)
    ap.add_argument("--ready-timeout-s", type=float, default=3 * 3600)
    ap.add_argument("--connect-timeout-s", type=float, default=900)
    ap.add_argument("--status-file", help="lifecycle record for the worker manager and the executor")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

    from dynamo.llm import FpmEventRelay, ModelInput, ModelRuntimeConfig, ModelType, WorkerType, register_model
    from dynamo.runtime import DistributedRuntime

    loop = asyncio.get_running_loop()
    runtime = await connect_runtime(DistributedRuntime, loop, a.connect_timeout_s)
    ns = os.environ.get("DYN_NAMESPACE", "dynamo")
    component = "prefill" if a.role == "prefill" else "backend"
    endpoint = runtime.endpoint(f"{ns}.{component}.generate")
    worker_id = str(endpoint.connection_id())
    cmd = cmd + ["--enable-forward-pass-metrics", "--forward-pass-metrics-worker-id", worker_id,
                 "--forward-pass-metrics-ipc-name", a.ipc]
    log(f"{a.role}: instance {worker_id} at {ns}.{component}.generate; engine: {' '.join(cmd)}")
    engine_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    engine = subprocess.Popen(cmd, env=engine_env, start_new_session=True)
    status = dict(role=a.role, worker_id=worker_id, engine_pid=engine.pid, started_at=time.time(),
                  registered=False, forced_kill=False)

    def record(**fields):
        status.update(fields)
        if a.status_file:
            path = Path(a.status_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(status, indent=2) + "\n")
            tmp.replace(path)

    stopping = asyncio.Event()
    loop.add_signal_handler(signal.SIGTERM, stopping.set)
    loop.add_signal_handler(signal.SIGINT, stopping.set)

    async def stop_engine():
        if "stopped_at" in status:  # the finally clause calls it again
            return engine.returncode
        t0 = time.time()
        if engine.poll() is None:
            engine.send_signal(signal.SIGTERM)
            deadline = time.time() + a.grace_s
            while engine.poll() is None and time.time() < deadline:
                await asyncio.sleep(1)
            if engine.poll() is None:
                log(f"engine still running {a.grace_s:.0f}s after SIGTERM; SIGKILL to its process group")
                status["forced_kill"] = True
        try:  # the engine's whole group: what is left of it after the engine exited, or all of it
            os.killpg(engine.pid, signal.SIGKILL)
            status["group_killed"] = True
        except ProcessLookupError:
            pass
        rc = engine.wait()
        try:
            record(engine_returncode=rc, stopped_at=time.time(), stop_s=round(time.time() - t0, 1), registered=False)
        except OSError as exc:
            log(f"cannot record engine cleanup: {exc!r}")
        return rc

    async def serve_engine():
        # Serve and register only once the engine answers, as dynamo.sglang does after engine init.
        t0 = time.time()
        while not stopping.is_set():
            if engine.poll() is not None:
                log(f"engine exited rc={engine.returncode} before it was ready")
                runtime.shutdown()
                return engine.returncode or 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001 - not up yet
                pass
            if time.time() - t0 > a.ready_timeout_s:
                log("engine not ready in time")
                await stop_engine()
                runtime.shutdown()
                return 1
            await asyncio.sleep(5)
        if stopping.is_set():
            rc = await stop_engine()
            runtime.shutdown()
            return rc

        cap = capacity(a.port)
        rc_cfg = ModelRuntimeConfig()
        rc_cfg.context_length = cap["context_length"]
        rc_cfg.total_kv_blocks = math.ceil(cap["max_total_num_tokens"] / cap["page_size"])
        if cap["max_running_requests"]:
            rc_cfg.max_num_seqs = int(cap["max_running_requests"])
        if cap["max_prefill_tokens"]:
            rc_cfg.max_num_batched_tokens = int(cap["max_prefill_tokens"])
        relay = FpmEventRelay(endpoint=endpoint, zmq_endpoint=f"{a.ipc}.0")
        log(f"engine ready after {time.time() - t0:.0f}s; capacity {cap}; relaying {a.ipc}.0")

        async def generate(request):
            raise RuntimeError("requests are routed by the SGLang Model Gateway, not through Dynamo")
            yield  # an async generator, like every Dynamo handler

        if a.role == "prefill":
            registration = register_model(
                ModelInput.Tokens, ModelType.Prefill, endpoint, a.model_path, a.served_model_name,
                kv_cache_block_size=cap["page_size"], runtime_config=rc_cfg,
                worker_type=WorkerType.Prefill, needs=[[WorkerType.Decode]])
        else:
            registration = register_model(
                ModelInput.Tokens, ModelType.Chat | ModelType.Completions, endpoint, a.model_path,
                a.served_model_name, kv_cache_block_size=cap["page_size"], runtime_config=rc_cfg,
                worker_type=WorkerType.Decode, needs=[[WorkerType.Prefill]])

        serving = asyncio.ensure_future(endpoint.serve_endpoint(generate, graceful_shutdown=False))
        if not await wait_registration(registration, stopping, engine, a.connect_timeout_s):
            return 0
        record(registered=True, registered_at=time.time(), capacity=cap)
        log(f"registered {a.role} instance {worker_id}")

        async def engine_exit():
            while engine.poll() is None:
                await asyncio.sleep(2)

        exited = asyncio.ensure_future(engine_exit())
        stop_wait = asyncio.ensure_future(stopping.wait())
        await asyncio.wait([exited, stop_wait, serving], return_when=asyncio.FIRST_COMPLETED)
        if engine.poll() is not None and not stopping.is_set():
            log(f"engine exited rc={engine.returncode}")
        runtime.shutdown()
        rc = await stop_engine()
        del relay
        log(f"stopped (engine rc={rc})")
        return 0 if stopping.is_set() else (rc or 1)

    try:
        record()
        return await serve_engine()
    finally:
        # Registration or metric setup can fail after the engine has started; the bridge never leaves
        # an unowned child when it exits.
        try:
            runtime.shutdown()
        except Exception as exc:  # noqa: BLE001
            log(f"runtime shutdown failed: {exc!r}")
        await stop_engine()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
