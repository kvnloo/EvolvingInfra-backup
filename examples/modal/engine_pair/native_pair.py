"""Serve the two fixed-role native SGLang workers and its stock gateway, then replay the paired inputs."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request

DEV = Path("/opt/pear-dev")
HERE = Path.cwd()
MODEL = "/weights/Qwen3.8-27B-PEAR"
DRAFT = "/weights/Qwen3.8-27B-PEAR-DFlash2"
REQUESTS = "/runs/pear-serve/stack/requests/explore.jsonl"
TOOLS = Path("/runs/pear-serve/stack/tools")
STOCK = TOOLS / "sglang-stock-297e54fd"
MOUNT = DEV / "examples/modal/engine_pair"
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "ignore_eos": True}
sys.path[:0] = [str(DEV/"baselines/dynamo_pear"), str(DEV/"examples/modal"), str(MOUNT)]
import settings
import paired_engines
import pear_node


def save(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2) + "\n")


def request(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


def wait_http(path, predicate, processes, seconds):
    deadline = time.monotonic() + seconds
    last = ""
    while time.monotonic() < deadline:
        for name, proc in processes.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} stopped: {proc.returncode}, see {name}.log")
        try:
            result = predicate(request(path))
            if result:
                return result
        except Exception as exc:
            last = str(exc)
        time.sleep(2)
    raise TimeoutError(f"{path} did not become ready: {last}")


def start(name, cmd, env, processes):
    (HERE/(name+".cmd")).write_text(shlex.join(cmd)+"\n")
    with (HERE/(name+".log")).open("w") as dest:
        processes[name] = subprocess.Popen(cmd, env=env, stdout=dest, stderr=subprocess.STDOUT,
                                           cwd=HERE, start_new_session=True)


def stop(processes):
    for proc in reversed(list(processes.values())):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    for proc in processes.values():
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)


def run_client(name, requests, expected, cap=None):
    client = DEV/"skills/optimize-speculative-decoding/scripts/fixed_batch_client.py"
    cmd = [sys.executable, str(client), "--endpoint", f"http://127.0.0.1:{settings.SMG_PORT}",
           "--requests", str(requests), "--concurrency", "16", "--arm", name, "--out", str(HERE/name),
           "--sampling", json.dumps(SAMPLING), "--node", "router"]
    if cap is not None:
        cmd += ["--max-new-tokens-cap", str(cap)]
    (HERE/(name+".cmd")).write_text(shlex.join(cmd)+"\n")
    with (HERE/(name+".log")).open("w") as log:
        subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                       env=os.environ | {"NO_PROXY": "*", "no_proxy": "*"}, timeout=3000, check=True)
    out = json.loads((HERE/name/"run.json").read_text())
    assert (out["n_done"], out["n_failed"]) == (expected, 0), out
    print(name, out["n_done"], "done", out["t_end"]-out["t_start"], flush=True)


def flush(port):
    for _ in range(60):
        try:
            request(f"http://127.0.0.1:{port}/flush_cache", {})
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"cache flush failed on {port}")


def main():
    info = paired_engines.install_upstream(str(HERE))
    assert info["match"] and info["info"]["git"] == "297e54fd105e974cdf401e5b4d20253a22c16f90"
    gateway_dir = Path("/tmp/pear-stock-model-gateway")
    gateway_dir.mkdir(exist_ok=True)
    archive = STOCK/"smg-stock.tar.gz"
    gateway = json.loads(Path(str(archive)+".json").read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == gateway["sha256"]
    with tarfile.open(archive) as src:
        src.extractall(gateway_dir, filter="data")
    save("stock-gateway.json", gateway)
    node = json.loads((HERE.parent/"node.json").read_text())
    ip, nics = node["ip"], node["transport"]["nics"]
    ws = settings.workers(1)
    processes = {}
    runtime = os.environ | pear_node.rdma_library_env() | settings.engine_env(ip, "efa")
    runtime.update(SGLANG_TIMEOUT_KEEP_ALIVE="120", PAIR_CLOCK="1")
    try:
        for w, role in zip(ws, ("prefill", "decode")):
            name = w["name"]
            cmd = settings.engine_command(w, role, nics, "efa")
            cmd[cmd.index("--speculative-draft-model-path")+1] = DRAFT
            cmd.extend(["--random-seed", "424242", "--decode-log-interval", "1",
                        "--mem-fraction-static", "0.73", "--max-running-requests", "48"])
            # Native resolves its DFlash2 chain length from the official drafter config.
            env = runtime | {"CUDA_VISIBLE_DEVICES": settings.visible_gpus(w),
                             "PYTHONPATH": str(MOUNT)+":"+paired_engines.UPSTREAM}
            save(name+".env.json", {key:value for key,value in env.items() if
                 key.startswith(("SGLANG_", "MOONCAKE_", "PAIR_")) or key in ("CUDA_VISIBLE_DEVICES","PYTHONPATH")})
            start(name, cmd, env, processes)
        for w, role in zip(ws, ("prefill","decode")):
            port = w["port"]
            wait_http(f"http://127.0.0.1:{port}/health", lambda _: True, processes, 1700)
            resolved = json.loads(request(f"http://127.0.0.1:{port}/server_info"))
            save(role+"-server.json", resolved)
            for key,val in dict(version="0.5.23", model_path=MODEL, speculative_draft_model_path=DRAFT,
                    tp_size=4, speculative_num_draft_tokens=8, speculative_algorithm="DFLASH",
                    disaggregation_mode=role, attention_backend="fa3", page_size=256,
                    random_seed=424242).items():
                assert resolved.get(key)==val, (role,key,resolved.get(key),val)
            print("ready",role,port,flush=True)
        cmd = settings.smg_command([ip], {0: "prefill", 1: "decode"})
        cmd[:1] = [sys.executable, str(gateway_dir/"smg")]
        start("gateway", cmd, runtime | {"PYTHONPATH": str(gateway_dir)+":"+paired_engines.UPSTREAM}, processes)
        def healthy(data):
            result = json.loads(data)
            return result if result["total"]==2 and all(w["is_healthy"] for w in result["workers"]) else None
        workers = wait_http(f"http://127.0.0.1:{settings.SMG_PORT}/workers", healthy, processes, 450)
        save("workers.json", workers)
        run_client("warmup", HERE.parent/"warmup.jsonl", 32, 256)
        for w in ws:
            flush(w["port"])
        save("flush.json", {"prefill": True, "decode": True})
        run_client("pass", REQUESTS, 559)
    finally:
        stop(processes)


if __name__ == "__main__":
    main()
