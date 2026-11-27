#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Paired single-engine decode comparison on one 8-GPU H100 machine: one engine at a time, TP 4 on
GPUs 0-3, the same requests in the same order.

  A   upstream SGLang v0.5.23: the stock image's installed package (/sgl-workspace/sglang at 297e54fd,
      with its compiled Rust extensions), copied into /opt/sglang-upstream and checked file by file
      against that image's manifest before A starts; the Dynamo baseline's engine arguments
      (baselines/dynamo_pear/settings.py ENGINE_COMMON + ENGINE_OPS, with --image-processor-backend pil)
  B   our engine with A's arguments, no PEAR switch, chain verify with 8 draft tokens, GDN cache rules off
  B2  B with the GDN cache pool rule (18 texts of 41,183 tokens)
  C   our engine, the final combination (PEAR switches, 16 draft tokens, GDN cache rules, static share 0.73)

Every engine runs with SGLANG_TIMEOUT_KEEP_ALIVE=120 (section 0.4) and logs every decode step
(--decode-log-interval 1); ours also write the scheduler
trace with GPU timing and phase timers. Per engine: start, check (A: the Rust TreeCore in the log and
version 0.5.23), warm up (the first 32 requests, 256 tokens), flush the cache, pass c16 (every request
at concurrency 16), flush, pass c36, stop. One torch profiler window (CPU and GPU, 50 steps) runs in
the middle of each pass.

  python3 paired_engines.py --out DIR --requests FILE [--variants A,B,B2,C] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

DEV = "/opt/pear-dev"
ENGINE_PATH = f"{DEV}/evolving_infra/engine"
SKILL = f"{DEV}/skills/optimize-speculative-decoding/scripts"
UPSTREAM = "/opt/sglang-upstream"
PACK = "/runs/pear-serve/stack/tools/sglang-stock-297e54fd"
PORT = 30000
URL = f"http://127.0.0.1:{PORT}"
GPUS = "0,1,2,3"
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "ignore_eos": True}
PASSES = ((16, 240.0), (36, 150.0))  # (concurrency, seconds into the pass when the profile window starts)
PROFILE_STEPS = 50

sys.path.insert(0, f"{DEV}/baselines/dynamo_pear")
sys.path.insert(0, f"{DEV}/examples/modal")


def log(msg: str) -> None:
    print(f"[paired {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http(path: str, body=None, timeout: float = 30.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode(errors="replace")
        return r.status, text


def manifest(root: str) -> dict:
    out = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            if f.endswith((".pyc", ".pyo")):
                continue
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def install_upstream(out: str) -> dict:
    """Unpack the stock image's sglang into UPSTREAM and compare every file with that image's manifest."""
    with open(f"{PACK}/upstream.tar.gz", "rb") as fh:
        tar_sha = hashlib.sha256(fh.read()).hexdigest()
    os.makedirs(UPSTREAM, exist_ok=True)
    with tarfile.open(f"{PACK}/upstream.tar.gz") as t:
        t.extractall(UPSTREAM)
    want = json.load(open(f"{PACK}/sglang-manifest.json"))
    got = manifest(f"{UPSTREAM}/sglang")
    res = dict(tarball_sha256=tar_sha, info=json.load(open(f"{PACK}/info.json")), files_expected=len(want),
               files_installed=len(got), identical=sum(1 for k in want if got.get(k) == want[k]),
               differ=sorted(k for k in want if k in got and got[k] != want[k])[:50],
               missing=sorted(k for k in want if k not in got)[:50], extra=sorted(k for k in got if k not in want)[:50])
    res["match"] = res["identical"] == len(want) == len(got)
    probe = subprocess.run([sys.executable, "-c", "import sglang; print(sglang.__version__, sglang.__file__)"],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=UPSTREAM))
    res["import"] = (probe.stdout + probe.stderr).strip()[-500:]
    json.dump(res, open(f"{out}/A-install.json", "w"), indent=1)
    return res


def variants(out: str) -> dict:
    import pear_stack as ps
    import settings as base
    serve = ["--served-model-name", base.SERVED, "--host", "127.0.0.1", "--port", str(PORT),
             "--base-gpu-id", "0", "--decode-log-interval", "1"]
    common = list(base.ENGINE_COMMON) + list(base.ENGINE_OPS) + serve
    ours = ["python3", "-m", "decoupled_engine.launch_server", *common]
    ours_env = {"PYTHONPATH": ENGINE_PATH, "SGLANG_SCHED_TRACE_GPU_TIME": "1", "SGLANG_SCHED_PHASE_TIMERS": "1"}
    pool_rule = {k: v for k, v in ps.GDN_CACHE_ENV.items() if "HOST" not in k}

    def trace(name):
        return ["--sched-trace-dir", f"{out}/{name}/trace"]
    return {
        "A": dict(cmd=["python3", "-m", "sglang.launch_server", *common], env={"PYTHONPATH": UPSTREAM}),
        "B": dict(cmd=ours + ["--speculative-num-draft-tokens", "8"] + trace("B"), env=dict(ours_env)),
        "B2": dict(cmd=ours + ["--speculative-num-draft-tokens", "8"] + trace("B2"), env={**ours_env, **pool_rule}),
        "C": dict(cmd=ours + ["--speculative-num-draft-tokens", "16", "--mem-fraction-static", str(ps.MEM_FRACTION_STATIC)]
                  + trace("C"), env={**ours_env, **ps.PEAR_TARGET_SWITCHES, **ps.PEAR_SPEC_SWITCHES, **ps.GDN_CACHE_ENV}),
    }


def engine_env(extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # Section 0.4: the HTTP server keeps an idle connection open for 120 s (both systems).
    env.update(CUDA_VISIBLE_DEVICES=GPUS, NO_PROXY="*", no_proxy="*", SGLANG_TIMEOUT_KEEP_ALIVE="120")
    env.update(extra)
    return env


def wait_ready(proc, logpath: str, limit_s: float = 1800.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            return False
        try:
            ok = http("/health", timeout=5)[0] == 200
        except Exception:  # noqa: BLE001 - not up yet
            ok = False
        if ok and "fired up" in open(logpath, errors="replace").read():
            return True
        time.sleep(5)
    return False


def stop(proc) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
    for _ in range(60):  # until GPUs 0-3 hold less than 2 GB each
        used = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split("\n")
        busy = [l for l in used if l.strip() and int(l.split(",")[0]) < 4 and int(l.split(",")[1]) > 2048]
        if not busy:
            return
        time.sleep(2)
    log(f"GPUs still in use after stop: {busy}")


def flush() -> bool:
    for _ in range(60):
        try:
            if http("/flush_cache", body={}, timeout=30)[0] == 200:
                return True
        except Exception:  # noqa: BLE001 - busy: retry
            pass
        time.sleep(2)
    return False


def client(name: str, out: str, requests: str, concurrency: int, cap=None) -> dict:
    cmd = ["python3", f"{SKILL}/fixed_batch_client.py", "--endpoint", URL, "--requests", requests,
           "--concurrency", str(concurrency), "--out", out, "--arm", name, "--node", "0", "--timeout", "3600",
           "--sampling", json.dumps(SAMPLING)]
    if cap:
        cmd += ["--max-new-tokens-cap", str(cap)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, NO_PROXY="*", no_proxy="*"))
    os.makedirs(out, exist_ok=True)
    open(f"{out}/client.log", "w").write(p.stdout + p.stderr)
    return dict(rc=p.returncode, start=t0, end=time.time(), tail=(p.stdout + p.stderr)[-600:])


def profile_later(delay: float, outdir: str, record: dict) -> threading.Thread:
    def run():
        time.sleep(delay)
        record["start"] = time.time()
        try:
            record["reply"] = http("/start_profile", {"output_dir": outdir, "num_steps": PROFILE_STEPS,
                                                      "activities": ["CPU", "GPU"]}, timeout=600)
        except Exception as e:  # noqa: BLE001 - keep the pass going
            record["error"] = repr(e)
        record["returned"] = time.time()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def run_variant(name: str, spec: dict, out: str, requests: str, warmup: str) -> dict:
    vdir = f"{out}/{name}"
    os.makedirs(vdir, exist_ok=True)
    rec = dict(name=name, cmd=spec["cmd"], env=spec["env"])
    logpath = f"{vdir}/engine.log"
    proc = subprocess.Popen(spec["cmd"], stdout=open(logpath, "w"), stderr=subprocess.STDOUT,
                            env=engine_env(spec["env"]), start_new_session=True, cwd=vdir)
    t0 = time.time()
    try:
        ready = wait_ready(proc, logpath)
        rec["ready_s"] = round(time.time() - t0, 1)
        if not ready:
            rec["error"] = f"not ready (rc={proc.poll()})"
            return rec
        text = open(logpath, errors="replace").read()
        rec["tree_core_lines"] = sorted({l.split("] ", 1)[-1][:200] for l in text.splitlines()
                                         if "TP0" in l and ("Tree Core" in l or "TreeCore" in l or "Tree cache" in l)})
        try:
            info = json.loads(http("/server_info", timeout=30)[1])
        except Exception as e:  # noqa: BLE001
            info = {"error": repr(e)}
        json.dump(info, open(f"{vdir}/server_info.json", "w"), indent=1, default=str)
        rec["version"] = info.get("version")
        rec["resolved"] = {k: info.get(k) for k in ("speculative_num_draft_tokens", "speculative_num_steps",
                                                     "mem_fraction_static", "max_total_num_tokens", "max_running_requests",
                                                     "disable_overlap_schedule", "chunked_prefill_size", "cuda_graph_max_bs",
                                                     "decode_log_interval", "attention_backend")}
        if name == "A":
            rust = any("RustUnifiedTreeCore" in l for l in rec["tree_core_lines"])
            python_fallback = "Using the Python TreeCore" in text
            rec["checks"] = dict(rust_tree_core=rust, python_tree_core_fallback=python_fallback,
                                 version_0_5_23=rec["version"] == "0.5.23")
            if not (rust and not python_fallback and rec["version"] == "0.5.23"):
                rec["error"] = "A's checks failed: no measurement"
                return rec
        rec["warmup"] = client(f"{name}-warmup", f"{vdir}/warmup", warmup, 16, cap=256)
        rec["flush_after_warmup"] = flush()
        rec["passes"] = {}
        for concurrency, at in PASSES:
            prof = {}
            th = profile_later(at, f"{vdir}/profile-c{concurrency}", prof)
            res = client(f"{name}-c{concurrency}", f"{vdir}/c{concurrency}", requests, concurrency)
            th.join(timeout=5)
            res["profile"] = prof
            res["flush_after"] = flush()
            rec["passes"][f"c{concurrency}"] = res
            log(f"{name} c{concurrency}: rc={res['rc']} {res['end'] - res['start']:.0f} s")
        try:
            json.dump(json.loads(http("/server_info", timeout=30)[1]), open(f"{vdir}/server_info_end.json", "w"),
                      indent=1, default=str)
        except Exception:  # noqa: BLE001
            pass
        return rec
    finally:
        stop(proc)
        rec["stopped"] = time.time()
        json.dump(rec, open(f"{vdir}/record.json", "w"), indent=1, default=str)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--variants", default="A,B,B2,C")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    specs = variants(a.out)
    names = a.variants.split(",")
    if a.dry_run:
        for n in names:
            print(n, json.dumps(specs[n]["env"]), " ".join(specs[n]["cmd"]))
        return 0
    warmup = f"{a.out}/warmup.jsonl"
    with open(a.requests) as src, open(warmup, "w") as dst:
        for i, line in enumerate(src):
            if i >= 32:
                break
            dst.write(line)
    summary = {}
    if "A" in names:
        inst = install_upstream(a.out)
        log(f"upstream install: match={inst['match']} identical={inst['identical']}/{inst['files_expected']} "
            f"import={inst['import']}")
        if not inst["match"]:
            names = [n for n in names if n != "A"]
            summary["A"] = dict(error="installed sglang differs from the stock image", install=inst)
    for n in names:
        log(f"starting {n}")
        summary[n] = run_variant(n, specs[n], a.out, a.requests, warmup)
        log(f"{n} done: {summary[n].get('error') or 'ok'}")
        json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
