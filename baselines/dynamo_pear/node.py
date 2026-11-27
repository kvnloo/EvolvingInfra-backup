# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""What runs in each container of a Dynamo-baseline run (Modal-agnostic apart from the Dict and Volume
handed in by app.py).

Every node runs its worker manager (worker_manager.py), which starts and stops the node's two engines
through the bridge. Rank 0 also runs etcd and NATS, starts the engines in their initial roles, starts
the SGLang Model Gateway and the forward-pass-metrics monitor, then the run of its kind:

  smoke   B3: the request file through the gateway with --logprobs (the reference node scores it)
  switch  B4: the executor applies scripted planner decisions while the request file loops through
          the gateway; then the real planner runs advisory-only to show it reads the engines' metrics

The node-local run directory /tmp/run/<run_id>/node<rank> is mirrored to the results Volume under
<run_id>/node<rank>/. The reference node of the probability check (reference_main) runs the plain
engines: AR (no speculation) on GPUs 0-3 and the scorer (no speculation, FP32 output layer) on GPUs 4-7.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings  # noqa: E402

if os.path.isdir(settings.CODE_DIR):  # inside the image: executor.py and the other scripts live here
    sys.path.append(settings.CODE_DIR)

CLIENT = "/skill/scripts/fixed_batch_client.py"
# The probability check every agent uses (PROGRESS.md 0.4): token_forcing.py of commit 3281d8c
# (sha256 c46ab423...), copied into checks/ beside this file.
TOKEN_FORCING = f"{settings.CODE_DIR}/checks/token_forcing.py"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: str, timeout: int = 900) -> tuple:
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def http_ok(url: str, timeout: float = 5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - not up yet
        return False


def http_json(url: str, timeout: float = 30, body=None, method=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
    except urllib.error.HTTPError as e:  # keep the server's explanation
        raise RuntimeError(f"{method or 'GET'} {url}: HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}") from e
    try:
        return json.loads(raw)
    except ValueError:
        return raw


class Ctl:
    """modal.Dict with retries (the Dict backend can answer 'overloaded' under load)."""

    def __init__(self, d, run_id: str):
        self.d, self.run_id = d, run_id

    def get(self, key: str, give_up_s: float = 900):
        t0 = time.time()
        while True:
            try:
                return self.d.get(f"{self.run_id}:{key}")
            except Exception as e:  # noqa: BLE001 - transient control-plane errors
                if time.time() - t0 > give_up_s:
                    raise
                log(f"ctl get {key} failed: {e!r}; retrying")
                time.sleep(5 + 5 * random.random())

    def put(self, key: str, value, give_up_s: float = 900):
        t0 = time.time()
        while True:
            try:
                self.d[f"{self.run_id}:{key}"] = value
                return
            except Exception as e:  # noqa: BLE001
                if time.time() - t0 > give_up_s:
                    raise
                log(f"ctl put {key} failed: {e!r}; retrying")
                time.sleep(5 + 5 * random.random())


class Syncer(threading.Thread):
    """Mirror a node-local directory into the results Volume every `period` seconds."""

    def __init__(self, src: str, dst: str, volume, period: int = 60):
        super().__init__(daemon=True)
        self.src, self.dst, self.volume, self.period = src, dst, volume, period
        self.lock = threading.Lock()

    def sync(self):
        with self.lock:
            os.makedirs(self.dst, exist_ok=True)
            sh(f"cp -ru {self.src}/. {self.dst}/", timeout=600)
            self.volume.commit()

    def run(self):
        while True:
            time.sleep(self.period)
            try:
                self.sync()
            except Exception as e:  # noqa: BLE001
                log(f"sync failed: {e!r}")


def start(cmd: list, directory: str, name: str, env: dict | None = None) -> subprocess.Popen:
    Path(directory).mkdir(parents=True, exist_ok=True)
    Path(directory, f"{name}.cmd").write_text(shlex.join(cmd))
    out = open(f"{directory}/{name}.log", "w")
    return subprocess.Popen(cmd, env=dict(os.environ, **(env or {})), stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop(p: subprocess.Popen | None, timeout: float = 60, sig: int = 15):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, sig)
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
    except ProcessLookupError:
        pass


# ------------------------------------------------------------------------------------------- NICs

PABI59_LIB = "/opt/rdma-core-pabi59/lib"


def rdma_library_env() -> dict:
    """LD_LIBRARY_PATH for processes that load Mooncake on this node: the rdma-core 59 libmlx5 first
    when the node's libibverbs exports private ABI 59 (Modal's AWS EFA nodes), else unchanged. The same
    rule as the Evolving Infra harness (examples/modal/pear_node.py)."""
    try:
        with open("/usr/lib/x86_64-linux-gnu/libibverbs.so.1", "rb") as f:
            pabi59 = b"IBVERBS_PRIVATE_59" in f.read()
    except OSError:
        return {}
    if not pabi59 or not os.path.isdir(PABI59_LIB):
        return {}
    rest = os.environ.get("LD_LIBRARY_PATH", "")
    return {"LD_LIBRARY_PATH": PABI59_LIB + (":" + rest if rest else "")}

def is_efa(nic: str) -> bool:
    """AWS EFA devices appear as rdmap<bus>s<slot> (mlx5_<n> for InfiniBand / RoCE)."""
    return nic.startswith("rdmap")


def nic_groups(gpu_paths: dict, nic_paths: dict) -> dict:
    """GPU index -> its RDMA devices by PCI locality, the same rule as the Evolving Infra harness
    (examples/modal/node.py): the longest common PCI path, index order as fallback. InfiniBand / RoCE:
    the one NIC beside each GPU. AWS EFA: every EFA device beside the GPU (four per H100 on p5),
    comma-separated, as --disaggregation-ib-device takes them. gpu_paths is in nvidia-smi order; a
    GPU without a PCI path is None."""
    nics = sorted(nic_paths)
    if not nics:
        return {}
    efa = all(is_efa(n) for n in nics)
    mapping, used = {}, set()
    for idx, gp in gpu_paths.items():
        if gp is None:
            mapping[idx] = nics[int(idx) % len(nics)]
            continue

        def common(n):
            return next((i for i, (a, b) in enumerate(zip(gp, nic_paths[n])) if a != b), min(len(gp), len(nic_paths[n])))
        if efa:
            top = max(common(n) for n in nics)
            mapping[idx] = ",".join(n for n in nics if common(n) == top)
            continue
        best = max(nics, key=lambda n: (common(n), n not in used))
        used.add(best)
        mapping[idx] = best
    return mapping


def nic_map() -> dict:
    """This node's GPU -> RDMA devices map from sysfs."""
    root = "/sys/class/infiniband"
    nics = sorted(os.listdir(root)) if os.path.isdir(root) else []
    rc, text = sh("nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader")
    gpu_paths = {}
    for line in text.splitlines():
        idx, bus = (x.strip() for x in line.split(","))
        dev = f"/sys/bus/pci/devices/{bus.lower()[-12:]}"
        gpu_paths[idx] = os.path.realpath(dev).split("/") if os.path.exists(dev) else None
    nic_paths = {n: os.path.realpath(f"{root}/{n}/device").split("/") for n in nics}
    return nic_groups(gpu_paths, nic_paths)


# ------------------------------------------------------------------------------------------- kernel cache

def restore_kcache(volume) -> dict | None:
    """Unpack the JIT caches (/cache and /root/.cache) a previous run saved, if any: engines then skip
    the kernel compilation of a cold start."""
    os.makedirs("/cache", exist_ok=True)
    volume.reload()
    if not os.path.exists(settings.KCACHE):
        log("no kernel cache: cold start")
        return None
    t0 = time.time()
    sh(f"tar -xf {settings.KCACHE} -C /", timeout=1800)
    log(f"restored kernel cache in {time.time() - t0:.0f}s")
    return dict(bytes=os.path.getsize(settings.KCACHE), seconds=round(time.time() - t0, 1))


def save_kcache(volume):
    """Rewrite the cache tar at the end of a run; never fails the run."""
    try:
        os.makedirs(os.path.dirname(settings.KCACHE), exist_ok=True)
        tmp = settings.KCACHE + ".tmp"
        dirs = " ".join(d for d in ("cache", "root/.cache") if os.path.isdir("/" + d))
        sh(f"tar -cf {tmp} --exclude=root/.cache/pip --exclude=root/.cache/uv -C / {dirs} && mv {tmp} {settings.KCACHE}",
           timeout=1800)
        volume.commit()
        log(f"saved kernel cache ({os.path.getsize(settings.KCACHE) / 2**30:.1f} GiB)")
    except Exception as e:  # noqa: BLE001
        log(f"kernel cache not saved: {e!r}")


# ------------------------------------------------------------------------------------------- engines

EXPECTED = dict(tp_size=4, page_size=256, context_length=262144, speculative_algorithm="DFLASH",
                mamba_ssm_dtype="float32", mamba_radix_cache_strategy="extra_buffer", mamba_track_interval=256,
                mm_preprocess_cache_size_mb=4096, image_processor_backend="pil", enable_cache_report=True,
                incremental_streaming_output=True, enable_forward_pass_metrics=True)
# Prefill engines hold the 62 GB-per-rank host tier; upstream runs decode engines without a radix cache
# under DFLASH and so without the host tier (settings.HICACHE).
EXPECTED_ROLE = {"prefill": dict(enable_hierarchical_cache=True, hicache_size=62),
                 "decode": dict(enable_hierarchical_cache=False, disable_radix_cache=True)}


def server_args(info: dict) -> dict:
    return info.get("server_args", info) if isinstance(info, dict) else {}


def check_settings(info: dict, role: str) -> dict:
    """The resolved settings of one engine against PROGRESS.md 0.4 and its role."""
    args = server_args(info)
    expected = dict(EXPECTED, **EXPECTED_ROLE[role], disaggregation_mode=role)
    wrong = {k: dict(expected=v, actual=args.get(k)) for k, v in expected.items() if args.get(k) != v}
    return dict(passed=not wrong, wrong=wrong)


AVAIL = re.compile(r"\[[^\]\n]*\b(TP\d+)\][^\n]*\b(avail mem|available_gpu_mem)=([\d.]+) GB")


def engine_avail(text: str) -> dict:
    """Per TP rank, the last free GPU memory an engine log reports, in GB: "avail_mem" (after the last
    CUDA graph capture) and "available_gpu_mem" (the last line of startup)."""
    out: dict = {}
    for m in AVAIL.finditer(text):
        out.setdefault(m.group(1), {})[m.group(2).replace(" ", "_")] = float(m.group(3))
    return out


def gpu_memory() -> dict:
    """Every GPU's used, free and total memory in MiB (nvidia-smi)."""
    rows = sh("nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total --format=csv,noheader,nounits")[1]
    return {int(r.split(",")[0]): dict(used=int(r.split(",")[1]), free=int(r.split(",")[2]), total=int(r.split(",")[3]))
            for r in rows.splitlines() if r.strip()}


def decode_row(load: dict) -> dict:
    """A decode engine's requests, queues and KV use in one /v1/loads snapshot (include=core,disagg,queues):
    `waiting` holds requests whose KV has arrived and that wait to run, `transfer` requests with KV slots
    whose KV is arriving, `prealloc` requests still waiting for KV slots."""
    disagg, queues = load.get("disaggregation") or {}, load.get("queues") or {}
    return dict(running=load["num_running_reqs"], waiting=queues.get("waiting"),
                prealloc=disagg.get("decode_prealloc_queue_reqs"), transfer=disagg.get("decode_transfer_queue_reqs"),
                retracted=disagg.get("decode_retracted_queue_reqs"), used_tokens=load.get("num_used_tokens"),
                token_usage=load.get("token_usage"), max_running=load.get("max_running_requests"),
                kv_transfer_gb_s=disagg.get("kv_transfer_speed_gb_s"))


def decode_load_summary(rows: list, since: float = 0) -> dict:
    """The decode engine over the samples taken at or after `since`: how many requests ran, how many held
    a request slot (running, waiting to run, or with KV arriving: upstream gives every pre-allocated
    request one of the max_running_requests slots), how full its KV pool was, the KV tokens per request
    holding a slot, and what queued requests waited on. A sample waits on KV when requests sat in the
    pre-allocation queue while the pool was at least 90% used and slots were free; it waits on slots
    when requests sat in the pre-allocation queue with every slot held; it waits on the running limit
    when the limit of running requests was reached and requests whose KV had arrived waited to run."""
    d = [r["decode"] for r in rows if r["at"] >= since and isinstance(r.get("decode"), dict)]
    if not d:
        return dict(samples=0)

    def q(values, p):
        values = sorted(values)
        return values[min(len(values) - 1, int(p * len(values)))]

    limit = d[0].get("max_running") or 48
    run, usage = [x["running"] for x in d], [x["token_usage"] or 0 for x in d]
    slots = [x["running"] + (x["waiting"] or 0) + (x["transfer"] or 0) for x in d]
    held = [(x["used_tokens"], x["running"] + (x["waiting"] or 0) + (x["transfer"] or 0)) for x in d
            if x.get("used_tokens") is not None]
    per_request = [t / n for t, n in held if n > 0]
    return dict(samples=len(d), limit=limit, running_p50=q(run, .5), running_p90=q(run, .9), running_max=max(run),
                samples_at_limit=sum(1 for r in run if r >= limit), slots_held_p50=q(slots, .5),
                slots_held_max=max(slots), transfer_p50=q([x["transfer"] or 0 for x in d], .5),
                token_usage_p50=q(usage, .5),
                token_usage_p90=q(usage, .9), token_usage_max=max(usage),
                kv_tokens_per_request_p50=round(q(per_request, .5)) if per_request else None,
                samples_prealloc_queued=sum(1 for x in d if (x["prealloc"] or 0) > 0),
                samples_waiting_on_kv=sum(1 for x, n in zip(d, slots) if (x["prealloc"] or 0) > 0
                                          and (x["token_usage"] or 0) >= 0.9 and n < limit),
                samples_waiting_on_slots=sum(1 for x, n in zip(d, slots) if (x["prealloc"] or 0) > 0 and n >= limit),
                samples_waiting_on_request_limit=sum(1 for x in d if x["running"] >= limit and (x["waiting"] or 0) > 0),
                samples_retracted=sum(1 for x in d if (x["retracted"] or 0) > 0))


class LoadSampler:
    """Every `period` s one JSON line: each GPU's memory (gpu_memory) and the decode engine's requests,
    queues and KV use (decode_row); `mins` keeps each GPU's lowest free memory over the samples."""

    def __init__(self, decode_url: str, path: Path, period: float = 2):
        self.url, self.path, self.period = decode_url + "/v1/loads?include=core,disagg,queues", path, period
        self.rows: list = []
        self.mins: dict = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        with self.path.open("a") as f:
            while not self.stop_event.wait(self.period):
                row = dict(at=time.time(), gpus=gpu_memory())
                try:
                    row["decode"] = decode_row(http_json(self.url, timeout=5)["loads"][0])
                except Exception as e:  # noqa: BLE001 - a busy engine may not answer within the timeout
                    row["decode"] = repr(e)
                for i, g in row["gpus"].items():
                    self.mins[i] = min(self.mins.get(i, g["free"]), g["free"])
                self.rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()

    def start(self) -> "LoadSampler":
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=60)


class Driver:
    def __init__(self, cfg: dict, ips: list, rundir: str, ctl: Ctl, commit):
        self.cfg, self.ips, self.rundir, self.ctl, self.commit = cfg, ips, Path(rundir), ctl, commit
        self.generation = 0
        self.ws = settings.workers(len(ips))[: cfg["n_workers"]]
        self.roles = settings.initial_roles(cfg["n_workers"], cfg["n_p"])
        self.services: dict = {}
        self.evidence: dict = {}
        self.gateway = f"http://127.0.0.1:{settings.SMG_PORT}"

    def save(self, name: str, data):
        (self.rundir / name).write_text(json.dumps(data, indent=1, default=str))

    def manager(self, w: dict) -> str:
        return f"http://{self.ips[w['node']]}:{settings.MANAGER_PORT}"

    def slot_status(self, w: dict) -> dict:
        return http_json(self.manager(w) + "/status", timeout=15)["slots"][str(w["slot"])]

    def dynamo_env(self) -> dict:
        return settings.dynamo_env(self.ips[0], self.ips[0], self.cfg["namespace"])

    # ---------------------------------------------------------------- startup
    def start_engines(self, generation: int = 0):
        headers = {"X-Experiment-Token": self.cfg["token"]}
        self.generation = generation
        for w in self.ws:
            t0 = time.time()
            while not http_ok(self.manager(w) + "/status"):
                if time.time() - t0 > 600:
                    raise TimeoutError(f"worker manager of node {w['node']} not up")
                time.sleep(2)
            r = http_json(self.manager(w) + "/start", body=dict(slot=w["slot"], role=self.roles[w["idx"]],
                                                                generation=generation), method="POST", headers=headers)
            log(f"started {w['name']} as {self.roles[w['idx']]}: pid {r.get('pid')}")

    def wait_engines(self):
        t0, pending = time.time(), {w["name"]: w for w in self.ws}
        while pending:
            for name, w in list(pending.items()):
                status = self.slot_status(w)
                if status["pid"] is None:
                    raise RuntimeError(f"{name} exited during startup: {status}")
                if (status.get("bridge") or {}).get("registered"):
                    pending.pop(name)
                    log(f"{name} ready and registered after {time.time() - t0:.0f}s")
            if time.time() - t0 > self.cfg["cold_start_deadline_s"]:
                raise TimeoutError(f"engines not ready: {sorted(pending)}")
            time.sleep(10)
        self.evidence.setdefault("engines_ready_s", []).append(round(time.time() - t0))
        settings_ok = {}
        for w in self.ws:
            info = http_json(settings.worker_url(w, self.ips) + "/server_info", timeout=60)
            gen = self.slot_status(w)["generation"]
            self.save(f"server_info-{w['name']}-g{gen}.json", info)
            settings_ok[w["name"]] = check_settings(info, self.roles[w["idx"]])
        self.evidence["engine_settings"] = settings_ok
        self.record_gpu_holders(f"g{self.generation}-ready")

    def record_gpu_holders(self, label: str):
        """Every node's GPU holders (worker_manager /gpu_holders) into gpu-holders-<label>.json; per GPU,
        the processes with its device file open go into the evidence too."""
        rows = {}
        for node in sorted({w["node"] for w in self.ws}):
            try:
                rows[node] = http_json(f"http://{self.ips[node]}:{settings.MANAGER_PORT}/gpu_holders", timeout=120)
            except Exception as e:  # noqa: BLE001 - a record, not a gate
                rows[node] = dict(error=repr(e))
        self.save(f"gpu-holders-{label}.json", rows)
        self.evidence.setdefault("gpu_holders", {})[label] = {
            node: {gpu: [f"{h['pid']}:{h['cmd'][:60]}" for h in holders]
                   for gpu, holders in (row.get("device_files") or {}).items()} for node, row in rows.items()}

    def start_gateway(self):
        cmd = settings.smg_command(self.ips, self.roles)
        self.services["smg"] = start(cmd, str(self.rundir), "smg", {"NO_PROXY": "*", "no_proxy": "*", "RUST_LOG": "info"})
        t0 = time.time()
        while True:
            if self.services["smg"].poll() is not None:
                raise RuntimeError("gateway exited; see smg.log")
            try:
                reply = http_json(self.gateway + "/workers", timeout=10)
                if reply["total"] == len(self.ws) and all(w["is_healthy"] for w in reply["workers"]):
                    break
            except Exception:  # noqa: BLE001 - not up yet
                pass
            if time.time() - t0 > 600:
                raise TimeoutError("gateway did not list every worker healthy")
            time.sleep(2)
        self.save("smg-workers-start.json", reply)
        log(f"gateway ready: {self.cfg['n_p']}P{len(self.ws) - self.cfg['n_p']}D")

    def start_monitor(self):
        self.services["fpm"] = start([settings.DYNAMO_PY, "-u", f"{settings.CODE_DIR}/fpm_monitor.py", "--out",
                                      str(self.rundir / "fpm")], str(self.rundir), "fpm-monitor", self.dynamo_env())

    def client(self, name: str, requests: str, concurrency: int, extra: list | None = None) -> list:
        return ["python3", CLIENT, "--endpoint", self.gateway, "--requests", requests,
                "--concurrency", str(concurrency), "--out", str(self.rundir / name), "--arm", name, "--node", "gateway",
                "--session-field", self.cfg["session_field"], "--max-new-tokens-cap", str(self.cfg["cap"]),
                "--sampling", json.dumps(self.cfg["sampling"]), *(extra or [])]

    def snapshot(self, label: str):
        """Gateway registry, every engine's load and the latest forward-pass metrics."""
        out = {"at": time.time()}
        try:
            out["gateway"] = http_json(self.gateway + "/workers", timeout=10)
        except Exception as e:  # noqa: BLE001
            out["gateway"] = repr(e)
        for w in self.ws:
            try:
                out[w["name"]] = http_json(settings.worker_url(w, self.ips) + "/v1/loads?include=core,disagg", timeout=10)
            except Exception as e:  # noqa: BLE001
                out[w["name"]] = repr(e)
        fpm = self.rundir / "fpm" / "FPM_LATEST.json"
        out["fpm"] = json.loads(fpm.read_text()) if fpm.exists() else None
        self.save(f"snapshot-{label}.json", out)
        return out

    # ---------------------------------------------------------------- B3
    def run_smoke(self) -> dict:
        req = self.cfg["requests"]
        cmd = self.client("candidate", req, self.cfg["concurrency"], ["--logprobs", str(self.cfg["top_k_logprobs"])])
        p = start(cmd, str(self.rundir), "candidate-client")
        t0 = time.time()
        while p.poll() is None:
            time.sleep(15)
            if time.time() - t0 > 3 * 3600:
                stop(p)
        self.snapshot("after-candidate")
        result = dict(client_exit=p.returncode, seconds=round(time.time() - t0),
                      outputs=sum(1 for _ in open(self.rundir / "candidate" / "outputs.jsonl"))
                      if (self.rundir / "candidate" / "outputs.jsonl").exists() else 0)
        self.commit()
        self.ctl.put("candidate", dict(result, path=f"{self.cfg['results']}/node0/candidate"))
        log(f"candidate run: {result}")
        fpm = (self.snapshot("end").get("fpm") or {}).get("roles") or {}
        self.evidence["fpm_samples"] = {role: {wid: v.get("nonzero_samples") for wid, v in rows.items()}
                                        for role, rows in fpm.items()}
        out = dict(candidate=result)
        if self.cfg.get("sequential"):  # the reference engines take this node's GPUs after the PD pair
            self.stop_engines()
            out["reference"] = reference_check(self.cfg, str(self.rundir / "reference"),
                                               lambda: str(self.rundir / "candidate"), self.commit)
        return out

    def stop_engines(self):
        """Stop every engine through its manager, record who still holds the GPUs once all are stopped,
        then wait until the GPUs hold no memory (wait_gpus_free; one engine's GPUs can stay held while
        another engine runs, so no single stop waits)."""
        self.stop_services()
        headers = {"X-Experiment-Token": self.cfg["token"]}
        for w in self.ws:
            r = http_json(self.manager(w) + "/stop", body=dict(slot=w["slot"], wait_gpus=False), method="POST",
                          headers=headers, timeout=450)
            log(f"stopped {w['name']}: {r}")
            with (self.rundir / "stops.jsonl").open("a") as f:  # what the stop took and who still held its GPUs
                f.write(json.dumps(dict(worker=w["name"], at=time.time(), **r)) + "\n")
        self.record_gpu_holders(f"g{self.generation}-stopped")
        try:
            wait_gpus_free()
        except TimeoutError as e:  # recorded; the next engines show whether the held memory hurts them
            used = sh("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits")[1]
            self.evidence.setdefault("gpus_not_released", []).append(dict(generation=self.generation, error=repr(e),
                                                                           used_mib=used))
            log(f"{e}: {used}")
        self.record_gpu_holders(f"g{self.generation}-released")

    # ---------------------------------------------------------------- B4
    def start_executor(self):
        run = self.rundir
        execfg = dict(ips=self.ips, rundir=str(run), token=self.cfg["token"], namespace=self.cfg["namespace"],
                      roles=self.roles)
        (run / "executor.json").write_text(json.dumps(execfg, indent=1))
        self.services["executor"] = start([settings.DYNAMO_PY, "-u", f"{settings.CODE_DIR}/executor.py", "--config",
                                           str(run / "executor.json")], str(run), "executor", self.dynamo_env())
        t0, journal = time.time(), run / "role-transitions.jsonl"
        while not (journal.exists() and "executor_ready" in journal.read_text(errors="replace")):
            if self.services["executor"].poll() is not None or time.time() - t0 > 300:
                raise RuntimeError("executor not ready; see executor.log")
            time.sleep(2)

    def start_planner(self, name: str = "planner", advisory: bool = False) -> subprocess.Popen:
        """The Dynamo planner with the paper's config over every GPU of the run."""
        cfg = settings.planner_config(4 * len(self.ws), self.cfg["namespace"])
        if advisory:
            cfg["advisory"] = True
        (self.rundir / f"{name}-config.json").write_text(json.dumps(cfg, indent=1))
        p = start([settings.DYNAMO_PY, "-m", "dynamo.planner", "--config", json.dumps(cfg)], str(self.rundir), name,
                  self.dynamo_env())
        self.services[name] = p
        return p

    def stream_check(self, out: Path) -> dict:
        """stream_check.py through the gateway: two streamed /generate requests of one prompt."""
        out.mkdir(exist_ok=True)
        p = subprocess.run(["python3", f"{settings.CODE_DIR}/stream_check.py", "--endpoint", self.gateway,
                            "--out", str(out / "stream-check.json")], capture_output=True, text=True, timeout=1200)
        try:
            result = json.loads((out / "stream-check.json").read_text())
        except (OSError, ValueError):
            result = dict(passed=False, error=(p.stdout + p.stderr)[-2000:])
        log(f"gateway stream check: passed={result.get('passed')}")
        return result

    def run_switch(self) -> dict:
        """B4: the replay client loads the gateway (cfg["replay"]) while scripted decisions, published
        through the planner's virtual connector, change roles (cfg["script"]); then the Dynamo planner runs
        until the replay ends, acting through the executor or advisory only (cfg["planner_mode"]). The
        replay is scored before, during and after every move. An executor that exits ends the replay
        early; the results are then taken from what the journal and the replay recorded."""
        run = self.rundir
        # Two requests from P to D through the gateway first: a KV transfer that fails ends the run here.
        check = self.stream_check(run / "conformance")
        if not check.get("passed"):
            return dict(stream_check=check)
        self.start_executor()
        stop_event = threading.Event()
        # Every engine's requests, queues and KV use every 10 s: with KV moving over EFA, how many requests
        # a decode engine holds and what the others wait on (decode_load_summary).
        threading.Thread(target=self.snapshot_loop, args=(stop_event, 10), daemon=True).start()
        procs, t0, rdir = self.start_replay(self.cfg["replay"])
        script = dict(namespace=self.cfg["namespace"], script=self.cfg["script"], out=str(run / "scripted-planner.jsonl"))
        (run / "script.json").write_text(json.dumps(script, indent=1))
        sp = start([settings.DYNAMO_PY, "-u", f"{settings.CODE_DIR}/scripted_planner.py", "--config", str(run / "script.json")],
                   str(run), "scripted-planner", self.dynamo_env())
        mode = self.cfg.get("planner_mode", "advisory")
        name = "planner" if mode == "acting" else "planner-advisory"
        planner, planner_started, executor_exit = None, None, None
        deadline = t0 + self.cfg["replay"]["duration_s"] + self.cfg["replay"].get("grace_s", 900)
        while any(p.poll() is None for p in procs):
            if self.services["executor"].poll() is not None:
                executor_exit = dict(code=self.services["executor"].returncode, at_s=round(time.time() - t0, 1))
                log(f"executor exited at replay {executor_exit['at_s']} s; stopping the replay")
                for p in procs:
                    stop(p)
                break
            if planner is None and sp.poll() is not None:
                planner = self.start_planner(name, advisory=mode != "acting")
                planner_started = round(time.time() - t0, 1)
                log(f"scripted decisions done (exit {sp.returncode}); {mode} planner started")
            if time.time() > deadline:
                for p in procs:
                    stop(p)
                break
            time.sleep(5)
        stop_event.set()
        stop(sp)
        planner_rc = None
        if planner is not None:
            planner_rc = planner.poll()
            stop(planner)
        journal = run / "role-transitions.jsonl"
        transitions = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
        acks = [t for t in transitions if t["event"] == "planner_ack"]
        import executor
        plog = run / f"{name}.log"
        summaries = [line for line in plog.read_text(errors="replace").splitlines() if "[summary]" in line] \
            if plog.exists() else []
        scripted = [json.loads(line) for line in (run / "scripted-planner.jsonl").read_text().splitlines()] \
            if (run / "scripted-planner.jsonl").exists() else []
        return dict(stream_check=check, scripted_exit=sp.returncode, script=self.cfg["script"],
                    scripted_acknowledged=sum(r["event"] == "decision_acknowledged" for r in scripted),
                    decisions=sum(t["event"] == "planner_decision" for t in transitions), acks=len(acks),
                    final_roles=acks[-1]["roles"] if acks else None, switch_phases=executor.switch_phases(transitions),
                    executor_exit=executor_exit, replay_exit=[p.returncode for p in procs],
                    windows=self.switch_windows(rdir, transitions), planner_mode=mode,
                    planner_started_s=planner_started, planner_alive_at_end=planner is not None and planner_rc is None,
                    planner_summaries=len(summaries), last_summaries=summaries[-5:])

    def switch_windows(self, rdir: Path, transitions: list) -> dict:
        """The replay scored (score.py) before the first move, between the moves and after the last one:
        hit rate, latencies and failures of the requests admitted in each window."""
        sys.path.insert(0, settings.REPLAY_DIR)
        import score
        firsts = []
        for path in sorted(rdir.glob("trie-lifecycle-*.jsonl")):
            with open(path) as f:
                line = f.readline()
            if line:
                firsts.append(json.loads(line)["ts_ns"])
        if not firsts:
            return dict(error="no lifecycle events")
        origin = min(firsts)
        out = {}
        for name, a, b in window_edges(origin, transitions, self.cfg["replay"]["duration_s"]):
            s = score.window_score(str(rdir), (a - origin) / 1e9, (b - a) / 1e9)
            out[name] = {k: s.get(k) for k in ("window_s", "completed_model_requests", "failed_requests", "failures_by_class",
                                              "cancelled_requests", "cache_hit", "ttft_p50", "ttft_p95", "ttft_p99",
                                              "e2e_p95", "e2e_p99", "tpot_p50", "tpot_p95", "tpot_p99")}
        return out

    def start_replay(self, rp: dict, dirname: str = "replay"):
        """Start the replay client's processes against the gateway: (processes, start time, directory)."""
        rdir = self.rundir / dirname
        rdir.mkdir(exist_ok=True)
        argvs = settings.trie_commands(rp["workload"], rp["processes"], rp["concurrency"], rp["duration_s"], str(rdir),
                                       self.cfg["run_id"])
        t0 = time.time()
        procs = [start(argv, str(rdir), f"trie-{i}", dict(rp.get("env") or {})) for i, argv in enumerate(argvs)]
        log(f"replay: {len(procs)} Trie processes, {rp['concurrency']} robots, {rp['duration_s']} s")
        return procs, t0, rdir

    # ---------------------------------------------------------------- GPU memory under a full decode engine
    def engine_memory_errors(self) -> dict:
        """Per engine of the current generation: fatal out-of-memory lines and the PyTorch allocator's
        "memory allocation failed with OOM" warnings (it released its cache and retried)."""
        out = {}
        for w in self.ws:
            gen = self.slot_status(w).get("generation", self.generation)
            path = Path(self.rundir, w["name"], f"g{gen}", "bridge.log")
            lines = path.read_text(errors="replace").splitlines() if path.exists() else []
            out[w["name"]] = dict(generation=gen, allocator_oom_retries=sum("failed with OOM" in line for line in lines),
                                  oom_lines=[line[:300] for line in lines
                                             if "out of memory" in line.lower() or "OutOfMemory" in line][:5])
        return out

    def decode_worker(self) -> dict:
        return next(w for w in self.ws if self.roles[w["idx"]] == "decode")

    def run_memcheck(self, rp: dict | None = None, dirname: str = "replay") -> dict:
        """The replay with more robots than the decode engine's running-request limit: per GPU the free
        memory after startup and its minimum during the load (LoadSampler every 2 s), the free memory each
        engine reported per TP rank after startup, the decode engine's requests, queues and KV use, and any
        out-of-memory line in the engine logs."""
        rp = rp or self.cfg["replay"]

        def engine_log(w: dict) -> str:
            return Path(self.rundir, w["name"], f"g{self.generation}", "bridge.log").read_text(errors="replace")

        startup = gpu_memory()
        avail = {w["name"]: engine_avail(engine_log(w)) for w in self.ws}
        decode = self.decode_worker()
        sampler = LoadSampler(settings.worker_url(decode, self.ips), self.rundir / f"load-samples-{dirname}.jsonl").start()
        procs, t0, rdir = self.start_replay(rp, dirname)
        deadline = t0 + rp["duration_s"] + rp.get("grace_s", 900)
        while any(p.poll() is None for p in procs):
            if time.time() > deadline:
                for p in procs:
                    stop(p)
                break
            time.sleep(5)
        sampler.stop()
        # Fatal out-of-memory errors, and the PyTorch allocator's warnings that an allocation failed until
        # it released its cache and retried ("memory allocation failed with OOM on device N").
        oom = {w["name"]: [line[:300] for line in engine_log(w).splitlines()
                           if "out of memory" in line.lower() or "OutOfMemory" in line][:5] for w in self.ws}
        retried = {w["name"]: sum("failed with OOM" in line for line in engine_log(w).splitlines()) for w in self.ws}
        sc = subprocess.run(settings.score_command(str(rdir), 0, rp["duration_s"]), capture_output=True, text=True,
                            timeout=600)
        (rdir / "score.json").write_text(sc.stdout)
        try:
            score = json.loads(sc.stdout)
        except ValueError:
            score = dict(error=(sc.stdout + sc.stderr)[-2000:])
        return dict(replay_exit=[p.returncode for p in procs], decode_gpus=list(range(decode["base_gpu"], decode["base_gpu"] + 4)),
                    startup_free_mib={i: g["free"] for i, g in startup.items()}, min_free_mib=sampler.mins,
                    engine_avail_after_startup_gb=avail, decode_load=decode_load_summary(sampler.rows, t0),
                    oom_lines=oom, allocator_oom_retries=retried,
                    score={k: score.get(k) for k in ("completed_model_requests", "failed_requests",
                                                                   "failures_by_class", "cache_hit", "tpot_p50",
                                                                   "tpot_p99", "e2e_p99")})

    # ---------------------------------------------------------------- replay (B5, formal runs)
    def snapshot_loop(self, stop_event: threading.Event, period: float = 60):
        """Gateway registry and every engine's load, one JSON line per period."""
        with (self.rundir / "snapshots.jsonl").open("a") as f:
            while True:
                row = {"at": time.time()}
                try:
                    row["gateway"] = http_json(self.gateway + "/workers", timeout=10)
                except Exception as e:  # noqa: BLE001
                    row["gateway"] = repr(e)
                for w in self.ws:
                    try:
                        row[w["name"]] = http_json(settings.worker_url(w, self.ips)
                                                   + "/v1/loads?include=core,disagg,queues", timeout=10)
                    except Exception as e:  # noqa: BLE001 - a restarting engine does not answer
                        row[w["name"]] = repr(e)
                f.write(json.dumps(row) + "\n")
                f.flush()
                if stop_event.wait(period):
                    return

    def run_replay(self) -> dict:
        """cfg["replay"]: {"argv", "env", "duration_s", "grace_s"} run against the gateway; with
        cfg["planner"] = {"start_s", "stop_s"} the executor runs from the start and the planner from
        start_s to stop_s of the replay clock (the paper's baseline: 1800 s to the end)."""
        rp, plan = self.cfg["replay"], self.cfg.get("planner")
        result = {}
        if rp.get("conformance", True):
            out = self.rundir / "conformance"
            out.mkdir(exist_ok=True)
            t0 = time.time()
            c = start(settings.conformance_command(str(out / "conformance.json")), str(out), "conformance",
                      dict(rp.get("env") or {}))
            try:
                rc = c.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                stop(c)
                rc = "timeout"
            result["conformance"] = dict(exit=rc, seconds=round(time.time() - t0), passed=rc == 0
                                         and (out / "conformance.json").exists())
            log(f"conformance through the gateway: {result['conformance']}")
            if not result["conformance"]["passed"]:
                return result
            result["stream_check"] = self.stream_check(out)
        if plan:
            self.start_executor()
        stop_event = threading.Event()
        # Every engine's requests, queues and KV use every 10 s (as in B4).
        scraper = threading.Thread(target=self.snapshot_loop, args=(stop_event, 10), daemon=True)
        scraper.start()
        sampler = LoadSampler(settings.worker_url(self.decode_worker(), self.ips), self.rundir / "load-samples-replay.jsonl",
                              rp["sample_s"]).start() if rp.get("sample_s") else None
        procs, t0, rdir = self.start_replay(rp)
        planner, planner_window = None, {}
        deadline = t0 + rp["duration_s"] + rp.get("grace_s", 900)
        while any(p.poll() is None for p in procs):
            now = time.time() - t0
            if plan and planner is None and now >= plan["start_s"] and not planner_window:
                planner = self.start_planner()
                planner_window["started_s"] = round(now, 1)
                log(f"planner started at replay {now:.0f}s")
            if planner is not None and now >= plan.get("stop_s", float("inf")):
                stop(planner)
                os.kill(self.services["executor"].pid, 10)  # SIGUSR1: no new decisions
                planner_window["stopped_s"] = round(now, 1)
                planner = None
                log(f"planner stopped at replay {now:.0f}s")
            if self.services.get("executor") is not None and self.services["executor"].poll() is not None:
                planner_window.setdefault("executor_exited_s", round(now, 1))
            if time.time() > deadline:
                log("replay past duration + grace; stopping it")
                for p in procs:
                    stop(p)
                break
            time.sleep(5)
        elapsed = time.time() - t0
        stop_event.set()
        scraper.join(timeout=60)
        if sampler is not None:
            sampler.stop()
            result["decode_load"] = decode_load_summary(sampler.rows, t0 + rp.get("sample_skip_s", 0))
            result["min_free_mib"] = sampler.mins
        result["engine_memory"] = self.engine_memory_errors()
        if planner is not None:
            stop(planner)
            planner_window["stopped_s"] = round(elapsed, 1)
        journal = self.rundir / "role-transitions.jsonl"
        transitions = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
        plog = self.rundir / "planner.log"
        summaries = [line for line in plog.read_text(errors="replace").splitlines() if "[summary]" in line] \
            if plog.exists() else []
        sc = subprocess.run(settings.score_command(str(rdir), rp.get("warmup_s", 0),
                                                   rp["duration_s"] - rp.get("warmup_s", 0)),
                            capture_output=True, text=True, timeout=600)
        (rdir / "score.json").write_text(sc.stdout)
        try:
            score = json.loads(sc.stdout)
        except ValueError:
            score = dict(error=(sc.stdout + sc.stderr)[-2000:])
        import executor
        if any(t["event"] == "switch_begin" for t in transitions):  # the planner moved workers
            result["switch_phases"] = executor.switch_phases(transitions)
            result["windows"] = self.switch_windows(rdir, transitions)
        errors = [t.get("error") for t in transitions if t["event"] == "executor_error"]
        return dict(result, replay_exit=[p.returncode for p in procs], elapsed_s=round(elapsed, 1), score=score,
                    planner=planner_window, executor_error=errors[-1] if errors else None,
                    executor_alive_at_end=self.services.get("executor") is not None
                    and self.services["executor"].poll() is None,
                    decisions=sum(t["event"] == "planner_decision" for t in transitions),
                    acks=sum(t["event"] == "planner_ack" for t in transitions),
                    switches=sum(t["event"] == "switch_complete" for t in transitions),
                    planner_summaries=len(summaries), last_summaries=summaries[-5:])

    # ---------------------------------------------------------------- run
    def run_suite(self) -> dict:
        """B3 then B5 on one machine: the smoke with the reference engines after it, then the PD pair
        again (generation 1) for the replay."""
        out = dict(smoke=self.run_smoke())
        self.commit()
        self.start_engines(generation=1)
        self.wait_engines()
        self.start_gateway()
        self.start_monitor()
        out["replay"] = self.run_replay()
        return out

    def run_b5(self) -> dict:
        """B5 on one machine: the replay client through the gateway, then the PD pair restarted
        (generation 1) for the GPU memory check in its own directory. The first gateway's and FPM
        monitor's logs move into the replay directory before the second ones start."""
        out = dict(replay=self.run_replay())
        self.commit()
        self.stop_engines()
        (self.rundir / "replay").mkdir(exist_ok=True)
        for name in ("smg.cmd", "smg.log", "smg-workers-start.json", "fpm-monitor.cmd", "fpm-monitor.log"):
            if (self.rundir / name).exists():
                (self.rundir / name).rename(self.rundir / "replay" / name)
        self.start_engines(generation=1)
        self.wait_engines()
        self.start_gateway()
        self.start_monitor()
        out["memcheck"] = self.run_memcheck(self.cfg["memcheck"], "memcheck")
        return out

    def run(self) -> dict:
        self.start_engines()
        self.wait_engines()
        self.start_gateway()
        self.start_monitor()
        kind = self.cfg["kind"]
        result = {"smoke": self.run_smoke, "switch": self.run_switch, "replay": self.run_replay,
                  "suite": self.run_suite, "memcheck": self.run_memcheck, "b5": self.run_b5}[kind]()
        summary = dict(run_id=self.cfg["run_id"], kind=kind, result=result, evidence=self.evidence)
        self.save("summary.json", summary)
        return summary

    def stop_services(self):
        for name in ("planner", "planner-advisory", "executor", "fpm", "smg"):
            stop(self.services.get(name), timeout=20)


def window_edges(origin_ns: int, transitions: list, duration_s: float) -> list:
    """[(name, start_ns, end_ns)]: before the first move, during and after each move (switch_begin to
    switch_complete in the executor's journal), up to the end of the replay; empty windows left out."""
    begins = [t["wall_ns"] for t in transitions if t["event"] == "switch_begin"]
    ends = [t["wall_ns"] for t in transitions if t["event"] == "switch_complete"]
    edges = [origin_ns] + [x for pair in zip(begins, ends) for x in pair] + [origin_ns + int(duration_s * 1e9)]
    names = ["before"] + [f"{kind}_{i}" for i in range(1, len(ends) + 1) for kind in ("during", "after")]
    return [(n, a, b) for n, a, b in zip(names, edges, edges[1:]) if b > a]


def control_plane(rundir: str, ip: str) -> list:
    procs = [start(settings.etcd_command(ip, "/tmp/etcd-data"), rundir, "etcd"),
             start(settings.nats_command("/tmp/nats-data"), rundir, "nats")]
    t0 = time.time()
    while not (http_ok(f"http://127.0.0.1:{settings.ETCD_PORT}/health") and
               http_ok(f"http://127.0.0.1:{settings.NATS_MONITOR_PORT}/healthz")):
        if any(p.poll() is not None for p in procs) or time.time() - t0 > 120:
            raise RuntimeError("etcd or NATS did not start; see etcd.log / nats.log")
        time.sleep(1)
    log("etcd and NATS up")
    return procs


def node_main(cfg: dict, cluster, ctl_dict, runs) -> dict | None:
    """`cluster`: modal.experimental.get_cluster_info() or None for a single container."""
    rank = cluster.rank if cluster is not None else 0
    ips = list(cluster.container_ipv4_ips) if cluster is not None else []
    if not ips:  # a one-container cluster gets no cluster addresses
        ips = [sh("hostname -I")[1].split()[0]]
    assert len(ips) == cfg["n_nodes"], (ips, cfg["n_nodes"])
    ctl = Ctl(ctl_dict, cfg["run_id"])
    starts = (ctl.get(f"starts:{rank}") or 0) + 1
    ctl.put(f"starts:{rank}", starts)
    if starts > 1:  # Modal restarts the whole cluster when a container dies at startup
        raise RuntimeError(f"rank {rank}: cluster restarted (start {starts}); not rerunning {cfg['run_id']}")
    local = f"/tmp/run/{cfg['run_id']}/node{rank}"
    os.makedirs(local, exist_ok=True)
    syncer = Syncer(local, f"{cfg['results']}/node{rank}", runs)
    syncer.start()
    kernel_cache = restore_kcache(runs)
    nics = nic_map()
    rc, gpus = sh("nvidia-smi --query-gpu=name --format=csv,noheader")
    node = dict(rank=rank, ip=ips[rank], ips=ips, nics=nics, gpus=gpus.splitlines(), task=os.environ.get("MODAL_TASK_ID"),
                ib=sh("ls /sys/class/infiniband 2>/dev/null | tr '\\n' ' '")[1], transport=cfg["transport"],
                ld_library_path=os.environ.get("LD_LIBRARY_PATH", ""), rdma_library_env=rdma_library_env(),
                kernel_cache=kernel_cache,
                mooncake_libs=sh("MC=$(python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))'); "
                                 "ldd $MC/engine.so | grep -i -E 'fabric|ibverbs|efa|mlx5'")[1])
    Path(local, "node.json").write_text(json.dumps(node, indent=1))
    log(f"rank {rank}/{len(ips)} ip={ips[rank]} nics={nics}")
    if rank == 0:
        Path(local, "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "token"}, indent=1))
    plane = control_plane(local, ips[0]) if rank == 0 else []
    rdma_env = rdma_library_env()
    mcfg = dict(rank=rank, ips=ips, nics=nics, port=settings.MANAGER_PORT, rundir=local, token=cfg["token"],
                transport=cfg["transport"], engine_env={**rdma_env, **settings.engine_env(ips[rank], cfg["transport"]),
                                                             **cfg.get("engine_env_extra", {})},
                dynamo_env=settings.dynamo_env(ips[rank], ips[0], cfg["namespace"]))
    Path("/tmp/manager.json").write_text(json.dumps(mcfg))
    manager = start(["python3", "-u", f"{settings.CODE_DIR}/worker_manager.py", "--config", "/tmp/manager.json"],
                    local, "worker-manager")
    summary = None
    if rank == 0:
        driver = Driver(cfg, ips, local, ctl, syncer.sync)
        try:
            summary = driver.run()
        except Exception as e:  # noqa: BLE001
            log(f"run failed: {e!r}")
            Path(local, "FAILED").write_text(repr(e))
            summary = dict(run_id=cfg["run_id"], error=repr(e), evidence=driver.evidence)
            driver.save("summary.json", summary)
            ctl.put("candidate", dict(error=repr(e)))
        finally:
            driver.stop_services()
            ctl.put("result", summary)
            ctl.put("phase", "teardown")
    while ctl.get("phase") != "teardown":
        time.sleep(10)
    syncer.sync()
    if rank == 0:
        save_kcache(runs)
    # Engines keep their pinned host memory until Modal reclaims the container: stopping them here would
    # stall the container for minutes.
    stop(manager, timeout=5, sig=9)
    for p in plane:
        stop(p, timeout=5)
    log("released")
    return summary


# ------------------------------------------------------------------------------------------- reference

def reference_check(cfg: dict, local: str, candidate, sync=lambda: None) -> dict:
    """AR and the scorer, both plain upstream engines without speculation, on this node's two slots:
    AR's run of the request file is the base; `candidate()` returns the directory of the PD run through
    the gateway (waiting for it if needed); the scorer scores both teacher-forced, then
    token_forcing.py probability decides."""
    os.makedirs(local, exist_ok=True)
    ws = settings.workers(1)
    env = settings.engine_env(sh("hostname -I")[1].split()[0], "tcp")
    engines = {"ar": (ws[0], settings.plain_command(ws[0], speculative=False, fp32_head=False)),
               "scorer": (ws[1], settings.plain_command(ws[1], speculative=False, fp32_head=True))}
    procs = {name: start(cmd, local, name, env) for name, (w, cmd) in engines.items()}
    out = dict(run_id=cfg["run_id"])
    try:
        t0 = time.time()
        for name, (w, _) in engines.items():
            url = f"http://127.0.0.1:{w['port']}"
            while not (http_ok(url + "/health") and "fired up" in Path(local, f"{name}.log").read_text(errors="replace")):
                if procs[name].poll() is not None:
                    raise RuntimeError(f"{name} exited; see {name}.log")
                if time.time() - t0 > 3600:
                    raise TimeoutError(f"{name} not ready")
                time.sleep(5)
            Path(local, f"server_info-{name}.json").write_text(json.dumps(http_json(url + "/server_info"), indent=1))
            log(f"{name} ready after {time.time() - t0:.0f}s")
        ar_url, sc_url = (f"http://127.0.0.1:{engines[n][0]['port']}" for n in ("ar", "scorer"))
        common = ["--requests", cfg["requests"], "--concurrency", str(cfg["concurrency"]),
                  "--session-field", cfg["session_field"], "--sampling", json.dumps(cfg["sampling"])]
        k = str(cfg["top_k_logprobs"])

        def client(name, args):
            t = time.time()
            p = subprocess.run(["python3", CLIENT, *args], capture_output=True, text=True, timeout=4 * 3600)
            Path(local, f"{name}.client.log").write_text(p.stdout + p.stderr)
            log(f"{name}: exit {p.returncode} in {time.time() - t:.0f}s")
            return dict(exit=p.returncode, seconds=round(time.time() - t), tail=(p.stdout + p.stderr)[-1500:])

        out["base"] = client("base", ["--endpoint", ar_url, "--out", f"{local}/base", "--arm", "ar", "--node", "ar",
                                      "--max-new-tokens-cap", str(cfg["cap"]), "--logprobs", k, *common])
        out["base_scored"] = client("base_scored", ["--endpoint", sc_url, "--out", f"{local}/base_scored",
                                                    "--score-from", f"{local}/base", "--score-top", k, *common])
        sync()
        cand_dir = candidate()
        out["candidate_scored"] = client("candidate_scored", ["--endpoint", sc_url, "--out", f"{local}/candidate_scored",
                                                              "--score-from", cand_dir, "--score-top", k, *common])
        p = subprocess.run(["python3", TOKEN_FORCING, "probability", "--base", f"{local}/base_scored",
                            "--cand", f"{local}/candidate_scored"], capture_output=True, text=True, timeout=3600)
        Path(local, "probability.txt").write_text(p.stdout + p.stderr)
        out["probability"] = dict(exit=p.returncode, out=(p.stdout + p.stderr)[-6000:])
        log(f"probability check exit {p.returncode}")
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
        log(f"reference failed: {e!r}")
    finally:
        for p in procs.values():
            stop(p, timeout=120)
        wait_gpus_free()
    Path(local, "summary.json").write_text(json.dumps(out, indent=1, default=str))
    sync()
    return out


def wait_gpus_free(limit: float = 600):
    """Until no process holds GPU memory (engines release pinned memory slowly in Modal's sandbox)."""
    t0 = time.time()

    def busy():
        used = [int(x) for x in sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")[1].split()]
        return sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader")[1].strip() or max(used or [0]) > 2048

    while busy():
        if time.time() - t0 > limit:
            raise TimeoutError("GPU memory still held after stopping the engines")
        time.sleep(5)
    log(f"GPUs free after {time.time() - t0:.0f}s")


def reference_main(cfg: dict, ctl_dict, runs) -> dict:
    """B3's reference node, beside the PD node: waits for the PD node's candidate run on the Volume."""
    ctl = Ctl(ctl_dict, cfg["run_id"])
    local = f"/tmp/run/{cfg['run_id']}/reference"
    syncer = Syncer(local, f"{cfg['results']}/reference", runs)
    os.makedirs(local, exist_ok=True)
    syncer.start()

    def candidate():
        t1 = time.time()
        while (cand := ctl.get("candidate")) is None:
            if time.time() - t1 > 4 * 3600:
                raise TimeoutError("no candidate run")
            time.sleep(20)
        if cand.get("error") or cand.get("client_exit") != 0:
            raise RuntimeError(f"candidate run failed: {cand}")
        runs.reload()
        sh(f"rm -rf {local}/candidate && cp -r {cfg['results']}/node0/candidate {local}/candidate")
        return f"{local}/candidate"

    return reference_check(cfg, local, candidate, syncer.sync)


# ------------------------------------------------------------------------------------------- image check

def check_image() -> dict:
    """Image contents: versions, the gateway's CLI, Dynamo's runtime with the pinned planner, and every
    engine flag the baseline passes (upstream SGLang derives its CLI from the server-args fields)."""
    out = {}
    py = settings.DYNAMO_PY
    env = f"PYTHONPATH={settings.DYNAMO_SRC}"
    for name, cmd in {
        "versions": "pip list 2>/dev/null | grep -i -E '^(sglang|sglang-router|sglang-kernel|flashinfer-python|"
                    "mooncake-transfer-engine-cuda13|torch|transformers) '",
        "sglang_commit": "cd /sgl-workspace/sglang && git log -1 --format='%H %D'",
        "mooncake": "MC=$(python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))') && "
                    "ls -la $MC/engine.so $MC/engine.so.pip && grep -c 'disabled for the patched engine' $MC/buffer_pool.py "
                    "&& (ldd $MC/engine.so | grep -i fabric || echo 'no libfabric link')",
        "dynamo": f"cd /tmp && {env} {py} -c 'import importlib.metadata as m, dynamo.planner, dynamo.llm; "
                  "print(m.version(\"ai-dynamo-runtime\"), m.version(\"ai-dynamo\"), dynamo.planner.__file__)' "
                  "&& cat /opt/dynamo-src/COMMIT",
        "dynamo_api": f"cd /tmp && {env} {py} -c 'from dynamo.llm import FpmEventRelay, FpmEventSubscriber, ModelInput, "
                      "ModelRuntimeConfig, ModelType, WorkerType, register_model; "
                      "from dynamo._core import VirtualConnectorClient, VirtualConnectorCoordinator; "
                      "from dynamo.runtime import DistributedRuntime; "
                      "from dynamo.planner.config.planner_config import PlannerConfig; import json; "
                      f"c = PlannerConfig.from_config_arg(json.dumps({json.dumps(settings.planner_config(16, 'ns'))})); "
                      "print(c.optimization_target, c.enable_load_scaling, c.enable_throughput_scaling, "
                      "c.load_adjustment_interval_seconds, c.max_gpu_budget, c.min_gpu_budget)'",
        "planner_help": f"cd /tmp && {env} {py} -m dynamo.planner --help | head -5",
        "control_plane": "etcd --version | head -1 && nats-server --version",
        "smg": f"ls -la /opt/sglang/bin/ | grep -i -E 'smg|gateway|router|amg'; {settings.SMG_BIN} --version 2>&1 | head -3; "
               f"{settings.SMG_BIN} launch --help 2>&1 | head -120",
        "weights": f"ls {settings.MODEL} {settings.DRAFT} && cat /weights/REVISIONS.json",
        "inputs": "ls /inputs/pear-libero-20261121/ | head; ls /requests 2>/dev/null",
    }.items():
        try:
            rc, text = sh(cmd)
        except subprocess.TimeoutExpired:
            rc, text = "timeout", ""
        out[name] = dict(rc=rc, out=text[-6000:])
    out["engine_flags"] = engine_flag_check()
    out["connector"] = connector_check()
    return out


def connector_check() -> dict:
    """Dynamo's virtual connector with this image's runtime and planner source: etcd and NATS on this
    container, then connector_check.py."""
    os.makedirs("/tmp/cc", exist_ok=True)
    ip = sh("hostname -I")[1].split()[0]
    procs = control_plane("/tmp/cc", ip)
    try:
        env = dict(os.environ, **settings.dynamo_env(ip, ip, "connector-check"))
        p = subprocess.run([settings.DYNAMO_PY, f"{settings.CODE_DIR}/connector_check.py", "--decisions", "30"],
                           capture_output=True, text=True, timeout=900, env=env, cwd=settings.CODE_DIR)
        return dict(rc=p.returncode, out=p.stdout[-6000:], log=p.stderr[-3000:])
    finally:
        for proc in procs:
            stop(proc, timeout=5)


WORKLOADS = "/runs/pear-serve/replay/workloads-20261124"


def client_runs() -> dict:
    """The replay client's settings of every run kind: B5's replay and memory check, B4 and the formal run."""
    b5 = settings.b5_config("check", f"{WORKLOADS}/explore.jsonl", 60, 5, 1200, f"{WORKLOADS}/smoke-4x3.jsonl", 96, 8,
                            600, "t")
    switch = settings.switch_config("check", f"{WORKLOADS}/explore.jsonl", 36, 3, 4200, "t")
    formal = settings.replay_config("check", f"{WORKLOADS}/sealed.jsonl", 288, 5400, "t", "efa", 16, 24,
                                    dict(start_s=1800, stop_s=float("inf")), 24, 1800)
    return {"b5 replay": b5["replay"], "b5 memcheck": b5["memcheck"], "switch": switch["replay"],
            "formal": formal["replay"]}


CANCELLED = ("CancelledError", "_BenchmarkAdmissionStopped")  # requests Trie cancels when it stops (score.py)


def client_replay_check(name: str, rp: dict, seconds: int = 60) -> dict:
    """Two Trie processes of two robots each, with a run's options, workload and environment, against
    checks/fake_generate.py on the gateway's port for `seconds`; then score.py over their files. Passes
    when both exit 0, requests complete, none fails except the ones cancelled at the end, and the stand-in
    took every request it got."""
    out = Path("/tmp/cc", name.replace(" ", "-"))
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{settings.SMG_PORT}"
    server = start([settings.TRIE_PY, f"{settings.CODE_DIR}/checks/fake_generate.py", "--port", str(settings.SMG_PORT)],
                   str(out), "fake-generate")
    procs, stats = [], None
    try:
        t0 = time.time()
        while not http_ok(base + "/stats") and time.time() - t0 < 60:
            time.sleep(0.5)
        argvs = settings.trie_commands(rp["workload"], 2, 4, seconds, str(out), f"check-{out.name}")
        procs = [start(argv, str(out), f"trie-{i}", dict(rp["env"])) for i, argv in enumerate(argvs)]
        deadline = time.time() + seconds + 600
        while any(p.poll() is None for p in procs) and time.time() < deadline:
            time.sleep(2)
        for p in procs:
            stop(p)
        stats = http_json(base + "/stats", timeout=10)
    finally:
        stop(server, timeout=5)
    events, failures = {}, {}
    for path in out.glob("trie-lifecycle-*.jsonl"):
        for line in path.read_text().splitlines():
            e = json.loads(line)
            events[e["event"]] = events.get(e["event"], 0) + 1
            if e["event"] == "REQUEST_FAILED":
                cls = e["attrs"].get("error_class")
                failures[cls] = failures.get(cls, 0) + 1
    sc = subprocess.run(settings.score_command(str(out), 0, seconds), capture_output=True, text=True, timeout=300)
    try:
        score = {k: v for k, v in json.loads(sc.stdout).items()
                 if k in ("completed_model_requests", "failed_requests", "cancelled_requests", "mean_prompt_tokens")}
    except ValueError:
        score = dict(error=(sc.stdout + sc.stderr)[-1000:])
    exits = [p.returncode for p in procs]
    passed = (exits == [0, 0] and events.get("CLIENT_COMPLETE", 0) > 0 and not stats["errors"]
              and not stats["duplicate_rids"] and not {k: v for k, v in failures.items() if k not in CANCELLED})
    return dict(passed=passed, exit=exits, events=events, failures=failures, server=stats, score=score,
                log_tail=None if passed else Path(out, "trie-0.log").read_text(errors="replace")[-2000:])


def client_check() -> dict:
    """CPU, no engine: every run kind's Trie arguments through Trie's own validation (its RunArgs
    blueprint, which a Trie process builds before it sends anything); the image layout module Trie
    loads; each workload replayed end to end against the stand-in /generate (client_replay_check);
    and the conformance check's argument parsing (with no gateway it stops at the first request; a
    parse error exits 2)."""
    code = "import sys, chz, trie.cli as c; chz.Blueprint(c.RunArgs).make_from_argv(sys.argv[1:]); print('arguments valid')"
    runs, out = client_runs(), {}
    for name, rp in runs.items():
        argvs = settings.trie_commands(rp["workload"], rp["processes"], rp["concurrency"], rp["duration_s"], "/tmp/cc",
                                       "check")
        rows = []
        for argv in argvs[:2]:  # processes differ only in seed and copy offset
            r = subprocess.run([settings.TRIE_PY, "-c", code, *argv[3:]], capture_output=True, text=True, timeout=300,
                               env=dict(os.environ, **rp["env"]))
            rows.append(dict(rc=r.returncode, tail=(r.stdout + r.stderr)[-800:]))
        out[f"{name} arguments"] = dict(processes=len(argvs), passed=all(r["rc"] == 0 for r in rows), checks=rows)
    layout = Path(settings.REPLAY_ENGINE_DIR, "image_layout.py")
    sha = hashlib.sha256(layout.read_bytes()).hexdigest() if layout.is_file() else None
    out["image layout"] = dict(path=str(layout), sha256=sha, passed=sha == settings.IMAGE_LAYOUT_SHA256)
    for name in ("b5 replay", "b5 memcheck", "formal"):  # B4 replays b5 replay's workload with its options
        out[f"{name} end to end"] = client_replay_check(name, runs[name])
    os.makedirs("/tmp/cc", exist_ok=True)
    r = subprocess.run(settings.conformance_command("/tmp/cc/conformance.json"), capture_output=True, text=True,
                       timeout=600)
    out["conformance arguments"] = dict(rc=r.returncode, passed=r.returncode != 2 and "usage:" not in r.stderr,
                                        tail=(r.stdout + r.stderr)[-800:])
    out["passed"] = all(v["passed"] for v in out.values())
    return out


def engine_flag_check() -> dict:
    """Parse every engine command of the baseline with upstream's own argument parser."""
    nics = {str(i): f"rdmap{i}s0" for i in range(8)}
    w = settings.workers(1)[1]
    cmds = {f"{role}-{t}": settings.engine_command(w, role, nics, t) for role in ("prefill", "decode") for t in ("tcp", "efa")}
    cmds["ar"] = settings.plain_command(w, speculative=False, fp32_head=False)
    cmds["scorer"] = settings.plain_command(w, speculative=False, fp32_head=True)
    extra = ["--enable-forward-pass-metrics", "--forward-pass-metrics-worker-id", "1",
             "--forward-pass-metrics-ipc-name", "ipc:///tmp/x"]
    script = ("import sys, argparse\n"
              "from sglang.srt.server_args import ServerArgs\n"
              "p = argparse.ArgumentParser()\n"
              "ServerArgs.add_cli_args(p)\n"
              "a, unknown = p.parse_known_args(sys.argv[1:])\n"
              "print('UNKNOWN', unknown)\n")
    out = {}
    for name, cmd in cmds.items():
        args = cmd[3:] + (extra if name.startswith(("prefill", "decode")) else [])
        p = subprocess.run(["python3", "-c", script, *args], capture_output=True, text=True, timeout=600)
        out[name] = dict(rc=p.returncode, out=(p.stdout + p.stderr).strip()[-1500:])
    return out


def token() -> str:
    return secrets.token_hex(16)
