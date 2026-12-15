# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""What runs in each container of a PEAR plan on Modal H100 nodes (see pear_stack.py for the plan).

Every rank starts the workers a phase places on its node; rank 0 also starts the KV indexer, the
frontend and the router when the phase asks for them, runs the phase's steps and then tells every
rank to stop its workers before the next phase. The local run directory /tmp/run/<run_id> is
mirrored to the results Volume under pear_stack.RESULTS_PREFIX/<run_id>/node<rank>/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

import node as base  # examples/modal/node.py: Ctl, Syncer, nic_map, start, stop, kernel cache
import pear_stack as ps

log = base.log


def sh(cmd: str, timeout: int = 900) -> dict:
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return dict(rc=p.returncode, out=(p.stdout + p.stderr).strip()[-3000:])


def check_image() -> dict:
    dev = ps.DEV
    return {
        "engine": sh(f"cd /tmp && PYTHONPATH={dev}/evolving_infra/engine python3 -c "
                     "'import decoupled_engine; print(decoupled_engine.__file__)'"),
        "router": sh(f"{ps.ROUTER_BIN} --version"),
        "services": sh(f"cd /tmp && PYTHONPATH={dev} {ps.SERVICE_PY} -c 'import dynamo.llm, "
                       "evolving_infra.router.frontend.server, evolving_infra.planner as p; print(p.__file__)'"),
        "trie": sh("/opt/trie-venv/bin/python -c 'import trie.cli, evolving_infra.router.client; print(\"ok\")'"),
        "weights": sh(f"ls {ps.MODEL} {ps.DRAFT} | head -40"),
        "inputs": sh(f"ls {ps.TRACE} {ps.TRACE}/split"),
        "versions": sh("pip list 2>/dev/null | grep -i -E '^(decoupled-engine|sglang-kernel|flashinfer-python|"
                       "mooncake-transfer-engine|torch|transformers) '"),
        "mooncake_libs": sh("MC=$(python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))'); "
                            "ldd $MC/engine.so | grep -i -E 'fabric|ibverbs|efa'"),
    }


# The libmlx5 of rdma-core 59 (docker/Dockerfile): Mooncake's CUDA build links libmlx5, and on Modal's
# AWS EFA nodes the node's libibverbs (rdma-core private ABI 59) replaces the image's.
PABI59_LIB = "/opt/rdma-core-pabi59/lib"


def rdma_library_env() -> dict:
    """LD_LIBRARY_PATH for processes that load Mooncake on this node: the rdma-core 59 libmlx5 first
    when the node's libibverbs exports private ABI 59 (Modal's AWS EFA nodes), else unchanged."""
    try:
        with open("/usr/lib/x86_64-linux-gnu/libibverbs.so.1", "rb") as f:
            pabi59 = b"IBVERBS_PRIVATE_59" in f.read()
    except OSError:
        return {}
    if not pabi59 or not os.path.isdir(PABI59_LIB):
        return {}
    rest = os.environ.get("LD_LIBRARY_PATH", "")
    return {"LD_LIBRARY_PATH": PABI59_LIB + (":" + rest if rest else "")}


def host_ip(ips: list, rank: int) -> str:
    return ips[rank]


def cluster_ips(cluster) -> tuple[int, list]:
    rank, ips = cluster.rank, list(cluster.container_ipv4_ips)
    if not ips:  # a one-container cluster gets no cluster addresses
        ips = [socket.gethostbyname(socket.gethostname())]
        out = sh("hostname -I")["out"].split()
        ips = [out[0]] if out else ips
    return rank, ips


def start_service(cmd: list[str], directory: str, name: str, env: dict | None = None) -> subprocess.Popen:
    """base.start from the checkout's directory: `python -m` puts the working directory first on the
    import path, ahead of PYTHONPATH, and the image's working directory holds the image's own copy of
    evolving_infra, so a service started there would not run the mounted checkout."""
    Path(directory, f"{name}.cmd").write_text(shlex.join(cmd))
    out = open(f"{directory}/{name}.log", "w")
    return subprocess.Popen(cmd, env=os.environ | (env or {}), stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=ps.DEV)


def transport_facts() -> dict:
    """What the node offers for KV transfer (EFA / libfabric / RDMA devices)."""
    return dict(
        ld_library_path=os.environ.get("LD_LIBRARY_PATH", ""),
        rdma_library_env=rdma_library_env(),
        fi_env={k: v for k, v in os.environ.items() if k.startswith(("FI_", "RDMAV_", "MC_"))},
        fi_info_efa_rdm=sh("(fi_info -p efa -t FI_EP_RDM 2>&1 || /opt/amazon/efa/bin/fi_info -p efa -t FI_EP_RDM 2>&1)"
                           " | head -60")["out"],
        ibv_devices=sh("ibv_devices 2>&1 | head -40")["out"],
        fi_info_efa=sh("(fi_info -p efa 2>&1 || /opt/amazon/efa/bin/fi_info -p efa 2>&1) | head -20")["out"],
        efa_dir=sh("ls /opt/amazon/efa/lib 2>&1 | head -30")["out"],
        mooncake_libs=sh("MC=$(python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))'); "
                         "ldd $MC/engine.so | grep -i -E 'fabric|ibverbs|efa'")["out"],
        nics=base.nic_map(),
    )


# ------------------------------------------------------------------------------------------- bench

def _bench_pair(ctl: base.Ctl, key: str, rank: int, owner_rank: int, reader_rank: int, owner_gpu: int,
                reader_gpu: int, protocol: str, nics: dict, ip: str, workdir: str, args: list,
                reader_timeout: float = 180) -> dict | None:
    """One owner/reader pair of transfer_bench.py; the reader's JSON line (or what went wrong) comes back
    on reader_rank. A reader that does not finish in reader_timeout seconds is killed and reported."""
    env = os.environ | {"MOONCAKE_PROTOCOL": protocol, "SGLANG_HOST_IP": ip, "PYTHONPATH": ps.ENGINE_PATH,
                        "FI_LOG_LEVEL": "warn", **rdma_library_env()}
    if protocol == "tcp":
        env["MC_FORCE_TCP"] = "1"
    script = f"{ps.DEV}/examples/modal/transfer_bench.py"
    info = f"{workdir}/{key}.json"
    result = None
    if rank == owner_rank:
        dev = nics[str(owner_gpu)] if protocol != "tcp" else ""
        p = subprocess.Popen(["python3", script, "owner", "--gpu", str(owner_gpu), "--devices", dev, "--info", info],
                             env=env, stdout=open(f"{workdir}/{key}-owner.log", "w"), stderr=subprocess.STDOUT,
                             start_new_session=True)
        t0 = time.time()
        while not os.path.exists(info) and p.poll() is None and time.time() - t0 < 180:
            time.sleep(0.5)
        ctl.put(f"{key}:owner", Path(info).read_text() if os.path.exists(info)
                else "FAILED " + sh(f"tail -c 2500 {workdir}/{key}-owner.log")["out"])
        if owner_rank != reader_rank:
            t0 = time.time()
            while ctl.get(f"{key}:done") is None and time.time() - t0 < reader_timeout + 240:
                time.sleep(1)
            Path(info + ".done").write_text("1")
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                kill_group(p, timeout=10)
    if rank == reader_rank:
        t0 = time.time()
        while (owner := ctl.get(f"{key}:owner")) is None and time.time() - t0 < 600:
            time.sleep(1)
        if owner and owner.startswith("FAILED "):
            result = dict(error="the owner failed", owner_log=owner[len("FAILED "):])
        elif owner:
            if owner_rank != reader_rank:
                Path(info).write_text(owner)
            dev = nics[str(reader_gpu)] if protocol != "tcp" else ""
            reader_log = f"{workdir}/{key}-reader.log"
            r = subprocess.Popen(["python3", script, "reader", "--gpu", str(reader_gpu), "--devices", dev,
                                  "--info", info, *args], env=env, stdout=open(reader_log, "w"),
                                 stderr=subprocess.STDOUT, start_new_session=True)
            try:
                r.wait(timeout=reader_timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                kill_group(r, timeout=10)
                Path(info + ".done").write_text("1")  # lets a same-node owner exit
                timed_out = True
            text = Path(reader_log).read_text(errors="replace")
            lines = [line for line in text.splitlines() if line.startswith("{") and '"gbps_median"' in line]
            if lines:  # the result line, also when the process hung after printing it
                result = dict(json.loads(lines[-1]), reader_exit="killed after the result" if timed_out else r.returncode)
            elif timed_out:
                result = dict(error=f"the reader did not finish in {reader_timeout:.0f} s", reader_log=text[-3000:])
            else:
                result = dict(rc=r.returncode, error=text[-3000:])
        else:
            result = dict(error="owner never published its buffer",
                          owner_log=sh(f"tail -c 3000 {workdir}/{key}-owner.log")["out"] if owner_rank == rank else None)
        ctl.put(f"{key}:done", 1)
    if rank == owner_rank == reader_rank and os.path.exists(f"{workdir}/{key}-owner.log"):
        time.sleep(1)
        kill_group(p, timeout=10)
        if result is not None and "error" in result:
            result["owner_log"] = sh(f"tail -c 3000 {workdir}/{key}-owner.log")["out"]
    return result


def transfer_bench(plan: dict, cluster, ctl_dict, workdir: str | None = None) -> dict:
    """GPU-to-GPU READ bandwidth through the engine's Mooncake wrapper: on one node from GPU 0 to
    GPUs 1 and 4; on two nodes from rank 1 GPU g to rank 0 GPU g. Each pair is bounded by
    plan["reader_timeout_s"] (default 180 s); a failed pair is reported and the next one runs. The
    owner and reader logs stay in workdir."""
    rank, ips = cluster_ips(cluster)
    ctl = base.Ctl(ctl_dict, plan["run_id"])
    workdir = workdir or f"/tmp/bench/{plan['run_id']}"
    os.makedirs(workdir, exist_ok=True)
    facts = transport_facts()
    ctl.put(f"facts:{rank}", facts)
    nics = facts["nics"]
    pairs = plan.get("pairs") or ([[0, 0, 0, 1], [0, 0, 0, 4]] if len(ips) == 1 else [[1, 0, 0, 0], [1, 4, 0, 4]])
    # "runs": [protocol, [owner rank, owner GPU, reader rank, reader GPU]] in the order given; else every
    # pair for each protocol in turn.
    runs = plan.get("runs") or [[protocol, pair] for protocol in plan.get("protocols", ["efa"]) for pair in pairs]
    out = dict(rank=rank, ips=ips, facts=facts, results=[])
    for i, (protocol, (o_rank, o_gpu, r_rank, r_gpu)) in enumerate(runs):
        key = f"{protocol}-{i}"
        try:
            res = _bench_pair(ctl, key, rank, o_rank, r_rank, o_gpu, r_gpu, protocol, nics, ips[rank],
                              workdir, [str(a) for a in plan.get("reader_args", [])],
                              float(plan.get("reader_timeout_s", 180)))
        except Exception as e:  # noqa: BLE001 - one pair must not end the run
            res = dict(error=repr(e)) if rank == r_rank else None
            if rank == r_rank:
                ctl.put(f"{key}:done", 1)
        if res is not None:
            out["results"].append({**res, "protocol": protocol, "owner": [o_rank, o_gpu],
                                   "reader": [r_rank, r_gpu]})
            log(f"bench {key}: {json.dumps(res)[:600]}")
    ctl.put(f"bench_done:{rank}", 1)
    t0 = time.time()
    while any(ctl.get(f"bench_done:{r}") is None for r in range(len(ips))) and time.time() - t0 < 600:
        time.sleep(2)
    if rank == 0:
        out["facts_by_rank"] = {r: ctl.get(f"facts:{r}") for r in range(len(ips))}
    return out


# ------------------------------------------------------------------------------------------- plan runner

def http_ok(url: str, timeout: float = 5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - not up yet
        return False


def http_call(url: str, body=None, method: str | None = None, timeout: float = 600, headers=None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method or ("POST" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = r.read().decode(errors="replace")
            return dict(status=r.status, body=text[-20000:])
    except urllib.error.HTTPError as e:
        return dict(status=e.code, body=e.read().decode(errors="replace")[-5000:])
    except Exception as e:  # noqa: BLE001
        return dict(status=None, body=repr(e))


def kill_group(p: subprocess.Popen | None, timeout: float = 90):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=60)
    except ProcessLookupError:
        pass


def gpus_free(gpus, limit_mib: int = 2000, deadline_s: float = 300) -> bool:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        used = sh("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits")["out"].splitlines()
        busy = [line for line in used if line.split(",")[0].strip() in {str(g) for g in gpus}
                and int(line.split(",")[1]) > limit_mib]
        if not busy:
            return True
        time.sleep(3)
    return False


def process_tree(pid: int) -> list[int]:
    """pid and its descendants (from /proc), parents first."""
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(stat.parent.name))
        except (OSError, ValueError, IndexError):
            continue
    out, todo = [], [pid]
    while todo:
        p = todo.pop(0)
        out.append(p)
        todo.extend(sorted(children.get(p, [])))
    return out


def catches_sigusr2(pid: int) -> bool:
    """Whether the process installed a SIGUSR2 handler (SigCgt of /proc/<pid>/status)."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("SigCgt:"):
                return bool(int(line.split()[1], 16) >> (signal.SIGUSR2 - 1) & 1)
    except (OSError, ValueError, IndexError):
        pass
    return False


class StallWatch(threading.Thread):
    """Thread dumps when the phase's workers stall: after their first step, no worker's iteration
    trace grew for phase["stall_dump_s"] seconds while the router still holds requests (its active
    executions; without a router, always). A dump sends SIGUSR2 to every worker process that
    catches it (the engine's SGLANG_FAULTHANDLER_SIGUSR2: the Python stacks of all its threads go
    to the worker log) and writes, under stall-dumps/<time>/, the processes signalled, each
    thread's kernel wait channel and the GPUs' utilization. One dump per stall, at most three per
    phase. (Modal containers deny ptrace, so py-spy and gdb cannot attach.)"""

    def __init__(self, phase_dir: Path, procs: dict, after_s: float, router: bool):
        super().__init__(daemon=True, name="stall-watch")
        self.dir, self.procs, self.after_s, self.router = phase_dir, procs, float(after_s), router
        self.stop_event, self.dumps = threading.Event(), 0

    def progress(self) -> int:
        return sum(f.stat().st_size for f in Path(ps.trace_root(str(self.dir))).glob("*/iter_trace*.jsonl"))

    def outstanding(self) -> bool:
        if not self.router:
            return True
        r = http_call(ps.ROUTER_URL + "/symmetric_pd/executions", timeout=5)
        try:
            return json.loads(r["body"]).get("active", 0) > 0
        except (TypeError, ValueError, AttributeError):
            return False  # the router is not serving (yet)

    def run(self):
        last, changed, dumped = None, time.time(), False
        while not self.stop_event.wait(5) and self.dumps < 3:
            size = self.progress()
            if size != last:
                last, changed, dumped = size, time.time(), False
            elif size and not dumped and time.time() - changed >= self.after_s and self.outstanding():
                self.dump(time.time() - changed)
                dumped = True

    def dump(self, stalled_s: float):
        out = self.dir / "stall-dumps" / time.strftime("%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        self.dumps += 1
        (out / "gpus.txt").write_text(
            sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv; "
               "nvidia-smi --query-compute-apps=pid,used_memory --format=csv", timeout=60)["out"])
        signalled = []
        for name, p in self.procs.items():
            for pid in process_tree(p.pid):
                if catches_sigusr2(pid):
                    os.kill(pid, signal.SIGUSR2)
                    signalled.append(f"{name} {pid}")
                wchan = sh(f"for t in /proc/{pid}/task/*; do echo $(basename $t) $(cat $t/comm) "
                           f"$(cat $t/wchan 2>/dev/null); done", timeout=30)["out"]
                (out / f"{name}-{pid}-wchan.txt").write_text(wchan + "\n")
        (out / "signalled.txt").write_text("\n".join(signalled) + "\n")
        log(f"stall: no worker step for {stalled_s:.0f} s with requests outstanding; SIGUSR2 to "
            f"{len(signalled)} processes (stacks in the worker logs), notes in {out}")


class Phase:
    """The workers one rank runs in one phase."""

    def __init__(self, plan: dict, phase: dict, rank: int, ips: list, nics: dict, rundir: str):
        self.plan, self.phase, self.rank, self.ips, self.nics = plan, phase, rank, ips, nics
        self.dir = Path(rundir, phase["name"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.workers = [w for w in ps.phase_workers(phase) if w["node"] == rank]
        self.procs: dict[str, subprocess.Popen] = {}
        # "frontends": N: every rank runs its own share of the phase's frontends (T i on node i mod n_nodes).
        self.t_local = ([i for i, n in enumerate(ps.frontend_nodes(phase, len(ips))) if n == rank]
                        if phase.get("frontend") and phase.get("frontends") else [])
        self.t_procs: dict[int, subprocess.Popen] = {}

    def start(self):
        self.trace_server = None
        self.gpu_monitor = None
        self.stall_watch = None
        if self.phase.get("gpu_monitor"):  # every GPU's used memory and utilization every 250 ms
            self.gpu_monitor = base.start(
                ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits", "-lms", "250"], str(self.dir), f"gpu-mem-node{self.rank}")
        if self.phase.get("controller"):
            Path(ps.trace_root(str(self.dir))).mkdir(parents=True, exist_ok=True)
            self.trace_server = start_service(ps.trace_server_command(str(self.dir)), str(self.dir), f"trace-server{self.rank}",
                                           {"PYTHONPATH": ps.DEV})
        plan = ps.phase_plan(self.plan, self.phase)
        for w in self.workers:
            trace = Path(ps.trace_root(str(self.dir))) / w["name"]
            trace.mkdir(parents=True, exist_ok=True)
            cmd = ps.engine_command(w, plan, self.nics, str(trace))
            env = {**rdma_library_env(), **ps.engine_env(w, plan, self.ips[self.rank])}
            if not env.get("PYTHONPATH"):
                env.pop("PYTHONPATH")
            (self.dir / f"{w['name']}.env.json").write_text(json.dumps(env, indent=1))
            self.procs[w["name"]] = base.start(cmd, str(self.dir), w["name"], env)
            log(f"{self.phase['name']}: launched {w['name']} ({w.get('kind', 'plain')}/{w.get('role', '-')}) "
                f"on GPUs {w['base_gpu']}-{w['base_gpu'] + 3}")
        if self.t_local:
            ws = [w for w in ps.phase_workers(self.phase) if w.get("kind") == "symmetric"]
            for i in self.t_local:
                path = self.dir / f"t{i}.json"
                path.write_text(json.dumps(ps.frontend_config(ws, self.ips, i, self.rank,
                                                              bool(self.phase.get("p_image_dedup"))), indent=1))
                self.t_procs[i] = start_service(ps.frontend_command(str(path), i), str(self.dir), f"t{i}",
                                                {"PYTHONPATH": ps.DEV})
                log(f"{self.phase['name']}: launched frontend t{i} on port {ps.FRONTEND_PORT + i}")
        if self.phase.get("stall_dump_s") and self.procs:
            self.stall_watch = StallWatch(self.dir, self.procs, self.phase["stall_dump_s"],
                                          bool(self.phase.get("router")) and self.rank == 0)
            self.stall_watch.start()

    def ready(self, deadline_s: float) -> dict:
        t0, pending = time.time(), {w["name"]: w for w in self.workers}
        state = {}
        while pending and time.time() - t0 < deadline_s:
            for name, w in list(pending.items()):
                p = self.procs[name]
                if p.poll() is not None:
                    state[name] = f"exited rc={p.returncode}"
                    pending.pop(name)
                    continue
                url = f"http://127.0.0.1:{w['port']}"
                logtext = (self.dir / f"{name}.log").read_text(errors="replace") if (self.dir / f"{name}.log").exists() else ""
                if http_ok(url + "/health") and "fired up" in logtext:
                    state[name] = f"ready after {time.time() - t0:.0f}s"
                    pending.pop(name)
                    log(f"{self.phase['name']}: {name} {state[name]}")
            time.sleep(5)
        for name in pending:
            state[name] = "not ready"
        for i in self.t_local:
            name = f"t{i}"
            while time.time() - t0 < deadline_s:
                p = self.t_procs[i]
                if p.poll() is not None:
                    state[name] = f"exited rc={p.returncode}"
                    break
                if http_ok(f"http://127.0.0.1:{ps.FRONTEND_PORT + i}/health"):
                    state[name] = f"ready after {time.time() - t0:.0f}s"
                    log(f"{self.phase['name']}: {name} {state[name]}")
                    break
                time.sleep(2)
            else:
                state[name] = "not ready"
        return state

    def stop(self):
        if getattr(self, "stall_watch", None) is not None:
            self.stall_watch.stop_event.set()
        for p in self.procs.values():
            kill_group(p)
        for p in self.t_procs.values():
            kill_group(p, timeout=30)
        kill_group(getattr(self, "trace_server", None), timeout=10)
        kill_group(getattr(self, "gpu_monitor", None), timeout=10)
        gpus = [g for w in self.workers for g in range(w["base_gpu"], w["base_gpu"] + 4)]
        free = gpus_free(gpus)
        log(f"{self.phase['name']}: workers stopped, GPUs free={free}")


class Procs:
    """The processes of one replay step; wait() writes the tail of each process's log to `out`."""

    def __init__(self, procs: list, logs: list, out: str):
        self.procs, self.logs, self.out = procs, logs, out

    def wait(self, timeout: float) -> int:
        deadline = time.time() + timeout
        rcs = []
        for p in self.procs:
            try:
                rcs.append(p.wait(timeout=max(1.0, deadline - time.time())))
            except subprocess.TimeoutExpired:
                kill_group(p, timeout=30)
                rcs.append(p.returncode if p.returncode is not None else -9)
        Path(self.out).write_text("".join(f"== {log}\n{Path(log).read_text(errors='replace')[-1500:]}\n"
                                          for log in self.logs))
        return max(rcs, key=abs) if rcs else 0


class Driver:
    """Rank 0: the services of a phase and its steps."""

    def __init__(self, plan: dict, ips: list, rundir: str):
        self.plan, self.ips, self.rundir = plan, ips, rundir
        self.services: dict[str, subprocess.Popen] = {}

    def start_services(self, phase: dict, pdir: Path) -> dict:
        ws = [w for w in ps.phase_workers(phase) if w.get("kind") == "symmetric"]
        out = {}
        query_url = None
        if phase.get("indexer", phase.get("router", False)):
            (pdir / "indexer.json").write_text(json.dumps(ps.indexer_config(ws, self.ips), indent=1))
            self.services["indexer"] = start_service(ps.indexer_command(str(pdir / "indexer.json"), str(pdir / "indexer")),
                                                  str(pdir), "indexer", {"PYTHONPATH": ps.DEV})
            t0 = time.time()
            while not (pdir / "indexer" / "ready.json").exists():
                if self.services["indexer"].poll() is not None or time.time() - t0 > 300:
                    raise RuntimeError("indexer not ready; see indexer.log")
                time.sleep(2)
            query_url = json.loads((pdir / "indexer" / "ready.json").read_text())["query_url"]
            out["indexer"] = query_url
        if phase.get("frontend") and phase.get("frontends"):
            # Every rank started its frontends with its workers (Phase.start) and reported them ready.
            out["frontend"] = [ps.frontend_url(self.ips, i, n)
                               for i, n in enumerate(ps.frontend_nodes(phase, len(self.ips)))]
        elif phase.get("frontend"):
            (pdir / "t0.json").write_text(json.dumps(ps.frontend_config(
                ws, self.ips, p_image_dedup=bool(phase.get("p_image_dedup"))), indent=1))
            self.services["t0"] = start_service(ps.frontend_command(str(pdir / "t0.json")), str(pdir), "t0",
                                             {"PYTHONPATH": ps.DEV})
            t0 = time.time()
            while not http_ok(f"http://127.0.0.1:{ps.FRONTEND_PORT}/health"):
                if self.services["t0"].poll() is not None or time.time() - t0 > 300:
                    raise RuntimeError("frontend not ready; see t0.log")
                time.sleep(2)
            out["frontend"] = f"http://{self.ips[0]}:{ps.FRONTEND_PORT}"
        if phase.get("router"):
            (pdir / "prepared.json").write_text(json.dumps(ps.prepared_config(self.ips), indent=1))
            env = {"RUST_LOG": "info", "NO_PROXY": "*", "EVOLVING_INFRA_PREPARED_CONFIG": str(pdir / "prepared.json")}
            if phase.get("role_control") or phase.get("controller"):
                token = Path(f"/tmp/pear-private/{self.plan['run_id']}/role-control-token")
                token.parent.mkdir(parents=True, exist_ok=True)
                token.touch(mode=0o600)
                token.write_text(os.urandom(32).hex())
                env["EVOLVING_INFRA_ROLE_CONTROL_TOKEN_FILE"] = str(token)
            argv = ps.router_command(phase, ws, self.ips, str(pdir), query_url)
            self.services["router"] = base.start(argv, str(pdir), "router", env)
            t0 = time.time()
            while not http_ok(f"{ps.ROUTER_URL}/readyz"):
                if self.services["router"].poll() is not None or time.time() - t0 > 900:
                    raise RuntimeError("router not ready; see router.log")
                time.sleep(2)
            want = sorted(ps.worker_url(w, self.ips) for w in ws)
            t0 = time.time()
            while True:
                try:
                    loads = json.loads(urllib.request.urlopen(f"{ps.ROUTER_URL}/symmetric_pd/backend/loads",
                                                              timeout=30).read())
                    have = sorted(loads["workers"])
                except Exception as e:  # noqa: BLE001
                    have = repr(e)
                if have == want:
                    break
                if time.time() - t0 > 1200:
                    raise RuntimeError(f"router lists {have}, expected {want}")
                time.sleep(2)
            out["router"] = ps.ROUTER_URL
        if phase.get("controller"):
            run_dir = pdir / "planner"
            run_dir.mkdir(parents=True, exist_ok=True)
            token = f"/tmp/pear-private/{self.plan['run_id']}/role-control-token"
            conf = ps.controller_config(phase, ws, self.ips, str(run_dir), token)
            (run_dir / "controller.json").write_text(json.dumps(conf, indent=1))
            clock_env = {}
            if phase.get("planner_uses_client_clock"):
                replay, = [step for step in phase["steps"] if step["type"] == "replay"]
                clock_env = {"PEAR_PLANNER_REPLAY_DIR": str(pdir / replay["name"]),
                             "PEAR_PLANNER_REPLAY_PROCESSES": str(replay["processes"]),
                             "PEAR_PLANNER_REPLAY_SECONDS": str(replay["duration"])}
            self.services["controller"] = start_service(ps.controller_command(str(run_dir / "controller.json")),
                                                     str(run_dir), "controller",
                                                     {**clock_env, "PYTHONPATH": ps.DEV, "OPENBLAS_NUM_THREADS": "1",
                                                      "OMP_NUM_THREADS": "1", "NO_PROXY": "*", "no_proxy": "*"})
            t0 = time.time()
            while not (run_dir / "role-controller-ready.json").exists():
                if self.services["controller"].poll() is not None or time.time() - t0 > 180:
                    raise RuntimeError("planner controller not ready; see planner/controller.log")
                time.sleep(1)
            out["controller"] = str(run_dir)
        return out

    def stop_services(self):
        for p, _, _ in getattr(self, "background", {}).values():  # clients a failed phase left running
            if isinstance(p, Procs):
                for q in p.procs:
                    kill_group(q, timeout=30)
            else:
                kill_group(p, timeout=30)
        self.background = {}
        for name in ("controller", "router", "t0", "indexer"):
            kill_group(self.services.pop(name, None), timeout=30)

    def role_update(self, ws: dict, changes: dict, drain_limit_s: float) -> dict:
        """One compare-and-set role change through the router's role API (as the planner sends it), then
        the router's decode->prefill drains followed to their end: put_s is the PUT's round trip,
        drained_s when the router stopped listing a draining worker. A drain still listed after
        drain_limit_s is reported as over_limit (the step does not wait longer)."""
        token = Path(f"/tmp/pear-private/{self.plan['run_id']}/role-control-token").read_text().strip()
        auth = {"Authorization": "Bearer " + token}
        now = http_call(f"{ps.ROUTER_URL}/symmetric_pd/roles", headers=auth, timeout=30)
        assignment = json.loads(now["body"])["assignment"]
        desired = dict(assignment["roles"])
        for name, role in changes.items():
            desired[ps.worker_url(ws[name], self.ips)] = role
        body = dict(epoch=assignment["epoch"], revision=assignment["revision"], expected=assignment["roles"],
                    desired=desired)
        t0 = time.time()
        reply = http_call(f"{ps.ROUTER_URL}/symmetric_pd/roles", body, "PUT", 60, headers=auth)
        out = dict(before=assignment, desired=desired, status=reply["status"], reply=reply["body"][-2000:],
                   put_s=round(time.time() - t0, 3))
        try:
            draining = set(json.loads(reply["body"]).get("draining") or [])
        except (ValueError, AttributeError):
            draining = set()
        drained = {}
        while draining and time.time() - t0 < drain_limit_s:
            time.sleep(0.5)
            state = http_call(f"{ps.ROUTER_URL}/symmetric_pd/roles", headers=auth, timeout=30)
            try:
                listed = set(json.loads(state["body"]).get("draining") or [])
            except (ValueError, AttributeError):
                continue
            for worker in draining - listed:
                drained[worker] = round(time.time() - t0, 3)
            draining &= listed
        out.update(drained_s=drained, over_limit=sorted(draining))
        if draining:
            log(f"role change {changes}: still draining {sorted(draining)} after {drain_limit_s:.0f} s")
        return out

    def run_steps(self, phase: dict, pdir: Path) -> list:
        """The phase's steps in order. phase["deadline_s"] bounds them all: no step starts after it, and
        every wait is cut at it (the phase then ends and the next one runs)."""
        ws = {w["name"]: w for w in ps.phase_workers(phase)}
        results = []
        background: dict[str, tuple] = {}
        self.background = background
        deadline = time.time() + float(phase.get("deadline_s", 4 * 3600))

        def limit(seconds: float) -> float:
            return max(30.0, min(float(seconds), deadline - time.time()))

        for st in phase.get("steps", []):
            st = ps.substitute(st, self.rundir)
            t0 = time.time()
            rec = dict(name=st.get("name"), type=st["type"])
            if t0 > deadline:
                log(f"phase {phase['name']}: deadline reached before step {st.get('name')}")
                results.append(dict(rec, skipped="phase deadline"))
                break
            if st["type"] == "sleep":
                time.sleep(float(st["seconds"]))
            elif st["type"] == "roles":
                rec.update(self.role_update(ws, st["set"],
                                            limit(st.get("drain_limit_s", phase.get("role_drain_timeout_s", 5) + 60))))
            elif st["type"] == "wait":
                for name in st.get("steps") or list(background):
                    p, out_path, started = background.pop(name)
                    try:
                        rc = p.wait(timeout=limit(st.get("timeout_s", 4 * 3600)))
                    except subprocess.TimeoutExpired:
                        kill_group(p, timeout=30)
                        rc = "killed at the step or phase limit"
                    text = Path(out_path).read_text(errors="replace")
                    results.append(dict(name=name, type="client", rc=rc, out=text[-2500:],
                                        seconds=round(time.time() - started, 1)))
                    log(f"step {name} (background): rc={rc} {text[-400:]}")
            elif st["type"] == "client":
                target = st.get("target", "router")
                endpoint = ps.ROUTER_URL if target == "router" else ps.worker_url(ws[target], self.ips)
                out = str(pdir / st["name"])
                cmd = ps.client_command(st, endpoint, out)
                (pdir / f"{st['name']}.cmd").write_text(shlex.join(cmd))
                env = os.environ | {"NO_PROXY": "*", "no_proxy": "*"}
                if st.get("background"):
                    out_path = str(pdir / f"{st['name']}.out")
                    p = subprocess.Popen(cmd, stdout=open(out_path, "w"), stderr=subprocess.STDOUT, env=env,
                                         start_new_session=True)
                    background[st["name"]] = (p, out_path, t0)
                    rec.update(started=True)
                    log(f"step {st['name']}: started in the background")
                    continue
                p = subprocess.run(cmd, capture_output=True, text=True, env=env,
                                   timeout=limit(st.get("timeout_s", 4 * 3600)))
                (pdir / f"{st['name']}.out").write_text(p.stdout + p.stderr)
                rec.update(rc=p.returncode, out=(p.stdout + p.stderr)[-2500:])
            elif st["type"] == "replay":
                out = pdir / st["name"]
                out.mkdir(parents=True, exist_ok=True)
                n_gpus = 4 * sum(1 for w in ws.values() if w.get("kind") == "symmetric")
                env = os.environ | {"NO_PROXY": "*", "no_proxy": "*", "PYTHONPATH": f"{ps.TRIE_SRC}:{ps.DEV}",
                                    "EVOLVING_INFRA_REPLAY": json.dumps(ps.replay_env(
                                        self.ips, phase.get("kv_session_retention", False),
                                        ps.frontend_nodes(phase, len(self.ips)) if phase.get("frontends") else None))}
                if phase.get("client_send_trace"):
                    env["PEAR_CLIENT_SEND_TRACE"] = "1"
                if st.get("capture_request_ids"):
                    env["PEAR_CAPTURE_REQUESTS"] = "1"
                procs, logs = [], []
                for i in range(int(st.get("processes", 1))):
                    cmd = ps.trie_command(st, str(out), i, n_gpus)
                    (out / f"trie-{i}.cmd").write_text(shlex.join(cmd))
                    logs.append(str(out / f"trie-{i}.log"))
                    procs.append(subprocess.Popen(cmd, stdout=open(logs[-1], "w"), stderr=subprocess.STDOUT,
                                                  env=env, cwd=str(out), start_new_session=True))
                group = Procs(procs, logs, str(pdir / f"{st['name']}.out"))
                if st.get("background"):
                    background[st["name"]] = (group, group.out, t0)
                    rec.update(started=True, processes=len(procs))
                    log(f"step {st['name']}: {len(procs)} replay processes started in the background")
                    continue
                rec.update(rc=group.wait(limit(float(st["duration"]) + st.get("grace_s", 900))),
                           out=Path(group.out).read_text(errors="replace")[-2500:])
            elif st["type"] == "shell":
                env = os.environ | {"NO_PROXY": "*", "no_proxy": "*"} | {k: str(v) for k, v in st.get("env", {}).items()}
                p = subprocess.run(["bash", "-c", st["cmd"]], capture_output=True, text=True, env=env,
                                   timeout=limit(st.get("timeout_s", 3600)), cwd=str(pdir))
                (pdir / f"{st['name']}.out").write_text(p.stdout + p.stderr)
                rec.update(rc=p.returncode, out=(p.stdout + p.stderr)[-4000:])
            elif st["type"] == "http":
                target = st.get("target", "router")
                url = (ps.ROUTER_URL if target == "router" else ps.worker_url(ws[target], self.ips)) + st["path"]
                rec.update(http_call(url, st.get("body"), st.get("method"), st.get("timeout_s", 600)))
            rec["seconds"] = round(time.time() - t0, 1)
            log(f"step {st.get('name')}: {json.dumps({k: v for k, v in rec.items() if k != 'out'})} "
                f"{(rec.get('out') or '')[-400:]}")
            results.append(rec)
            if st.get("required") and rec.get("rc", 0) != 0:
                log(f"required step {st.get('name')} failed; ending the phase")
                break
        return results


def node_main(plan: dict, cluster, ctl_dict, results, kcache) -> dict | None:
    rank, ips = cluster_ips(cluster)
    assert len(ips) == plan["n_nodes"], (ips, plan["n_nodes"])
    ctl = base.Ctl(ctl_dict, plan["run_id"])
    local = f"/tmp/run/{plan['run_id']}"
    os.makedirs(local, exist_ok=True)
    syncer = base.Syncer(local, f"{ps.RESULTS_MOUNT}{ps.RESULTS_PREFIX}/{plan['run_id']}/node{rank}", results)
    syncer.start()
    facts = transport_facts()
    nics = facts["nics"]
    node = dict(rank=rank, ip=ips[rank], gpus=sh("nvidia-smi --query-gpu=name --format=csv,noheader")["out"],
                task=os.environ.get("MODAL_TASK_ID"), transport=facts,
                kernel_cache=base.restore_kcache(plan, kcache) if plan.get("source", {}).get("engine_tree") else None)
    node["gpu_inventory"] = sh("nvidia-smi --query-gpu=index,uuid,name,memory.total,power.limit --format=csv,noheader")["out"].splitlines()
    Path(local, "node.json").write_text(json.dumps(node, indent=1))
    if rank == 0:
        Path(local, "plan.json").write_text(json.dumps(plan, indent=1))
    log(f"rank {rank}/{len(ips)} ip={ips[rank]} nics={nics}")
    summary = dict(run_id=plan["run_id"], phases=[])
    auto_protocol = "efa"
    if plan.get("bench"):  # the KV transport's GPU-to-GPU bandwidth before the phases
        try:
            bench = transfer_bench(dict(plan["bench"], run_id=plan["run_id"] + "-bench"), cluster, ctl_dict,
                                   f"{local}/bench")
        except Exception as e:  # noqa: BLE001 - the phases run without the bench
            bench = dict(error=repr(e), results=[])
            log(f"bench failed: {e!r}")
        Path(local, f"bench-rank{rank}.json").write_text(json.dumps(bench, indent=1))
        summary["bench"] = bench.get("results")
        # A phase with protocol "auto" uses EFA when a cross-node EFA read of the bench returned the
        # owner's bytes, else TCP; rank 0 decides for every rank.
        if rank == 0:
            ok = any(r.get("protocol") == "efa" and r.get("bytes_equal") and r["owner"][0] != r["reader"][0]
                     for r in bench.get("results", []))
            ctl.put("auto_protocol", "efa" if ok else "tcp")
        t0 = time.time()
        while (auto_protocol := ctl.get("auto_protocol")) is None and time.time() - t0 < 900:
            time.sleep(2)
        auto_protocol = auto_protocol or "tcp"
        log(f"protocol of the auto phases: {auto_protocol}")
    driver = Driver(plan, ips, local) if rank == 0 else None
    for i, phase in enumerate(plan["phases"]):
        if "kv_session_retention" in plan:
            phase = {"kv_session_retention": plan["kv_session_retention"], **phase}
        if phase.get("protocol") == "auto":
            phase = dict(phase, protocol=auto_protocol)
        if rank == 0:
            ctl.put(f"phase{i}:go", 1)
        else:
            while ctl.get(f"phase{i}:go") is None:
                time.sleep(2)
        ph = Phase(plan, phase, rank, ips, nics, local)
        ph.start()
        state = ph.ready(phase.get("ready_deadline_s", 2400))
        ctl.put(f"phase{i}:ready:{rank}", state)
        entry = dict(name=phase["name"])
        if rank == 0:
            t0 = time.time()
            while any(ctl.get(f"phase{i}:ready:{r}") is None for r in range(len(ips))) and time.time() - t0 < 3000:
                time.sleep(3)
            entry["workers"] = {r: ctl.get(f"phase{i}:ready:{r}") for r in range(len(ips))}
            all_ready = all(str(v).startswith("ready") for st in entry["workers"].values() for v in (st or {}).values())
            if all_ready:
                try:
                    entry["services"] = driver.start_services(phase, ph.dir)
                    entry["steps"] = driver.run_steps(phase, ph.dir)
                except Exception as e:  # noqa: BLE001
                    entry["error"] = repr(e)
                    log(f"phase {phase['name']} failed: {e!r}")
                finally:
                    driver.stop_services()
            else:
                entry["error"] = "workers not ready"
            summary["phases"].append(entry)
            Path(local, "summary.json").write_text(json.dumps(summary, indent=1))
            ctl.put(f"phase{i}:stop", 1)
        else:
            while ctl.get(f"phase{i}:stop") is None:
                time.sleep(3)
        ph.stop()
        ctl.put(f"phase{i}:stopped:{rank}", 1)
        if rank == 0:
            t0 = time.time()
            while any(ctl.get(f"phase{i}:stopped:{r}") is None for r in range(len(ips))) and time.time() - t0 < 900:
                time.sleep(3)
        syncer.sync()
    if rank == 0:
        ctl.put("result", summary)
        if plan.get("source", {}).get("engine_tree"):
            base.save_kcache(plan, kcache)
    syncer.sync()
    log("released")
    return summary if rank == 0 else None
