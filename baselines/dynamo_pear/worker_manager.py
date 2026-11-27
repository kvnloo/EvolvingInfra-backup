# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Per-node service that owns this node's two engine slots: it starts an engine generation in a role
through the bridge and stops it, so the executor can restart a worker in its new role.

  python worker_manager.py --config manager.json

manager.json: {"rank", "ips", "nics", "transport", "port", "rundir", "token", "engine_env", "dynamo_env"}.

  GET  /status                  every slot: role, generation, pid, return code, bridge record
  GET  /clock                   wall and monotonic clock of this node
  GET  /gpu_holders             who holds each GPU: nvidia-smi's compute processes and the processes
                                with its device file open
  POST /start {slot, role, generation}   (header X-Experiment-Token)
  POST /stop  {slot, wait_gpus}           SIGTERM the bridge (it leaves discovery, then stops the
                                          engine within its grace period); SIGKILL the bridge after
                                          STOP_TIMEOUT_S and whatever is left of the engine's process
                                          group; then wait until the slot's GPUs are released

Generation g of slot s writes <rundir>/<worker>/g<g>/{bridge.log, bridge-status.json, command.json}.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings  # noqa: E402

# The bridge's grace period for its engine (settings.BRIDGE_GRACE_S) plus its own exit.
STOP_TIMEOUT_S = settings.BRIDGE_GRACE_S + 30
# The slot's GPUs count as released when each holds less than GPU_FREE_MIB; a stop fails when they are
# not released within GPU_FREE_TIMEOUT_S, rather than starting the next engine on occupied GPUs. An engine
# holds over 60 GB of each of its GPUs. A released GPU can still carry about 2 GB held by a process
# outside the engine (B4: 2,121 MiB on GPU 0 of node 1 after its engine on GPUs 0-3 exited, while the
# node's other engine ran), so the bound sits above that.
GPU_FREE_MIB, GPU_FREE_TIMEOUT_S = 6144, 180


def gpu_processes() -> list:
    """Processes holding GPU memory on this node (pid, name, MiB, GPU index), as far as nvidia-smi sees them."""
    try:
        index = {u.strip(): int(i) for i, u in (line.split(",") for line in subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True,
            timeout=30).stdout.splitlines() if line.strip())}
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except FileNotFoundError:
        return []
    out = []
    for line in rows.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            out.append(dict(pid=parts[0], name=parts[1], mib=parts[2], gpu=index.get(parts[3])))
    return out


DEVICE = re.compile(r"/dev/nvidia(\d+)$")


def gpu_device_holders(proc: str = "/proc") -> dict:
    """Every process that maps a GPU's device file /dev/nvidiaN into its memory, per GPU: pid, parent pid
    and command line, read from /proc/<pid>/maps. CUDA opens every GPU's device file when it initialises,
    so open files say nothing; the mappings come with a context on that GPU. (nvidia-smi inside the
    container reports every process as pid 1.)"""
    out: dict = {}
    for pid in sorted((p for p in os.listdir(proc) if p.isdigit()), key=int) if os.path.isdir(proc) else []:
        try:
            gpus = set()
            with open(f"{proc}/{pid}/maps", errors="replace") as maps:
                for line in maps:
                    m = DEVICE.search(line.rstrip())
                    if m:
                        gpus.add(int(m.group(1)))
            if not gpus:
                continue
            cmd = Path(f"{proc}/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            ppid = next((line.split()[1] for line in Path(f"{proc}/{pid}/status").read_text().splitlines()
                         if line.startswith("PPid:")), None)
        except OSError:  # gone, or not ours to read
            continue
        for gpu in gpus:
            out.setdefault(gpu, []).append(dict(pid=int(pid), ppid=ppid, cmd=cmd[:240]))
    return out


def gpu_holders() -> dict:
    """Who holds this node's GPUs: nvidia-smi's compute processes and the device-file holders."""
    return dict(at=time.time(), used_mib=gpu_used_mib(), nvidia_smi=gpu_processes(), device_files=gpu_device_holders())


def gpu_used_mib() -> dict:
    """Used memory of every GPU of this node in MiB; empty when nvidia-smi is missing."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except FileNotFoundError:
        return {}
    return {int(i): int(m) for i, m in (line.split(",") for line in out.splitlines() if line.strip())}


class Slot:
    def __init__(self, w: dict, cfg: dict):
        self.w, self.cfg = w, cfg
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.state: dict | None = None
        self.stopping = False
        self.gpu_used = gpu_used_mib
        self.gpu_processes = gpu_processes

    def output(self, generation: int) -> Path:
        return Path(self.cfg["rundir"], self.w["name"], f"g{generation}")

    def status(self) -> dict:
        with self.lock:
            out = dict(self.state or dict(worker=self.w["name"], idx=self.w["idx"], role=None, generation=None))
            alive = self.process is not None and self.process.poll() is None
            out.update(pid=self.process.pid if alive else None,
                       returncode=None if self.process is None else self.process.poll(), stopping=self.stopping)
            if self.state:
                p = self.output(self.state["generation"]) / "bridge-status.json"
                try:
                    out["bridge"] = json.loads(p.read_text()) if p.exists() else None
                except ValueError:  # replaced while being read
                    out["bridge"] = None
            return out

    def start(self, role: str, generation: int) -> dict:
        if role not in ("prefill", "decode") or type(generation) is not int or generation < 0:
            raise ValueError("unknown role or generation")
        with self.lock:
            if self.stopping or (self.process is not None and self.process.poll() is None):
                raise RuntimeError("an engine or a stop of this slot is still active")
            out = self.output(generation)
            out.mkdir(parents=True, exist_ok=False)
            cmd = settings.bridge_command(self.w, role, generation, self.cfg["nics"], self.cfg["transport"],
                                          str(out / "bridge-status.json"))
            env = {**os.environ, **self.cfg["engine_env"], **self.cfg["dynamo_env"],
                   "CUDA_VISIBLE_DEVICES": settings.visible_gpus(self.w)}
            shown = set(self.cfg["engine_env"]) | set(self.cfg["dynamo_env"]) | {"LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"}
            (out / "command.json").write_text(json.dumps(dict(command=cmd, env={k: env.get(k) for k in sorted(shown)}),
                                                         indent=1))
            with (out / "bridge.log").open("ab") as logf:
                self.process = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                                                start_new_session=True)
            self.state = dict(worker=self.w["name"], idx=self.w["idx"], role=role, generation=generation,
                              output=str(out), started_at=time.time())
        return self.status()

    def engine_pid(self):
        """The engine's pid from the bridge's record; the engine leads its own process group."""
        if not self.state:
            return None
        try:
            return json.loads((self.output(self.state["generation"]) / "bridge-status.json").read_text()).get("engine_pid")
        except (OSError, ValueError):
            return None

    def wait_gpus_released(self) -> dict:
        """Seconds until each of the slot's GPUs holds less than GPU_FREE_MIB, the memory each still holds
        then, and the processes nvidia-smi lists on them."""
        gpus = range(self.w["base_gpu"], self.w["base_gpu"] + 4)
        t0 = time.time()
        while True:
            used = self.gpu_used()
            held = {i: used[i] for i in gpus if used.get(i, 0) >= GPU_FREE_MIB}
            if not held:
                holders = gpu_device_holders()
                return dict(seconds=round(time.time() - t0, 1), used_mib={i: used.get(i) for i in gpus},
                            processes=[p for p in self.gpu_processes() if p["gpu"] in gpus],
                            device_files={i: holders.get(i, []) for i in gpus})
            if time.time() - t0 > GPU_FREE_TIMEOUT_S:
                raise RuntimeError(f"GPUs of {self.w['name']} still hold memory {GPU_FREE_TIMEOUT_S} s after the "
                                   f"stop (MiB per GPU): {held}; processes: {self.gpu_processes()}")
            time.sleep(2)

    def stop(self, wait_gpus: bool = True) -> dict:
        """Stop the slot's bridge and engine: the bridge's own shutdown first, SIGKILL after STOP_TIMEOUT_S,
        then SIGKILL to whatever is left of the engine's process group, then wait for the slot's GPUs
        (wait_gpus; else record what they hold now)."""
        with self.lock:
            if self.stopping:
                raise RuntimeError("stop already in progress")
            process, self.stopping = self.process, True
        forced, leftover = False, False
        engine_pid = self.engine_pid()
        t0 = time.time()
        try:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=STOP_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
                    forced = True
            if engine_pid:
                try:
                    os.killpg(engine_pid, signal.SIGKILL)
                    leftover = True
                except ProcessLookupError:
                    pass
            stopped_s = round(time.time() - t0, 1)
            if wait_gpus:
                gpus = self.wait_gpus_released()
            else:
                used, holders, slot_gpus = self.gpu_used(), gpu_device_holders(), range(self.w["base_gpu"], self.w["base_gpu"] + 4)
                gpus = dict(used_mib={i: used.get(i) for i in slot_gpus}, device_files={i: holders.get(i, []) for i in slot_gpus})
            return dict(stopped=True, forced_kill=forced, engine_group_left=leftover, seconds=stopped_s, gpus=gpus,
                        returncode=None if process is None else process.returncode)
        finally:
            with self.lock:
                self.stopping = False


def make_server(cfg: dict) -> ThreadingHTTPServer:
    """The node's HTTP service; `server.slots` holds its two slots."""
    slots = {w["slot"]: Slot(w, cfg) for w in settings.workers(len(cfg["ips"])) if w["node"] == cfg["rank"]}
    token = cfg["token"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code: int, value):
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/clock":
                self.reply(200, dict(wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns()))
            elif self.path == "/status":
                self.reply(200, dict(rank=cfg["rank"], slots={str(s): slot.status() for s, slot in slots.items()}))
            elif self.path == "/gpu_holders":
                self.reply(200, gpu_holders())
            else:
                self.reply(404, dict(error="unknown endpoint"))

        def do_POST(self):
            if self.headers.get("X-Experiment-Token") != token:
                self.reply(403, dict(error="wrong token"))
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                slot = slots[int(body["slot"])]
                if self.path == "/start":
                    result = slot.start(body["role"], body["generation"])
                elif self.path == "/stop":
                    result = slot.stop(wait_gpus=body.get("wait_gpus", True))
                else:
                    self.reply(404, dict(error="unknown endpoint"))
                    return
                self.reply(200, result)
            except Exception as e:  # noqa: BLE001 - reported to the caller and logged
                traceback.print_exc()
                self.reply(500, dict(error=type(e).__name__, message=str(e)))

    server = ThreadingHTTPServer(("0.0.0.0", cfg["port"]), Handler)
    server.slots = slots
    return server


def serve(server: ThreadingHTTPServer) -> None:
    """Serve until shut down, then stop the slots' engines."""
    try:
        server.serve_forever()
    finally:
        for slot in server.slots.values():
            try:
                slot.stop()
            except RuntimeError:
                pass
        server.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    server = make_server(json.loads(Path(ap.parse_args().config).read_text()))

    def halt(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    serve(server)


if __name__ == "__main__":
    main()
