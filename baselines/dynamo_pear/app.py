# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The Dynamo baseline for PEAR on Modal H100 nodes (see README.md in this directory).

  modal run app.py::check                      # CPU container: image contents and flag checks
  modal run app.py::smoke                      # B3: 1P1D native PD + DFlash2, probability check
  modal run app.py::switch                     # B4: 2 nodes, scripted planner decisions under load
  python3 app.py --dry-run                     # offline: commands and configs

The image is upstream SGLang v0.5.23 (lmsysorg/sglang:v0.5.23-cu130) with its SGLang Model Gateway
0.3.2, plus the Mooncake transfer engine rebuilt with the repository's polling-only patch (Modal's
sandbox needs it, docker/README.md), Dynamo's runtime ai-dynamo 1.4.0 with the planner source at
2164d01e in /opt/dynamo-venv, etcd and NATS. Results go to the pear-specdec-runs Volume under
/pear-serve/dynamo/<run_id>/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import modal
import modal.experimental

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings  # noqa: E402

# Locally: this directory and the repository checkout around it. Inside a container this file is
# /root/app.py; the image definition is evaluated again there without reading local files.
HERE = Path(__file__).resolve().parent if modal.is_local() else Path(settings.CODE_DIR)
REPO = HERE.parents[1] if modal.is_local() else Path("/")
APP = os.environ.get("DYNAMO_PEAR_APP", "pear-serve-dynamo")
GPU = "H100!:8"

BASE = "docker.io/lmsysorg/sglang:v0.5.23-cu130"
MOONCAKE_VERSION = "v0.3.13"
DYNAMO_VERSION = "1.4.0"
DYNAMO_PLANNER_COMMIT = "2164d01e4373aa49d3a2c3abc000f16b1d229432"
# The planner's perf-model module imports aiconfigurator_core.sdk at import time.
AIC_CORE_VERSION = "0.12.0"
ETCD_VERSION = "v3.5.33"
NATS_VERSION = "v2.10.24"

# ON adds Mooncake's AWS EFA transport (libfabric SRD, MOONCAKE_PROTOCOL=efa) beside RDMA, as the
# Evolving Infra image does: the distro libfabric-dev provides the headers and the link-time library;
# on an EFA host the node's /opt/amazon/efa/lib, first on LD_LIBRARY_PATH, is loaded instead.
MOONCAKE_USE_EFA = os.environ.get("DYNAMO_PEAR_MOONCAKE_USE_EFA", "ON")

# The Mooncake step of the Evolving Infra image's Dockerfile: the same version, patch and options.
MOONCAKE_BUILD = (
    f"if [ \"{MOONCAKE_USE_EFA}\" = ON ]; then apt-get update && apt-get install -y --no-install-recommends "
    "libfabric-dev && rm -rf /var/lib/apt/lists/*; fi "
    f"&& git clone --depth 1 --branch {MOONCAKE_VERSION} https://github.com/kvcache-ai/Mooncake /opt/mooncake/src "
    "&& cd /opt/mooncake/src && git submodule update --init --depth 1 extern/pybind11 "
    "&& git apply /opt/mooncake/rdma-polling-only.patch && mkdir build && cd build "
    "&& cmake -G Ninja .. -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DWITH_STORE=OFF "
    "-DWITH_P2P_STORE=OFF -DWITH_EP=OFF -DWITH_STORE_RUST=OFF -DUSE_ETCD=OFF -DUSE_HTTP=OFF "
    f"-DUSE_EFA=\"{MOONCAKE_USE_EFA}\" "
    "-DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF "
    "-DPython3_EXECUTABLE=\"$(which python3)\" "
    "-DCMAKE_EXE_LINKER_FLAGS=-L/usr/local/cuda/lib64/stubs -DCMAKE_SHARED_LINKER_FLAGS=-L/usr/local/cuda/lib64/stubs "
    "&& ninja engine "
    "&& MC=$(python3 -c 'import os, importlib.util as u; print(os.path.dirname(u.find_spec(\"mooncake\").origin))') "
    "&& cp \"$MC/engine.so\" \"$MC/engine.so.pip\" "
    "&& cp \"$(find /opt/mooncake/src/build -name 'engine*.so' | head -1)\" \"$MC/engine.so\" "
    "&& sed -i 's/^    from mooncake.store import BufferPool$/    raise ImportError(\"mooncake.store disabled for the patched engine\")/' \"$MC/buffer_pool.py\" "
    "&& grep -q 'disabled for the patched engine' \"$MC/buffer_pool.py\" "
    "&& ! (ldd \"$MC/engine.so\" | grep 'not found' | grep -v libcuda.so.1) "
    f"&& {{ [ \"{MOONCAKE_USE_EFA}\" != ON ] || ldd \"$MC/engine.so\" | grep -q 'libfabric.so.1'; }} "
    "&& cd / && rm -rf /opt/mooncake/src/build"
)

# On AWS EFA nodes run by Modal, the node's libibverbs (and libefa, libfabric) replace the image's and
# come from rdma-core with private ABI 59 (releases 59 to 62). Mooncake's CUDA build links libmlx5,
# whose distro build (rdma-core 50, private ABI 34) then fails to load. The libmlx5 of rdma-core 59 goes
# to /opt/rdma-core-pabi59/lib, for LD_LIBRARY_PATH on such nodes only (node.rdma_library_env). The
# same step as the Evolving Infra image's Dockerfile.
RDMA_CORE_PABI59_VERSION = "59.0"
RDMA_CORE_PABI59 = (
    f"if [ \"{MOONCAKE_USE_EFA}\" = ON ]; then "
    "apt-get update && apt-get install -y --no-install-recommends libnl-3-dev libnl-route-3-dev libudev-dev "
    "&& rm -rf /var/lib/apt/lists/* "
    f"&& git clone --depth 1 --branch \"v{RDMA_CORE_PABI59_VERSION}\" https://github.com/linux-rdma/rdma-core /tmp/rdma-core "
    "&& cmake -S /tmp/rdma-core -B /tmp/rdma-core/build -G Ninja -DNO_PYVERBS=1 -DNO_MAN_PAGES=1 "
    "&& ninja -C /tmp/rdma-core/build "
    "&& mkdir -p /opt/rdma-core-pabi59/lib "
    "&& cp -a /tmp/rdma-core/build/lib/libmlx5.so* /opt/rdma-core-pabi59/lib/ "
    "&& grep -q IBVERBS_PRIVATE_59 /opt/rdma-core-pabi59/lib/libmlx5.so.1 "
    "&& rm -rf /tmp/rdma-core; fi"
)

# Dynamo's runtime and the planner's own requirements (components/src/dynamo/planner at the pinned
# commit; container/deps/requirements.planner.txt of that commit) in a venv of their own.
DYNAMO_VENV = (
    "python3 -m venv /opt/dynamo-venv",
    f"/opt/dynamo-venv/bin/pip install -q ai-dynamo=={DYNAMO_VERSION} aiconfigurator-core=={AIC_CORE_VERSION} "
    "msgspec pyzmq pydantic numpy",
    f"mkdir -p /opt/dynamo-src && curl -sSL https://codeload.github.com/ai-dynamo/dynamo/tar.gz/{DYNAMO_PLANNER_COMMIT} "
    f"| tar xz -C /opt/dynamo-src --strip-components=1 dynamo-{DYNAMO_PLANNER_COMMIT}/components/src "
    f"dynamo-{DYNAMO_PLANNER_COMMIT}/container/deps/requirements.planner.txt",
    "grep -v -E '^(#|$)' /opt/dynamo-src/container/deps/requirements.planner.txt > /tmp/planner-req.txt "
    "&& /opt/dynamo-venv/bin/pip install -q -r /tmp/planner-req.txt",
    f"echo {DYNAMO_PLANNER_COMMIT} > /opt/dynamo-src/COMMIT",
    "cd /tmp && PYTHONPATH=/opt/dynamo-src/components/src /opt/dynamo-venv/bin/python -c "
    "'import dynamo.planner.connectors.virtual, dynamo.planner.core.planner_factory, dynamo.llm, dynamo._core as c; "
    "print(dynamo.planner.__file__, c.VirtualConnectorClient)'",
)

CONTROL_PLANE = (
    f"curl -sSL https://github.com/etcd-io/etcd/releases/download/{ETCD_VERSION}/etcd-{ETCD_VERSION}-linux-amd64.tar.gz "
    f"| tar xz -C /tmp && install -m 0755 /tmp/etcd-{ETCD_VERSION}-linux-amd64/etcd /usr/local/bin/etcd "
    f"&& install -m 0755 /tmp/etcd-{ETCD_VERSION}-linux-amd64/etcdctl /usr/local/bin/etcdctl && rm -rf /tmp/etcd-*",
    f"curl -sSL https://github.com/nats-io/nats-server/releases/download/{NATS_VERSION}/nats-server-{NATS_VERSION}-linux-amd64.tar.gz "
    f"| tar xz -C /tmp && install -m 0755 /tmp/nats-server-{NATS_VERSION}-linux-amd64/nats-server /usr/local/bin/nats-server "
    "&& rm -rf /tmp/nats-server-*",
    "etcd --version && nats-server --version",
)

image = (
    modal.Image.from_registry(BASE)
    .entrypoint([])
    .apt_install("rdma-core", "ibverbs-utils", "perftest", "iproute2", "pciutils", "cmake", "ninja-build", "git",
                 "curl", "ca-certificates", "pkg-config", "patchelf", "libibverbs-dev", "libgoogle-glog-dev",
                 "libgflags-dev", "libjsoncpp-dev", "libunwind-dev", "libnuma-dev", "libboost-all-dev", "libssl-dev",
                 "libyaml-cpp-dev", "libcurl4-openssl-dev", "liburing-dev", "libzstd-dev", "libasio-dev",
                 "libxxhash-dev", "libmsgpack-dev")
    .add_local_file(REPO / "docker" / "patches" / "mooncake-rdma-polling-only.patch",
                    "/opt/mooncake/rdma-polling-only.patch", copy=True)
    .run_commands(MOONCAKE_BUILD)
    .run_commands(RDMA_CORE_PABI59)
    .run_commands(*DYNAMO_VENV)
    .run_commands(*CONTROL_PLANE)
    .env({
        "PYTHONUNBUFFERED": "1",
        # The values the Evolving Infra image sets for every deployment (docker/README.md).
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
        # JIT caches on local disk, restored from / saved to the results Volume (node.py, kcache).
        "SGLANG_CACHE_DIR": "/cache", "TILELANG_CACHE_DIR": "/cache/tilelang",
        "SGLANG_DG_CACHE_DIR": "/cache/deep_gemm", "TRITON_CACHE_DIR": "/cache/triton",
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600", "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600",
        "MOONCAKE_PROTOCOL": "rdma",
        # Modal's container runtime: Mooncake busy-polls its completion queues and registers GPU memory
        # through DMA-BUF (docker/README.md).
        "MC_RDMA_POLLING_ONLY": "1", "WITH_NVIDIA_PEERMEM": "0",
    })
)
# The replay client of section 1 (benchmarks/trie and benchmarks/replay of the given checkout) in its own
# venv, with the pins of the Evolving Infra image's /opt/trie-venv.
REPLAY_SRC = Path(os.environ.get("DYNAMO_PEAR_REPLAY_SRC", str(REPO)))
if modal.is_local() and (REPLAY_SRC / "benchmarks" / "trie" / "pyproject.toml").exists():
    image = (image.add_local_dir(REPLAY_SRC / "benchmarks", "/opt/replay/benchmarks", copy=True,
                                 ignore=["**/__pycache__", "**/*.pyc", "**/.venv", "**/tests"])
             .run_commands("python3 -m venv /opt/trie-venv",
                           "/opt/trie-venv/bin/pip install -q /opt/replay/benchmarks/trie 'openai==2.30.0' "
                           "'httpx==0.28.1' tiktoken pillow",
                           "/opt/trie-venv/bin/python -c 'import trie.cli; print(trie.cli.__file__)'"))
    # The engine's image_layout.py for Trie (settings.REPLAY_ENGINE_DIR): DYNAMO_PEAR_ENGINE_FILES names the
    # directory that holds it, else the replay checkout's own engine tree. `modal run app.py::client`
    # checks its SHA-256 against settings.IMAGE_LAYOUT_SHA256.
    ENGINE_FILES = Path(os.environ.get("DYNAMO_PEAR_ENGINE_FILES",
                                       str(REPLAY_SRC / "evolving_infra" / "engine" / "decoupled_engine")))
    if (ENGINE_FILES / "image_layout.py").is_file():
        image = image.add_local_file(ENGINE_FILES / "image_layout.py", f"{settings.REPLAY_ENGINE_DIR}/image_layout.py",
                                     copy=True)
# Files added at container start (no build step may follow them).
image = (image.add_local_dir(REPO / "skills" / "optimize-speculative-decoding" / "scripts", "/skill/scripts")
         .add_local_dir(HERE, settings.CODE_DIR, ignore=["__pycache__", "tests", "*.pyc"])
         .add_local_python_source("settings", "node"))
# Request files of the GPU checks (built from the trace's split, see README.md), mounted at /requests.
REQUESTS = Path(os.environ.get("DYNAMO_PEAR_REQUESTS", str(Path.home() / "pear-serve" / "dynamo" / "requests")))
if modal.is_local() and REQUESTS.is_dir():
    image = image.add_local_dir(REQUESTS, "/requests")

app = modal.App(APP)
runs = modal.Volume.from_name("pear-specdec-runs", create_if_missing=True)
ctl = modal.Dict.from_name(f"{APP}-ctl", create_if_missing=True)
VOLUMES = {
    "/weights": modal.Volume.from_name("pear-specdec-weights").with_mount_options(read_only=True),
    "/inputs": modal.Volume.from_name("pear-specdec-inputs").with_mount_options(read_only=True),
    "/runs": runs,
}
# 496 GB of pinned HiCache (62 GB x 8 ranks) plus the engine processes.
NODE = dict(image=image, gpu=GPU, cpu=64, memory=1_000_000, retries=0, single_use_containers=True,
            volumes=VOLUMES)


def cluster_run(cfg: dict):
    import node
    return node.node_main(cfg, modal.experimental.get_cluster_info(), ctl, runs)


@app.function(**NODE, cloud="aws", timeout=4 * 3600)
@modal.experimental.clustered(size=1, rdma=True)
def run_1node(cfg: dict):
    return cluster_run(cfg)


@app.function(**NODE, cloud="aws", timeout=4 * 3600)
@modal.experimental.clustered(size=2, rdma=True)
def run_2node(cfg: dict):
    return cluster_run(cfg)


@app.function(**NODE, cloud="aws", timeout=6 * 3600)
@modal.experimental.clustered(size=8, rdma=True)
def run_8node(cfg: dict):
    return cluster_run(cfg)


@app.function(**NODE, cloud="aws", timeout=6 * 3600)
@modal.experimental.clustered(size=16, rdma=True)
def run_16node(cfg: dict):
    return cluster_run(cfg)


@app.function(**NODE, cloud="aws", timeout=4 * 3600)
@modal.experimental.clustered(size=1, rdma=True)
def reference(cfg: dict):
    """The plain engines of the probability check on one 8-GPU node: AR on GPUs 0-3, the scorer on
    GPUs 4-7 (a one-node cluster like the PD node, so both land on the same kind of machine)."""
    import node
    return node.reference_main(cfg, ctl, runs)


def one_node(transport: str):
    """The function of a one-node run: a plain 8-GPU machine for Mooncake over TCP, else a one-node
    cluster (rdma=True) whose EFA devices carry P to D as across nodes."""
    return run_single if transport == "tcp" else run_1node


@app.function(**dict(NODE, memory=786_432), timeout=4 * 3600)
def run_single(cfg: dict):
    """One node without a cluster: native P/D over Mooncake's TCP transport (the memory of the
    single-engine runner's 8-GPU machines, which Modal grants without a cluster)."""
    import node
    return node.node_main(cfg, None, ctl, runs)


# ------------------------------------------------------------------------------------------- checks

@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def check_image() -> dict:
    import node
    return node.check_image()


@app.local_entrypoint()
def check():
    print(json.dumps(check_image.remote(), indent=1))


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def client_check() -> dict:
    import node
    return node.client_check()


@app.local_entrypoint()
def client():
    """CPU container: every run kind's replay client arguments through Trie's own validation."""
    out = client_check.remote()
    print(json.dumps(out, indent=1))
    if not out["passed"]:
        raise SystemExit(1)


@app.function(image=image, cpu=4, memory=16384, timeout=1800)
def connector_check() -> dict:
    import node
    return node.connector_check()


@app.local_entrypoint()
def connector():
    """CPU container: the executor's read of planner decisions against a real etcd (connector_check.py)."""
    out = connector_check.remote()
    print(out["out"])
    print("EXIT", out["rc"])


# ------------------------------------------------------------------------------------------- runs

def source() -> dict:
    """Where this run's code came from: git when the checkout is here, else SOURCE.json written by the
    copy that brought this directory to the launching host."""
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    rec = dict(commit=commit, dirty=bool(git("status", "--porcelain"))) if commit else \
        json.loads((HERE / "SOURCE.json").read_text()) if (HERE / "SOURCE.json").exists() else {}
    return dict(rec, app=APP, image=dict(base=BASE, mooncake=MOONCAKE_VERSION, mooncake_use_efa=MOONCAKE_USE_EFA,
                                         rdma_core_pabi59=RDMA_CORE_PABI59_VERSION,
                                         dynamo=DYNAMO_VERSION, planner_commit=DYNAMO_PLANNER_COMMIT,
                                         aiconfigurator_core=AIC_CORE_VERSION, etcd=ETCD_VERSION, nats=NATS_VERSION))


def new_run_id(kind: str) -> str:
    return f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def finish(cfg: dict):
    """The run's code source and, from DYNAMO_PEAR_ENGINE_ENV (a JSON object), extra environment for every
    engine of a diagnostic run (recorded in config.json); then announce the run."""
    cfg["source"] = source()
    if os.environ.get("DYNAMO_PEAR_ENGINE_ENV"):
        cfg["engine_env_extra"] = json.loads(os.environ["DYNAMO_PEAR_ENGINE_ENV"])
    announce(cfg)


def announce(cfg: dict):
    print(json.dumps(dict(run_id=cfg["run_id"], app=APP, results=f"pear-specdec-runs:{cfg['results'][len('/runs'):]}/"),
                     indent=1), flush=True)


@app.local_entrypoint()
def smoke(requests: str = "/requests/smoke.jsonl", cap: int = 2048, concurrency: int = 8, transport: str = "tcp",
          cluster: bool = False, sequential: bool = True):
    """B3: one node 1P1D through the gateway (requests: a path inside the container) and AR and the
    scorer for the probability check, on a second node or (sequential) on the same node afterwards."""
    cfg = settings.smoke_config(new_run_id("smoke"), requests, cap, concurrency, uuid.uuid4().hex, transport, sequential)
    finish(cfg)
    pd = (run_1node if cluster or transport != "tcp" else run_single).spawn(cfg)
    if sequential:
        print(json.dumps(pd.get(), indent=1, default=str)[-30000:])
        return
    ref = reference.spawn(cfg)
    try:
        pd_out = pd.get()
    except Exception as e:  # noqa: BLE001 - the reference node must not wait for a candidate that never comes
        pd_out = dict(error=repr(e))
        ctl[f"{cfg['run_id']}:candidate"] = pd_out
    out = dict(pd=pd_out, reference=ref.get())
    print(json.dumps(out, indent=1, default=str)[-30000:])


@app.local_entrypoint()
def switch(workload: str = "/runs/pear-serve/replay/workloads-20261124/explore.jsonl", robots: int = 36,
           processes: int = 3, duration: int = 4200, transport: str = "efa", moves: str = "", planner: str = "acting"):
    """B4: two nodes start 2P2D under the replay client; scripted planner decisions change roles
    (moves "delay,p,d;...", default settings.B4_MOVES), then the Dynamo planner runs until the replay ends."""
    script = [[int(x) for x in m.split(",")] for m in moves.split(";")] if moves else None
    cfg = settings.switch_config(new_run_id("switch"), workload, robots, processes, duration, uuid.uuid4().hex,
                                 transport, script, planner)
    finish(cfg)
    print(json.dumps(run_2node.remote(cfg), indent=1, default=str)[-30000:])


@app.local_entrypoint()
def replay(workload: str = "/runs/pear-serve/replay/workloads-20261124/smoke-4x3.jsonl", concurrency: int = 4,
           duration: int = 1200, transport: str = "tcp", nodes: int = 1, n_p: int = 1, planner_start: int = -1,
           planner_stop: int = -1, processes: int = 1, warmup: int = 0, sample_s: float = 0):
    """B5 (one node, 1P1D, the replay client through the gateway) and full runs (nodes > 1; with
    planner_start >= 0 the Dynamo planner runs from planner_start to planner_stop seconds of the replay).
    One node with --transport efa runs on a one-node cluster, P and D over EFA. sample_s > 0 samples
    the first decode engine's requests, queues and KV use every sample_s seconds (after the warm-up)."""
    planner = dict(start_s=planner_start, stop_s=planner_stop if planner_stop >= 0 else float("inf")) \
        if planner_start >= 0 else None
    cfg = settings.replay_config(new_run_id("replay"), workload, concurrency, duration, uuid.uuid4().hex, transport,
                                 nodes, n_p, planner, processes, warmup)
    if sample_s > 0:
        cfg["replay"].update(sample_s=sample_s, sample_skip_s=warmup)
    finish(cfg)
    fn = {1: one_node(transport), 2: run_2node, 8: run_8node, 16: run_16node}[nodes]
    print(json.dumps(fn.remote(cfg), indent=1, default=str)[-30000:])


@app.local_entrypoint()
def suite(requests: str = "/requests/smoke.jsonl", cap: int = 2048, concurrency: int = 8,
          workload: str = "/runs/pear-serve/replay/workloads-20261124/smoke-4x3.jsonl", robots: int = 4,
          duration: int = 1200):
    """B3 then B5 on one non-clustered 8-GPU machine (Mooncake over TCP)."""
    cfg = settings.suite_config(new_run_id("suite"), requests, cap, concurrency, workload, robots, duration,
                                uuid.uuid4().hex)
    finish(cfg)
    print(json.dumps(run_single.remote(cfg), indent=1, default=str)[-30000:])


SMOKE_WORKLOAD = "/runs/pear-serve/replay/workloads-20261124/smoke-4x3.jsonl"


@app.local_entrypoint()
def memcheck(workload: str = SMOKE_WORKLOAD, robots: int = 96, processes: int = 8, duration: int = 600,
             transport: str = "tcp"):
    """One node, 1P1D: more robots than the decode engine's 48 running requests, GPU memory recorded."""
    cfg = settings.memcheck_config(new_run_id("memcheck"), workload, robots, processes, duration, uuid.uuid4().hex,
                                   transport)
    finish(cfg)
    print(json.dumps(one_node(transport).remote(cfg), indent=1, default=str)[-30000:])


@app.local_entrypoint()
def b5(workload: str = "/runs/pear-serve/replay/workloads-20261124/explore.jsonl", robots: int = 60, processes: int = 5,
       duration: int = 1200, mem_workload: str = SMOKE_WORKLOAD, mem_robots: int = 96, mem_processes: int = 8,
       mem_duration: int = 600, transport: str = "tcp", planner_start: int = -1):
    """B5 on one 8-GPU machine (Mooncake over TCP; --transport efa: a one-node cluster, P and D over EFA):
    the replay client through the gateway with the decode engine's load sampled (and, with planner_start
    >= 0, the executor and from planner_start seconds the Dynamo planner), then the PD pair restarted
    for the GPU memory check (memcheck's load)."""
    cfg = settings.b5_config(new_run_id("b5"), workload, robots, processes, duration, mem_workload, mem_robots,
                             mem_processes, mem_duration, uuid.uuid4().hex, transport,
                             planner_start_s=planner_start if planner_start >= 0 else None)
    finish(cfg)
    print(json.dumps(one_node(transport).remote(cfg), indent=1, default=str)[-30000:])


def dry_run():
    cfg = settings.switch_config("dry-run", "/runs/pear-serve/replay/workloads-20261124/explore.jsonl", 36, 3, 4200, "TOKEN")
    ips = ["10.0.0.1", "10.0.0.2"]
    nics = {str(i): ",".join(f"rdmap{4 * i + j}s0" for j in range(4)) for i in range(8)}
    for w in settings.workers(2)[:2]:
        for role in ("prefill", "decode"):
            print(f"== {w['name']} {role}\n" + subprocess.list2cmdline(settings.engine_command(w, role, nics, "efa")))
    print("== smg\n" + subprocess.list2cmdline(settings.smg_command(ips, {0: "prefill", 1: "prefill", 2: "decode", 3: "decode"})))
    print("== planner\n" + json.dumps(settings.planner_config(16, "ns"), indent=1))
    print("== dynamo env\n" + json.dumps(settings.dynamo_env("10.0.0.2", "10.0.0.1", "ns"), indent=1))
    print("== engine env\n" + json.dumps(settings.engine_env("10.0.0.2", "efa"), indent=1))
    print("== config\n" + json.dumps(cfg, indent=1))


if __name__ == "__main__":
    dry_run()
