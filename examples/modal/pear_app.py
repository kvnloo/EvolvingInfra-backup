# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""PEAR (Qwen3.8-27B-PEAR with the DFlash2 drafter) on Modal H100 nodes (see README.md in this directory).

  modal run examples/modal/pear_app.py::check_image_main               # CPU: image contents, name checks
  modal run examples/modal/pear_app.py::plan --file PLAN.json          # GPU: a plan on 1, 2, 4 or 8 nodes
  python3 examples/modal/pear_app.py --dry-run PLAN.json               # offline: the commands a plan runs

The image is docker/Dockerfile, built by Modal one section per layer (dockerfile_image) from
PEAR_IMAGE_CONTEXT (default: this checkout). The
checkout's Python sources (engine, router services, planner, skill scripts) are mounted at container
start under /opt/pear-dev and come first on every process's import path, so a checkout whose Rust
router and dependencies equal those of the image context runs without rebuilding the image. Results go
to the Volume PEAR_RESULTS under PEAR_RESULTS_PREFIX/<run_id>/node<rank>/.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import sys
import time
import uuid

import modal
import modal.experimental

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pear_stack  # noqa: E402

LOCAL = modal.is_local()
REPO = Path(__file__).resolve().parents[2] if LOCAL else Path(pear_stack.DEV)
CONTEXT = Path(os.environ.get("PEAR_IMAGE_CONTEXT", str(REPO))) if LOCAL else REPO
APP = os.environ.get("PEAR_APP", "pear-serve-stack")
RESULTS = os.environ.get("PEAR_RESULTS", "pear-specdec-runs")
KCACHE = os.environ.get("PEAR_KCACHE", "pear-serve-stack-kcache")
CTL = os.environ.get("PEAR_CTL", "pear-serve-stack-ctl")
WEIGHTS = os.environ.get("PEAR_WEIGHTS", "pear-specdec-weights")
INPUTS = os.environ.get("PEAR_INPUTS", "pear-specdec-inputs")
# H100 only ("!": Modal never moves the function to another GPU type), on AWS p5 nodes, whose
# RDMA devices are EFA: the engines use Mooncake's EFA transport (MOONCAKE_PROTOCOL=efa).
# PEAR_GPU overrides the GPU type (e.g. "H200:8" with PEAR_CLOUD=gcp, MOONCAKE_PROTOCOL=rdma plans).
GPU = os.environ.get("PEAR_GPU", "H100!:8")
CLOUD = os.environ.get("PEAR_CLOUD", "aws")
# Host memory: 8 TP processes x 62 GB pinned HiCache (496 GB) plus engines, router and clients.
MEMORY_MIB = 1_000_000

SECTION = re.compile(r"^# -{40,} (.+)$")


def dockerfile_image(context: Path) -> modal.Image:
    """docker/Dockerfile as one cached Modal layer per section from its "engine" section on.

    Modal caches a Dockerfile build as one layer keyed by every file its COPYs read, so a change to
    the engine's code would rebuild Mooncake, rdma-core and the router. The lines before the engine
    section become the first layer on the base image; each later section is a layer of its own
    (with the Dockerfile's ARG and SHELL lines), so a change to the engine or a service rebuilds
    only its layer and the ones after it. A context whose Dockerfile ends with a "Mooncake EFA post
    limit" section (an image context that rebuilds Mooncake's engine.so on top of an existing image)
    gets that section as one more layer."""
    lines = (context / "docker" / "Dockerfile").read_text().splitlines()
    # PEAR_MOONCAKE_USE_EFA=OFF builds Mooncake without its EFA transport: with it, Mooncake's Python
    # initialize installs TCP for every protocol but "efa", so InfiniBand / RoCE nodes need OFF.
    if efa := os.environ.get("PEAR_MOONCAKE_USE_EFA"):
        lines = [f"ARG MOONCAKE_USE_EFA={efa}" if l.startswith("ARG MOONCAKE_USE_EFA=") else l for l in lines]
    base = next(l.split("=", 1)[1] for l in lines if l.startswith("ARG BASE_IMAGE="))
    start = next(i for i, l in enumerate(lines) if l.startswith("FROM ")) + 1
    common = [l for l in lines[start:] if l.startswith(("ARG ", "SHELL "))]
    cuts = [i for i, l in enumerate(lines) if (m := SECTION.match(l)) and m.group(1) in
            ("engine", "frontend, indexer, planner", "replay client", "Mooncake EFA post limit")]
    parts = [lines[start:cuts[0]]] + [common + lines[a:b] for a, b in zip(cuts, cuts[1:] + [len(lines)])]
    image = modal.Image.from_registry(base)
    for part in parts:
        image = image.dockerfile_commands(part, context_dir=context)
    return image


runtime_image = dockerfile_image(CONTEXT)
if LOCAL and (router_binary := os.environ.get("PEAR_ROUTER_BINARY")):
    runtime_image = runtime_image.add_local_file(router_binary, "/usr/local/bin/sgl-router", copy=True)

image = (
    runtime_image
    .entrypoint([])
    .env({
        # Modal's container runtime: Mooncake busy-polls its completion queues and registers GPU memory
        # through DMA-BUF (peermem registration fails there); see docker/README.md.
        "MC_RDMA_POLLING_ONLY": "1", "WITH_NVIDIA_PEERMEM": "0",
        "SGLANG_CACHE_DIR": "/cache", "TILELANG_CACHE_DIR": "/cache/tilelang",
        "SGLANG_DG_CACHE_DIR": "/cache/deep_gemm", "TRITON_CACHE_DIR": "/cache/triton",
    })
    .add_local_python_source("stack", "node", "pear_stack", "pear_node")
    .add_local_dir(REPO, pear_stack.DEV, copy=False,
                   ignore=["**/.git", ".pytest_cache", ".pytest_cache/**", "**/.pytest_cache", "**/__pycache__", "**/*.pyc", "**/.venv", "**/node_modules",
                           "evolving_infra/router/core/target", "tech_report", "uv.lock", "docs"])
)

app = modal.App(APP)
results = modal.Volume.from_name(RESULTS, create_if_missing=True)
kcache = modal.Volume.from_name(KCACHE, create_if_missing=True)
ctl = modal.Dict.from_name(CTL, create_if_missing=True)
VOLUMES = {
    "/weights": modal.Volume.from_name(WEIGHTS).with_mount_options(read_only=True),
    "/inputs": modal.Volume.from_name(INPUTS).with_mount_options(read_only=True),
    pear_stack.RESULTS_MOUNT: results,
    "/kcache": kcache,
}
NODE = dict(image=image, gpu=GPU, cloud=CLOUD, cpu=64, memory=MEMORY_MIB, retries=0, single_use_containers=True,
            volumes=VOLUMES, timeout=6 * 3600)


def cluster_run(plan: dict) -> dict | None:
    import pear_node
    return pear_node.node_main(plan, modal.experimental.get_cluster_info(), ctl, results, kcache)


@app.function(**NODE)
@modal.experimental.clustered(size=1, rdma=True)
def run_n1(plan: dict):
    return cluster_run(plan)


@app.function(**NODE)
@modal.experimental.clustered(size=2, rdma=True)
def run_n2(plan: dict):
    return cluster_run(plan)


@app.function(**NODE)
@modal.experimental.clustered(size=4, rdma=True)
def run_n4(plan: dict):
    return cluster_run(plan)


@app.function(**NODE)
@modal.experimental.clustered(size=8, rdma=True)
def run_n8(plan: dict):
    return cluster_run(plan)


RUNNERS = {1: run_n1, 2: run_n2, 4: run_n4, 8: run_n8}


@app.function(image=image, cpu=1, memory=2048, timeout=24 * 3600, retries=0,
              volumes={pear_stack.RESULTS_MOUNT: results})
def run_after_native(plan: dict, predecessor: str):
    """Release the native allocation before requesting the eight EvolvingInfra nodes."""
    directory = Path(pear_stack.RESULTS_MOUNT) / "pear-serve/paired-8node-planners" / plan["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(run_id=plan["run_id"], native_call=predecessor, state="waiting_for_native")

    def publish():
        (directory / "queue.json").write_text(json.dumps(record, indent=2))
        results.commit()

    publish()
    native = modal.FunctionCall.from_id(predecessor)
    while True:
        roots = native.get_call_graph()
        if roots and all(root.status.name != "PENDING" for root in roots):
            record["native_status"] = [root.status.name for root in roots]
            break
        time.sleep(30)
    call = run_n8.spawn(plan)
    record.update(state="evolving_submitted", call_id=call.object_id)
    publish()
    try:
        result = call.get()
    except Exception as exc:
        record.update(state="evolving_failed", error=repr(exc))
        publish()
        raise
    record["state"] = "evolving_returned"
    publish()
    return result


class OneNode:
    """The cluster info of a single machine outside a cluster."""
    rank, container_ipv4_ips = 0, []


# One machine outside a cluster (no RDMA devices): single-node plans with Mooncake over TCP.
# PEAR_SINGLE_CLOUD pins the machine's cloud (unset: any cloud).
SINGLE = dict(NODE, gpu=GPU)
SINGLE.pop("cloud")
if os.environ.get("PEAR_SINGLE_CLOUD"):
    SINGLE["cloud"] = os.environ["PEAR_SINGLE_CLOUD"]


@app.function(**SINGLE)
def run_single(plan: dict):
    import pear_node
    return pear_node.node_main(plan, OneNode(), ctl, results, kcache)


def cluster_bench(plan: dict) -> dict:
    import pear_node
    return pear_node.transfer_bench(plan, modal.experimental.get_cluster_info(), ctl)


@app.function(**dict(NODE, timeout=3600))
@modal.experimental.clustered(size=1, rdma=True)
def bench_n1(plan: dict):
    return cluster_bench(plan)


@app.function(**dict(NODE, timeout=3600))
@modal.experimental.clustered(size=2, rdma=True)
def bench_n2(plan: dict):
    return cluster_bench(plan)


@app.local_entrypoint()
def bench(nodes: int = 1, protocols: str = "efa", block_kib: int = 256, iters: int = 20):
    """GPU-to-GPU READ bandwidth of the KV transport (transfer_bench.py) on one node or between two."""
    p = dict(run_id=f"bench-n{nodes}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}",
             protocols=protocols.split(","), reader_args=["--block-kib", str(block_kib), "--iters", str(iters)])
    print(json.dumps(dict(run_id=p["run_id"], app=APP, nodes=nodes, cloud=CLOUD), indent=1), flush=True)
    result = {1: bench_n1, 2: bench_n2}[nodes].remote(p)
    print(json.dumps(result, indent=1, default=str)[-30000:])


def source() -> dict:
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                dirty=bool(git("status", "--porcelain")), engine_tree=git("rev-parse", "HEAD:evolving_infra/engine"),
                image_context=str(CONTEXT), app=APP, cloud=CLOUD, results=f"{RESULTS}:{pear_stack.RESULTS_PREFIX}")


@app.local_entrypoint()
def plan(file: str, run_id: str = ""):
    """Run the plan in FILE (JSON, see pear_node.py) on as many nodes as it names."""
    p = json.loads(Path(file).read_text())
    p["run_id"] = run_id or f"{p.get('name', 'plan')}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    p["source"] = p.get("source") or source()
    pear_stack.check_plan(p)
    print(json.dumps(dict(run_id=p["run_id"], app=APP, nodes=p["n_nodes"],
                          results=f"{RESULTS}:{pear_stack.RESULTS_PREFIX}/{p['run_id']}/"), indent=1), flush=True)
    single = p["n_nodes"] == 1 and p.get("protocol") == "tcp"  # no RDMA needed: any H100 machine
    result = (run_single if single else RUNNERS[p["n_nodes"]]).remote(p)
    print(json.dumps(result, indent=1, default=str)[-30000:])


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes={"/weights": VOLUMES["/weights"],
                                                                       "/inputs": VOLUMES["/inputs"]})
def check_image() -> dict:
    import pear_node
    return pear_node.check_image()


@app.local_entrypoint()
def check_image_main():
    print(json.dumps(check_image.remote(), indent=1))


@app.function(image=image, cpu=8, memory=32768, timeout=3600)
def cpu_shell(cmd: str) -> dict:
    """A command in the image on CPU, from the checkout (/opt/pear-dev), the engine on the import path."""
    import subprocess
    env = dict(os.environ, PYTHONPATH=f"{pear_stack.ENGINE_PATH}:{pear_stack.DEV}")
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, cwd=pear_stack.DEV, env=env,
                       timeout=3500)
    return dict(rc=p.returncode, out=(p.stdout + p.stderr)[-20000:])


@app.local_entrypoint()
def shell(cmd: str):
    """e.g. --cmd 'python3 -m pytest -q tests/engine' (engine unit tests that need torch)."""
    r = cpu_shell.remote(cmd)
    print(r["out"])
    print("EXIT", r["rc"])


if __name__ == "__main__" and "--dry-run" in sys.argv:
    p = json.loads(Path(sys.argv[sys.argv.index("--dry-run") + 1]).read_text())
    p.setdefault("run_id", "dry-run")
    pear_stack.check_plan(p)
    print(pear_stack.describe(p))
