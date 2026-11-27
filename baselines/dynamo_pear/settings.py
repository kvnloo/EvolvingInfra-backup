# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Commands and configs of the Dynamo baseline (pure functions, no Modal, no I/O).

One 8-GPU node holds two TP-4 workers of upstream SGLang v0.5.23 in native P/D disaggregation:
worker `idx` lives on node idx // 2, slot idx % 2 (GPUs 4 * slot ... 4 * slot + 3); slot s shifts every
per-worker port by 1000 * s. The first `n_p` workers start as prefill (P), the rest as decode (D).
Rank 0 also runs etcd, NATS (JetStream), the SGLang Model Gateway, the Dynamo planner and the
executor that applies its decisions.

The engine settings shared with Evolving Infra are those of PROGRESS.md section 0.4: the same PEAR and
DFlash2 weights, TP 4, page 256, context 262,144, GDN state in fp32, extra_buffer tracking every 256
tokens, the 4096 MB preprocessing cache, images preprocessed on the CPU, 62 GB of CPU HiCache per TP
rank and DFlash2's engine defaults. The gateway, planner and executor settings are those of the paper's Dynamo baseline.
"""
from __future__ import annotations

import json

MODEL = "/weights/Qwen3.8-27B-PEAR"
DRAFT = "/weights/Qwen3.8-27B-DFlash2"
SERVED = "pear"  # the served model name of the Evolving Infra PEAR stack
CODE_DIR = "/opt/dynamo-pear"
RESULTS_ROOT = "/runs/pear-serve/dynamo"
# JIT kernel caches of the image's engine, kept between runs (node.py restore_kcache / save_kcache).
KCACHE = f"{RESULTS_ROOT}/kcache/sglang-v0.5.23-h100.tar"

ENGINE_PY = "python3"  # upstream SGLang in the base image's /opt/sglang venv
DYNAMO_PY = "/opt/dynamo-venv/bin/python"
DYNAMO_SRC = "/opt/dynamo-src/components/src"  # the planner at DYNAMO_PLANNER_COMMIT
SMG_BIN = "/opt/sglang/bin/smg"  # SGLang Model Gateway 0.3.2 of the base image

ETCD_PORT, ETCD_PEER_PORT = 2379, 2380
NATS_PORT, NATS_MONITOR_PORT = 4222, 8222
MANAGER_PORT = 17600
SMG_PORT, SMG_METRICS_PORT = 30900, 29000

# PROGRESS.md 0.4, in the order written there, then the host tier.
ENGINE_COMMON = [
    "--model-path", MODEL, "--trust-remote-code", "--tp-size", "4",
    "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", DRAFT,
    "--page-size", "256", "--context-length", "262144",
    "--mamba-ssm-dtype", "float32", "--mamba-radix-cache-strategy", "extra_buffer", "--mamba-track-interval", "256",
    "--mm-preprocess-cache-size-mb", "4096",
    # Images are preprocessed on the CPU. Upstream's default preprocesses them on the engine's first GPU,
    # and the memory it frees there stays cached, so that GPU's free memory falls towards zero under
    # load; with P/D both P and D preprocess every request's images (PROGRESS.md 0.4).
    "--image-processor-backend", "pil",
    # Upstream reports cached_tokens in usage only with this flag; the replay scorer's prefix hit reads it.
    "--enable-cache-report",
    # Each streamed chunk carries only the new tokens and text (without it upstream resends the whole output
    # in every chunk of /generate); it changes the stream format only, and Evolving Infra's launcher sets it.
    "--incremental-streaming-output",
]
# The CPU HiCache, 62 GB per TP rank. Prefill engines only: upstream SGLang refuses
# --disaggregation-decode-enable-radix-cache with DFLASH, so a decode engine runs without a radix cache,
# and it refuses --enable-hierarchical-cache without one ("enable-hierarchical-cache and
# disable-radix-cache are mutually exclusive").
HICACHE = ["--enable-hierarchical-cache", "--hicache-size", "62", "--hicache-write-policy", "write_through"]
# Operational settings of every engine: a long prefill or a TP rank allocating its pinned host tier
# must not trip the watchdog or the collective timeout.
ENGINE_OPS = ["--watchdog-timeout", "900", "--dist-timeout", "1800", "--enable-metrics"]

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": -1}

# The SGLang Model Gateway flags of the paper's baseline.
SMG_ARGS = [
    "--pd-disaggregation", "--policy", "round_robin", "--prefill-policy", "cache_aware",
    "--decode-policy", "round_robin", "--cache-threshold", "0.3", "--balance-abs-threshold", "64",
    "--balance-rel-threshold", "1.5", "--max-tree-size", "1073741824", "--request-timeout-secs", "3600",
    "--queue-timeout-secs", "3600", "--disable-retries", "--disable-circuit-breaker",
    "--worker-startup-timeout-secs", "3600",
]

TRIE_PY = "/opt/trie-venv/bin/python"
TRIE_DIR = "/opt/replay/benchmarks/trie"
REPLAY_DIR = "/opt/replay/benchmarks/replay"
# Trie expands each image placeholder with the engine's image_layout.py, which it loads by path from
# DECOUPLED_ENGINE_DIR (trie/engine_files.py). The baseline's image holds no Evolving Infra engine, so
# the module is copied to REPLAY_ENGINE_DIR: the images branch's version (e536a5d) that the workloads were
# converted with (PROGRESS.md R1), the one the Evolving Infra side's replay client loads.
REPLAY_ENGINE_DIR = "/opt/replay-engine"
IMAGE_LAYOUT_SHA256 = "3608b17328b39b27e50bae5bc4f5a8d48734d0e08527792c02dd7f81471aacc0"

# The replay client's options shared with Evolving Infra (PROGRESS.md 0.4, the replay client's common
# options; benchmarks/trie/docs/pear-libero-replay.md): strict replay with the model's own outputs as
# later context, PEAR's sampling with top-k -1 sent explicitly (the checkpoint's generation_config
# defaults to 20), ten random prefix tokens per episode copy, every copy k > 0 with its own image
# versions, robots started at staggered turns. The gateway takes token IDs and images only on SGLang's
# native /generate, so the baseline's entry point is Trie's sglang_generate transport (the endpoint
# stays .../v1; the client posts to /generate beside it).
TRIE_OPTIONS = dict(transport="sglang_generate", strict_replay="true", replay_output_mode="model",
                    replay_context_mode="actual_output", warm_start="stationary", trajectory_prefix_tokens="10",
                    cache_salt_mode="global", image_copy_variants="true", temperature="1.0", top_p="0.95", top_k="-1",
                    stream="true", max_retries="0", timeout="3600", prefix_block_size="256", api_key="EMPTY")
# The environment run_trie.py sets for the paper's replay (PAPER_ENV): in-flight requests get 180 s to
# cancel when the replay ends, and the published workloads were validated when they were built.
TRIE_ENV = {"TRIE_BENCHMARK_CANCEL_TIMEOUT_S": "180", "TRIE_SKIP_ROW_VALIDATION": "1"}

# Executor timeouts of the paper's baseline (dynamo_executor.py / nsc_executor.py).
DRAIN_TIMEOUT_S = 900
ENGINE_STARTUP_TIMEOUT_S = 1200
# Seconds an engine gets after SIGTERM before the bridge SIGKILLs its process group: an upstream engine
# exits in about 10 s (P with its host tier) once drained, but a process can hang in Mooncake's transfer
# engine destructor after its transfers are done.
BRIDGE_GRACE_S = 30
# B4's moves, [delay_s, prefill, decode] each after the previous one is acknowledged: from 2P2D one P of
# node 0 goes to D and back, then one D of node 1 goes to P and back (the executor moves the
# highest-index P and the lowest-index D), so both nodes' workers change role in both directions.
B4_MOVES = [[600, 1, 3], [300, 2, 2], [300, 3, 1], [300, 2, 2]]


def workers(n_nodes: int) -> list[dict]:
    return [dict(node=r, slot=s, idx=2 * r + s, name=f"w{r}{s}", base_gpu=4 * s, port=30000 + 1000 * s,
                 nccl_port=30500 + 1000 * s, bootstrap=8998 + 1000 * s)
            for r in range(n_nodes) for s in range(2)]


def initial_roles(n_workers: int, n_p: int) -> dict[int, str]:
    return {i: "prefill" if i < n_p else "decode" for i in range(n_workers)}


def worker_url(w: dict, ips: list) -> str:
    return f"http://{ips[w['node']]}:{w['port']}"


def visible_gpus(w: dict) -> str:
    """CUDA_VISIBLE_DEVICES of worker `w`'s bridge and engine: its four GPUs only. Without it every
    process of an engine that does not select a device (its HTTP server, detokenizer, ...) makes its
    CUDA context on GPU 0, in the GPUs of the node's other engine when this one runs on GPUs 4-7."""
    return ",".join(str(w["base_gpu"] + i) for i in range(4))


def local_nics(w: dict, nics: dict) -> dict:
    """The node's GPU -> RDMA device map renumbered as worker `w`'s engine sees its GPUs (visible_gpus)."""
    return {str(i): nics[str(w["base_gpu"] + i)] for i in range(4) if str(w["base_gpu"] + i) in nics}


def nic_arg(nics: dict) -> str:
    """--disaggregation-ib-device: per-GPU mapping keyed by the process-visible GPU id (upstream looks up
    its device's index, get_device().gpu_id), so a worker's map is local_nics."""
    return json.dumps({str(k): v for k, v in sorted(nics.items(), key=lambda kv: int(kv[0]))})


def transfer_args(nics: dict, transport: str) -> list[str]:
    """KV transfer of native P/D. "tcp": Mooncake's TCP transport (MC_FORCE_TCP through upstream's
    mooncake_tcp backend name). "efa" / "rdma": Mooncake's EFA or RDMA transport (MOONCAKE_PROTOCOL,
    engine_env) over the node's per-GPU device map."""
    if transport == "tcp":
        return ["--disaggregation-transfer-backend", "mooncake_tcp"]
    if transport not in ("efa", "rdma"):
        raise ValueError(f"transport {transport!r}")
    return ["--disaggregation-transfer-backend", "mooncake", "--disaggregation-ib-device", nic_arg(nics)]


def engine_command(w: dict, role: str, nics: dict, transport: str) -> list[str]:
    """The engine of worker `w` as `role`, run with CUDA_VISIBLE_DEVICES = visible_gpus(w) (the worker
    manager sets it), so its GPUs are 0-3. The bridge appends the forward-pass-metrics flags."""
    if role not in ("prefill", "decode"):
        raise ValueError(f"role {role!r}")
    return [ENGINE_PY, "-m", "sglang.launch_server", *ENGINE_COMMON, *(HICACHE if role == "prefill" else []),
            "--served-model-name", SERVED, "--base-gpu-id", "0", "--host", "0.0.0.0",
            "--port", str(w["port"]), "--nccl-port", str(w["nccl_port"]), "--disaggregation-mode", role,
            *transfer_args(local_nics(w, nics), transport), "--disaggregation-bootstrap-port", str(w["bootstrap"]),
            *ENGINE_OPS]


def plain_command(w: dict, *, speculative: bool, fp32_head: bool) -> list[str]:
    """A non-disaggregated engine on worker `w`'s GPUs for the probability check: the same settings
    without the host tier (it changes no numbers), with or without DFlash2, and the scorer's FP32
    output layer."""
    common = list(ENGINE_COMMON)
    if not speculative:
        i = common.index("--speculative-algorithm")
        del common[i:i + 4]
    cmd = [ENGINE_PY, "-m", "sglang.launch_server", *common, "--served-model-name", SERVED,
           "--base-gpu-id", str(w["base_gpu"]), "--host", "0.0.0.0", "--port", str(w["port"]),
           "--nccl-port", str(w["nccl_port"]), *ENGINE_OPS]
    return cmd + (["--enable-fp32-lm-head"] if fp32_head else [])


def engine_env(ip: str, transport: str) -> dict:
    # Mooncake binds and advertises SGLANG_HOST_IP; the default egress address is not reachable between
    # Modal containers.
    env = {"SGLANG_HOST_IP": ip, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NO_PROXY": "*", "no_proxy": "*",
           # The engine keeps idle HTTP connections 120 s (upstream: 5 s), longer than its clients keep
           # them pooled (the gateway 50 s, Evolving Infra's router 90 s), so a client never reuses a
           # connection the engine has just closed; with retries off that failed a request in B4
           # (PROGRESS.md 0.4).
           "SGLANG_TIMEOUT_KEEP_ALIVE": "120"}
    if transport in ("efa", "rdma"):
        env["MOONCAKE_PROTOCOL"] = transport
    if transport == "efa":
        # Same-node KV goes through the EFA device, not libfabric's shared-memory path (PROGRESS.md 0.4): on
        # one node that path moved KV at 0.02 GB/s (16.6 s per transfer, median) against 3.87 GB/s (56 ms)
        # without it, and kept a stopped prefill engine's first GPU (20.6 GB) held until the decode engine
        # it had sent to exited.
        env["FI_EFA_ENABLE_SHM_TRANSFER"] = "0"
    # FI_LOG_LEVEL stays unset (PROGRESS.md 0.4): libfabric then logs nothing, while at warn its EFA
    # provider writes about 680 MB of one repeated warning per engine every 10 minutes.
    # Modal's AWS nodes put the node's /opt/amazon/efa/lib first on LD_LIBRARY_PATH, so Mooncake's EFA
    # transport loads the node's libfabric with its EFA provider.
    return env


def dynamo_env(ip: str, rank0_ip: str, namespace: str) -> dict:
    """Environment of every Dynamo process (bridge, planner, executor, monitor), as in the paper's
    baseline: etcd and NATS on rank 0, discovery and event plane on this node's address."""
    # Events (the engines' forward-pass metrics the planner reads) go through NATS on rank 0. Over Dynamo's
    # default ZMQ event plane a publisher advertises the container's default address (172.20.x), not the
    # cluster address, so on two nodes neither the planner nor fpm_monitor received one metric of the
    # decode engines on node 1 (replay-20261124-234522-bc4524).
    return {"ETCD_ENDPOINTS": f"http://{rank0_ip}:{ETCD_PORT}", "NATS_SERVER": f"nats://{rank0_ip}:{NATS_PORT}",
            "DYN_EVENT_PLANE": "nats", "DYN_NAMESPACE": namespace, "DYN_SYSTEM_HOST": ip, "DYN_EVENT_PLANE_HOST": ip,
            "ETCD_LEASE_TTL": "60", "PYTHONPATH": DYNAMO_SRC, "NO_PROXY": "*", "no_proxy": "*",
            "RUST_LOG": "info", "PYTHONUNBUFFERED": "1"}


def bridge_command(w: dict, role: str, generation: int, nics: dict, transport: str, status_file: str) -> list[str]:
    ipc = f"ipc:///tmp/fpm-{w['name']}-g{generation}"
    return [DYNAMO_PY, "-u", f"{CODE_DIR}/bridge.py", "--role", role, "--port", str(w["port"]), "--ipc", ipc,
            "--model-path", MODEL, "--served-model-name", SERVED, "--status-file", status_file,
            "--grace-s", str(BRIDGE_GRACE_S), "--", *engine_command(w, role, nics, transport)]


def etcd_command(ip: str, data_dir: str) -> list[str]:
    return ["etcd", "--name", "planner", "--data-dir", data_dir,
            "--listen-client-urls", f"http://0.0.0.0:{ETCD_PORT}", "--advertise-client-urls", f"http://{ip}:{ETCD_PORT}",
            "--listen-peer-urls", f"http://127.0.0.1:{ETCD_PEER_PORT}",
            "--initial-advertise-peer-urls", f"http://127.0.0.1:{ETCD_PEER_PORT}",
            "--initial-cluster", f"planner=http://127.0.0.1:{ETCD_PEER_PORT}"]


def nats_command(store_dir: str) -> list[str]:
    return ["nats-server", "-a", "0.0.0.0", "-p", str(NATS_PORT), "-m", str(NATS_MONITOR_PORT), "-js", "-sd", store_dir]


def smg_command(ips: list, roles: dict[int, str]) -> list[str]:
    cmd = [SMG_BIN, "launch", "--host", "0.0.0.0", "--port", str(SMG_PORT), "--prometheus-host", "127.0.0.1",
           "--prometheus-port", str(SMG_METRICS_PORT), "--tokenizer-path", f"{MODEL}/tokenizer.json", *SMG_ARGS]
    ws = workers(len(ips))
    for idx in sorted(roles):
        w = ws[idx]
        cmd += (["--prefill", worker_url(w, ips), str(w["bootstrap"])] if roles[idx] == "prefill"
                else ["--decode", worker_url(w, ips)])
    return cmd


def trie_commands(workload: str, processes: int, concurrency: int, duration_s: int, outdir: str,
                  run_id: str) -> list[list[str]]:
    """The replay client against the gateway, in `processes` Trie processes as run_trie.py splits a run:
    every process replays the same workload with its own seed (seed = its index, the same on both
    systems), a 1/N share of the robots, its copies numbered apart (image_copy_stride = N,
    image_copy_offset = its index) and files trie-results-<i>.json and trie-lifecycle-<i>.jsonl (what
    score.py reads)."""
    if processes < 1 or concurrency % processes:
        raise ValueError(f"{concurrency} robots do not split evenly over {processes} processes")
    out = []
    for i in range(processes):
        args = dict(TRIE_OPTIONS, workload_path=workload, seed=str(i), endpoint=f"http://127.0.0.1:{SMG_PORT}/v1",
                    model=SERVED, tokenizer_model=MODEL, concurrency=str(concurrency // processes),
                    duration=str(duration_s), output_json=f"{outdir}/trie-results-{i}.json",
                    lifecycle_output_jsonl=f"{outdir}/trie-lifecycle-{i}.jsonl", lifecycle_run_id=run_id,
                    lifecycle_cell_id="dynamo-baseline", lifecycle_arm="on",
                    lifecycle_concurrency=str(concurrency // processes))
        if processes > 1:
            args.update(image_copy_stride=str(processes), image_copy_offset=str(i))
        out.append([TRIE_PY, "-m", "trie.cli"] + [f"{k}={v}" for k, v in args.items()])
    return out


def score_command(replay_dir: str, skip_s: float, window_s: float) -> list[str]:
    return ["python3", f"{REPLAY_DIR}/score.py", replay_dir, "--skip-s", str(skip_s), "--window-s", str(window_s)]


def conformance_command(output: str) -> list[str]:
    """The strict-replay conformance check in model mode (DFLASH takes no forced outputs) through the
    gateway's /generate, with PEAR's sampling and the verify width of DFlash2 (8); the mixed-batch probe
    compares output lengths, since the gateway drops logit_bias, and does not require the long request to
    finish last: through P/D every request waits for its own bootstrap and KV transfer, so the script's
    timing gate holds only on one engine (its --mixed-batch-lag overlap, for P/D chains)."""
    return [TRIE_PY, f"{TRIE_DIR}/scripts/sglang_strict_replay_conformance.py", "--mode", "model",
            "--transport", "generate", "--tokenizer", MODEL, "--endpoint", f"http://127.0.0.1:{SMG_PORT}/v1",
            "--model", SERVED, "--verify-width", "8", "--temperature", "1.0", "--top-p", "0.95", "--top-k", "-1",
            "--mixed-batch-check", "lengths", "--mixed-batch-lag", "overlap", "--output", output]


def planner_config(n_gpus: int, namespace: str) -> dict:
    """The paper's planner: throughput target (static queue-depth and KV-utilization thresholds), the
    whole GPU budget fixed, 4-GPU engines, one endpoint at least per role, decisions every 5 s."""
    return {"environment": "virtual", "backend": "sglang", "mode": "disagg", "optimization_target": "throughput",
            "max_gpu_budget": n_gpus, "min_gpu_budget": n_gpus, "prefill_engine_num_gpu": 4,
            "decode_engine_num_gpu": 4, "min_endpoint": 1, "load_adjustment_interval_seconds": 5,
            "model_name": SERVED, "namespace": namespace}


# ------------------------------------------------------------------------------------------- configs

def _base(run_id: str, kind: str, n_nodes: int, n_p: int, transport: str, token: str) -> dict:
    return dict(run_id=run_id, kind=kind, n_nodes=n_nodes, n_workers=2 * n_nodes, n_p=n_p, transport=transport,
                namespace=f"pear-{run_id}", sampling=SAMPLING, cold_start_deadline_s=3600,
                results=f"{RESULTS_ROOT}/{run_id}", token=token)


def smoke_config(run_id: str, requests: str, cap: int, concurrency: int, token: str, transport: str = "tcp",
                 sequential: bool = False) -> dict:
    """B3: one node, 1P1D, the request file sent through the gateway with --logprobs; AR and the scorer
    run on a second node, or on the same node after the PD pair (sequential)."""
    return dict(_base(run_id, "smoke", 1, 1, transport, token), requests=requests, cap=cap, concurrency=concurrency,
                session_field="episode", top_k_logprobs=64, sequential=sequential)


def replay_config(run_id: str, workload: str, concurrency: int, duration_s: int, token: str, transport: str = "tcp",
                  n_nodes: int = 1, n_p: int = 1, planner: dict | None = None, processes: int = 1,
                  warmup_s: float = 0) -> dict:
    """B5 and full runs: the replay client (`processes` Trie processes, trie_commands) against the
    gateway, scored over [warmup_s, duration_s); with `planner` ({"start_s", "stop_s"}) the Dynamo planner
    and the executor change roles during the replay."""
    return dict(_base(run_id, "replay", n_nodes, n_p, transport, token), planner=planner,
                replay=dict(workload=workload, processes=processes, concurrency=concurrency,
                            env={"NO_PROXY": "*", "no_proxy": "*", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                 "DECOUPLED_ENGINE_DIR": REPLAY_ENGINE_DIR, **TRIE_ENV},
                            duration_s=duration_s, warmup_s=warmup_s, grace_s=900))


def suite_config(run_id: str, requests: str, cap: int, concurrency: int, workload: str, robots: int, duration_s: int,
                 token: str, transport: str = "tcp") -> dict:
    """B3 then B5 on one machine: the smoke with the reference engines after the PD pair, then the PD
    pair again for the replay client."""
    smoke = smoke_config(run_id, requests, cap, concurrency, token, transport, sequential=True)
    replay = replay_config(run_id, workload, robots, duration_s, token, transport)
    return dict(smoke, kind="suite", replay=replay["replay"], planner=None)


def memcheck_config(run_id: str, workload: str, robots: int, processes: int, duration_s: int, token: str,
                    transport: str = "tcp") -> dict:
    """One node, 1P1D, more robots than the decode engine's upstream limit of 48 running requests, so it
    stays full while new turns prefill: GPU memory after startup and its minimum during the load. The
    workload's contexts must let 48 requests fit in the decode engine's KV pool at once (the smoke
    workload's turns hold 1-7K tokens; the explore workload's, weighted by decode time, about 62K)."""
    replay = replay_config(run_id, workload, robots, duration_s, token, transport, 1, 1, None, processes)["replay"]
    return dict(_base(run_id, "memcheck", 1, 1, transport, token), replay=replay)


def b5_config(run_id: str, workload: str, robots: int, processes: int, duration_s: int, mem_workload: str,
              mem_robots: int, mem_processes: int, mem_duration_s: int, token: str, transport: str = "tcp",
              sample_s: float = 2, sample_skip_s: float = 300, planner_start_s: float | None = None) -> dict:
    """B5 on one machine: the replay client through the gateway (cfg["replay"]) with the decode engine's
    requests, queues and KV use sampled every sample_s seconds and summarised after sample_skip_s, then the
    PD pair restarted and the GPU memory check (cfg["memcheck"], memcheck_config's load) in its own directory.
    With planner_start_s the executor runs through the replay and the Dynamo planner from planner_start_s to
    its end (one node holds only 1P1D, so the planner can start, read the engines' metrics and decide, but
    no decision moves a worker)."""
    planner = dict(start_s=planner_start_s, stop_s=float("inf")) if planner_start_s is not None else None
    replay = replay_config(run_id, workload, robots, duration_s, token, transport, 1, 1, planner, processes)
    replay["replay"].update(sample_s=sample_s, sample_skip_s=sample_skip_s)
    mem = memcheck_config(run_id, mem_workload, mem_robots, mem_processes, mem_duration_s, token, transport)["replay"]
    return dict(replay, kind="b5", memcheck=mem)


def switch_config(run_id: str, workload: str, robots: int, processes: int, duration_s: int, token: str,
                  transport: str = "efa", moves: list | None = None, planner: str = "acting") -> dict:
    """B4: two nodes start 2P2D under the replay client; scripted planner decisions (`moves`, default
    B4_MOVES) change roles, each after the previous one is acknowledged; then the Dynamo planner runs
    with the paper's config until the replay ends, acting through the executor (planner="acting") or
    only logging its decisions ("advisory")."""
    if planner not in ("acting", "advisory"):
        raise ValueError("planner is acting or advisory")
    replay = replay_config(run_id, workload, robots, duration_s, token, transport, 2, 2, None, processes)["replay"]
    return dict(_base(run_id, "switch", 2, 2, transport, token), replay=replay,
                script=[list(m) for m in (moves or B4_MOVES)], planner_mode=planner)
