# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Commands and configs of the PEAR stack on Modal H100 nodes (pure functions, no Modal, no I/O).

PEAR is Qwen3.8-27B-PEAR (Qwen3.5 hybrid: 48 GDN layers and 16 full-attention layers, images) with
the DFlash2 drafter. One 8-GPU node holds two TP-4 workers; worker `w<node><slot>` lives on that node
and slot s shifts every per-worker port by 1000 * s, as in stack.py.

A plan (JSON) names the nodes, the transport and a list of phases. A phase starts its workers (each
a plain engine, an "ar" engine (the same engine without speculative decoding: the base of the
lossless check), a scorer or a symmetric P/D worker), optionally the KV indexer, a frontend and the
router, runs its steps in order and stops everything again:

  {"name": "s3", "n_nodes": 1, "protocol": "efa",
   "phases": [{"name": "pd", "router": true,
               "workers": [{"node": 0, "slot": 0, "kind": "symmetric", "role": "prefill"},
                           {"node": 0, "slot": 1, "kind": "symmetric", "role": "decode"}],
               "steps": [{"type": "client", "name": "gen", "target": "router", "requests": "...",
                          "concurrency": 8, "args": ["--logprobs", "64"]}]}]}

Step types: client (fixed_batch_client.py against a worker or the router; "background": true
starts it and goes on), replay (the robot replay through the prepared path, run_trie.py in
"processes" processes: "workload", "robots", "duration"), wait (for background clients), roles (a
compare-and-set role change through the router's role API, {"set": {"w00": "decode"}}, followed to
the end of its drains), shell (a command on rank 0), http (a request to the router or a worker),
sleep. Paths in a step may use {run} (this run's directory) and {skill} (the skill scripts). A phase
with "controller" (PlannerArgs fields) also starts the planner's trace server on every node and its
controller on rank 0; "frontend": true starts the frontend (a replay step needs it); "deadline_s"
bounds its steps; "gpu_monitor": true samples GPU memory and utilization; "stall_dump_s": N dumps
every worker process's threads once no worker made a step for N seconds while the router holds
requests (stall-dumps/; the Python stacks go to the worker logs). A worker's "env" adds engine
environment variables. A phase's "router_extra" adds router flags and "router_drop" leaves out
flags of ROUTER_ARGS that take no value (such as "--symmetric-pd-decode-host-return"). A phase may
override the plan's
"late_decode_candidates" (the router's --pd-late-decode-candidates: all, or a count),
"protocol" ("auto": EFA when the plan's bench read across nodes over EFA, else TCP), "peer_kv",
"gdn_cache", "engine_env", "engine_code", "mem_fraction_static" (symmetric workers' static
memory share; unset, MEM_FRACTION_STATIC; null, the engine resolves it) and "fi_log_level" (libfabric's FI_LOG_LEVEL for an EFA
diagnosis run; unset, libfabric logs nothing).
"""
from __future__ import annotations

import json
import shlex

DEV = "/opt/pear-dev"  # the checkout's sources, mounted at container start
ENGINE_PATH = f"{DEV}/evolving_infra/engine"
SKILL = f"{DEV}/skills/optimize-speculative-decoding/scripts"
RESULTS_MOUNT = "/runs"  # the volume pear-specdec-runs (the replay workloads name their images under it)
RESULTS_PREFIX = "/pear-serve/stack"
MODEL = "/weights/Qwen3.8-27B-PEAR"
DRAFT = "/weights/Qwen3.8-27B-PEAR-DFlash2"
SERVED = "pear"
TRACE = "/inputs/pear-libero-20261121"
SERVICE_PY = "/opt/indexer-venv/bin/python"
ROUTER_BIN = "/usr/local/bin/sgl-router"
ROUTER_PORT = 30900
ROUTER_URL = f"http://127.0.0.1:{ROUTER_PORT}"
CONFIG_ID = "pear"
INDEXER_ID_BASE = 20001
FRONTEND_PORT = 28100
PAGE = 256
TRIE_PY = "/opt/trie-venv/bin/python"
REPLAY_DIR = f"{DEV}/benchmarks/replay"
TRIE_SRC = f"{DEV}/benchmarks/trie/src"
WORKLOADS = f"{RESULTS_MOUNT}/pear-serve/replay/workloads-20261124"  # converted by benchmarks/trie (R1)

# The checkpoint's image layout (config.json image_token_id; processor_config.json image_processor),
# as the engine's image_layout.py freezes it; the frontend prepares image requests with it.
IMAGE_CONFIG = dict(layout_type="qwen3_5", image_token_id=248056, patch_size=16, merge_size=2,
                    temporal_patch_size=2, min_pixels=65536, max_pixels=16777216,
                    image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])

# Section 0.4 of the PEAR plan: the settings both compared systems share.
BASE_ARGS = [
    "--model-path", MODEL, "--trust-remote-code", "--tp-size", "4",
    "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", DRAFT,
    "--page-size", str(PAGE), "--context-length", "262144", "--mamba-ssm-dtype", "float32",
    "--mamba-radix-cache-strategy", "extra_buffer", "--mamba-track-interval", "256",
    "--mm-preprocess-cache-size-mb", "4096",
    # Images are preprocessed on the CPU: the default backend preprocesses them on the engine's first
    # GPU in the tokenizer process, whose freed memory stays cached there until that GPU is full.
    "--image-processor-backend", "pil",
    # usage.prompt_tokens_details.cached_tokens, which the replay scorer reads (reporting only)
    "--enable-cache-report",
]
SPEC_ARGS = ("--speculative-algorithm", "--speculative-draft-model-path")
# Symmetric workers' static memory share. With the final switches the engine resolves 0.757, and under
# 48 sessions (prefill and decode in one engine, or 1P1D over EFA) each engine's first GPU then peaks at
# 79,357 of 81,559 MiB (2,202 MiB free; the other GPUs 4,083-5,097 MiB): the peak moves with the share
# at the full 81,559 MiB per unit (76,449 MiB at 0.72). 0.73 keeps about 4,400 MiB free on every GPU,
# for a KV pool of about 1.55 million tokens instead of 1.66 million (m2-mem-stress-20261125-000024-ff6f).
MEM_FRACTION_STATIC = 0.73
# The final PEAR switches (PEAR plan sections 4 and 5). Of the target model, for every engine: the fused
# QK norm, RoPE and gate view.
PEAR_TARGET_SWITCHES = {"SGLANG_PEAR_QK_NORM_ROPE_GATE_VIEW": "1"}
# Of speculative decoding, only for engines that speculate (an engine without it must not set them: its
# GDN backend then builds the tree verify without a tree size and fails at startup): the DFlash2 tree
# verify with kernel B, the keyed sampler, the batch-wide verify budget, the calibrated scoring table,
# bf16 verify logits, FlashAttention-3 scheduling metadata computed once per step and the draft
# vocabulary subset of 98,304 tokens.
PEAR_SPEC_SWITCHES = {
    "SGLANG_PEAR_TREE": "ddtree", "SGLANG_PEAR_TREE_GDN": "b", "SGLANG_PEAR_KEYED_SAMPLER": "1",
    "SGLANG_PEAR_VERIFY_BUDGET": "10:x16;64:x8", "SGLANG_PEAR_TREE_CALIB": "1",
    "SGLANG_PEAR_VERIFY_LOGITS_BF16": "1", "SGLANG_PEAR_FA3_SCHED_ONCE": "1",
    "SGLANG_PEAR_DRAFT_VOCAB_SIZE": "98304",
}
PEAR_SWITCHES = {**PEAR_TARGET_SWITCHES, **PEAR_SPEC_SWITCHES}
# Section 0.4, both systems: the engine's HTTP server (uvicorn) closes a keep-alive connection after
# this many idle seconds (default 5). Longer than the idle time of every client that pools connections
# to the engines (the router's load polls and server_info queries: reqwest's 90 s; the Dynamo gateway's
# pool: 50 s), so a client never sends on a connection the engine has just closed.
HTTP_KEEP_ALIVE = {"SGLANG_TIMEOUT_KEEP_ALIVE": "120"}
HICACHE_GB_PER_RANK = 62  # 4 TP processes x 2 workers x 62 GB = 496 GB of host KV per node

# The PEAR GDN cache rules (section 3 of the plan; docs/configuration.md), sized for the 16-node run
# (288 robots on 32 engines, 24P8D). A robot's context sits on its P and on its D: 2 x 288 / 32 = 18
# texts per engine on the GPU. A D keeps every robot it decoded on its host tier for D->P returns and
# pulls: 288 / 8 = 36 texts. A text is as long as the development set's mean prompt per turn, 41,183
# tokens (31 episodes, 559 turns), so it holds 41,183 // 8,192 + 1 = 6 states.
GDN_CACHE_ENV = {
    "SGLANG_PEAR_GDN_CACHE": "1",
    "SGLANG_PEAR_GDN_POOL_CACHED_TEXTS": "18", "SGLANG_PEAR_GDN_POOL_AVG_TEXT_LEN": "41183",
    "SGLANG_PEAR_GDN_HOST_CACHED_TEXTS": "36", "SGLANG_PEAR_GDN_HOST_AVG_TEXT_LEN": "41183",
}

# The original PEAR experiment used GPU-only imports and disabled session
# retention. A phase with kv_session_retention enables import write-through
# and versioned branch references on its router and symmetric workers.
ROUTER_ARGS = [
    "--policy", "symmetric_pd", "--symmetric-pd-force-split",
    "--symmetric-pd-p-select", "cost-function", "--symmetric-pd-d-select", "round-robin",
    "--symmetric-pd-import-cache-policy", "gpu-only",
    "--symmetric-pd-load-poll-ms", "100", "--symmetric-pd-pull-hint", "--kv-indexer-timeout-ms", "200",
    "--request-timeout-secs", "3600", "--stale-request-timeout-secs", "3600", "--cb-threshold", "4294967295",
    "--copy-price", "4.6",
    "--prefill-poll-ms", "100",
    "--prefill-wait", "tokens", "--global-queue=false",
    "--kv-pull-hint-min-tokens", "256", "--kv-pull-hint-min-incremental-tokens", "512",
    "--symmetric-pd-unknown-expire-secs", "60", "--symmetric-pd-pull-from-any-holder",
    "--pd-native-decode-state", "--pd-late-decode", "choose", "--pd-late-decode-rule", "fit_req",
    "--pd-late-decode-candidates", "all", "--pd-late-decode-local", "off", "--pd-late-decode-fit-native",
    "--pd-late-decode-fit-state-max-age-ms", "1000",
    "--symmetric-pd-no-kv-session-retention", "--symmetric-pd-decode-host-return",
]


def worker(node: int, slot: int, **extra) -> dict:
    return dict(extra, node=node, slot=slot, name=f"w{node}{slot}", base_gpu=4 * slot,
                port=30000 + 1000 * slot, bootstrap=8998 + 1000 * slot, kv_events=5557 + 1000 * slot,
                peer_kv=18100 + 1000 * slot, late_d=21776 + 1000 * slot, idx=2 * node + slot)


PHASE_OVERRIDES = ("protocol", "peer_kv", "engine_env", "engine_code", "gdn_cache", "mem_fraction_static",
                   "fi_log_level", "kv_session_retention")


def phase_plan(plan: dict, phase: dict) -> dict:
    """The plan settings a phase's workers start with: a phase may override the transport, the peer
    KV servicer, the engine environment and the engine code."""
    return {**plan, **{k: phase[k] for k in PHASE_OVERRIDES if k in phase}}


def phase_workers(phase: dict) -> list[dict]:
    return [worker(w["node"], w["slot"], **{k: v for k, v in w.items() if k not in ("node", "slot")})
            for w in phase["workers"]]


def worker_url(w: dict, ips: list) -> str:
    return f"http://{ips[w['node']]}:{w['port']}"


def visible_gpus(w: dict) -> str:
    """A worker's CUDA_VISIBLE_DEVICES: the four GPUs of its slot. An engine process that does not
    choose a GPU (the HTTP server, the detokenizer) uses device 0, which is then the worker's first GPU
    and not GPU 0 of the node, where the other worker runs."""
    return ",".join(str(g) for g in range(w["base_gpu"], w["base_gpu"] + 4))


def ib_devices(nics: dict, base_gpu: int) -> str:
    """--disaggregation-ib-device as a JSON map from the engine's own GPU index (0-3, the only GPUs it
    sees) to the RDMA devices of the node GPU behind it (`nics`, by node GPU index; several devices per
    GPU on EFA)."""
    return json.dumps({str(i): nics[str(base_gpu + i)] for i in range(4)}, separators=(",", ":"))


def engine_command(w: dict, plan: dict, nics: dict, trace_dir: str) -> list[str]:
    kind = w.get("kind", "plain")
    args = list(BASE_ARGS)
    if kind in ("ar", "scorer"):  # the same engine without speculation (section 0.4's lossless base)
        for flag in SPEC_ARGS:
            i = args.index(flag)
            del args[i:i + 2]
    if kind == "scorer":  # token_forcing.py's scorer: no speculation, FP32 output layer
        args.append("--enable-fp32-lm-head")
    cmd = ["python3", "-m", "decoupled_engine.launch_server", *args,
           "--served-model-name", SERVED, "--base-gpu-id", "0",  # of the slot's GPUs (CUDA_VISIBLE_DEVICES)
           "--host", "0.0.0.0", "--port", str(w["port"]),
           "--nccl-port", str(w["port"] + 500), "--engine-info-bootstrap-port", str(w["port"] + 600),
           "--watchdog-timeout", "900", "--enable-metrics", "--sched-trace-dir", trace_dir]
    if kind == "symmetric":
        # TCP (a machine without RDMA devices): no device lists; Mooncake installs its TCP transport.
        tcp = plan.get("protocol", "efa") == "tcp"
        devices = None if tcp else ib_devices(nics, w["base_gpu"])
        events = {"publisher": "zmq", "endpoint": f"tcp://*:{w['kv_events']}",
                  "replay_endpoint": f"tcp://*:{w['kv_events'] + 1}"}
        peer_trace = trace_dir.replace(f"/{TRACE_SUBDIR}/", "/peer-trace/")  # per-pull and per-lookup records
        # peer_reader_slot: the peer KV reader (host-to-host reads into this worker's host pool) uses
        # the RDMA devices of that slot's GPUs on the node, through a dedicated Mooncake engine. On AWS
        # EFA nodes a device that writes host memory delays the host-memory reads of the GPU on its PCIe
        # switch, which slows that GPU's kernels launched outside CUDA graphs.
        reader_slot = w.get("peer_reader_slot")
        reader_devices = devices if tcp or reader_slot is None else ib_devices(nics, 4 * reader_slot)
        peer_backend = {"backend_name": "peer_kv",
                        "module_path": "decoupled_engine.srt.mem_cache.storage.peer_kv.peer_kv_backend",
                        "class_name": "PeerKVBackend", "interface_v1": 1, "ib_device": reader_devices,
                        "trace_dir": peer_trace + "/reader"}
        cmd += [
            "--incremental-streaming-output",  # the prepared path's streams carry each chunk's new tokens
            "--enable-hierarchical-cache", "--hicache-size", str(HICACHE_GB_PER_RANK),
            "--hicache-write-policy", "write_through", "--dist-timeout", "1800",
            "--disaggregation-mode", "symmetric", "--disaggregation-transfer-backend", "mooncake",
            *([] if tcp else ["--disaggregation-ib-device", devices]),
            "--disaggregation-bootstrap-port", str(w["bootstrap"]),
            "--kv-events-config", json.dumps(events),
        ]
        if plan.get("kv_session_retention", False):
            cmd.append("--enable-kv-session-retention")
        if plan.get("peer_kv", True):  # the peer KV servicer and its pulls (HiCache storage backend)
            cmd += [
                "--enable-peer-kv-servicer", "--peer-kv-servicer-port", str(w["peer_kv"]),
                "--peer-kv-servicer-trace-dir", peer_trace + "/owner",
                *([] if tcp else ["--mooncake-ib-device", devices]),
                "--hicache-storage-backend", "dynamic",
                "--hicache-storage-backend-extra-config", json.dumps(peer_backend),
            ]
        cmd += [
            "--enable-prefill-work-snapshot",
            "--disaggregation-late-d", "choose", "--disaggregation-late-d-control-port", str(w["late_d"]),
            "--disaggregation-late-d-lead-mode", "need", "--disaggregation-late-d-allocation-trigger", "first_chunk",
        ]
    fraction = plan.get("mem_fraction_static", MEM_FRACTION_STATIC)
    if fraction is not None and kind == "symmetric":
        # The static share of GPU memory (weights, KV and state pools); the rest holds CUDA graphs,
        # NCCL and activations. A run that returns log-probabilities needs a larger rest (0.72);
        # null lets the engine resolve it.
        cmd += ["--mem-fraction-static", str(fraction)]
    return cmd + [str(a) for a in w.get("extra", [])]


def engine_env(w: dict, plan: dict, ip: str) -> dict:
    """SGLANG_HOST_IP: Mooncake and the ZMQ KV index advertise it (the default egress address is
    not reachable between Modal containers). MOONCAKE_PROTOCOL: efa on AWS EFA nodes, rdma on
    InfiniBand / RoCE. CUDA_VISIBLE_DEVICES: the worker's four GPUs (visible_gpus); set at launch
    only, since a symmetric role change keeps the engine running."""
    code = w.get("engine_code", plan.get("engine_code", "dev"))  # dev: the checkout; base: the image's
    env = {"SGLANG_HOST_IP": ip, "MOONCAKE_PROTOCOL": plan.get("protocol", "efa"),
           "PYTHONPATH": ENGINE_PATH if code == "dev" else "", "CUDA_VISIBLE_DEVICES": visible_gpus(w)}
    env.update(HTTP_KEEP_ALIVE)
    env.update(PEAR_TARGET_SWITCHES)
    if w.get("kind", "plain") not in ("ar", "scorer"):  # the engines that speculate
        env.update(PEAR_SPEC_SWITCHES)
    if plan.get("protocol") == "tcp":
        env["MC_FORCE_TCP"] = "1"  # the engine's Mooncake wrapper then passes no RDMA device
    if plan.get("protocol", "efa") == "efa":
        # libfabric's EFA provider sends between processes of one node through its shared-memory
        # path by default: a median 16.6 s per KV transfer (0.02 GB/s) in the Dynamo baseline's
        # one-node runs, against 56 ms (3.87 GB/s) without it.
        env["FI_EFA_ENABLE_SHM_TRANSFER"] = "0"
    if plan.get("protocol") != "tcp" and plan.get("fi_log_level"):
        # EFA diagnosis runs only. Unset, libfabric logs nothing (src/log.c sets no level); "warn" also
        # prints a warning for every transfer address that libfabric's CUDA code looks up on a thread
        # without a CUDA context (millions of lines in a 10-minute replay). A name libfabric does not
        # know, such as "error", counts as "warn".
        env["FI_LOG_LEVEL"] = plan["fi_log_level"]
    if plan.get("gdn_cache", True):
        env.update(GDN_CACHE_ENV)
    if w.get("kind") == "symmetric":
        env.update({
            # A D declares a P lost after 6 failed bootstrap heartbeats 5 s apart (a worker exit can
            # freeze a Modal node for ~16 s).
            "SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL": "5", "SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE": "6",
            "SGLANG_DECODE_SELECTION_METRICS": "1",
            # SIGUSR2 writes the scheduler threads' stacks to the worker log (a phase's stall dumps).
            "SGLANG_FAULTHANDLER_SIGUSR2": "1",
        })
    env.update({k: str(v) for k, v in plan.get("engine_env", {}).items()})
    env.update({k: str(v) for k, v in w.get("env", {}).items()})
    return env


def indexer_config(ws: list, ips: list) -> dict:
    """The Dynamo KV indexer over every symmetric worker's KV events (plain token pages)."""
    return dict(workers=[dict(instance_id=INDEXER_ID_BASE + w["idx"],
                              events_endpoint=f"tcp://{ips[w['node']]}:{w['kv_events']}",
                              replay_endpoint=f"tcp://{ips[w['node']]}:{w['kv_events'] + 1}",
                              bridge_pub_port=26100 + 2 * w["idx"], bridge_replay_port=26100 + 2 * w["idx"] + 1)
                         for w in ws],
                model_name=SERVED, block_size=PAGE, eagle=False, indexer_port=8090, query_port=8091, threads=4)


def indexer_command(config: str, output: str) -> list[str]:
    return [SERVICE_PY, "-m", "evolving_infra.router.indexer", "--config", config, "--output", output]


def frontend_nodes(phase: dict, n_nodes: int) -> list[int]:
    """The node of each frontend (T) of a phase. Default: one T on node 0. With "frontends": N, T i runs on
    node i mod n_nodes, as examples/modal/stack.py lays them out (one T per replay process; run_trie.py's
    process i uses T i mod N)."""
    n = int(phase.get("frontends") or 0)
    return [0] if n <= 0 else [i % n_nodes for i in range(n)]


def frontend_url(ips: list, i: int, node: int) -> str:
    return f"http://{ips[node]}:{FRONTEND_PORT + i}"


def frontend_config(ws: list, ips: list, i: int = 0, node: int = 0, p_image_dedup: bool = False) -> dict:
    # p_image_dedup: prefill uploads carry only images not yet sent to that worker (frontend README).
    return dict(node_id=f"t{i}", p_image_dedup=p_image_dedup, config_id=CONFIG_ID, model_path=MODEL,
                tokenize_endpoint=worker_url(ws[0], ips) + "/tokenize",
                targets={worker_url(w, ips) + "/generate": CONFIG_ID for w in ws},
                page_size=PAGE, context_length=262144, hash_mode="dynamo", is_eagle=False, cache_salt=None,
                callback_targets=[f"http://{ips[0]}:{ROUTER_PORT}/symmetric_pd/events"],
                callback_timeout_seconds=5, callback_outbox_max_plans=4096,
                # Workers fetch a request's uploaded frames from here when a D prefills locally.
                public_url=frontend_url(ips, i, node), image_config=IMAGE_CONFIG,
                max_body_bytes=256 * 2**20, max_response_bytes=64 * 2**20, max_staging_bytes=16 * 2**30,
                ttl_seconds=3600, request_timeout_seconds=7200)


def frontend_command(path: str, i: int = 0) -> list[str]:
    return [SERVICE_PY, "-m", "evolving_infra.router.frontend", "--config", path,
            "--host", "0.0.0.0", "--port", str(FRONTEND_PORT + i)]


def prepared_config(ips: list) -> dict:
    return dict(callback_url=f"http://{ips[0]}:{ROUTER_PORT}/symmetric_pd/events", max_inflight=4096,
                contracts={CONFIG_ID: dict(page_size=PAGE, is_eagle=False, model_path=MODEL, cache_namespace=None,
                                           image_config=IMAGE_CONFIG)})


def replay_env(ips: list, retention_enabled: bool = False, frontend_nodes: list | None = None) -> dict:
    """EVOLVING_INFRA_REPLAY for benchmarks/replay/run_trie.py: the prepared path through the phase's
    frontend(s) (``frontend_nodes``: the node of each T, default one T on node 0) and router; the symmetric
    engines stream each chunk's new tokens only (--incremental-streaming-output) and end agent branches
    when retention is enabled."""
    urls = [frontend_url(ips, i, n) for i, n in enumerate(frontend_nodes or [0])]
    return dict(router_url=ROUTER_URL, tokenizer_urls=urls, config_id=CONFIG_ID,
                model_name=SERVED, model_path=MODEL, incremental_streaming_output=True, cache_salt=None,
                timeout_s=3600, retention_enabled=retention_enabled)


# The PEAR robot replay (benchmarks/trie/docs/pear-libero-replay.md) beside run_trie.py's paper preset:
# PEAR's sampling, one image version per episode copy.
REPLAY_ARGS = dict(temperature=1.0, top_p=0.95, top_k=20, image_copy_variants="true")


def trie_command(step: dict, outdir: str, i: int, n_gpus: int) -> list[str]:
    """Process i of a replay step: robots / processes robots replaying step["workload"] for
    step["duration"] seconds, seed i (run_trie numbers the processes' episode copies apart)."""
    n = int(step.get("processes", 1))
    args = dict(workload_path=step["workload"], endpoint=f"{ROUTER_URL}/v1", model=SERVED, tokenizer_model=MODEL,
                prefix_block_size=PAGE, num_gpus=n_gpus, concurrency=step["robots"], duration=step["duration"],
                output_dir=outdir, processes=n, process=i, seed=i, **REPLAY_ARGS, **step.get("args", {}))
    return [TRIE_PY, f"{REPLAY_DIR}/run_trie.py"] + [f"{k}={v}" for k, v in args.items()]


def router_flags_without_value() -> set[str]:
    """The flags of ROUTER_ARGS that take no value: a phase's router_drop may leave these out."""
    return {a for i, a in enumerate(ROUTER_ARGS)
            if a.startswith("--") and "=" not in a and (i + 1 == len(ROUTER_ARGS) or ROUTER_ARGS[i + 1].startswith("--"))}


def check_router_drop(drop) -> None:
    bad = set(drop) - router_flags_without_value()
    assert not bad, f"router_drop may leave out only flags of ROUTER_ARGS without a value, not {sorted(bad)}"


def router_command(phase: dict, ws: list, ips: list, rundir: str, query_url: str | None) -> list[str]:
    drop = set(phase.get("router_drop", []))
    check_router_drop(drop)
    cmd = [ROUTER_BIN, "--host", "0.0.0.0", "--port", str(ROUTER_PORT), "--model-id", SERVED,
           "--tokenizer-path", f"{MODEL}/tokenizer.json", *(a for a in ROUTER_ARGS if a not in drop),
           "--placement-trace", f"{rundir}/router-placement.jsonl"]
    if phase.get("kv_session_retention", False):
        if "--symmetric-pd-no-kv-session-retention" in cmd:
            cmd.remove("--symmetric-pd-no-kv-session-retention")
        cmd.append("--symmetric-pd-kv-session-retention")
        cmd[cmd.index("--symmetric-pd-import-cache-policy") + 1] = "retain"
    if phase.get("late_decode_candidates") is not None:
        # Late D choose: decode candidates per request (ROUTER_ARGS: all).
        cmd[cmd.index("--pd-late-decode-candidates") + 1] = str(phase["late_decode_candidates"])
    for flag, value in phase.get("router_values", {}).items():
        # A phase's router_values sets the value of a valued flag of ROUTER_ARGS.
        cmd[cmd.index(flag) + 1] = str(value)
    if query_url:
        cmd += ["--kv-indexer-url", query_url]
    if phase.get("role_control") or phase.get("controller"):
        cmd += ["--symmetric-pd-external-role-control", "--symmetric-pd-role-drain-timeout-secs",
                str(phase.get("role_drain_timeout_s", 5))]
    for w in ws:
        weights = "1,0" if w.get("role") == "prefill" else "0,1"
        cmd += ["--symmetric-pd-worker", f"{worker_url(w, ips)},{w['bootstrap']},{weights}"]
    worker_map = [dict(id=INDEXER_ID_BASE + w["idx"], url=worker_url(w, ips), servicer=f"{ips[w['node']]}:{w['peer_kv']}")
                  for w in ws]
    return cmd + ["--kv-worker-map", json.dumps(worker_map)] + [str(a) for a in phase.get("router_extra", [])]


TRACE_PORT = 18500  # planner serve-traces, one per node
TRACE_SUBDIR = "sched-trace"


def trace_root(phase_dir: str) -> str:
    """Every worker of a phase writes its scheduler traces to <phase>/sched-trace/<worker>, the
    directory the node's trace server serves to the planner."""
    return f"{phase_dir}/{TRACE_SUBDIR}"


def trace_server_command(phase_dir: str) -> list[str]:
    return [SERVICE_PY, "-m", "evolving_infra.planner", "serve-traces", "--root", trace_root(phase_dir),
            "--port", str(TRACE_PORT)]


def controller_config(phase: dict, ws: list, ips: list, run_dir: str, token_file: str) -> dict:
    """planner `control --config` (PlannerArgs field names) for the phase's symmetric workers."""
    c = dict(phase["controller"])
    workers_ = [dict(node=f"node{w['idx']}", idx=w["idx"], name=w["name"], host=w["node"], ip=ips[w["node"]],
                     url=worker_url(w, ips), trace_url=f"http://{ips[w['node']]}:{TRACE_PORT}",
                     initial_role=w.get("role", "decode"))
                for w in ws]
    # The scratch directory (trace mirrors, the frozen fit snapshot) lives in the synced run directory,
    # so a failed fit can be reproduced from the Volume. The router writes its placement trace to the phase
    # directory (router_command), the parent of run_dir.
    return dict(c, router_url=ROUTER_URL, role_control_token_file=token_file, run_dir=run_dir,
                scratch_dir=f"{run_dir}/scratch", placement_trace=f"{run_dir.rsplit('/', 1)[0]}/router-placement.jsonl",
                hosts=[dict(index=i, ip=ip) for i, ip in enumerate(ips)], workers=workers_)


def controller_command(path: str) -> list[str]:
    return [SERVICE_PY, "-m", "evolving_infra.planner", "control", "--config", path]


def client_command(step: dict, endpoint: str, out: str) -> list[str]:
    cmd = ["python3", f"{SKILL}/fixed_batch_client.py", "--endpoint", endpoint, "--requests", step["requests"],
           "--concurrency", str(step["concurrency"]), "--out", out, "--arm", step.get("arm", step["name"]),
           "--node", step.get("target", "router")]
    return cmd + [str(a) for a in step.get("args", [])]


def substitute(value, run: str):
    if isinstance(value, str):
        return value.replace("{run}", run).replace("{skill}", SKILL)
    if isinstance(value, list):
        return [substitute(v, run) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, run) for k, v in value.items()}
    return value


def check_plan(plan: dict) -> None:
    assert plan.get("n_nodes") in (1, 2, 4, 8), "n_nodes must be 1, 2, 4 or 8"
    assert plan.get("protocol", "efa") in ("efa", "rdma", "tcp"), plan.get("protocol")
    for ph in plan.get("phases", []):
        assert ph.get("protocol", "efa") in ("efa", "rdma", "tcp", "auto"), ph.get("protocol")
        assert ph.get("protocol") != "auto" or plan.get("bench"), "an auto phase needs the plan's bench"
        check_router_drop(ph.get("router_drop", []))
        assert 0 <= int(ph.get("frontends") or 0) <= 64, ph.get("frontends")
        assert not ph.get("frontends") or ph.get("frontend"), "frontends needs the phase's frontend"
        names = set()
        for w in phase_workers(ph):
            assert 0 <= w["node"] < plan["n_nodes"] and w["slot"] in (0, 1), w
            assert w.get("kind", "plain") in ("plain", "ar", "scorer", "symmetric"), w
            assert w.get("peer_reader_slot") in (None, 0, 1), w
            assert w["name"] not in names, f"{w['name']} twice in phase {ph['name']}"
            names.add(w["name"])
        for st in ph.get("steps", []):
            assert st["type"] in ("client", "shell", "http", "sleep", "roles", "wait", "replay"), st
            if st["type"] == "replay":
                assert ph.get("router") and ph.get("frontend"), "a replay step needs the phase's router and frontend"
                assert int(st["robots"]) % int(st.get("processes", 1)) == 0, "robots must split evenly"
            if st["type"] == "client":
                assert st.get("target", "router") == "router" or st["target"] in names, st


def describe(plan: dict) -> str:
    ips = [f"10.0.0.{i + 1}" for i in range(plan["n_nodes"])]
    nics = {str(g): f"rdmap{g}a,rdmap{g}b" for g in range(8)}
    lines = []
    for ph in plan.get("phases", []):
        ws = phase_workers(ph)
        lines.append(f"== phase {ph['name']}")
        pp = phase_plan(plan, ph)
        for w in ws:
            lines.append(f"-- {w['name']} ({w.get('kind', 'plain')}/{w.get('role', '-')}) env="
                         + json.dumps(engine_env(w, pp, ips[w['node']])))
            lines.append(shlex.join(engine_command(w, pp, nics, f"/tmp/run/{ph['name']}/{w['name']}/trace")))
        if ph.get("router"):
            effective = {**ph, "kv_session_retention": pp.get("kv_session_retention", False)}
            lines.append("-- router\n" + shlex.join(router_command(effective, ws, ips, "/tmp/run", "http://127.0.0.1:8091")))
        for st in ph.get("steps", []):
            lines.append(f"-- step {json.dumps(st)}")
    return "\n".join(lines)
