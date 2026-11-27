# Dynamo baseline for PEAR on Modal

The paper's Dynamo baseline, set up for the PEAR multi-robot experiment on Modal H100 nodes:

- **Engines**: upstream SGLang v0.5.23 in native P/D disaggregation (`--disaggregation-mode prefill|decode`,
  Mooncake KV transfer) with the engine's stock DFlash2 speculative decoding. Two TP-4 engines per
  8-GPU node.
- **Router**: SGLang Model Gateway 0.3.2, prefill policy `cache_aware`, decode `round_robin`.
- **Planner**: the Dynamo planner (source at `2164d01e`, runtime ai-dynamo 1.4.0) with the paper's
  config: throughput target (static thresholds on queue depth and KV utilization), the whole GPU
  budget fixed, 4-GPU engines, at least one engine per role, decisions every 5 s. It reads every
  engine's forward-pass metrics through Dynamo's event plane over NATS on rank 0 (the default ZMQ
  plane advertises an address the other nodes cannot reach).
- **Role changes**: `executor.py` takes each planner decision from Dynamo's virtual connector. It
  removes the worker from the gateway, waits until its queues are idle, flushes its cache, restarts
  the engine in the new role through the node's worker manager, waits until the bridge has
  registered it in Dynamo, and adds it back to the gateway. D -> P moves the lowest-index decode
  worker, P -> D the highest-index prefill worker.

The engine settings shared with Evolving Infra are those of the experiment's common settings: the
same PEAR and DFlash2 weights, TP 4, page 256, context 262,144, GDN state in fp32, `extra_buffer`
tracking every 256 tokens, a 4096 MB preprocessing cache, images preprocessed on the CPU
(`--image-processor-backend pil`), 62 GB of CPU HiCache per TP rank, DFlash2's engine defaults, and
sampling at temperature 1.0, top-p 0.95, top-k -1 (`settings.py`).
Upstream SGLang refuses `--disaggregation-decode-enable-radix-cache` with DFLASH, so the decode
engines run without a prefix cache, and HiCache needs one: only the prefill engines hold the 62 GB
per TP rank of CPU HiCache.

## Files

| File | Runs | What it does |
|---|---|---|
| `app.py` | locally (`modal run`) | image, Modal functions, entrypoints |
| `settings.py` | everywhere | every command and setting (pure functions) |
| `node.py` | each container | control plane on rank 0, worker managers, engines, gateway, the run |
| `worker_manager.py` | each node | HTTP service that starts and stops the node's engines through the bridge |
| `bridge.py` | per engine, Dynamo's venv | registers the engine in Dynamo's discovery and relays its forward-pass metrics; runs the engine in its own process group |
| `executor.py` | rank 0, Dynamo's venv | applies the planner's decisions |
| `scripted_planner.py` | rank 0, Dynamo's venv | publishes scripted decisions through the planner's virtual connector |
| `fpm_monitor.py` | rank 0, Dynamo's venv | records the forward-pass metrics the planner reads |
| `connector_check.py` | CPU container, Dynamo's venv | the executor's read of planner decisions against a real etcd |

## Image

`lmsysorg/sglang:v0.5.23-cu130` (upstream SGLang at `297e54fd`, SGLang Model Gateway 0.3.2 as
`/opt/sglang/bin/smg`), plus:

- Mooncake v0.3.13 rebuilt exactly as in the Evolving Infra image: with
  `docker/patches/mooncake-rdma-polling-only.patch` (Modal's sandbox needs it) and Mooncake's EFA
  transport (`-DUSE_EFA=ON` against the distro libfabric; on an AWS node the node's
  `/opt/amazon/efa/lib`, first on `LD_LIBRARY_PATH`, is loaded). `DYNAMO_PEAR_MOONCAKE_USE_EFA=OFF` at
  build time leaves the EFA transport out;
- `/opt/dynamo-venv`: ai-dynamo 1.4.0, aiconfigurator-core 0.12.0 (imported by the planner's
  perf-model module) and the planner's requirements, with the planner source at
  `/opt/dynamo-src/components/src` on `PYTHONPATH`;
- etcd v3.5.33 and NATS v2.10.24.

## Runs

From this directory, on a host with Modal credentials (`modal` 1.5.5):

```bash
modal run app.py::check                       # CPU container: versions, gateway CLI, planner import, engine flags
modal run app.py::connector                   # CPU container: connector_check.py against etcd
modal run app.py::suite                       # B3 then B5 on one 8-GPU machine (Mooncake over TCP)
modal run app.py::smoke [--sequential]        # B3 alone
modal run app.py::replay [--nodes N --n-p P --planner-start S]   # B5 / full runs with the replay client
modal run app.py::b5                          # B5 then the GPU memory check on one 8-GPU machine
modal run app.py::memcheck                    # the GPU memory check alone
modal run app.py::client                      # CPU container: every run's replay client arguments through Trie's validation
modal run app.py::switch                      # B4: 2 nodes, scripted role changes, then the planner, under the replay (EFA)
python3 app.py                                # offline: commands and configs
python3 -m unittest discover -s tests         # unit tests (standard library only)
```

The replay client comes from the checkout `DYNAMO_PEAR_REPLAY_SRC` points at (its `benchmarks/`,
installed into `/opt/trie-venv`). Trie expands images with the engine's `image_layout.py`, loaded by
path (`DECOUPLED_ENGINE_DIR`); the image copies it from the directory `DYNAMO_PEAR_ENGINE_FILES` names
(the images branch's version, SHA-256 `settings.IMAGE_LAYOUT_SHA256`) to `/opt/replay-engine`. Request files are read from `~/pear-serve/dynamo/requests` (or
`DYNAMO_PEAR_REQUESTS`) and mounted at `/requests`; image paths inside them point at the `pear-specdec-inputs` Volume (`/inputs/...`).
Results go to the `pear-specdec-runs` Volume under `/pear-serve/dynamo/<run_id>/`: one directory per
node (`node<rank>/`, with every engine generation's bridge log and command) and `reference/` for the
probability check.

`DYNAMO_PEAR_ENGINE_ENV` (a JSON object) adds environment variables to every engine of a run, for
diagnostic runs; `config.json` records them.

KV transfer is a setting of each run: `tcp` (Mooncake's TCP transport, upstream's `mooncake_tcp`),
`efa` (Mooncake's EFA transport over the node's `rdmap*s0` devices, `MOONCAKE_PROTOCOL=efa`) or `rdma`.
Multi-node runs request `clustered(size=N, rdma=True)` on AWS. A one-node run with `--transport tcp`
gets a plain 8-GPU machine; with `--transport efa` (`replay`, `b5`, `memcheck`) it gets a one-node
cluster (`rdma=True`), so P and D exchange KV over EFA as across nodes: on one machine Mooncake's TCP
transport limits a long replay and its sessions can fail under load, so long one-node runs use EFA.

## Full runs

`replay` runs the replay client against the gateway on N nodes (1, 2, 8 or 16; AWS EFA across
nodes), with the Dynamo planner switching roles inside a window of the replay clock, as the paper's
baseline did (the planner from 1800 s to the end of the replay). The formal run: 16 nodes, 24P8D, 288
robots in 24 client processes (12 robots each, seed = process index), the sealed workload, 90 min with
the first 30 min as warm-up:

```bash
modal run app.py::replay --nodes 16 --n-p 24 --transport efa --concurrency 288 --processes 24 \
  --duration 5400 --warmup 1800 --planner-start 1800 \
  --workload /runs/pear-serve/replay/workloads-20261124/sealed.jsonl
```

Rank 0 writes `node0/summary.json` (replay exit codes, the scorer's window, the planner window,
decisions, acknowledgements and switches), `node0/replay/` (Trie results and lifecycles, `score.json`),
`node0/role-transitions.jsonl` and `node0/snapshots.jsonl` (gateway registry and engine loads every
60 s).

## Reading the planner's decisions

Dynamo's runtime 1.4.0 writes a decision as three etcd puts (prefill count, decode count, decision id),
and `VirtualConnectorClient.wait()` returns on the first change after it is called. A client that
reads right after `wait()` can see new counts with the old decision id, and one that only waits misses
a decision stored while it was busy. `executor.py` therefore takes a decision once two reads 1 s apart
agree, takes a stored decision newer than the last one it handled before waiting, and leaves alone the
decision stored before it started. `connector_check.py` shows both: on a real etcd, 30 decisions read
the plain way came back torn 29 times; read the executor's way, all 30 arrived in order, none torn.

## Checks

- **B3** (`smoke`): the PD node runs 1P1D; the request file goes through the gateway at temperature 1
  with `--logprobs 64`. AR (upstream engine without speculation) runs the same requests and the
  scorer (no speculation, FP32 output layer) scores both runs teacher-forced, on a second node or,
  with `--sequential`, on the same node after the PD engines stop; then
  `token_forcing.py probability --base <AR> --cand <PD + DFlash2>`.
- **B5** (`replay`, or `suite` after B3 on the same machine): the conformance check runs in model mode
  through the gateway's `/generate`, `stream_check.py` checks the gateway's streamed `/generate`, then
  the replay client replays the robots (Trie's `sglang_generate` transport: the gateway's OpenAI
  completions take neither token IDs nor images) and `score.py` scores the run.
  `b5` replays 60 robots of the explore workload this way and samples the decode engine every 2 s
  (`load-samples-replay.jsonl`): running requests, requests whose KV has arrived and wait to run,
  requests still waiting for KV slots, KV tokens in use. `summary.json` says, from 300 s on, how many
  requests the decode engine held, the KV tokens per request and how often requests waited for KV
  slots or for the 48-request limit.
- **GPU memory** (`memcheck`, or `b5` after the replay on the same machine with the engines restarted):
  96 robots of the smoke workload keep the decode engine at its 48 running requests while new turns
  prefill on P and move to D, for 600 s, with upstream's default memory fraction and block size. Rank 0
  records every GPU's free memory after startup and its minimum under the load (`nvidia-smi` every 2 s),
  the free memory each engine reported per TP rank after startup, the decode engine's requests, queues
  and KV use (`load-samples-memcheck.jsonl`), and any out-of-memory line in the engine logs.
- **Replay client** (`client`, CPU): the Trie arguments of B5, the memory check, B4 and the formal run
  go through Trie's own validation; the image layout module's SHA-256 is checked; each workload
  (explore, smoke, sealed) is replayed for 60 s by two Trie processes of two robots with the run's
  options against `checks/fake_generate.py`, a stand-in for the gateway's `/generate` that expands
  every image as the engine does, and passes when requests complete and none fails; the conformance
  check's flags go through its parser. Run it before any GPU run.
- **B4** (`switch`): two nodes start 2P2D under 36 robots of the explore workload (3 client processes);
  scripted decisions published through the planner's virtual connector go to 1P3D, 2P2D, 3P1D and 2P2D,
  each 300 s after the previous one is acknowledged (the first at 600 s), so a worker of each node
  changes role in both directions and KV moves within and across nodes; then the Dynamo planner runs
  with the paper's config until the replay ends, acting through the executor (`--planner advisory`
  only logs its decisions). The replay is scored before, during and after each move; the run passes
  when every decision was acknowledged and no request failed. `summary.json` gives every switch's
  steps in seconds and what its stop took: an engine gets 30 s after SIGTERM, then the bridge SIGKILLs
  its process group (and whatever is left of it once the engine exited: a process can hang in
  Mooncake's transfer engine destructor), and the worker manager waits until the slot's GPUs hold
  under 6 GiB each before the new engine starts (an engine holds over 60 GB of each; about 2 GB can
  stay held by a process outside it), or fails the stop after 180 s, and records the processes
  nvidia-smi lists on those GPUs. An executor that stops writes `executor_error` with the reason into
  `role-transitions.jsonl`.
