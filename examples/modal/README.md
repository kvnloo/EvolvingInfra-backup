# Benchmarks on Modal

`app.py` runs the [Modal benchmarks](../../benchmarks/reproduce/README.md#benchmarks-on-modal) on
Modal H200 nodes, with every component built from this checkout. Its settings are constants in
`stack.py`; it does not read the YAML configs of `examples/`.

| Benchmark | Nodes | Workers | Replay | Scored window |
|---|---|---|---|---|
| `static` | 1 | 1P1D | 1200 s | 600-1200 s |
| `dynamic` | 2 | 2P2D; the planner learns for 600 s once the cold start is over, then switches to 1P3D 150 s after the fit and back 300 s later | 1800 s | 900-1800 s |
| `paper` | 8 (64 GPUs) | the paper's H200 run: 12P4D, the planner learns for 1800 s from the first completed request and decides every 600 s; Claude Code at 384 agents from 32 Trie processes | 5400 s | 1800-5400 s |

```bash
m() { uv run --no-project --with modal==1.5.5 modal "$@"; }
uv run --no-project --with modal==1.5.5 python examples/modal/app.py --dry-run [--dynamic]  # offline: commands, configs, flag/env name checks
m run examples/modal/app.py::check_image_main            # CPU container: image contents, name checks
m run --detach examples/modal/app.py::static
m run --detach examples/modal/app.py::dynamic
m run --detach examples/modal/app.py::paper
```

## What it builds and starts

- **Image**: `docker/Dockerfile`, built by Modal from this checkout (`modal.Image.from_dockerfile`),
  plus the three harness modules. Nothing is built locally.
- **Every node**: two TP-4 `decoupled_engine` workers in symmetric mode over Mooncake RDMA, the
  frontends assigned to the node (one per Trie process, `python -m evolving_infra.router.frontend`),
  and in dynamic runs the planner's trace server (`python -m evolving_infra.planner serve-traces`).
- **Rank 0** additionally runs the indexer supervisor (`python -m evolving_infra.router.indexer`,
  Dynamo 1.4.0), the router (`evolving_infra/router/core`, binary `sgl-router`), the planner controller in dynamic
  runs (`python -m evolving_infra.planner control`), and Trie through
  `benchmarks/replay/run_trie.py`.

`stack.py` holds every command and setting (memory fraction 0.71,
host tier 4.445, DSPARK with a fixed oracle accept rate 0.6, peer-KV servicer, late D, cost-function
P selection with pull hints). KV session retention is on in engines and router, and the replay ends
every branch with a session END.

## How a run is judged

Rank 0 writes `summary.json`; `valid` is true only when all of these pass:

1. **Input conformance**: the workload and `tokenizer.json` match the sha256 its offline
   validation report attests (`benchmarks/replay/check_inputs.py`), before and after sharding; the
   shard digests are recorded.
2. **Conformance**: Trie's strict-replay conformance probe against each worker directly
   (`--mixed-batch-lag strict`), after a quiet window.
3. **Quiet window** before load: every worker drained, request counters unchanged for 60 s.
4. **Steady-state zero failures**: requests admitted in the scored window completed with zero
   failures, every Trie result has zero failed requests, clients exit 0, no worker exited, and the
   replay ran its full duration.
5. **Monotonic counters**: no worker's `sglang:num_requests_total` goes backwards across the
   periodic snapshots (role switches do not restart engines).
6. **Method evidence**: router alive and every worker registered at start and end; static roles as
   configured; for the planner runs also the planner's fit completed, the scripted switches
   confirmed (dynamic), controller alive at the end of the replay and the router's roles equal to the last applied update.

The window score ([`benchmarks/replay/score.py`](../../benchmarks/replay/score.py)) reports requests admitted in the window (warm-start
requests excluded), token-weighted prefix hit, client TTFT percentiles.

## Isolation and data

- App `evolving-infra-bench`, results Volume `evolving-infra-bench-runs`, kernel-cache Volume
  `evolving-infra-bench-kcache` and control Dict `evolving-infra-bench-ctl` belong to this harness only;
  `EVOLVING_INFRA_APP`, `_RESULTS`, `_KCACHE` and `_CTL` rename them for a parallel deployment.
- Read-only inputs, which you provide as two existing Volumes (defaults `evolving-infra-weights` and
  `evolving-infra-inputs`; set `EVOLVING_INFRA_WEIGHTS` / `EVOLVING_INFRA_INPUTS` to use others):
  - weights, mounted at `/weights`: a Hugging Face cache holding `deepseek-ai/DeepSeek-V4-Flash-0731`
    at the snapshot `stack.MODEL` names (`hub/models--deepseek-ai--DeepSeek-V4-Flash-0731/snapshots/...`);
  - inputs, mounted at `/inputs`: the workload `stack.WORKLOAD` (`workloads/cc062126-dsv4-flash.jsonl`)
    and its offline validation report beside it (`<workload>.validate.json`). The workload is the Claude Code
    trace of [cc-trace-replay](../../benchmarks/trie/docs/cc-trace-replay.md) for the DeepSeek-V4-Flash
    tokenizer (tool waits capped at 2 min), as replayed in the paper's H200 runs. Download it from
    [Hugging Face](https://huggingface.co/datasets/crmsndu/evolving-infra-traces) and put it on the
    Volume, with the report under the name the input check reads:

    ```bash
    hf download crmsndu/evolving-infra-traces --repo-type dataset --local-dir traces \
      --include 'claude-code/cc062126-dsv4-flash.jsonl*'
    modal volume put evolving-infra-inputs traces/claude-code/cc062126-dsv4-flash.jsonl \
      workloads/cc062126-dsv4-flash.jsonl
    modal volume put evolving-infra-inputs traces/claude-code/cc062126-dsv4-flash.jsonl.validation.json \
      workloads/cc062126-dsv4-flash.jsonl.validate.json
    ```

    The harness checks it against the sha256 its validation report attests (`2916be77…`).

  No secrets are used.
- Each run writes `<run_id>/node<rank>/` (engine, router, frontend and indexer logs and commands,
  `metrics/`, `replay/` with Trie results and lifecycles, planner outputs in dynamic runs).
  The role-control token stays on the node outside that directory.
- The first run on a new engine tree compiles kernels (cold start); rank 0 saves the JIT caches to
  the kernel-cache Volume at the end, keyed by the engine's git tree hash.

## Limits

- H200 on GCP only; GPU type and placement are fixed so that results are comparable across runs.
- Modal can pre-empt GPU containers; a pre-empted run is invalid and is rerun with a new run id.
- The harness covers one, two and eight nodes.

## PEAR on H100 (`pear_app.py`)

`pear_app.py` runs PEAR (Qwen3.8-27B-PEAR with the DFlash2 drafter, images) on Modal H100 nodes:
clustered AWS p5 nodes (`H100!:8`, `rdma=True`, `cloud="aws"`; `PEAR_CLOUD` changes the cloud),
whose RDMA devices are EFA, so every engine runs Mooncake's EFA transport (`MOONCAKE_PROTOCOL=efa`,
the image's Mooncake is built with it; [docker/README.md](../../docker/README.md#aws-efa)).
`pear_stack.py` holds the commands: the shared engine settings of the PEAR experiment (page 256,
context 262,144, FP32 GDN state, `extra_buffer` GDN caching every 256 tokens, 4096 MB preprocessing
cache, DFlash2), 62 GB of host KV per TP process (496 GB per node), and the paper's router flags with
KV session retention off in the historical plan. Set `"kv_session_retention": true` on a plan or
phase to enable PEAR GDN session retention on its symmetric workers and router. The router then
uses the `retain` import policy, and the replay client sends END when each agent branch finishes.
Every engine runs the final PEAR switches of the target model
(`PEAR_TARGET_SWITCHES` in `pear_stack.py`: the fused QK norm), every engine that speculates also those
of speculative decoding (`PEAR_SPEC_SWITCHES`: the DFlash2 tree verify with kernel B and its
companions, the draft vocabulary subset; an engine without speculation fails to start with them), and
over EFA every engine sets `FI_EFA_ENABLE_SHM_TRANSFER=0`, since libfabric's shared-memory path between
the engines of a node moved KV at 0.02 GB/s. Every engine keeps an idle HTTP connection open for 120 s
(`SGLANG_TIMEOUT_KEEP_ALIVE=120`; uvicorn's default is 5 s), longer than the 90 s for which the router's
pooled clients (its load polls) keep one, so no request goes out on a connection the engine has closed. Each engine sees only the four GPUs of its slot
(`CUDA_VISIBLE_DEVICES`) and numbers them 0-3, its RDMA device map too, so the engine processes that do
not choose a GPU stay on the engine's own first GPU. A plan (JSON, format in `pear_stack.py`) runs phases of plain
engines, scorers (no speculation, FP32 output layer) and symmetric P/D workers with the KV indexer and
the router, and steps: `fixed_batch_client.py` runs, shell commands, HTTP calls.

```bash
m() { uv run --no-project --with modal==1.5.5 modal "$@"; }
m run examples/modal/pear_app.py::check_image_main                        # CPU: image contents
m run examples/modal/pear_app.py::bench --nodes 1 --protocols efa,tcp     # GPU-to-GPU READ bandwidth, one node
m run examples/modal/pear_app.py::bench --nodes 2 --protocols efa         # the same between two nodes
m run --detach examples/modal/pear_app.py::plan --file PLAN.json           # a plan on 1, 2, 4 or 8 nodes
```

A one-node plan whose `protocol` is `tcp` runs on a plain (not clustered) 8-GPU H100 machine, which
Modal grants sooner; Mooncake then moves KV over TCP. Every other plan runs on clustered nodes with
RDMA, a one-node `efa` plan as well: its P and D move KV over EFA between the GPUs of that node, the
same way as between two nodes. `plans/pear-1node.json` runs a 1P1D over EFA on one clustered node
with the D->P return, then the same engine without
speculative decoding and the scorer, and checks the per-token probabilities and the next turns' P
hits; `plans/pear-2node.json` measures the cross-node READ bandwidth, runs a cross-node 1P1D over
EFA, a 2P2D with three role changes under the robot replay (36 robots, prepared path), the
probability checks, and a planner run under the replay:

```bash
export PEAR_IMAGE_CONTEXT=<a snapshot of this checkout>    # e.g. git archive HEAD | tar x -C <dir>
m run --detach examples/modal/pear_app.py::plan --file examples/modal/plans/pear-1node.json
m run --detach examples/modal/pear_app.py::plan --file examples/modal/plans/pear-2node.json
```

They read the request files and replay workloads the PEAR study put on `pear-specdec-runs`
(`/runs/pear-serve/stack/requests/`, `/runs/pear-serve/replay/workloads-20261124/`).

To benchmark a Rust router change on an existing PEAR image, set `PEAR_ROUTER_BINARY` to
the executable release build of `sgl-router` and keep the original `PEAR_IMAGE_CONTEXT`.
Modal copies the executable to `/usr/local/bin/sgl-router` in an additional image layer.

The image is `docker/Dockerfile` built as one Modal layer per section: the lines before its engine
section (dependencies, FlashInfer, Mooncake, rdma-core, router) on the base image, then the engine,
the services and the replay client each as a layer of its own, so a change to the engine's code
rebuilds only the last three. `PEAR_IMAGE_CONTEXT` builds the image from another directory than this checkout (a frozen snapshot,
so that editing engine code does not rebuild the image): the checkout's Python sources are mounted at
`/opt/pear-dev` at container start and come first on every process's import path. Results go to the
Volume `pear-specdec-runs` under `/pear-serve/stack/<run_id>/node<rank>/`; weights come from
`pear-specdec-weights` and the LIBERO trace from `pear-specdec-inputs`. `pear_checks.py` reads a
finished phase: the prefix hits of every follow-up turn per worker (from the engines' request
traces), the accepted tokens per verify step of each client run, and the peer KV servicer's lookups
and the reader's pulls counted by refusal reason and verdict (`peers`, from the phase's
`peer-trace/<worker>/` records). For a long replay, `loads-sample` runs in the background of a phase
and writes the decode engine's `/v1/loads` every 2 s, and `records` adds what `score.py` leaves out:
the end-to-end latency p50 by `score.py`'s rule, the decode engine's running, waiting and importing
requests and its KV use over the replay and the score window, and per engine the allocator's retry
warnings and out-of-memory lines.
