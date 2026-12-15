# Configuration

Evolving Infra runs the paper's configuration by default. With `--disaggregation-mode symmetric`
on the engines and `--policy symmetric_pd` on the router, every feature below is on unless a flag
says otherwise; set `--symmetric-preset none` (engine) and `--symmetric-pd-preset none` (router)
to take the flags as given, and use the same preset on both sides. Run `sgl-router --help` or
`python -m decoupled_engine.launch_server --help` for every flag.

## Engine (`decoupled_engine.launch_server`)

The engine takes SGLang's server arguments. These are the ones Evolving Infra adds or depends on.

### Required

| Flag | Description |
|---|---|
| `--disaggregation-mode symmetric` | Any worker can run the prefill or the decode leg. |
| `--disaggregation-transfer-backend mooncake` | Move KV between workers with Mooncake over RDMA. |
| `--disaggregation-ib-device JSON` | RDMA device of every GPU, e.g. `{"0": "mlx5_0", ...}`. List all GPUs the worker uses. Peer KV pulls use the same devices. |
| `--disaggregation-bootstrap-port N` | Base port of the worker's KV transfer side channel; it uses two ports per GPU from N, so engines on one node need ranges that do not overlap. Must match the router's `--symmetric-pd-worker`. |
| `--kv-events-config JSON` | Publish KV store and remove events over ZMQ for the KV directory. |
| `--enable-metrics`, `--enable-cache-report` | Prometheus metrics and per-request cached-token counts. The router and planner read both. |
| `--incremental-streaming-output` | Required by the frontend. |

### On by default in symmetric mode

`--symmetric-preset paper` (the default) turns these on when the flags leave them off, and logs
them in one `Symmetric features:` line at startup.

| Feature | Flags it sets | Default |
|---|---|---|
| Host KV tier | `--enable-hierarchical-cache`, `--hicache-write-policy write_through` | Host tier 4× the GPU cache with host dedup (4.445× with the peer KV servicer, which keeps 10 % for pulls), with host-pool auto-sizing (`--hicache-host-memory-fraction`) off; `--hicache-ratio` sets it |
| Host dedup | `--enable-dsa-hicache-host-dedup` (GLM-5.2), `--enable-mla-hicache-host-dedup` (Kimi-K2.6), `--enable-dsv4-hicache-host-dedup` (DeepSeek-V4) | The model's attention kind, on single-node TP. Each node stores a host page once instead of once per GPU |
| Peer KV pulls | `--enable-peer-kv-servicer`, `--hicache-storage-backend dynamic` with the peer KV backend | On when `--disaggregation-ib-device` is set. The servicer listens on `--peer-kv-servicer-port` (default 18100) and the next ports, one per GPU; give each engine on a node its own range |
| Late decode choice | `--disaggregation-late-d choose`, `--disaggregation-late-d-lead-mode need`, `--disaggregation-late-d-allocation-trigger first_chunk` | The router-link port is a free port, reported in `/server_info` |
| Prefill work snapshot | `--enable-prefill-work-snapshot` | Read by the router's cost function |
| KV session retention | `--enable-kv-session-retention` | Preset for FULL-only models and DeepSeek-V4. PEAR supports explicit opt-in with `SGLANG_PEAR_GDN_CACHE=1` and write-through HiCache |

### Other flags

| Flag | Description |
|---|---|
| `--sched-trace-dir DIR` | Write scheduler step traces for the [planner](dynamic-pd.md). |
| `SGLANG_SCHED_TRACE_ALL_RANKS=1` | With scheduler traces enabled, every attention tensor-parallel rank writes its iteration trace, not only rank 0. Rank 0 keeps writing to `--sched-trace-dir`; rank *r* writes to `DIR/ranks/tp<r>/`. Off by default. |
| `SGLANG_SCHED_TRACE_RETAINED_RID_PREFIX` | With scheduler traces enabled, count output tokens retained during each decode step for request IDs starting with this prefix. An empty prefix disables the count. |
| `--hicache-ratio R` | Host tier size as a multiple of the GPU cache. |

### Environment

The engine keeps SGLang's `SGLANG_*` variables. Set these yourself:

| Variable | Description |
|---|---|
| `SGLANG_HOST_IP` | Address Mooncake and the KV events advertise. Set it when the default route is not reachable from the other workers. |
| `WITH_NVIDIA_PEERMEM=0` | Register GPU memory with RDMA through dma-buf. Set it on hosts without the `nvidia_peermem` module, such as GB300 nodes and gVisor sandboxes. |
| `SGLANG_SPEC_MROPE_DELTA_ASYNC_COPY=1` | Copy multimodal position offsets from pinned CPU memory on the current CUDA stream during speculative decode. This lets the CPU prepare target verification while previously queued draft kernels run. Off by default. |
| `SGLANG_PEAR_COMPACT_DECODE_INPUT=1` | On prepared Qwen image imports, broadcast the image layout, decode position offset and a single expanded prompt. Compute the absolute positions when a forward reads the prompt. Off by default. |
| `SGLANG_PEAR_OVERLAP_DECODE_INPUT=1` | During a symmetric decode forward, the TP leader nonblockingly reads one message from its tokenizer socket and packs imported padded token IDs as int32 when representable. All ranks receive the request at the usual TP broadcast and widen packed IDs into their own int64 arrays. Off by default. |
| `SGLANG_PEAR_SHARED_DECODE_INGRESS=1` | For local tensor-parallel symmetric Qwen image imports of at least 8192 expanded tokens, the tokenizer writes the raw, model and cache token IDs and any dense positions to a read-only tmpfs body. TP broadcasts only its descriptor and request metadata. Each rank obtains private arrays before admission. Short requests, pixel-bearing requests, requests carrying `session_params` and over-capacity publications use regular IPC. The pending-body budget is 128 MiB per tokenizer. Off by default. |
| `--symmetric-pd-prefer-session-decode` (router) | Prefer the last bound decode worker of the same live session among eligible workers with fresh capacity. It must fit the rounded prompt and output reserve, with at most one additional active request and one prompt of additional context relative to the original choice. On 256-token pages the original choice remains the in-flight token rule. Off by default. |
| `SGLANG_PEAR_TREE=ddtree` | DFlash2 drafts: verify a best-first tree of `--speculative-num-draft-tokens` nodes built on the selector's candidate lattice instead of its single chain. Sampled requests need `SGLANG_PEAR_KEYED_SAMPLER=1`, which draws every node's target token from a race keyed by the request seed and the position. `SGLANG_PEAR_TREE_GDN` picks the linear-attention tree verify: `snapshot` (default, a state per node), `a` or `b` (no per-node states; `b` takes at most 16 nodes and an sm_90 GPU). `SGLANG_PEAR_TREE_CALIB=1` scores the tree's edges with the fitted table of `pear_tree_calib.py`. `SGLANG_PEAR_VERIFY_BUDGET="bs:rows;..."` (rows an integer or `xK`, K per request) verifies that many rows per batch, each request's root and the batch's best-scored nodes. `SGLANG_PEAR_VERIFY_LOGITS_BF16=1` keeps the verify logits in bf16; `SGLANG_PEAR_FA3_SCHED_ONCE=1` builds the FA3 scheduler metadata of the tree's prefix attention once per forward. `SGLANG_PEAR_LATTICE_DUMP=DIR` records the lattices for `pear_tree_replay.py`. All are off by default. |
| `SGLANG_PEAR_TP_SAMPLE_MIN_ROWS` | Minimum live PEAR target-verify rows for tensor-parallel keyed sampling. Each CUDA TP rank samples a consecutive block of full-vocabulary rows, then shares its token IDs. The default `0` keeps replicated sampling. Greedy, logprob and sampling-mask batches use the usual path. |
| `SGLANG_PEAR_TP_SAMPLE_VOCAB_ALL_TO_ALL=1` | With TP row sampling enabled, a BF16 target-verify CUDA graph writes each rank’s local vocabulary shard. The sampled batch exchanges vocabulary slices by row owner. Other batches reconstruct the full logits. Off by default. |
| `SGLANG_PEAR_TP_FUSE_VOCAB_SCALE=1` | With PEAR vocabulary all-to-all, combine restoring vocabulary order, BF16-to-FP32 conversion and temperature division for top-p sampling. Each owner rank then applies the ordinary FP32 softmax, top-p and position-keyed draw. Other sampling configurations keep their current path. Off by default. |
| `SGLANG_PEAR_TP_SAMPLE_CHECK_STEPS` | For the first N tree-verify steps that use vocabulary all-to-all, reconstruct the full logits from that same forward and compare the keyed token predictions on every TP rank. A mismatch stops the worker. The default `0` disables these warmup checks. |
| `SGLANG_KV_EVENTS_WIRE_FORMAT` | Encoding of the published KV events. `ei_array` (default): positional msgpack arrays, the format the router's KV directory (`sgl-kv-indexer`) decodes, and replay replies framed `[empty, sequence, payload]` as the router's KV-event bridge reads them. `upstream_map`: SGLang's tagged maps and its replay framing with the topic frame, for consumers that expect upstream SGLang's format. |
| `SGLANG_PEAR_GDN_CACHE=1` | GDN (Mamba) cache rules for hybrid models such as Qwen3.5: each cached text keeps a state at every multiple of `SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL` (default 8192) and one at its tail; a state leaves only with its KV, tail segments first; a text's old tail is freed when the text grows; prefill chunks end at checkpoint positions. Default off. |
| `SGLANG_PEAR_GDN_POOL_CACHED_TEXTS`, `SGLANG_PEAR_GDN_POOL_AVG_TEXT_LEN` | With the rules on: the GPU state pool holds `max_running_requests` x 3 + texts x (length / interval + 1) states and KV takes the rest. Unset: `--mamba-full-memory-ratio` sizes it. |
| `SGLANG_PEAR_GDN_HOST_CACHED_TEXTS`, `SGLANG_PEAR_GDN_HOST_AVG_TEXT_LEN` | With the rules on: the host state pool holds texts x (length / interval + 1) states of `--hicache-size` and KV takes the rest. Unset: the host tier splits in proportion to the GPU pools. |
| `SGLANG_HICACHE_D2H_MAX_RELAYOUT_BLOCKS=N` | For page-first staged writes to CPU memory, launch at most N CUDA thread blocks to gather rows into the GPU transfer buffer. This applies to attention KV and to GDN temporal state when its staged writer is enabled. The default of 0 uses the full grid. |
| `SGLANG_PEAR_INPUT_HOST_MIRROR=1`, `SGLANG_PEAR_INPUT_HOST_MIRROR_JOBS=N` | PEAR symmetric TP workers, set on P and D: a decode worker fills the host copy of an imported prompt's target and draft KV by reading it from the prefill worker's host memory instead of copying it from its own GPU. It mirrors at most N imports at once (default 1); an import that arrives while all N are in progress, or that is not eligible, is copied from the GPU as usual. Off by default. |
| `SGLANG_SCHED_RECV_SHM_BROADCAST=1` | Plain tensor parallelism (no DP attention, no pipeline parallelism): the TP leader sends the requests it received in each scheduler pass to the other TP ranks through the TP group's shared-memory message queue (`SGLANG_USE_MESSAGE_QUEUE_BROADCASTER`, on by default) instead of gloo broadcasts. Off by default. |
| `SGLANG_SHM_CPU_ALL_REDUCE=1` | Scheduler processes: synchronous MIN and MAX all-reduces of CPU integer tensors of at most 8192 elements (the HiCache, import and transfer lockstep checks) go through memory shared by the ranks of their group instead of gloo, when those ranks are all on one x86-64 host. Other all-reduces keep gloo. Off by default. |
| `SGLANG_SYMMETRIC_ASYNC_IMAGE_RECOVERY=1` | Symmetric mode: a request that a decode retraction sends back to local recompute recovers its prepared images on a background thread instead of in the scheduler loop. It joins recompute once every TP rank has its images; a recovery failure on any rank aborts it on every rank. Off by default. |
| `SGLANG_SYMMETRIC_SHM_CONSENSUS=1` | Symmetric mode: the TP ranks of a scheduler vote on import admission, decode capacity and transfer states through a memory mapping they share instead of their gloo group. Applies when all ranks of the scheduler are on one x86-64 host; otherwise the votes stay on gloo. Off by default. |
| `SGLANG_FAULTHANDLER_SIGUSR2=1` | Diagnostics: when an engine process that loads symmetric mode (the schedulers among them) receives SIGUSR2, it writes the stack of the interrupted thread (normally the main thread, also while it waits inside C code) to stderr at once, and the stacks of all its Python threads when its main thread next runs Python. Default off: SIGUSR2 then ends the process. |
| `SGLANG_TEST_PULL_READ_FAIL_RATE`, `SGLANG_TEST_PULL_READ_TIMEOUT_RATE` | Tests only: the probability that a KV import READ of the decode side fails (every attempt returns -2 without moving data, so the import fails) or times out (the READ is submitted without waiting and reported as -1 with its batch as the fence, so the import is quarantined until that batch ends). The reader logs each injected fault and counts them in `faults_injected` of its `/server_info` record. Default 0. |
| `SGLANG_PEAR_DRAFT_FP8`, `SGLANG_PEAR_DRAFT_FP8_ATTN`, `SGLANG_PEAR_DRAFT_FP8_MAX_ROWS=N` | Run the DFlash drafter's MLP projections (gate_up, down), and its attention projections (qkv, o), on block-scaled FP8 copies of their weights (128 x 128 blocks) through the engine's block-FP8 GEMM, for batches of at most N rows (default 640; larger batches keep BF16). Off by default. Drafts only: the row-parallel projections still sum over the tensor-parallel group, and the verify never reads the copies. |
| `SGLANG_PEAR_DRAFT_VOCAB_SIZE=S`, `SGLANG_PEAR_DRAFT_VOCAB_RANKING=FILE`, `SGLANG_PEAR_DRAFT_FP8_HEAD` | DFlash2 drafts take their candidates from S vocabulary ids instead of all of them: the first S ids of the ranking file (default: the ranking of PEAR's explore outputs, `srt/models/dflash_draft_vocab_pear.json`), split evenly over the tensor-parallel ranks. S is a multiple of the TP size; 0 (default) keeps the whole vocabulary. `SGLANG_PEAR_DRAFT_FP8_HEAD=1` keeps those head rows in block-scaled FP8. The verify keeps the whole head, so outputs keep the target's distribution. |
| `SGLANG_PEAR_QK_NORM_ROPE_GATE_VIEW`, `SGLANG_PEAR_QK_NORM_ROPE_ROWS=MIN:MAX` | Qwen3.5 attention normalizes and rotates q and k without copying the output gate, which stays a strided view of the projection output, with several heads per program when the rank's query and key head counts allow it. The outputs are bit-identical to the default kernel's. Off by default; batches of MIN to MAX rows (default 1:1024) take it. |
| `SGLANG_PEAR_GDN_FUSED_IN_PROJ` | Qwen3.5 GDN layers project batches of at most 1024 rows with one GEMM over the stacked qkvz and ba weights instead of two. cuBLAS can sum it in another order than the two GEMMs (b and a at most row counts), so outputs can differ from the default in their last bits, with the same error against the exact product. Off by default. |
| `SGLANG_PEAR_FUSED_EXPAND_METADATA=1` | Build the FA3 suffix page table and row lengths for packed PEAR trees with up to 64 nodes in a Triton kernel. Off by default. |
| `SGLANG_PEAR_GDN_PACKED_ROWS=1` | With PEAR GDN kernel B and a packed DDTree verify budget, read convolution and gate inputs through the dense-to-packed index map and write each kept output directly to its packed row. Off by default. |
| `SGLANG_PEAR_GDN_STAGED_HOST_BACKUP=1` | With CUDA write-through HiCache, `--hicache-io-backend kernel` and `--hicache-mem-layout page_first`, gather the contiguous layer rows of a GDN temporal checkpoint into one GPU buffer and copy it to its pinned CPU slot. Each TP rank reuses one checkpoint-sized buffer (36 MiB for PEAR TP4). Off by default. |

The features turn on the variables they use, and the engine logs them in one
`Symmetric defaults:` line. Set a variable to `0` to keep it off.

| When | Variables turned on |
|---|---|
| Late decode (`alloc` or `choose`) | `SGLANG_SYMMETRIC_PD_IMPORT_LOCAL_RESERVE=1`, `SGLANG_SYMMETRIC_PD_IMPORT_BUDGET_FRACTION=1.0` |
| Symmetric mode | `SGLANG_PREBUILT_NONBLOCKING_H2D`, `SGLANG_PREFILL_UNSERIALIZE_LOOP`, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1500`, `SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1500`, `SGLANG_RETRACT_BACKUP_MAX_GB=20`; with the peer KV servicer `SGLANG_PEER_KV_PUSH_FAST`; with the host tier on plain TP `SGLANG_HICACHE_PIPELINED_SYNC` and `SGLANG_HICACHE_SKIP_IDLE_SYNC`; with `--kv-events-config` `SGLANG_KV_EVENTS_LAZY_LOAD_BACK`, `SGLANG_KV_EVENTS_LAZY_FAST_BUILD`, `SGLANG_KV_EVENTS_BATCH_PUBLISH` |
| Late decode choice | `SGLANG_SYMMETRIC_IMPORT_L2_RESTORE`, `SGLANG_SYMMETRIC_SKIP_REUSED_PREFIX_PUBLICATION`, `SGLANG_SYMMETRIC_PUBLISH_AFTER_RESULT`, `SGLANG_SYMMETRIC_BUDGET_STANDARD_PD`, `SGLANG_SYMMETRIC_LAUNCH_THREAD`, `SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH`, `SGLANG_HICACHE_DECODE_CLEAR_CONSUMER`, `SGLANG_DECODE_SELECTION_METRICS`; with retention also `SGLANG_KV_SESSION_ADMIT_TAG` |
| Prefill work snapshot | `SGLANG_PREFILL_ROUTING_SNAPSHOT`, `SGLANG_SYMMETRIC_ROUTING_SNAPSHOT`, `SGLANG_PREFILL_ROUTING_SNAPSHOT_MAX_RECORDS=256`, `SGLANG_PREFILL_ROUTING_SNAPSHOT_MAX_BYTES=98304`, `SGLANG_LOAD_SNAPSHOT_SLOT_BYTES=131072` |
| DSA or MLA host dedup | `SGLANG_DSA_HOST_DEDUP_FANOUT=ce_peer` or `SGLANG_MLA_HOST_DEDUP_FANOUT=ce_peer` with `--hicache-io-backend direct --hicache-mem-layout page_first_direct`; on GB300 also `SGLANG_DSA_HOST_DEDUP_LAYER_PARTS=8`, `SGLANG_DSA_HOST_DEDUP_PART_PLAN=hybrid`, `SGLANG_DSA_HOST_DEDUP_STREAM_REDRAW=1`; with DSA dedup `SGLANG_DSA_HOST_DEDUP_SHARED_VERIFY=0`. Set the fan-out variable to `nccl` for the NCCL broadcast with `--hicache-io-backend kernel --hicache-mem-layout page_first`. |

A variable turned on this way that the model or the scheduler loop does not support, such as
the L2 restore on DeepSeek-V4, is turned off again with a log line.

## Router (`sgl-router`)

### Required

| Flag | Description |
|---|---|
| `--model-id NAME` | The served model name. The router serves one model. |
| `--tokenizer-path PATH` | Local `tokenizer.json` or a Hugging Face repo id. |
| `--policy symmetric_pd` | Pick a P and a D for every request over symmetric workers. |
| `--symmetric-pd-worker URL,BOOTSTRAP_PORT,P_WEIGHT,D_WEIGHT` | One per worker. The weights set the starting role: `1,0` prefill, `0,1` decode; `0` excludes the worker from that leg. |
| `--kv-indexer-url URL` | The KV directory's query URL (`query_url` in the indexer's `ready.json`). |
| `--kv-worker-map JSON` | Maps indexer instance IDs to workers and their peer KV servicers: `[{"id": 20001, "url": "...", "servicer": "host:18100"}]`. |
| `EVOLVING_INFRA_PREPARED_CONFIG=FILE` | Prepared-path contracts (environment variable). See [Prepared path](#prepared-path-config). |

### On by default with `--policy symmetric_pd`

`--symmetric-pd-preset paper` (the default) sets these when the flags leave them unset. A flag
that is given wins.

| Feature | Flags it sets |
|---|---|
| Prefill placement by predicted time to first token, with peer pulls | `--symmetric-pd-p-select cost-function`, `--symmetric-pd-pull-hint`, `--symmetric-pd-pull-from-any-holder`, `--kv-pull-hint-min-incremental-tokens 512`, `--prefill-poll-ms 100`. On when `--kv-indexer-url` is set and `--kv-worker-map` names the servicers; otherwise `cache-first` |
| Prefill completion forecast and global queue (with the cost function) | `--prefill-wait forecast`, `--global-queue`, `--global-queue-room forecast`, `--forecast-next-pass-lag`, `--move-margin 0`, `--max-state-age-ms 5000`, and the error table built into the router. The paper's runs used `--prefill-wait tokens --global-queue=false`; the GLM-5.2 and DeepSeek-V4-Flash configs pin these |
| Late decode choice | `--pd-late-decode choose --pd-late-decode-rule fit_req --pd-late-decode-candidates all --pd-late-decode-local off --pd-late-decode-fit-native --pd-native-decode-state` |
| KV session retention | `--symmetric-pd-kv-session-retention`; `--symmetric-pd-no-kv-session-retention` keeps it off when the engine runs without retention |
| Placement basics | `--symmetric-pd-force-split`, `--symmetric-pd-d-select round-robin`, `--symmetric-pd-load-poll-ms 100`, `--symmetric-pd-import-cache-policy retain` (a D may become a P later, so imported KV follows the host write policy), `--kv-indexer-timeout-ms 200` |

### Tuning

| Flag | Description |
|---|---|
| `--symmetric-pd-defer-decode-body-ms N` | Send the prompt to the decode worker the prefill worker confirms. For prepared requests the distributed tokenizer waits on the router’s authenticated decode admission endpoint before it uploads the body. After N ms without confirmation, eligible candidates can receive the original upload. Omit the flag for eager delivery. Set N below the engine's early-control retention time. |
| `--copy-price X\|auto` | Price per fetched token of the second copy a KV fetch creates (default 4.6). `auto` measures it while serving; `--copy-price-min`, `-max` and `-fallback` bound it and give the value before the first measurement. |
| `--prefill-rate-tokens-per-s R\|auto` | Prefill tokens one P computes per second, which turns wait and fetch time into tokens (default 13500). `auto` measures it. |
| `--fetch-fixed-ms N`, `--fetch-ms-per-100k-tokens N` | Time of one KV fetch: a fixed part (default 450 ms) and a part per 100k fetched tokens (default 100 ms). |
| `--prefill-wait tokens\|forecast` | Where a P's wait comes from. `tokens`: the router's count of uncached tokens routed to it. `forecast` (the preset's default): the prefill completion forecast from the engine's reported state, which also fits a model whose prefill time is not proportional to tokens (images). A P that cannot have a forecast (chunk or page size outside the error table, no routing snapshot) is placed exactly as with `tokens`, with a warning naming the reason. |
| `--forecast-error-table FILE` | The forecast's error bounds (schema `forecast-error-table.v2`). Default: the table built into the router, fitted for engines with 8192-token chunks and 64-token pages; a P with another chunk or page size has no forecast. |
| `--forecast-fit FILE`, `--forecast-push-port PORT`, `--forecast-next-pass-lag[=false]`, `--max-state-age-ms N`, `--move-margin M` | Forecast settings: offline step-model constants in place of the online fits (needed for a P that is never idle), the port of the engines' state push (engine `SGLANG_PREFILL_STATE_PUSH_PORT`), the lag of a request's next pass, the oldest engine state the forecast uses (default 1500 ms; 5000 with the preset), and how far a gain must exceed the forecast's error bound before a request leaves the worker that holds its cache (default 1; 0 with the preset). |
| `--global-queue[=false]`, `--global-queue-room tokens\|forecast` | Hold a request that no P is bound to in one router queue until its cheapest P has room, by queued tokens or also by the forecast drain time. On with the preset. |
| `--prefill-poll-ms N` | How often the router reads each P's prefill progress (default 100). |
| `--placement-trace FILE` | Write every placement decision to a new JSONL file (schema `placement-trace.v1`). |
| `--symmetric-pd-p-select cache-first\|cost-function` | `cache-first`: the worker with the best cache hit unless it is overloaded. `cost-function`: the lowest predicted wait plus compute plus pull cost. See [Placement](placement.md). |
| `--pd-late-decode-rule fit_req\|d1` | How late decode choice picks D. Late decode choice applies to `/v1/completions` and `/v1/chat/completions`; a native `/generate` request gets its D at arrival. A chat request with `n` above 1 is refused, as a batch prompt is. |
| `--chat-tools-tokenize` | A chat request with `tools` is placed on token ids from an engine's `/v1/tokenize` (prompt length, KV directory query, pull hint). The router's chat encoder renders messages only, so without the flag such a request matches no cached prefix. The ids are not forwarded to the engine; a tokenize that fails or takes over 3 s leaves the request placed as without the flag. Off by default; the configs in `examples/agents` turn it on. |

### Reproduction flags

These flags are hidden from `--help`. They reproduce or compare runs and are not needed to serve.

| Flag | Description |
|---|---|
| `--symmetric-pd-decision-replay FILE`, `--symmetric-pd-decision-replay-header NAME` | Replay the per-request (P, D) choices of a reference run, keyed by the routing-key header. |
| `--pd-decision-replay FILE`, `--pd-decision-replay-header NAME` | The same for the traditional P/D path (not `--policy symmetric_pd`). |
| `--symmetric-pd-trace-session-moves` | Add a `session_move` record to the placement trace for each request with a session identity. |
| `--symmetric-pd-w-hit`, `--symmetric-pd-w-backlog`, `--symmetric-pd-w-role`, `--symmetric-pd-w-xfer`, `--symmetric-pd-w-dload` | Weights of `--symmetric-pd-p-select score`. |
| `--gateway-ca-cache-threshold`, `--gateway-ca-balance-abs-threshold`, `--gateway-ca-balance-rel-threshold`, `--gateway-ca-eviction-interval-secs`, `--gateway-ca-max-tree-size` | The sgl-model-gateway cache-aware baseline (`--policy gateway_cache_aware` or `--symmetric-pd-p-select gateway-cache-aware`). |
| `--pd-late-decode-local off` | Accepted for command lines of sgl-model-gateway; only `off` is supported. |

### Dynamic P/D

| Flag | Description |
|---|---|
| `--symmetric-pd-external-role-control` | Accept role changes on `PUT /symmetric_pd/roles`. Needed by the [planner](dynamic-pd.md). |
| `EVOLVING_INFRA_ROLE_CONTROL_TOKEN_FILE=FILE` | Token the role API requires (environment variable; at least 32 characters). |
| `--symmetric-pd-role-drain-timeout-secs N` | How long a worker moving from decode to prefill waits for its decode legs before moving them elsewhere (default 5). |

### Timeouts

| Flag | Description |
|---|---|
| `--request-timeout-secs`, `--stale-request-timeout-secs` | Agent requests with long contexts can run for many minutes. The benchmarks use 3600. |

<a id="prepared-path-config"></a>

## Prepared path

The frontend and the router share one contract per model configuration: page size, EAGLE or not,
model path and cache namespace must match on both sides and match the engines.

Router (`EVOLVING_INFRA_PREPARED_CONFIG`):

```json
{"callback_url": "http://router:30900/symmetric_pd/events", "max_inflight": 4096,
 "contracts": {"dsv4": {"page_size": 256, "is_eagle": false, "model_path": "/models/dsv4", "cache_namespace": null}}}
```

| Key | Description |
|---|---|
| `max_inflight` | Prepared executions the router holds at once; a plan beyond it is refused. |
| `decode_unresolved_expire_secs` | A decode leg reported failed or cancelled without the engine's confirmation ends after this long without a callback (default 300; 0 = never). |
| `silent_expire_secs` | A claimed execution without any callback for this long is treated as abandoned by its frontend: its decode leg ends, and its prefill reservation leaves once the prefill worker no longer lists the request (default 7500; 0 = never). Keep it above the frontend's `request_timeout_seconds`. |

Frontend (`python -m evolving_infra.router.frontend --config FILE`):

| Key | Description |
|---|---|
| `config_id` | The contract name in the router config. |
| `model_path`, `page_size`, `is_eagle`, `cache_salt` | Must match the contract (`cache_salt` matches `cache_namespace`). |
| `tokenize_endpoint` | An engine's `/tokenize`. |
| `targets` | Every engine `/generate` URL the frontend may send to, mapped to the `config_id`. |
| `hash_mode` | `dynamo`: hash pages the way the KV directory does. |
| `callback_targets` | Must contain the router's `callback_url`. |
| `context_length`, `max_staging_bytes`, `ttl_seconds` | Input size limit, memory for staged inputs, and how long an unused prepared input is kept. |
| `p_image_dedup` | `true`: a prefill upload carries only the images this tokenizer has not yet sent to that prefill worker (`prepared_image_indices` names their layout positions). The worker fetches an omitted image from `public_url` only when its tokens fall outside the reused prefix. Default `false`: every upload carries every image. |
| `request_timeout_seconds` | Limit on one request including its whole streamed output (default 7200). |

Run one frontend per client process.

## KV directory (`evolving_infra.router.indexer`)

One JSON file: `model_name`, `block_size` (the engine page size), `eagle`, the indexer and query
ports, and one entry per worker with its `instance_id` (the `id` in `--kv-worker-map`) and the
engine's KV event endpoints. The [quickstart](quickstart.md#2-start-the-kv-directory) has a
complete example.

## Planner

See [Dynamic P/D](dynamic-pd.md#configuration).

## Launcher config

`evolving-infra serve --config <file>` reads one YAML file ([`examples/`](../examples/README.md)).
The launcher detects GPUs and RDMA NICs, lays out the ports and passes the presets; the file
holds what it cannot detect.

| Key | Meaning | Default |
|---|---|---|
| `model` | model directory, the same path on every host; holds `tokenizer.json` | required |
| `served_model_name` | the model name clients send | the directory's name, lower case |
| `page_size` | KV block size of engine, router and KV directory | 64 |
| `context_length` | maximum prompt length | 1048576 for the frontend |
| `gpus_per_worker` | TP size of one worker | all GPUs of a host; half of them on a single host |
| `prefill_workers` | workers that start as prefill | half of the workers |
| `retention` | KV session retention in the router; `false` when the engine runs without retention | `true` |
| `tokenizer` | the `tokenizers` file the router reads | `<model>/tokenizer.json` |
| `engine_env` | environment variables of every engine | none |
| `frontend` | settings added to the tokenizer frontend's config: `image_config` for image input, body and staging limits | none |
| `gateway` | start the agent gateway for coding-agent harnesses on port 30800 (`evolving_infra/router/gateway`); `host` is its bind address | off; `host` 127.0.0.1 |
| `engine_args`, `router_args` | flags appended to every engine and to the router | `--trust-remote-code`; none |
| `planner` | planner arguments ([Dynamic P/D](dynamic-pd.md)); used with `--planner` | none |
| `base` | another config file to start from; `engine_args` and `router_args` replace the base's options of the same name, including their values | none |

Both argument lists accept `--name=value` and separate tokens such as
`[--page-size, '64']`. A child option replaces the base option together with all
of its value tokens. Other options and their values keep their order. A value
in either form that names a file relative to the current directory is passed as
that file's full path, because the processes run in the work directory.

`examples/slurm/submit.py` also reads `benchmarks` (a map of name to replay: `workload`,
`concurrency`, `duration`, `warmup`, `prefill_workers`; `processes` and `shards` for several
client processes; `router_args`, `engine_args` and `planner` added to the served config for
that benchmark) and `slurm` (site settings).

When the stack is ready the first host writes `READY` and `stack.json` (router and tokenizer
URLs, model, block size, GPU and worker counts) to its work directory;
`benchmarks/replay/run_trie.py stack=<work dir>` reads it.
