# KV Retention

An agent pauses between turns for tool calls or user input, then comes back with the same context
plus a little more. Plain LRU eviction treats that context like any other cache entry and often
evicts it during the pause. KV retention lets the router tell the engines which context agents
still need, so the engines evict unreferenced KV first.

The engine takes retention on a FULL-only, FULL+SWA or PEAR FULL+MAMBA cache tree. The symmetric preset turns it on
for models with a FULL-only tree (GLM-5.2, Kimi-K2.6) and for DeepSeek-V4 (FULL+SWA). Another model
with sliding-window layers needs `--enable-kv-session-retention` on its engines. PEAR also needs
that flag and `SGLANG_PEAR_GDN_CACHE=1`. For late decode placement, use import policy `retain`
so the selected decode worker writes its imported pages and checkpoints through to host memory.

## Use it

For the PEAR Modal launcher, set `kv_session_retention` to `true` in the plan or phase.
The launcher enables retention on the router and workers, selects the `retain` import policy
and configures the replay client to end each branch. A phase setting takes precedence over the plan.

For the other models enabled by the symmetric preset, engines enable `--enable-kv-session-retention`
with a write-through host tier, and `--policy symmetric_pd` enables `--symmetric-pd-kv-session-retention`
on the router. With late decode placement the engine also enables `SGLANG_KV_SESSION_ADMIT_TAG`,
so the selected decode worker records the branch. An engine with retention disabled ignores session tags.

Clients tag every request with `x-agent-context` and end each branch with
`POST /kv_sessions/end` (below).

## How it works

**Identity.** Each request carries `x-agent-context: {"agent_id", "subagent_id",
"request_id"}`. A sub-agent is one branch of an agent's trajectory; one branch is one session.
The router derives a session key from the identity. Cache salt and prefix hashes do not change.

**Reference.** The router adds a `kv_session` tag `{session_id, version}` to the P leg (and to
the D leg when late D is off). The engine records one reference per session on the committed
context. Host pages that some session references are evicted after unreferenced ones. Among
referenced pages, the session predicted to return last goes first: the engine estimates the
remaining idle time from how long the session has been idle, and treats a session idle for 150 s
or longer as finished. `SGLANG_KV_SESSION_RETENTION_ORDER=lru` orders them by last access
instead. The version moves forward on every new request of the branch and whenever its P changes.

On a FULL+SWA tree the host keeps sliding-window (SWA) copies in a pool of their own, and a
session resumes only from the window that ends its context. Pressure on that pool frees SWA copies
in the same order, with one more rule: the windows that live sessions resume from go last. A
session counts as ready on a worker once that window is on the host with the FULL copy.

For PEAR, a worker can resume at a page boundary once the host holds the KV pages from the
root through that boundary and the GDN state for that exact boundary. A later checkpoint
cannot restore an earlier token. The worker keeps the state at a referenced input boundary
and at the branch's latest cached endpoint while pruning older intermediate states. Several
branches can share a checkpoint. Releasing the last reference makes an intermediate state
eligible for ordinary pruning. Both host KV and GDN slot pressure use the session order.

Each eviction call ranks every host candidate. `SGLANG_KV_SESSION_HOST_EVICT_MIN_FRACTION` (default
0) makes a call free at least that fraction of the host pool, so that a large host tier is ranked
less often; the DeepSeek-V4 H200 configs set 0.01.

**Moving a session.** When a branch's next request goes to a different P, the old worker keeps
its copy until the new P reports the full context ready. Then the router releases the old
reference. A missing reply keeps the extra copy; KV is never released early.

**Ending a branch.** When a branch finishes, the client calls:

```bash
curl -X POST http://router:30900/kv_sessions/end -H 'Content-Type: application/json' \
  -d '{"agent_id": "task-42", "subagent_id": 0}'
```

The router sends `end` to every engine that held the session. A router without retention
refuses this call, so leave it off in the client too.

**Control messages.** The router batches `status`, `release` and `end` operations to each engine
(`POST /kv_session/control`) in the background. Each is fenced by the session version and the
engine's boot ID, so a late or repeated message cannot drop a newer reference or touch a
restarted engine. Role changes release a drained worker's references the same way.
