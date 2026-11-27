# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Checks over a finished PEAR plan phase (rank 0's run directory).

  python3 pear_checks.py hits --phase DIR --client NAME [--workers w00 w01]
  python3 pear_checks.py accept DIR...
  python3 pear_checks.py peers --phase DIR
  python3 pear_checks.py memory --phase DIR
  python3 pear_checks.py returns --phase DIR [DIR...] [--replay DIR]
  python3 pear_checks.py faults --phase DIR [DIR...]
  python3 pear_checks.py gpu-maps [--proc /proc]
  python3 pear_checks.py loads-sample --url URL --out FILE [--period S] [--pid-file FILE]
  python3 pear_checks.py records --phase DIR --replay DIR --skip-s S --window-s W [--loads FILE]

peers: per worker, the peer KV servicer's lookups counted by operation and refusal reason
(peer-trace/<w>/owner) and the peer KV reader's records counted by event and verdict
(peer-trace/<w>/reader).

memory: for a phase run with "gpu_monitor", every GPU's peak used memory, its total and the least
headroom (total minus peak, MiB) from the 250 ms nvidia-smi samples, and per worker the engine's own
numbers: the resolved mem_fraction_static, the KV pool in tokens, the free memory when serving started
(available_gpu_mem) and any out-of-memory error.

returns: every D->P host return of a phase (the engines' "host_return event=..." lines, joined by
oid; give the phase directory of every node): its outcome or the reason P declined it, the quantiles
of its four steps (D queued -> D host copy and P notified -> P import start -> P import done), and
the conversation's next turn: when it reached the worker that ran its prefill (that worker's request
trace; a late-D candidate receives the request earlier), the share of next turns that arrived before
the return landed, where those returns were then and how long they still took, and the next turns'
TTFT (client, with --replay), time to prefill done and P hit for turns that came first against
turns that came after the landing. The next turn is the next generate event of the same Trie
episode copy (--replay, the replay step's directory) or, without it, the next "<task>-t<turn>"
request id.

hits: for every turn after a task's first, the prefix it shares with the previous turn (the
previous prompt and output, L = prompt_tokens + completion_tokens of that turn), the page-aligned
part of it (floor(L / 256) * 256), and what the engines served from cache for the turn, read from
the per-request scheduler traces of the phase's workers (req_trace*.jsonl: device, host and
storage hits; storage = pulled from a peer). With --prefill, a turn reused the previous output
when one of those workers served at least floor(L / 256) * 256 - 256 tokens from cache (the last
page holds the turn boundary) and more than the previous prompt; a decode worker's own hits
(its local reuse of imported context) do not count.

accept: accepted tokens per verify step of each fixed_batch_client run (outputs.jsonl spec counters).

faults: a run with injected READ faults (SGLANG_TEST_PULL_READ_*_RATE): per worker and TP rank the
injected failures and timeouts, the quarantines (with and without a transport fence), their
recoveries and the imports that ended (engine logs); the transfers with an injected fault against
the transfers whose import ended, the D-legs the router moved to a new pair after a failed import
(router.log), the resumed requests the router placed (router-placement.jsonl, request ids
m<sent>-<id>) and the resumes the distributed tokenizer logged (t*.log, pd_resumed).

gpu-maps (while the engines run): per engine (a process running decoupled_engine.launch_server, named
by its --port) every process of its tree with the device files (/dev/nvidiaN) it maps, and the table
from device file number to node GPU index (NVML's minor numbers; the two numberings differ).
nvidia-smi in a container reports no process ids, and every process holds the device files open, so
the memory maps are where this shows.

loads-sample (while the engines run, in the background): every --period seconds one JSON line
{"at": unix time, "load": ...} with an engine's first /v1/loads entry (sections core, disagg and
queues: running and waiting requests, KV use, the symmetric import queue), or {"at", "error"} when
the engine does not answer within 5 s. It runs until killed; --pid-file gets its process id, so a
plan step stops it with `kill $(cat FILE)` instead of a pattern that also matches the step's shell.

records: what a long replay records beyond score.py: the end-to-end latency p50 by score.py's rule
(completed requests admitted in the score window, warm-start requests left out, completion minus
request start) with p95 and p99 computed the same way (they equal score.py's); the decode engine's
running requests, waiting requests, imports (KV arriving: active; waiting to start: bound; late-D
candidates no P has bound yet: deferred), retracted requests and KV use over the replay and over the
score window (the loads-sample file, default <phase>/d-load.jsonl); and per engine log the PyTorch
allocator's retry warnings (lines with "failed with OOM", the count the Dynamo baseline reports),
out-of-memory lines, tracebacks and scheduler exceptions.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
import urllib.request

PAGE = 256


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def traces(phase_dir: str, workers) -> dict:
    """rid -> {worker: record} from every worker's req_trace (the router may suffix rids)."""
    out: dict = {}
    for w in workers:
        for path in glob.glob(os.path.join(phase_dir, "sched-trace", w, "req_trace*.jsonl")):
            for rec in read_jsonl(path):
                out.setdefault(rec["rid"], {})[w] = rec
    return out


def find(rid_map: dict, rid: str) -> dict:
    if rid in rid_map:
        return rid_map[rid]
    hits = {}
    for key, recs in rid_map.items():
        if key.startswith(rid) or rid in key:
            hits.update(recs)
    return hits


def hits(phase_dir: str, client: str, workers, prefill=None) -> dict:
    run = json.load(open(os.path.join(phase_dir, client, "run.json")))
    outs = {r["id"]: r for r in read_jsonl(os.path.join(phase_dir, client, "outputs.jsonl"))}
    reqs = read_jsonl(run["requests"])
    field = run.get("session_field") or "episode"
    rid_map = traces(phase_dir, workers)
    rows, prev = [], {}
    for req in reqs:
        task = req[field]
        out = outs.get(req["id"])
        if out is None:
            prev.pop(task, None)
            continue
        recs = find(rid_map, req["id"])
        row = dict(id=req["id"], prompt_tokens=out.get("prompt_tokens"), completion_tokens=out.get("completion_tokens"),
                   served={w: dict(cached=r.get("cached_tokens"), device=r.get("cached_tokens_device"),
                                   host=r.get("cached_tokens_host"), storage=r.get("cached_tokens_storage"),
                                   input_len=r.get("input_len"), output_len=r.get("output_len"))
                           for w, r in recs.items()})
        if task in prev:
            p = prev[task]
            shared = int(p["prompt_tokens"]) + int(p["completion_tokens"])
            row.update(shared_with_previous=shared, page_aligned=shared // PAGE * PAGE)
            cached = max([s.get("cached") or 0 for w, s in row["served"].items()
                          if prefill is None or w in prefill] or [0])
            row["reused_previous_output"] = cached >= shared // PAGE * PAGE - PAGE and cached > int(p["prompt_tokens"])
        rows.append(row)
        prev[task] = out
    follow = [r for r in rows if "shared_with_previous" in r]
    return dict(turns=rows, followups=len(follow), reused_previous_output=sum(bool(r["reused_previous_output"]) for r in follow))


def accept(dirs) -> list:
    res = []
    for d in dirs:
        rows = read_jsonl(os.path.join(d, "outputs.jsonl"))
        v = [r for r in rows if r.get("spec_verify_ct")]
        steps = sum(r["spec_verify_ct"] for r in v)
        res.append(dict(run=d, requests=len(rows), output_tokens=sum(len(r.get("output_ids") or []) for r in rows),
                        verify_steps=steps,
                        accepted_per_step=round(sum(r["spec_num_correct_drafts"] + r["spec_verify_ct"] for r in v)
                                                / max(1, steps), 4)))
    return res


def peers(phase_dir: str) -> dict:
    out: dict = {}
    for side, fields in (("owner", ("op", "refused_reason")), ("reader", ("event", "verdict"))):
        for path in sorted(glob.glob(os.path.join(phase_dir, "peer-trace", "*", side, "*.jsonl"))):
            w = path.split(os.sep)[-3]
            counts = out.setdefault(w, {}).setdefault(side, {})
            for rec in read_jsonl(path):
                key = " ".join(str(rec.get(f)) for f in fields)
                counts[key] = counts.get(key, 0) + 1
    return out


def memory(phase_dir: str) -> dict:
    gpus: dict = {}
    for path in sorted(glob.glob(os.path.join(phase_dir, "gpu-mem-node*.log"))):
        node = os.path.basename(path)[len("gpu-mem-node"):-len(".log")]
        for line in open(path, errors="replace"):
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 4 or not parts[1].isdigit():  # timestamp, GPU, used, total[, utilization]
                continue
            g = gpus.setdefault(f"node{node}/gpu{parts[1]}", dict(peak_mib=0, total_mib=int(parts[3]), samples=0))
            g["peak_mib"] = max(g["peak_mib"], int(parts[2]))
            g["samples"] += 1
    for g in gpus.values():
        g["headroom_mib"] = g["total_mib"] - g["peak_mib"]
    engines = {}
    for path in sorted(glob.glob(os.path.join(phase_dir, "w*.log"))):
        text = open(path, errors="replace").read()
        found = lambda pattern: re.findall(pattern, text)  # noqa: E731
        engines[os.path.basename(path)[:-4]] = dict(
            mem_fraction_static=(found(r"mem_fraction_static': ([0-9.]+)") or [None])[0],
            kv_pool_tokens=(found(r"max_total_num_tokens=(\d+)") or [None])[0],
            available_gpu_mem_gb=(found(r"available_gpu_mem=([0-9.]+) GB") or [None])[0],
            intermediate_state_gb=(found(r"intermediate_ssm_state_cache size: ([0-9.]+)GB") or [None])[0],
            out_of_memory=len(found(r"OutOfMemoryError|CUDA out of memory")),
        )
    return dict(gpus=gpus, engines=engines)


HOST_RETURN = re.compile(r"host_return event=(\w+) oid=(\S+) (.*?) ?t_ms=(\d+)")


def _pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q / 100 * len(xs)))], 3) if xs else None


def _quantiles(xs) -> dict:
    return {q: _pct(xs, q) for q in (50, 90, 99)}


def returns(phase_dirs, replay_dir=None) -> dict:
    """Every D->P host return of a phase and the conversation's next turn (see the module docstring)."""
    events: dict = {}
    prefills: dict = {}  # rid -> the record of the worker that ran its prefill
    for d in phase_dirs:
        for path in glob.glob(os.path.join(d, "w*.log")):
            for line in open(path, errors="replace"):
                m = HOST_RETURN.search(line)
                if m:
                    event, oid, rest, t_ms = m.groups()
                    fields = dict(kv.split("=", 1) for kv in rest.split() if "=" in kv)
                    events.setdefault(oid, {})[event] = dict(fields, t=int(t_ms) / 1000)
        for path in glob.glob(os.path.join(d, "sched-trace", "*", "req_trace*.jsonl")):
            for rec in read_jsonl(path):
                # A late-D candidate receives the request when the router places it, before its P
                # does; the turn reaches its prefill worker when that worker receives it.
                if (rec.get("num_prefill_chunks") or 0) < 1 or not rec.get("prefill_finished_time") \
                        or rec.get("scheduler_recv_time") is None or rec.get("mono_to_unix") is None:
                    continue
                arrive = rec["scheduler_recv_time"] + rec["mono_to_unix"]
                done = rec["prefill_finished_time"] + rec["mono_to_unix"]
                if rec["rid"] not in prefills or arrive < prefills[rec["rid"]]["arrive"]:
                    prefills[rec["rid"]] = dict(arrive=arrive, prefill_done_s=done - arrive,
                                                cached=rec.get("cached_tokens") or 0)
    following, ttft = {}, {}
    if replay_dir:
        copies: dict = {}
        for i, path in enumerate(sorted(glob.glob(os.path.join(replay_dir, "trie-lifecycle-*.jsonl")))):
            for e in read_jsonl(path):
                r = e["request"]
                if e["event"] == "CLIENT_ADMIT":
                    copies.setdefault((i, r.get("trace_id_hash"), r.get("cycle_id")), []).append(
                        (r.get("event_index"), r["experiment_request_id"]))
                elif e["event"] == "CLIENT_COMPLETE":
                    timing = (e.get("attrs") or {}).get("client_timing") or {}
                    s, f = timing.get("request_start_ts_ns"), timing.get("first_parsed_token_ts_ns")
                    if s and f:
                        ttft[r["experiment_request_id"]] = (f - s) / 1e9
        for turns in copies.values():
            turns.sort()
            following.update({a[1]: b[1] for a, b in zip(turns, turns[1:])})
    rows = []
    for oid, ev in events.items():
        q, nt, st, done = (ev.get(k) for k in ("queued", "notified", "import_started", "import_done"))
        row = dict(oid=oid, rid=q and q.get("rid"), status=done and done.get("status"),
                   loaded=done and int(done.get("loaded", 0)))
        for name, a, b in (("host_copy_s", q, nt), ("to_import_s", nt, st), ("import_s", st, done),
                           ("landed_s", q, done)):
            if a and b:
                row[name] = b["t"] - a["t"]
        rid = row["rid"]
        nxt = following.get(rid)
        if nxt is None and rid and re.fullmatch(r".*-t\d+", rid):
            stem, turn = rid.rsplit("-t", 1)
            nxt = f"{stem}-t{int(turn) + 1:0{len(turn)}d}"
        if q and done and nxt in prefills:
            p = prefills[nxt]
            row.update(next_turn=nxt, next_turn_after_landing_s=p["arrive"] - done["t"],
                       next_turn_prefill_done_s=p["prefill_done_s"], next_turn_hit=p["cached"],
                       next_turn_ttft_s=ttft.get(nxt))
            if p["arrive"] < done["t"]:  # where the return was when the turn arrived
                row["stage_at_arrival"] = ("D host copy" if nt is None or p["arrive"] < nt["t"] else
                                           "notified, P not importing" if st is None or p["arrive"] < st["t"]
                                           else "P import")
        rows.append(row)
    statuses: dict = {}
    for r in rows:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    paired = [r for r in rows if r["status"] == "complete" and "next_turn_after_landing_s" in r]
    early = [r for r in paired if r["next_turn_after_landing_s"] < 0]
    normal = [r for r in paired if r["next_turn_after_landing_s"] >= 0]
    stages: dict = {}
    for r in early:
        stages[r["stage_at_arrival"]] = stages.get(r["stage_at_arrival"], 0) + 1

    def turns(rs):
        return dict(n=len(rs), ttft_s=_quantiles([r["next_turn_ttft_s"] for r in rs if r.get("next_turn_ttft_s")]),
                    prefill_done_s=_quantiles([r["next_turn_prefill_done_s"] for r in rs]),
                    hit_tokens_p50=_pct([r["next_turn_hit"] for r in rs], 50))

    return dict(returns=len(rows), outcomes=statuses,
                segments_s={name: _quantiles([r[key] for r in rows if key in r and r["status"] == "complete"])
                            for name, key in (("D queued -> D host copy, P notified", "host_copy_s"),
                                              ("P notified -> P import start", "to_import_s"),
                                              ("P import start -> P import done", "import_s"),
                                              ("D queued -> P import done", "landed_s"))},
                next_turn_paired=len(paired), next_turn_first=len(early),
                next_turn_first_share=round(len(early) / len(paired), 4) if paired else None,
                stage_at_arrival=stages,
                still_to_land_s=_quantiles([-r["next_turn_after_landing_s"] for r in early]),
                next_turn_first_turns=turns(early), return_first_turns=turns(normal), rows=rows)


_RANK = r"\[[^\]]* TP(\d+)\] "
_INJECTED = re.compile(_RANK + r"pull reader: transfer (\d+) \([^)]*\) READ fault injected: (\w+)")
_QUARANTINED = re.compile(_RANK + r"pull reader: transfer (\d+) quarantined \((transport fence kept|no transport fence)\)")
_RECOVERED = re.compile(_RANK + r"pull reader: transfer (\d+) recovered from quarantine")
_ENDED = re.compile(_RANK + r"symmetric-pd import rid=(\S+) transfer_id=(\d+) failed \((.*)\); (.*)$")


def faults(phase_dirs) -> dict:
    workers, injected, ended, migrations, resumed, tokenizer_resumes = {}, set(), set(), set(), set(), set()
    for phase_dir in phase_dirs:
        for path in sorted(glob.glob(os.path.join(phase_dir, "w*.log"))):
            ranks = workers.setdefault(os.path.basename(path)[:-4], {})
            row = lambda rank: ranks.setdefault(f"TP{rank}", dict(  # noqa: E731
                injected_fail=0, injected_timeout=0, quarantined=0, quarantined_without_fence=0,
                recovered=0, imports_ended=0, ended_for_resume=0))
            for line in open(path, errors="replace"):
                if m := _INJECTED.search(line):
                    row(m[1])[f"injected_{m[3]}"] += 1
                    injected.add(int(m[2]))
                elif m := _QUARANTINED.search(line):
                    row(m[1])["quarantined"] += 1
                    row(m[1])["quarantined_without_fence"] += m[3] == "no transport fence"
                elif m := _RECOVERED.search(line):
                    row(m[1])["recovered"] += 1
                elif m := _ENDED.search(line):
                    row(m[1])["imports_ended"] += 1
                    row(m[1])["ended_for_resume"] += m[5].startswith("ending the D-leg")
                    ended.add(int(m[3]))
        router_log = os.path.join(phase_dir, "router.log")
        if os.path.exists(router_log):
            for line in open(router_log, errors="replace"):
                if "D-leg ended by a failed KV import migrates" in line:
                    migrations.add((re.findall(r"rid=(\S+)", line) or [line])[0])
        placement = os.path.join(phase_dir, "router-placement.jsonl")
        if os.path.exists(placement):
            for line in open(placement, errors="replace"):
                resumed.update(re.findall(r'"(m\d+-[^"]+)"', line))
        for path in glob.glob(os.path.join(phase_dir, "t*.log")):  # the distributed tokenizer
            for line in open(path, errors="replace"):
                if "pd_resumed rid=" in line:
                    tokenizer_resumes.add(re.findall(r"resumed_rid='([^']+)'", line)[0] if "resumed_rid='" in line else line)
    return dict(workers=workers, injected_transfers=len(injected), ended_transfers=len(ended),
                injected_not_ended=sorted(injected - ended)[:20], ended_not_injected=sorted(ended - injected)[:20],
                router_migrations=len(migrations), resumed_requests=len(resumed),
                tokenizer_resumes=len(tokenizer_resumes))


LOADS_QUERY = "/v1/loads?include=core,disagg,queues"


def _fetch_load(url: str) -> dict:
    with urllib.request.urlopen(url + LOADS_QUERY, timeout=5) as r:
        return json.load(r)["loads"][0]


def sample_loads(url: str, out: str, period: float = 2.0, pid_file: str | None = None,
                 count: int | None = None, fetch=_fetch_load) -> None:
    """loads-sample: one line per `period` seconds until killed (or `count` lines)."""
    if pid_file:
        with open(pid_file, "w") as f:
            f.write(str(os.getpid()))
    n = 0
    with open(out, "a") as f:
        while count is None or n < count:
            t = time.time()
            row: dict = {"at": t}
            try:
                row["load"] = fetch(url)
            except Exception as e:  # noqa: BLE001 - a busy engine may not answer in time
                row["error"] = repr(e)[:300]
            f.write(json.dumps(row) + "\n")
            f.flush()
            n += 1
            if count is None or n < count:
                time.sleep(max(0.0, period - (time.time() - t)))


def _score_pct(xs, p):
    """benchmarks/replay/score.py's percentile: no interpolation, no rounding, None left out."""
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


def replay_window(replay_dir: str, skip_s: float, window_s: float) -> dict:
    """score.py's window (it opens skip_s after the first lifecycle event of any Trie process and
    lasts window_s), the replay's first and last event, and the end-to-end latency of the window's
    completed requests by score.py's rule."""
    files = sorted(glob.glob(os.path.join(replay_dir, "trie-lifecycle-*.jsonl")))
    firsts, lasts = [], []
    admits, ends, completes = {}, {}, {}
    for i, path in enumerate(files):
        last = None
        with open(path) as f:
            for n, line in enumerate(f):
                e = json.loads(line)
                rid, kind, ts = (i, e["request"]["experiment_request_id"]), e["event"], e["ts_ns"]
                if n == 0:
                    firsts.append(ts)
                last = ts
                if kind == "CLIENT_ADMIT":
                    admits[rid] = (ts, bool(e["attrs"].get("warmup")))
                elif kind == "CLIENT_COMPLETE":
                    completes[rid], ends[rid] = e["attrs"], ts
                elif kind == "REQUEST_FAILED":
                    ends[rid] = ts
        if last is not None:
            lasts.append(last)
    if not firsts:
        raise ValueError(f"no lifecycle events in {replay_dir}")
    start = min(firsts) + int(skip_s * 1e9)
    end = start + int(window_s * 1e9)
    e2e = []
    for r, (ts, warm) in admits.items():
        if start <= ts < end and not warm and r in completes:
            s = (completes[r].get("client_timing") or {}).get("request_start_ts_ns")
            e2e.append((ends[r] - s) / 1e9 if s else None)
    return dict(replay_start_s=min(firsts) / 1e9, replay_end_s=max(lasts) / 1e9, window_start_s=start / 1e9,
                window_end_s=end / 1e9, e2e_n=sum(1 for x in e2e if x is not None),
                e2e_p50=_score_pct(e2e, 50), e2e_p95=_score_pct(e2e, 95), e2e_p99=_score_pct(e2e, 99))


def decode_loads(path: str, since: float, until: float) -> dict:
    """The loads-sample lines taken in [since, until): quantiles of every series, the samples with a
    request waiting to run and with an import waiting to start, and the lines with no answer."""
    rows, unanswered = [], 0
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                unanswered += 1
                continue
            if not since <= r.get("at", -1) < until:
                continue
            if "load" not in r:
                unanswered += 1
                continue
            rows.append(r["load"])
    if not rows:
        return dict(samples=0, unanswered=unanswered)
    sym = [x.get("symmetric") or {} for x in rows]
    series = dict(
        running=[x.get("num_running_reqs") or 0 for x in rows],
        waiting=[x.get("num_waiting_reqs") or 0 for x in rows],
        import_active=[s.get("import_active_reqs") or 0 for s in sym],
        import_bound=[s.get("import_bound_reqs") or 0 for s in sym],
        import_deferred=[s.get("import_deferred_reqs") or 0 for s in sym],
        retracted=[(x.get("queues") or {}).get("retracted") or 0 for x in rows],
        token_usage=[x.get("token_usage") or 0.0 for x in rows],
    )
    out = dict(samples=len(rows), unanswered=unanswered, max_running_requests=rows[0].get("max_running_requests"),
               max_total_num_tokens=rows[0].get("max_total_num_tokens"))
    for name, xs in series.items():
        out[name] = dict(p50=_score_pct(xs, 50), p90=_score_pct(xs, 90), p99=_score_pct(xs, 99), max=max(xs))
    out["samples_with_waiting"] = sum(1 for x in series["waiting"] if x > 0)
    out["samples_with_imports_waiting"] = sum(1 for x in series["import_bound"] if x > 0)
    return out


def engine_log_counts(phase_dir: str) -> dict:
    out = {}
    for path in sorted(glob.glob(os.path.join(phase_dir, "w*.log"))):
        counts = dict(allocator_retry_lines=0, out_of_memory_lines=0, tracebacks=0, scheduler_exceptions=0)
        examples = []
        with open(path, errors="replace") as f:
            for line in f:
                counts["allocator_retry_lines"] += "failed with OOM" in line
                if "out of memory" in line.lower() or "OutOfMemory" in line:
                    counts["out_of_memory_lines"] += 1
                    if len(examples) < 3:
                        examples.append(line.strip()[:300])
                counts["tracebacks"] += "Traceback (most recent call last)" in line
                counts["scheduler_exceptions"] += "Scheduler hit an exception" in line
        out[os.path.basename(path)[:-4]] = dict(counts, out_of_memory_examples=examples)
    return out


def records(phase_dir: str, replay_dir: str, skip_s: float, window_s: float, loads_path: str | None = None) -> dict:
    window = replay_window(replay_dir, skip_s, window_s)
    out = dict(lifecycle=window, engines=engine_log_counts(phase_dir))
    loads_path = loads_path or os.path.join(phase_dir, "d-load.jsonl")
    if os.path.exists(loads_path):
        out["decode_load_replay"] = decode_loads(loads_path, window["replay_start_s"], window["replay_end_s"])
        out["decode_load_window"] = decode_loads(loads_path, window["window_start_s"], window["window_end_s"])
    return out


_GPU_FILE = re.compile(r"\s/dev/nvidia(\d+)$")


def gpu_maps(proc: str = "/proc") -> dict:
    procs = {}
    for stat in glob.glob(os.path.join(proc, "[0-9]*", "stat")):
        pid = int(os.path.basename(os.path.dirname(stat)))
        try:
            parent = int(open(stat).read().rsplit(")", 1)[1].split()[1])
            cmdline = open(os.path.join(proc, str(pid), "cmdline"), "rb").read().split(b"\0")
        except (OSError, ValueError, IndexError):
            continue
        procs[pid] = (parent, [a.decode(errors="replace") for a in cmdline if a])
    children: dict = {}
    for pid, (parent, _) in procs.items():
        children.setdefault(parent, []).append(pid)
    out = {}
    for pid, (_, args) in sorted(procs.items()):
        if "decoupled_engine.launch_server" not in args or "--port" not in args:
            continue
        rows, todo = {}, [pid]
        while todo:
            p = todo.pop(0)
            todo.extend(sorted(children.get(p, [])))
            try:
                maps = open(os.path.join(proc, str(p), "maps"), errors="replace").read().splitlines()
                comm = open(os.path.join(proc, str(p), "comm")).read().strip()
            except OSError:
                continue
            rows[p] = dict(comm=comm, gpus=sorted({int(m[1]) for line in maps if (m := _GPU_FILE.search(line))}))
        port = args[args.index("--port") + 1]
        out[f"port {port}"] = dict(processes=rows, gpus=sorted({g for r in rows.values() for g in r["gpus"]}))
    return out


def gpu_minors(nvml=None) -> dict:
    """Device file number (/dev/nvidiaN) -> node GPU index, from NVML's minor number of each GPU (the
    driver numbers its device files in probe order, not in the PCI order of the GPU indices). Empty
    without NVML."""
    if nvml is None:
        try:
            import pynvml as nvml
        except ImportError:
            return {}
    nvml.nvmlInit()
    return dict(sorted((int(nvml.nvmlDeviceGetMinorNumber(nvml.nvmlDeviceGetHandleByIndex(i))), i)
                       for i in range(nvml.nvmlDeviceGetCount())))


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hits")
    h.add_argument("--phase", required=True)
    h.add_argument("--client", required=True)
    h.add_argument("--workers", nargs="+", default=["w00", "w01", "w10", "w11"])
    h.add_argument("--prefill", nargs="+", default=None,
                   help="the prefill workers: reuse of the previous output is judged on their hits")
    a = sub.add_parser("accept")
    a.add_argument("dirs", nargs="+")
    sub.add_parser("peers").add_argument("--phase", required=True)
    sub.add_parser("memory").add_argument("--phase", required=True)
    r = sub.add_parser("returns")
    r.add_argument("--phase", nargs="+", required=True, help="the phase directory of every node")
    r.add_argument("--replay", default=None, help="the replay step's directory (trie-lifecycle-*.jsonl)")
    sub.add_parser("faults").add_argument("--phase", nargs="+", required=True)
    sub.add_parser("gpu-maps").add_argument("--proc", default="/proc")
    s = sub.add_parser("loads-sample")
    s.add_argument("--url", required=True, help="the engine, e.g. http://127.0.0.1:31000")
    s.add_argument("--out", required=True)
    s.add_argument("--period", type=float, default=2.0)
    s.add_argument("--pid-file", default=None)
    m = sub.add_parser("records")
    m.add_argument("--phase", required=True)
    m.add_argument("--replay", required=True, help="the replay step's directory (trie-lifecycle-*.jsonl)")
    m.add_argument("--skip-s", type=float, required=True)
    m.add_argument("--window-s", type=float, required=True)
    m.add_argument("--loads", default=None, help="the loads-sample file (default <phase>/d-load.jsonl)")
    args = p.parse_args()
    if args.cmd == "loads-sample":
        sample_loads(args.url, args.out, args.period, args.pid_file)
    elif args.cmd == "records":
        print(json.dumps(records(args.phase, args.replay, args.skip_s, args.window_s, args.loads), indent=1))
    elif args.cmd == "hits":
        print(json.dumps(hits(args.phase, args.client, args.workers, args.prefill), indent=1))
    elif args.cmd == "peers":
        print(json.dumps(peers(args.phase), indent=1))
    elif args.cmd == "memory":
        print(json.dumps(memory(args.phase), indent=1))
    elif args.cmd == "faults":
        print(json.dumps(faults(args.phase), indent=1))
    elif args.cmd == "gpu-maps":
        engines = gpu_maps(args.proc)
        minors = gpu_minors()
        for e in engines.values():
            e["node_gpus"] = sorted(minors.get(g, -1) for g in e["gpus"])
        print(json.dumps(dict(engines=engines, device_file_to_gpu=minors), indent=1))
    elif args.cmd == "returns":
        out = returns(args.phase, args.replay)
        rows = out.pop("rows")
        print(json.dumps(out, indent=1))
        for row in rows:
            print(json.dumps(row))
    else:
        print(json.dumps(accept(args.dirs), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
