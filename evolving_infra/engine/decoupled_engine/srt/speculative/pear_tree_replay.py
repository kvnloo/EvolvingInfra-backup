# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline tools on recorded DFlash2 lattices (``SGLANG_PEAR_LATTICE_DUMP``): fit the tree
builder's calibration table and replay trees exactly.

    python -m decoupled_engine.srt.speculative.pear_tree_replay fit \\
        --lattices L.jsonl [...] --outputs outputs.jsonl [...] --table-out pear_tree_calib.py
    python -m decoupled_engine.srt.speculative.pear_tree_replay replay \\
        --lattices L.jsonl [...] --outputs outputs.jsonl [...] --nodes 8,16 [--table T.py]
    python -m decoupled_engine.srt.speculative.pear_tree_replay budget \\
        --lattices L.jsonl [...] --outputs outputs.jsonl [...] --bs 16,36 --per-request 6,8,16
    python -m decoupled_engine.srt.speculative.pear_tree_replay drafts \\
        --lattices L.jsonl [...] --outputs outputs.jsonl [...] --policies 16,12,8,a:8:4

A record's slot s drafts ``output_ids[pos + s]``; ``output_ids[pos - 1]`` is its anchor. The
target's tokens after a step are the recorded run's own outputs (sampled from the target), so
the number of a tree's nodes they confirm is an unbiased sample of what the tree verify
accepts there: a child is accepted when its token is the target's draw after its parent, and
the draw is the recorded token on the recorded path.

Budget: consecutive recorded steps form batches of ``--bs`` requests; a batch verifies
bs * K nodes, every request's root plus the batch's best-scored other nodes of its requests'
N-node trees (``SGLANG_PEAR_VERIFY_BUDGET``), against K nodes for every request.

Drafts: a request drafts L tokens (L - 1 lattice slots, so the tree is at most L - 1 deep),
fixed (``16``) or chosen from the drafts its previous recorded step accepted
(``a:HI:LO``: 16 when it accepted at least HI, 12 when at least LO, else 8).

Fit: along the recorded path, at slot s the row of the recorded parent (the anchor's row at
slot 0) scores the slot's candidates; each candidate falls in a cell (slot, rank among its
siblings, probability bin) and counts as confirmed when it is the recorded token. LOG_Q is
the log of the smoothed confirmed fraction of each cell (smoothed toward the bin's mid
probability with weight ``--prior``). BLEND is chosen on the held-out half of the requests
(split by request id): the blend whose trees confirm the most tokens per step.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

N_SLOT, N_RANK = 10, 7
BIN_EDGES = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
N_BIN = len(BIN_EDGES) + 2  # the table keeps SpecPilot's 18 bins (the last one unused)


def rank_bucket(rank: int) -> int:
    return rank if rank < 5 else (5 if rank < 8 else 6)


def prob_bin(p: float) -> int:
    return sum(1 for e in BIN_EDGES if p >= e)


def bin_mid(b: int) -> float:
    """Mid probability of bin b (bins past the last edge cover [last edge, 1])."""
    lo = 0.0 if b == 0 else BIN_EDGES[min(b, len(BIN_EDGES)) - 1]
    hi = BIN_EDGES[b] if b < len(BIN_EDGES) else 1.0
    return max(1e-4, (lo + hi) / 2)


def softmax(row: Sequence[float], inv_t: float = 1.0) -> List[float]:
    x = [v * inv_t for v in row]
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def ranks(p: Sequence[float]) -> List[int]:
    k = len(p)
    return [sum(1 for j in range(k) if p[j] > p[c] or (p[j] == p[c] and j < c)) for c in range(k)]


# ------------------------------------------------------------------ inputs
def read_jsonl(paths: Sequence[str]):
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def load_outputs(paths: Sequence[str]) -> Dict[str, List[int]]:
    out = {}
    for rec in read_jsonl(paths):
        rid = rec.get("rid") or rec.get("id")
        ids = rec.get("output_ids")
        if rid is not None and ids is not None:
            out[str(rid)] = list(ids)
    return out


def steps(lattice_paths, outputs, rid_map=None):
    """(record, the recorded tokens after its anchor) of every lattice step whose anchor is
    the recorded output token at pos - 1."""
    bad = 0
    for rec in read_jsonl(lattice_paths):
        rid = str(rec["id"])
        if rid_map is not None:
            rid = rid_map.get(rid, rid)
        ids = outputs.get(rid)
        pos = int(rec["pos"])
        if ids is None or pos < 1 or pos > len(ids) or ids[pos - 1] != rec["anchor"]:
            bad += 1
            continue
        yield rec, ids[pos:]
    if bad:
        print(f"[replay] {bad} lattice steps did not match their run's outputs", file=sys.stderr)


def half_of(rid: str) -> int:
    return hashlib.sha1(rid.encode()).digest()[0] & 1


# ------------------------------------------------------------------ fit
def fit_counts(lattice_paths, outputs, half: Optional[int] = None):
    total = collections.Counter()
    hit = collections.Counter()
    for rec, future in steps(lattice_paths, outputs):
        if half is not None and half_of(str(rec["id"])) != half:
            continue
        cands, pair = rec["cands"], rec["pair"]
        S = len(cands)
        row = pair[0][0] if isinstance(pair[0][0], list) else pair[0]
        for s in range(min(S, len(future))):
            if s > 0:
                prev = future[s - 1]
                if prev not in cands[s - 1]:
                    break
                row = pair[s][cands[s - 1].index(prev)]
            p = softmax(row)
            rk = ranks(p)
            sl = min(s, N_SLOT - 1)
            for c, tok in enumerate(cands[s]):
                cell = (sl, rank_bucket(rk[c]), prob_bin(p[c]))
                total[cell] += 1
                if tok == future[s]:
                    hit[cell] += 1
            if future[s] not in cands[s]:
                break
    return total, hit


def fit_table(total, hit, prior: float) -> List[float]:
    log_q = []
    for s in range(N_SLOT):
        for r in range(N_RANK):
            for b in range(N_BIN):
                n, k = total[(s, r, b)], hit[(s, r, b)]
                q = (k + prior * bin_mid(b)) / (n + prior)
                log_q.append(math.log(min(max(q, 1e-6), 1.0)))
    return log_q


def write_table(path: str, log_q: Sequence[float], blend: float, note: str) -> None:
    lines = []
    for s in range(N_SLOT):
        lines.append(f"    # slot {s + 1}" + (" and later" if s == N_SLOT - 1 else ""))
        for r in range(N_RANK):
            row = log_q[(s * N_RANK + r) * N_BIN:(s * N_RANK + r + 1) * N_BIN]
            lines.append("    " + ", ".join(f"{x:.5f}" for x in row) + ",")
    body = "\n".join(lines)
    text = f'''# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Calibration table of the tree builder's edge scores (``SGLANG_PEAR_TREE_CALIB``).

``LOG_Q[slot, rank, bin]`` is the log of the empirical probability that a lattice candidate is the
target's next token, given the candidate's slot (1..10; the last bucket holds slots >= 10), its
rank among its siblings (0..4, 5-7, >= 8) and its drafter probability bin (edges ``BIN_EDGES``).
An edge scores ``(1 - BLEND) log p + BLEND LOG_Q``. The table only changes which tree is
proposed; the verify and the accept rule do not read it.

{note}
"""

N_SLOT, N_RANK, N_BIN = {N_SLOT}, {N_RANK}, {N_BIN}
BLEND = {blend}
BIN_EDGES = {BIN_EDGES!r}

LOG_Q = (
{body}
)
'''
    with open(path, "w") as f:
        f.write(text)


# ------------------------------------------------------------------ exact replay
def edge_rows(rec, log_q: Optional[Sequence[float]], blend: float, inv_t: float = 1.0):
    """Edge log-scores: [slot][parent cand][child cand], slot 0 has one row (the anchor)."""
    cands, pair = rec["cands"], rec["pair"]
    S = len(cands)
    out = []
    for s in range(S):
        rows = [pair[0][0] if isinstance(pair[0][0], list) else pair[0]] if s == 0 else pair[s]
        slot_rows = []
        for row in rows:
            p = softmax(row, inv_t)
            if log_q is None:
                slot_rows.append([math.log(max(x, 1e-12)) for x in p])
            else:
                rk = ranks(p)
                sl = min(s, N_SLOT - 1)
                slot_rows.append([
                    (1 - blend) * math.log(max(p[c], 1e-12))
                    + blend * log_q[(sl * N_RANK + rank_bucket(rk[c])) * N_BIN + prob_bin(p[c])]
                    for c in range(len(p))
                ])
        out.append(slot_rows)
    return out


def best_first(rec, edges, n_nodes: int, n_slots: Optional[int] = None):
    """Nodes (score, depth, parent node, candidate index) in best-first order, node 0 = root."""
    cands = rec["cands"]
    S = len(cands) if n_slots is None else min(n_slots, len(cands))
    K = len(cands[0])
    nodes = [(0.0, 0, -1, -1)]
    heap = [(-edges[0][0][c], c, 0, c, 1) for c in range(K)]  # (neg score, entry, parent, cand, depth)
    heapq.heapify(heap)
    while len(nodes) < n_nodes and heap:
        neg, _, parent, c, d = heapq.heappop(heap)
        node = len(nodes)
        nodes.append((-neg, d, parent, c))
        if d < S:
            for cc in range(K):
                heapq.heappush(heap, (neg - edges[d][c][cc], node * K + cc, node, cc, d + 1))
    return nodes


def accepted(rec, nodes, future) -> int:
    """Drafts the target's recorded tokens confirm (the bonus not counted)."""
    cands = rec["cands"]
    children = collections.defaultdict(list)
    for i, (_, d, parent, c) in enumerate(nodes):
        if parent >= 0:
            children[parent].append(i)
    cur, a = 0, 0
    while a < len(future):
        nxt = [i for i in children[cur] if cands[nodes[i][1] - 1][nodes[i][3]] == future[a]]
        if not nxt:
            break
        cur = nxt[0]
        a += 1
    return a


def replay(lattice_paths, outputs, node_counts, log_q=None, blend=0.0, half=None, slot_caps=(None,)):
    """Mean tokens per step (accepted drafts + 1) of best-first trees per node count."""
    sums = collections.defaultdict(float)
    n = 0
    for rec, future in steps(lattice_paths, outputs):
        if half is not None and half_of(str(rec["id"])) != half:
            continue
        edges = edge_rows(rec, log_q, blend)
        for cap in slot_caps:
            nodes = best_first(rec, edges, max(node_counts), cap)
            for k in node_counts:
                sums[(k, cap)] += accepted(rec, nodes[:k], future) + 1
        n += 1
    return {key: v / max(n, 1) for key, v in sums.items()}, n


def budget(lattice_paths, outputs, batch_sizes, per_request, n_nodes, log_q=None, blend=0.0):
    """Mean tokens per step of a batch-wide budget of K nodes per request (kept by path
    score over the batch, every root kept) and of K nodes for every request."""
    trees = []
    for rec, future in steps(lattice_paths, outputs):
        nodes = best_first(rec, edge_rows(rec, log_q, blend), n_nodes)
        acc = [accepted(rec, nodes[:k], future) + 1 for k in range(1, len(nodes) + 1)]
        trees.append(([nd[0] for nd in nodes], acc))
    out = {}
    for bs in batch_sizes:
        n_batches = len(trees) // bs
        for k in per_request:
            pooled = uniform = 0.0
            for i in range(n_batches):
                batch = trees[i * bs:(i + 1) * bs]
                rest = sorted(((-sc[j], b, j) for b, (sc, _) in enumerate(batch) for j in range(1, len(sc))))
                counts = [1] * bs
                for _, b, j in rest[:max(0, bs * k - bs)]:
                    counts[b] += 1
                pooled += sum(acc[min(c, len(acc)) - 1] for (_, acc), c in zip(batch, counts))
                uniform += sum(acc[min(k, len(acc)) - 1] for _, acc in batch)
            denom = max(n_batches * bs, 1)
            out[f"{bs}:{k}"] = {"budget": pooled / denom, "uniform": uniform / denom, "batches": n_batches}
    return out, len(trees)


def draft_policy(spec: str):
    """``16`` -> fixed 16; ``a:HI:LO`` -> 16 / 12 / 8 by the previous step's accepted drafts."""
    if spec.startswith("a:"):
        hi, lo = (int(x) for x in spec[2:].split(":"))
        return lambda prev: 16 if prev is None or prev >= hi else (12 if prev >= lo else 8)
    fixed = int(spec)
    return lambda prev: fixed


def drafts(lattice_paths, outputs, n_nodes, policies):
    """Mean tokens per step and mean draft length of each draft-length policy."""
    fns = {p: draft_policy(p) for p in policies}
    prev = {p: {} for p in policies}
    sums = {p: [0.0, 0.0] for p in policies}
    n = 0
    for rec, future in steps(lattice_paths, outputs):
        rid = str(rec["id"])
        edges = edge_rows(rec, None, 0.0)
        for p, fn in fns.items():
            length = fn(prev[p].get(rid))
            a = accepted(rec, best_first(rec, edges, n_nodes, length - 1), future)
            prev[p][rid] = a
            sums[p][0] += a + 1
            sums[p][1] += length
        n += 1
    return {p: {"tokens_per_step": v[0] / max(n, 1), "draft_len": v[1] / max(n, 1)} for p, v in sums.items()}, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("fit")
    rep = sub.add_parser("replay")
    bud = sub.add_parser("budget")
    dra = sub.add_parser("drafts")
    for p in (fit, rep, bud, dra):
        p.add_argument("--lattices", nargs="+", required=True)
        p.add_argument("--outputs", nargs="+", required=True)
    bud.add_argument("--bs", default="8,16,24,36,48")
    bud.add_argument("--per-request", default="4,6,8,10,12,16")
    bud.add_argument("--nodes", type=int, default=16)
    bud.add_argument("--table", default=None, help="a calibration table module file (LOG_Q, BLEND)")
    dra.add_argument("--nodes", type=int, default=16)
    dra.add_argument("--policies", default="16,12,8,a:8:4,a:6:3")
    fit.add_argument("--table-out", required=True)
    fit.add_argument("--prior", type=float, default=5.0)
    fit.add_argument("--nodes", type=int, default=16)
    fit.add_argument("--blends", default="0,0.25,0.5,0.75,1")
    rep.add_argument("--nodes", default="8,16,32")
    rep.add_argument("--slot-caps", default="", help="comma-separated drafted slots per request (draft length - 1)")
    rep.add_argument("--table", default=None, help="a calibration table module file (LOG_Q, BLEND)")
    args = ap.parse_args(argv)
    outputs = load_outputs(args.outputs)
    if args.mode == "fit":
        # held-out choice of the blend: fit on half 0, evaluate on half 1; then refit on all
        total, hit = fit_counts(args.lattices, outputs, half=0)
        log_q0 = fit_table(total, hit, args.prior)
        base, n_eval = replay(args.lattices, outputs, [args.nodes], half=1)
        results = {}
        for blend in (float(x) for x in args.blends.split(",")):
            r, _ = replay(args.lattices, outputs, [args.nodes], log_q=log_q0, blend=blend, half=1)
            results[blend] = r.get((args.nodes, None), 0.0)
        best = max(results, key=results.get) if n_eval else 0.5
        total, hit = fit_counts(args.lattices, outputs)
        log_q = fit_table(total, hit, args.prior)
        plain = base.get((args.nodes, None), 0.0)
        note = (
            f"Fitted by pear_tree_replay.py fit on {sum(total.values())} lattice candidates of the PEAR "
            f"development requests (prior {args.prior}). BLEND chosen on the held-out half ({n_eval} steps, "
            f"{args.nodes}-node trees): tokens per step {plain:.4f} uncalibrated, "
            + ", ".join(f"{b:g}: {v:.4f}" for b, v in sorted(results.items()))
            + "."
        )
        write_table(args.table_out, log_q, best, note)
        print(json.dumps({"steps_eval": n_eval, "plain": plain, "by_blend": results, "blend": best,
                          "cells": len(total), "candidates": sum(total.values())}))
        return 0
    if args.mode == "drafts":
        res, n = drafts(args.lattices, outputs, args.nodes, [p for p in args.policies.split(",") if p])
        print(json.dumps({"steps": n, "policies": res}))
        return 0
    log_q, blend = None, 0.0
    if args.table:
        import importlib.util

        spec = importlib.util.spec_from_file_location("calib_table", args.table)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        log_q, blend = list(mod.LOG_Q), float(mod.BLEND)
    if args.mode == "budget":
        res, n = budget(args.lattices, outputs, [int(x) for x in args.bs.split(",")],
                        [int(x) for x in args.per_request.split(",")], args.nodes, log_q=log_q, blend=blend)
        print(json.dumps({"steps": n, "tokens_per_step": res}))
        return 0
    node_counts = [int(x) for x in args.nodes.split(",")]
    caps = [int(x) for x in args.slot_caps.split(",") if x.strip()] or [None]
    res, n = replay(args.lattices, outputs, node_counts, log_q=log_q, blend=blend, slot_caps=caps)
    print(json.dumps({"steps": n, "tokens_per_step": {f"{k}:{c}": v for (k, c), v in sorted(res.items(), key=str)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
