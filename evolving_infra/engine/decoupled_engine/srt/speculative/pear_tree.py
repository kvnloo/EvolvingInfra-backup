# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Draft trees on the DFlash2 selector lattice (``SGLANG_PEAR_TREE=ddtree``).

A tree replaces the selector's single walk with N - 1 draft nodes, N = the verify width
(``--speculative-num-draft-tokens``), chosen best-first from the drafter's per-slot top-K
candidates. A node's score is the sum of its edge scores from the root; an edge scores
``log_softmax(score[b, slot, parent_cand, :] / T)``, the selector's first-order conditional, or,
with ``SGLANG_PEAR_TREE_CALIB``, ``(1 - B) log p + B log q[slot, rank, bin]`` from the table in
``pear_tree_calib.py``. Edge scores are at most 0, so a parent always precedes its children.

Layout per request: node 0 = root = the previous bonus token at position ``seq_len``;
``parents[0] = -1``; parents precede children; node position = ``seq_len + depth``; siblings
carry distinct tokens. ``next_token`` / ``next_sibling`` are the first-child / next-sibling links
the tree attention and the GDN tree kernels read; ``mask[b, i, j]`` is True when j is i or an
ancestor of i.

Accept: ``pred[b, i]`` is the token the target emits after node i (the argmax for greedy
requests, the keyed draw for sampled ones). A child is accepted when its token equals its
parent's prediction; the deepest accepted node (lowest index among equals) is the leaf, its
root path the accepted path, and the leaf's prediction the bonus.

Commit: the verify wrote node i's K/V to the slot of position ``seq_len + i``. The accepted
path's nodes move to the slots of positions ``seq_len + d`` (``commit_path_kv``), so the request's
``req_to_token`` row is never permuted and any page size works.
"""
from __future__ import annotations

import functools
import importlib
import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import triton
import triton.language as tl

from decoupled_engine.srt.environ import envs

GDN_MODES = ("snapshot", "a", "b")


@dataclass(frozen=True)
class TreeConfig:
    mode: str
    temp: float
    calib: bool
    gdn: str

    def inv_temps(self, n_slots: int, device) -> torch.Tensor:
        return torch.full(
            (max(1, int(n_slots)),), 1.0 / self.temp, dtype=torch.float32, device=device
        )


@functools.lru_cache(maxsize=None)
def tree_config() -> Optional[TreeConfig]:
    mode = envs.SGLANG_PEAR_TREE.get().strip().lower()
    if mode in ("", "0", "off", "none", "chain"):
        return None
    if mode != "ddtree":
        raise ValueError(f"SGLANG_PEAR_TREE={mode!r}: expected 'ddtree' or unset")
    temp = float(envs.SGLANG_PEAR_TREE_TEMP.get())
    if not temp > 0:
        raise ValueError(f"SGLANG_PEAR_TREE_TEMP must be > 0, got {temp}")
    gdn = envs.SGLANG_PEAR_TREE_GDN.get().strip().lower() or "snapshot"
    if gdn not in GDN_MODES:
        raise ValueError(f"SGLANG_PEAR_TREE_GDN={gdn!r}: expected one of {GDN_MODES}")
    return TreeConfig(
        mode=mode, temp=temp, calib=bool(envs.SGLANG_PEAR_TREE_CALIB.get()), gdn=gdn
    )


def tree_enabled() -> bool:
    return tree_config() is not None


def tree_gdn_mode() -> Optional[str]:
    cfg = tree_config()
    return None if cfg is None else cfg.gdn


def skips_gdn_intermediate() -> bool:
    """A tree verify with GDN kernel "a" or "b" keeps its own per-node commit inputs and never
    reads MambaPool's per-node state snapshots: the pool does not allocate them
    (memory_pool.py) and the pool sizing does not reserve them (kv_cache_configurator.py)."""
    return tree_gdn_mode() in ("a", "b")


# ------------------------------------------------------------------------------------------
# calibrated edge scores
# ------------------------------------------------------------------------------------------
_CALIB_TABLES: Dict[str, torch.Tensor] = {}


@functools.lru_cache(maxsize=None)
def calib_module():
    if os.environ.get("PEAR_STUDY_CALIBRATION") == "OfficialFit":
        return importlib.import_module("decoupled_engine.srt.speculative.pear_tree_calib_official")
    if os.environ.get("PEAR_STUDY_CALIBRATION") == "ReplayFit":
        return importlib.import_module("decoupled_engine.srt.speculative.pear_tree_calib_replay")
    return importlib.import_module(
        "decoupled_engine.srt.speculative.pear_tree_calib"
    )


def calib_table(device) -> torch.Tensor:
    """Device copy of LOG_Q (flattened), the bin edges, then BLEND; created once per device,
    before graph capture (the worker builds it at init)."""
    key = str(torch.device(device))
    t = _CALIB_TABLES.get(key)
    if t is None:
        tab = calib_module()
        assert len(tab.LOG_Q) == tab.N_SLOT * tab.N_RANK * tab.N_BIN
        vals = list(tab.LOG_Q) + list(tab.BIN_EDGES) + [float(tab.BLEND)]
        t = torch.tensor(vals, dtype=torch.float32, device=device)
        _CALIB_TABLES[key] = t
    return t


def rank_bucket(rank: int) -> int:
    """Sibling rank -> table row: 0..4 as is, 5..7 -> 5, >= 8 -> 6 (as the kernel)."""
    return rank if rank < 5 else (5 if rank < 8 else 6)


@triton.jit
def _calib_kernel(
    scores_ptr,  # [rows, K] float (contiguous; rows = bs * S * K, slot = (row // K) % S)
    out_ptr,  # [rows, K] float32 calibrated edge log-scores
    inv_temp_ptr,  # [S] float32
    table_ptr,  # [N_SLOT * N_RANK * N_BIN + N_EDGE + 1] float32
    S: tl.constexpr,
    K: tl.constexpr,
    N_SLOT: tl.constexpr,
    N_RANK: tl.constexpr,
    N_BIN: tl.constexpr,
    N_EDGE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    s = (r // K) % S
    kk = tl.arange(0, K)
    row = tl.load(scores_ptr + r * K + kk).to(tl.float32) * tl.load(inv_temp_ptr + s)
    m = tl.max(row, 0)
    e = tl.exp(row - m)
    p = e / tl.sum(e, 0)
    pj = p[None, :]
    pc = p[:, None]
    ahead = (pj > pc) | ((pj == pc) & (kk[None, :] < kk[:, None]))
    rank = tl.sum(ahead.to(tl.int32), 1)
    rb = tl.where(rank < 5, rank, tl.where(rank < 8, 5, 6))
    pb = tl.zeros([K], dtype=tl.int32)
    for i in tl.static_range(N_EDGE):
        edge = tl.load(table_ptr + N_SLOT * N_RANK * N_BIN + i)
        pb += (p >= edge).to(tl.int32)
    sl = tl.minimum(s, N_SLOT - 1)
    lq = tl.load(table_ptr + sl * (N_RANK * N_BIN) + rb * N_BIN + pb)
    blend = tl.load(table_ptr + N_SLOT * N_RANK * N_BIN + N_EDGE)
    out = (1.0 - blend) * tl.log(tl.maximum(p, 1e-12)) + blend * lq
    tl.store(out_ptr + r * K + kk, out)


def calibrate(scores: torch.Tensor, inv_temps: torch.Tensor) -> torch.Tensor:
    """[bs, S, K, K] lattice scores -> calibrated edge log-scores (same shape, float32)."""
    tab = calib_module()
    bs, S, K, _ = scores.shape
    scores = scores.contiguous()
    out = torch.empty((bs, S, K, K), dtype=torch.float32, device=scores.device)
    _calib_kernel[(bs * S * K,)](
        scores,
        out,
        inv_temps,
        calib_table(scores.device),
        S=S,
        K=K,
        N_SLOT=tab.N_SLOT,
        N_RANK=tab.N_RANK,
        N_BIN=tab.N_BIN,
        N_EDGE=len(tab.BIN_EDGES),
    )
    return out


def _np2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


# ------------------------------------------------------------------------------------------
# tree construction (in the draft graph: static shapes, no host sync)
# ------------------------------------------------------------------------------------------
@triton.jit
def _tree_build_kernel(
    scores_ptr,  # [bs, S, K, K] float (contiguous)
    cand_ptr,  # [bs, S, K] int64 (contiguous)
    anchor_ptr,  # [bs] int64
    tokens_out,  # [bs, N] int64
    parents_out,  # [bs, N] int64
    depth_out,  # [bs, N] int64
    next_tok_out,  # [bs, N] int32
    next_sib_out,  # [bs, N] int32
    mask_out,  # [bs, N, N] bool (as int8)
    score_out,  # [bs, N] float32 path score (root 0)
    inv_temp_ptr,  # [S] float32: 1 / temperature of the children at slot s
    slots_ptr,  # [bs] int32 drafted slots of each request (SLOT_CAP), else unused
    S: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,
    NORM: tl.constexpr,  # False: scores are ready edge log-scores (calibrated), no temperature / lse
    SLOT_CAP: tl.constexpr,  # per-request draft length: nodes deeper than its slots are never taken
):
    b = tl.program_id(0).to(tl.int64)
    if SLOT_CAP:
        s_cap = tl.minimum(tl.load(slots_ptr + b), S)
    else:
        s_cap = S
    P: tl.constexpr = NP * K
    pidx = tl.arange(0, P)
    kidx = tl.arange(0, K)
    nidx = tl.arange(0, NP)
    s_base = scores_ptr + b * (S * K * K)
    c_base = cand_ptr + b * (S * K)

    n_tok = tl.zeros([NP], dtype=tl.int64)
    n_par = tl.full([NP], -1, dtype=tl.int64)
    n_dep = tl.zeros([NP], dtype=tl.int64)
    n_sc = tl.zeros([NP], dtype=tl.float32)
    n_anc = tl.where(nidx == 0, 1, 0).to(tl.int64)
    anchor = tl.load(anchor_ptr + b).to(tl.int64)
    n_tok = tl.where(nidx == 0, anchor, n_tok)

    # pool entry e = parent_node * K + child candidate index; root children: slot 0, row 0
    if NORM:
        inv_temp = tl.load(inv_temp_ptr)
        row = tl.load(s_base + kidx).to(tl.float32) * inv_temp
        m = tl.max(row, 0)
        lse = m + tl.log(tl.sum(tl.exp(row - m), 0))
    else:
        inv_temp = 1.0
        lse = 0.0
    vals = tl.load(s_base + (pidx % K), mask=pidx < K, other=0.0).to(tl.float32)
    pool = tl.where(pidx < K, vals * inv_temp - lse, float("-inf"))

    for n in tl.static_range(1, N):
        best = tl.max(pool, 0)
        e = tl.min(tl.where(pool == best, pidx, P), 0)
        e = tl.minimum(e, P - 1)
        p = (e // K).to(tl.int64)
        c = (e % K).to(tl.int64)
        p_dep = tl.sum(tl.where(nidx == p, n_dep, 0), 0)
        p_anc = tl.sum(tl.where(nidx == p, n_anc, 0), 0)
        d = p_dep + 1
        tok = tl.load(c_base + (d - 1) * K + c)
        n_tok = tl.where(nidx == n, tok, n_tok)
        n_par = tl.where(nidx == n, p, n_par)
        n_dep = tl.where(nidx == n, d, n_dep)
        n_sc = tl.where(nidx == n, best, n_sc)
        n_anc = tl.where(nidx == n, p_anc | (1 << n), n_anc)
        pool = tl.where(pidx == e, float("-inf"), pool)
        # children of the new node live at slot d (depth d + 1), row = its candidate index
        has_kids = d < s_cap
        r_base = s_base + tl.minimum(d, S - 1) * (K * K) + c * K
        if NORM:
            inv_temp = tl.load(inv_temp_ptr + tl.minimum(d, S - 1))
            row = tl.load(r_base + kidx).to(tl.float32) * inv_temp
            m = tl.max(row, 0)
            lse = m + tl.log(tl.sum(tl.exp(row - m), 0))
        seg = (pidx // K) == n
        vals = tl.load(r_base + (pidx % K), mask=seg, other=0.0).to(tl.float32)
        pool = tl.where(seg & has_kids, best + vals * inv_temp - lse, pool)

    out_mask = nidx < N
    o_base = b * N
    tl.store(tokens_out + o_base + nidx, n_tok, mask=out_mask)
    tl.store(parents_out + o_base + nidx, n_par, mask=out_mask)
    tl.store(depth_out + o_base + nidx, n_dep, mask=out_mask)
    tl.store(score_out + o_base + nidx, n_sc, mask=out_mask)
    jj = nidx[None, :]
    ii = nidx[:, None]
    valid_j = jj < N
    is_child = (n_par[None, :] == ii) & valid_j & (jj > 0)
    first = tl.min(tl.where(is_child, jj, NP), 1)
    first = tl.where(first >= NP, -1, first)
    same = (n_par[None, :] == n_par[:, None]) & (n_par[:, None] >= 0) & (jj > ii) & valid_j
    nsib = tl.min(tl.where(same, jj, NP), 1)
    nsib = tl.where(nsib >= NP, -1, nsib)
    tl.store(next_tok_out + o_base + nidx, first.to(tl.int32), mask=out_mask)
    tl.store(next_sib_out + o_base + nidx, nsib.to(tl.int32), mask=out_mask)
    anc_bits = (n_anc[:, None] >> jj.to(tl.int64)) & 1
    m_ptr = mask_out + b * (N * N) + ii * N + jj
    tl.store(m_ptr, anc_bits.to(tl.int8), mask=(ii < N) & valid_j)


def build_tree(
    scores: torch.Tensor,
    cand_ids: torch.Tensor,
    anchor: torch.Tensor,
    *,
    n_nodes: int,
    inv_temps: torch.Tensor,
    calib: bool,
    out: dict,
    slots: Optional[torch.Tensor] = None,
) -> None:
    """Best-first conditional tree, written into the static buffers of ``out`` (first bs rows).
    ``slots`` [bs] int32 caps each request's depth at its drafted slots (a per-request draft
    length); the lattice rows past it are never read."""
    bs, S, K = cand_ids.shape
    assert scores.shape == (bs, S, K, K), (scores.shape, cand_ids.shape)
    assert K & (K - 1) == 0, "K must be a power of two"
    N = int(n_nodes)
    assert 2 <= N <= 63, "the ancestor bitmask holds at most 63 nodes"
    assert inv_temps.numel() >= S and inv_temps.dtype == torch.float32
    scores = scores.contiguous()
    cand_ids = cand_ids.contiguous()
    if cand_ids.dtype != torch.int64:
        cand_ids = cand_ids.long()
    if calib:
        scores = calibrate(scores, inv_temps)
    _tree_build_kernel[(bs,)](
        scores,
        cand_ids,
        anchor.reshape(-1).long(),
        out["tokens"],
        out["parents"],
        out["depth"],
        out["next_token"],
        out["next_sibling"],
        out["mask"].view(torch.int8),
        out["score"],
        inv_temps,
        slots if slots is not None else inv_temps,
        S=S,
        K=K,
        N=N,
        NP=_np2(N),
        NORM=not calib,
        SLOT_CAP=slots is not None,
    )


def alloc_tree_buffers(max_bs: int, n_nodes: int, device) -> dict:
    N = int(n_nodes)
    return {
        "tokens": torch.zeros((max_bs, N), dtype=torch.int64, device=device),
        "parents": torch.full((max_bs, N), -1, dtype=torch.int64, device=device),
        "depth": torch.zeros((max_bs, N), dtype=torch.int64, device=device),
        "next_token": torch.full((max_bs, N), -1, dtype=torch.int32, device=device),
        "next_sibling": torch.full((max_bs, N), -1, dtype=torch.int32, device=device),
        "mask": torch.zeros((max_bs, N, N), dtype=torch.bool, device=device),
        "score": torch.zeros((max_bs, N), dtype=torch.float32, device=device),
    }


def slice_buffers(bufs: dict, bs: int) -> dict:
    return {k: v[:bs] for k, v in bufs.items()}


# ------------------------------------------------------------------------------------------
# accept (eager, after verify; no host sync)
# ------------------------------------------------------------------------------------------
@triton.jit
def _tree_accept_kernel(
    tokens_ptr,  # [bs, N] int64, node 0 = root
    parents_ptr,  # [bs, N] int64
    pred_ptr,  # [bs, N] int64: the target's token after each node
    prefix_ptr,  # [bs] committed length (root position)
    accept_len_out,  # [bs] int32
    commit_out,  # [bs] int32
    bonus_out,  # [bs] int64
    out_tokens_out,  # [bs, N] int64
    new_seq_out,  # [bs] int64
    leaf_out,  # [bs] int64
    path_out,  # [bs, N] int64, node index per depth, -1 past the leaf
    N: tl.constexpr,
    NP: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    nidx = tl.arange(0, NP)
    live = nidx < N
    base = b * N
    tok = tl.load(tokens_ptr + base + nidx, mask=live, other=-1)
    par = tl.load(parents_ptr + base + nidx, mask=live, other=-2)
    pred = tl.load(pred_ptr + base + nidx, mask=live, other=-1)
    ii = nidx[:, None]
    jj = nidx[None, :]
    is_par = par[:, None] == jj  # [i, j]: j is the parent of i
    ppred = tl.sum(tl.where(is_par, pred[None, :], 0), 1)
    ok = live & (par >= 0) & (tok == ppred) & (tok >= 0)
    acc = nidx == 0
    dep = tl.zeros([NP], dtype=tl.int64)
    for _ in tl.static_range(N - 1):
        acc_par = tl.sum(tl.where(is_par, acc.to(tl.int32)[None, :], 0), 1) > 0
        acc = (nidx == 0) | (ok & acc_par)
        dep_par = tl.sum(tl.where(is_par, dep[None, :], 0), 1)
        dep = tl.where(par >= 0, dep_par + 1, 0)
    key = tl.where(acc, dep * (NP + 1) + (NP - nidx), -1)
    best = tl.max(key, 0)
    leaf = tl.min(tl.where(key == best, nidx, NP), 0).to(tl.int64)
    a = tl.sum(tl.where(nidx == leaf, dep, 0), 0)
    path = tl.full([NP], -1, dtype=tl.int64)
    cur = leaf
    for _ in tl.static_range(N):
        dcur = tl.sum(tl.where(nidx == cur, dep, 0), 0)
        path = tl.where((nidx == dcur) & (cur >= 0), cur, path)
        nxt = tl.sum(tl.where(nidx == cur, par, 0), 0)
        cur = tl.where(cur > 0, nxt, -1)
    path_next = tl.sum(tl.where(jj == ii + 1, path[None, :], 0), 1)
    tok_next = tl.sum(tl.where(jj == path_next[:, None], tok[None, :], 0), 1)
    bonus = tl.sum(tl.where(nidx == leaf, pred, 0), 0)
    out = tl.where(nidx < a, tok_next, tl.where(nidx == a, bonus, 0))
    prefix = tl.load(prefix_ptr + b).to(tl.int64)
    tl.store(accept_len_out + b, a.to(tl.int32))
    tl.store(commit_out + b, (a + 1).to(tl.int32))
    tl.store(bonus_out + b, bonus)
    tl.store(new_seq_out + b, prefix + a + 1)
    tl.store(leaf_out + b, leaf)
    tl.store(out_tokens_out + base + nidx, out, mask=live)
    tl.store(path_out + base + nidx, path, mask=live)


def tree_accept(
    *,
    tokens: torch.Tensor,
    parents: torch.Tensor,
    pred: torch.Tensor,
    prefix_lens: torch.Tensor,
    out: dict,
) -> None:
    """Longest accepted root path of every request's tree. Writes into ``out`` (first bs rows):
    accept_len int32, commit_lens int32 (accept_len + 1), bonus int64, out_tokens [bs, N] int64
    (accepted drafts then the bonus), new_seq_lens int64, leaf int64 and path [bs, N] int64.
    A node whose token is negative (a pruned node) is never accepted."""
    bs, N = tokens.shape
    _tree_accept_kernel[(bs,)](
        tokens,
        parents,
        pred,
        prefix_lens,
        out["accept_len"],
        out["commit_lens"],
        out["bonus"],
        out["out_tokens"],
        out["new_seq_lens"],
        out["leaf"],
        out["path"],
        N=N,
        NP=_np2(N),
    )


def alloc_accept_buffers(max_bs: int, n_nodes: int, device) -> dict:
    N = int(n_nodes)
    return {
        "accept_len": torch.zeros((max_bs,), dtype=torch.int32, device=device),
        "commit_lens": torch.zeros((max_bs,), dtype=torch.int32, device=device),
        "bonus": torch.zeros((max_bs,), dtype=torch.int64, device=device),
        "out_tokens": torch.zeros((max_bs, N), dtype=torch.int64, device=device),
        "new_seq_lens": torch.zeros((max_bs,), dtype=torch.int64, device=device),
        "leaf": torch.zeros((max_bs,), dtype=torch.int64, device=device),
        "path": torch.full((max_bs, N), -1, dtype=torch.int64, device=device),
    }


# ------------------------------------------------------------------------------------------
# KV commit: move the accepted path's K/V rows to the slots of their positions
# ------------------------------------------------------------------------------------------
@triton.jit
def _kv_path_commit_kernel(
    ptrs,  # [2 * L] uint64: K buffers then V buffers of the full-attention layers
    write_ids_ptr,  # [bs, N] int64: physical slot of position seq_len + i
    path_ptr,  # [bs, N] int64
    alen_ptr,  # [bs] int32
    row_elems,  # elements per slot row
    STORAGE_TYPE: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    buf = tl.program_id(1)
    chunk = tl.program_id(2)
    a = tl.load(alen_ptr + b).to(tl.int32)
    base = tl.load(ptrs + buf).to(tl.pointer_type(STORAGE_TYPE))
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    m = offs < row_elems
    # sequential in depth: a source path[d'] >= d' > d is never a target of an earlier move
    for d in range(1, a + 1):
        node = tl.load(path_ptr + b * N + d)
        if node != d:
            src = tl.load(write_ids_ptr + b * N + node).to(tl.int64)
            dst = tl.load(write_ids_ptr + b * N + d).to(tl.int64)
            x = tl.load(base + src * row_elems + offs, mask=m)
            tl.store(base + dst * row_elems + offs, x, mask=m)


class PathKVCommitter:
    """Move accepted nodes' physical KV rows without converting their stored bits."""

    def __init__(self, kv_pool):
        pool = getattr(kv_pool, "full_kv_pool", kv_pool)
        k_bufs, v_bufs = list(pool.k_buffer), list(pool.v_buffer)
        assert k_bufs and len(k_bufs) == len(v_bufs)
        row_shape = tuple(k_bufs[0].shape[1:])
        element_bytes = k_bufs[0].element_size()
        for buf in k_bufs + v_bufs:
            if (
                buf.dim() != 3
                or not buf.is_contiguous()
                or element_bytes not in (1, 2)
                or buf.element_size() != element_bytes
                or buf.device != k_bufs[0].device
                or tuple(buf.shape[1:]) != row_shape
            ):
                raise ValueError(
                    "tree KV commit needs contiguous [slots, heads, dim] K/V buffers of "
                    "one row shape and 8- or 16-bit storage width on the same device, "
                    f"got {tuple(buf.shape)} {buf.dtype} on {buf.device}"
                )
        self.storage_type = tl.uint8 if element_bytes == 1 else tl.int16
        self.row_elems = int(row_shape[0] * row_shape[1])
        self.num_bufs = len(k_bufs) + len(v_bufs)
        self.ptrs = torch.tensor(
            [t.data_ptr() for t in k_bufs + v_bufs],
            dtype=torch.uint64,
            device=k_bufs[0].device,
        )
        self.block = min(1024, triton.next_power_of_2(self.row_elems))

    def commit(
        self, write_ids: torch.Tensor, path: torch.Tensor, accept_len: torch.Tensor
    ) -> None:
        bs, N = path.shape
        if bs == 0:
            return
        grid = (bs, self.num_bufs, triton.cdiv(self.row_elems, self.block))
        _kv_path_commit_kernel[grid](
            self.ptrs,
            write_ids.to(torch.int64).contiguous(),
            path,
            accept_len,
            self.row_elems,
            STORAGE_TYPE=self.storage_type,
            N=N,
            BLOCK=self.block,
            num_warps=4,
        )


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------
def tree_mask_rows(tree_mask: torch.Tensor, bs: int) -> torch.Tensor:
    """[b, N, N] ancestor mask -> [bs * N, N] rows for the FA3 cascade expand page table; graph
    padding rows (bs > b) see only themselves."""
    b, N, _ = tree_mask.shape
    m = tree_mask.reshape(b * N, N)
    if bs > b:
        eye = torch.eye(N, dtype=torch.bool, device=m.device).repeat(bs - b, 1)
        m = torch.cat([m, eye], 0)
    return m


def path_rows(path: torch.Tensor) -> torch.Tensor:
    """[bs, N] path -> [bs, N] row index of the node at each depth (the leaf repeats past it),
    for gathering per-node rows (hidden states, logits) in path order."""
    leaf_fill = path.clamp(min=0)
    last = torch.cummax(leaf_fill, dim=1).values
    return torch.where(path >= 0, path, last)
