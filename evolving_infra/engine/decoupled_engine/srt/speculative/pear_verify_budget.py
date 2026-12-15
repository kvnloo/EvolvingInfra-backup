# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Batch-wide verify budget of a tree verify (``SGLANG_PEAR_VERIFY_BUDGET``).

A step verifies R(bs) rows in total instead of N per request: every request keeps its root,
and the other R - bs rows go to the best-scored nodes of the whole batch. Path scores never
increase along a request's best-first node order, so a request's kept nodes are its first
``n_eff[b]`` nodes, a subtree closed under parents. The kept rows are packed request by
request (``packed_to_dense``); a pruned node's token is set to -1 so the accept never takes it.

Table: ``"bs:rows;bs:rows;..."`` with rows an integer or ``xK`` (K per request). A batch of
size bs takes the first entry whose bs is >= its size, the last entry above them all; the
rows are clamped to [bs, bs * N]. Example ``8:x16;16:192;24:192;48:384``.
"""
from __future__ import annotations

import functools
from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from decoupled_engine.srt.environ import envs


def parse_table(raw: str) -> Optional[List[Tuple[int, str]]]:
    raw = (raw or "").strip()
    if raw in ("", "0", "off"):
        return None
    entries = []
    for ent in raw.split(";"):
        ent = ent.strip()
        if not ent:
            continue
        key, val = ent.split(":")
        key, val = int(key), val.strip().lower()
        if key <= 0:
            raise ValueError(f"SGLANG_PEAR_VERIFY_BUDGET: bad batch size in {ent!r}")
        if val.startswith("x"):
            if int(val[1:]) <= 0:
                raise ValueError(f"SGLANG_PEAR_VERIFY_BUDGET: bad rows in {ent!r}")
        elif int(val) <= 0:
            raise ValueError(f"SGLANG_PEAR_VERIFY_BUDGET: bad rows in {ent!r}")
        entries.append((key, val))
    entries.sort()
    return entries


@functools.lru_cache(maxsize=None)
def budget_table() -> Optional[Tuple[Tuple[int, str], ...]]:
    t = parse_table(envs.SGLANG_PEAR_VERIFY_BUDGET.get())
    return None if t is None else tuple(t)


def rows_for(bs: int, n_nodes: int, table=None) -> int:
    """Verify rows of a batch of ``bs`` requests (bs * N without a table)."""
    table = budget_table() if table is None else table
    if not table:
        return bs * n_nodes
    val = table[-1][1]
    for key, v in table:
        if bs <= key:
            val = v
            break
    rows = bs * int(val[1:]) if val.startswith("x") else int(val)
    return max(bs, min(rows, bs * n_nodes))


def select_counts(scores: torch.Tensor, rows: int) -> torch.Tensor:
    """[bs, N] path scores (non-increasing along each row) -> [bs] int32 kept nodes per request:
    the root of every request plus the rows - bs best non-root nodes of the batch (ties to the
    lower request, then the lower node)."""
    bs, n = scores.shape
    extra = rows - bs
    if extra <= 0:
        return torch.ones((bs,), dtype=torch.int32, device=scores.device)
    if extra >= bs * (n - 1):
        return torch.full((bs,), n, dtype=torch.int32, device=scores.device)
    rest = scores[:, 1:].float().reshape(-1)
    # break ties toward lower (request, node): subtract a tiny rank-preserving offset
    order = torch.arange(rest.numel(), device=scores.device, dtype=torch.float64)
    key = rest.double() - order * 1e-12
    picked = torch.topk(key, extra, sorted=False).indices
    counts = torch.zeros((bs,), dtype=torch.int32, device=scores.device)
    counts.index_add_(0, (picked // (n - 1)).to(torch.int64), torch.ones_like(picked, dtype=torch.int32))
    return counts + 1


@triton.jit
def _layout_kernel(
    counts_ptr,  # [bs] int32 kept nodes of the live requests
    qo_indptr_ptr,  # [bs_graph + 1] int32 (out)
    p2d_ptr,  # [rows] int64 (out): dense index b * N + i of each packed row, -1 for padding
    d2p_ptr,  # [bs_graph * N] int64 (out): packed row of each dense node, -1 when pruned
    bs,
    bs_graph,
    rows,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # graph padding requests (bs <= b < bs_graph) keep their root only
    offs = tl.arange(0, BLOCK)
    m = offs < bs_graph
    c = tl.load(counts_ptr + offs, mask=offs < bs, other=1)
    c = tl.where(m, c, 0)
    incl = tl.cumsum(c, 0)
    start = incl - c
    tl.store(qo_indptr_ptr + 1 + offs, incl, mask=m)
    tl.store(qo_indptr_ptr + offs * 0, 0, mask=offs == 0)
    total = tl.sum(c, 0)
    for b in range(0, bs_graph):
        cb = tl.sum(tl.where(offs == b, c, 0), 0)
        sb = tl.sum(tl.where(offs == b, start, 0), 0)
        for i in tl.static_range(N):
            dense = b * N + i
            if i < cb:
                tl.store(p2d_ptr + sb + i, dense.to(tl.int64))
                tl.store(d2p_ptr + dense, (sb + i).to(tl.int64))
            else:
                tl.store(d2p_ptr + dense, -1)
    for r in range(total, rows):
        tl.store(p2d_ptr + r, -1)


def packed_layout(counts: torch.Tensor, rows: int, n_nodes: int, bs_graph: Optional[int] = None):
    """[bs] kept nodes -> (qo_indptr [bs_graph + 1] int32, packed_to_dense [rows] int64 with -1
    for padding rows, dense_to_packed [bs_graph * N] int64 with -1 for pruned nodes). Graph
    padding requests (bs <= b < bs_graph) keep their root."""
    bs = counts.shape[0]
    bs_graph = bs if bs_graph is None else int(bs_graph)
    dev = counts.device
    qo = torch.empty((bs_graph + 1,), dtype=torch.int32, device=dev)
    p2d = torch.empty((rows,), dtype=torch.int64, device=dev)
    d2p = torch.empty((bs_graph * n_nodes,), dtype=torch.int64, device=dev)
    _layout_kernel[(1,)](
        counts.to(torch.int32).contiguous(), qo, p2d, d2p, bs, bs_graph, rows, N=n_nodes,
        BLOCK=triton.next_power_of_2(max(bs_graph, 2)),
    )
    return qo, p2d, d2p


@triton.jit
def _packed_expand_rows_kernel(
    p2d, tree_mask, seq_lens, req_indices, req_to_token, page_table, lengths,
    live_bs, N: tl.constexpr, BLOCK: tl.constexpr,
    P2D_S: tl.constexpr, MASK_B: tl.constexpr, MASK_R: tl.constexpr, MASK_C: tl.constexpr,
    LENS_S: tl.constexpr, REQ_S: tl.constexpr, POOL_R: tl.constexpr, POOL_C: tl.constexpr,
    PAGE_R: tl.constexpr, PAGE_C: tl.constexpr, OUT_S: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    packed = tl.load(p2d + row * P2D_S)
    dense = tl.maximum(packed, 0)
    req, node = dense // N, dense % N
    visible = tl.load(
        tree_mask + req * MASK_B + node * MASK_R + offsets * MASK_C,
        mask=(req < live_bs) & (offsets < N), other=0,
    ) != 0
    # Graph padding requests see only their own node. Unused packed rows
    # follow the reference's request-zero, first-slot convention.
    visible = tl.where(req < live_bs, visible, offsets == node)
    visible = tl.where(packed >= 0, visible, offsets == 0) & (offsets < N)
    prefix = tl.cumsum(visible.to(tl.int32), 0)
    length = tl.sum(visible.to(tl.int32), 0)
    # Preserve the order of both parts of the reference's sorted row.
    dst = tl.where(visible, prefix - 1, length + offsets - prefix)
    pool_row = tl.load(req_indices + req * REQ_S).to(tl.int64)
    start = tl.load(seq_lens + req * LENS_S)
    slots = tl.load(
        req_to_token + pool_row * POOL_R + (start + offsets) * POOL_C,
        mask=offsets < N, other=0,
    )
    tl.store(page_table + row * PAGE_R + dst * PAGE_C, slots, mask=offsets < N)
    tl.store(lengths + row * OUT_S, length)


def fill_packed_expand_metadata(p2d, tree_mask, seq_lens, req_indices, req_to_token,
                                page_table, lengths, cumulative_lengths):
    """Write FA3's suffix slots, visible lengths and inclusive ends for packed rows."""
    n = tree_mask.shape[-1]
    _packed_expand_rows_kernel[(p2d.numel(),)](
        p2d, tree_mask, seq_lens, req_indices, req_to_token, page_table, lengths,
        tree_mask.shape[0], n, triton.next_power_of_2(n),
        p2d.stride(0), *tree_mask.stride(), seq_lens.stride(0), req_indices.stride(0),
        *req_to_token.stride(), *page_table.stride(), lengths.stride(0), num_warps=1,
    )
    torch.cumsum(lengths, dim=0, dtype=torch.int32, out=cumulative_lengths)


def uniform_counts(bs: int, rows: int, n_nodes: int, device) -> torch.Tensor:
    """A capture-time layout: rows spread over bs requests (each 1..N)."""
    base, rem = divmod(rows, bs)
    counts = [min(n_nodes, base + (1 if b < rem else 0)) for b in range(bs)]
    return torch.tensor(counts, dtype=torch.int32, device=device)


def mask_pruned(tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """[bs, N] tokens with every node at index >= counts[b] set to -1."""
    n = tokens.shape[1]
    keep = torch.arange(n, device=tokens.device).view(1, n) < counts.view(-1, 1)
    return torch.where(keep, tokens, torch.full_like(tokens, -1))


class TreePack:
    """The packed rows of one tree verify: ``bs`` live requests in a forward of ``bs_graph``
    requests (graph padding keeps one root each) and ``rows`` packed rows."""

    __slots__ = ("bs", "bs_graph", "rows", "n_nodes", "counts", "qo_indptr", "p2d", "d2p")

    def __init__(self, *, bs, bs_graph, rows, n_nodes, counts, qo_indptr, p2d, d2p):
        self.bs, self.bs_graph, self.rows, self.n_nodes = bs, bs_graph, rows, n_nodes
        self.counts, self.qo_indptr, self.p2d, self.d2p = counts, qo_indptr, p2d, d2p

    @classmethod
    def build(cls, *, scores: torch.Tensor, bs_graph: int, rows: int) -> "TreePack":
        """Select the live requests' nodes (scores [bs, N]) for a forward of bs_graph requests
        and ``rows`` packed rows (graph padding requests take one row each)."""
        bs, n = scores.shape
        live_rows = rows - (bs_graph - bs)
        counts = select_counts(scores, live_rows)
        qo, p2d, d2p = packed_layout(counts, rows, n, bs_graph=bs_graph)
        return cls(bs=bs, bs_graph=bs_graph, rows=rows, n_nodes=n, counts=counts,
                   qo_indptr=qo, p2d=p2d, d2p=d2p)

    def packed_rows(self, path_rows: torch.Tensor) -> torch.Tensor:
        """[bs, N] dense node index per depth (``pear_tree.path_rows``) -> packed rows."""
        bs, n = path_rows.shape
        dense = path_rows + torch.arange(bs, device=path_rows.device).view(bs, 1) * n
        return self.d2p[dense.view(-1)].view(bs, n).clamp(min=0)


class TreePacker:
    """Packs the target verify of CUDA graph batch sizes whose budget is below bs * N.

    The graph keeps its dense [bs * N] input buffers; ``head_hook`` (a capture head hook of the
    target runner) gathers the packed token rows inside the captured forward with a static
    per-bs ``p2d``, so every token-wise op runs on R(bs) rows. The worker writes the live
    ``p2d`` into the static buffer before each replay."""

    def __init__(self, n_nodes: int, device):
        self.n_nodes = int(n_nodes)
        self.device = device
        self.p2d: dict = {}
        self.qo: dict = {}
        # SGLANG_PEAR_GDN_PACKED_ROWS: the GDN layers also read the dense-to-packed map.
        self.with_d2p = bool(envs.SGLANG_PEAR_GDN_PACKED_ROWS.get())
        self.d2p: dict = {}

    def rows(self, bs: int) -> int:
        return rows_for(bs, self.n_nodes)

    def active(self, bs: int) -> bool:
        return budget_table() is not None and self.rows(bs) < bs * self.n_nodes

    def static_buffers(self, bs: int):
        if bs not in self.p2d:
            rows = self.rows(bs)
            counts = uniform_counts(bs, rows, self.n_nodes, self.device)
            qo, p2d, d2p = packed_layout(counts, rows, self.n_nodes)
            self.p2d[bs], self.qo[bs] = p2d, qo
            if self.with_d2p:
                self.d2p[bs] = d2p
        return self.p2d[bs], self.qo[bs]

    def stage(self, pack: TreePack) -> None:
        """Before a graph replay of bs_graph requests: the live layout into the static buffers."""
        p2d, qo = self.static_buffers(pack.bs_graph)
        p2d.copy_(pack.p2d)
        qo.copy_(pack.qo_indptr)
        if self.with_d2p:
            self.d2p[pack.bs_graph].copy_(pack.d2p)

    def head_hook(self, runner, forward_batch) -> None:
        """Capture head hook: replace the forward's token rows by the packed rows."""
        if runner.model_runner.is_draft_worker or not forward_batch.forward_mode.is_target_verify():
            return
        bs = int(forward_batch.batch_size)
        if not self.active(bs):
            return
        p2d, qo = self.static_buffers(bs)
        orig = getattr(forward_batch, "_pear_dense_rows", None)
        if orig is None:
            orig = (forward_batch.input_ids, forward_batch.positions, forward_batch.out_cache_loc,
                    forward_batch.mrope_positions, forward_batch.next_token_logits_buffer)
            forward_batch._pear_dense_rows = orig
        ids, pos, loc, mrope, logits_buffer = orig
        idx = p2d.clamp(min=0)
        valid = p2d >= 0
        forward_batch.input_ids = torch.where(valid, ids[idx], torch.zeros_like(ids[idx]))
        forward_batch.positions = torch.where(valid, pos[idx], torch.zeros_like(pos[idx]))
        if loc is not None:
            forward_batch.out_cache_loc = torch.where(valid, loc[idx], torch.zeros_like(loc[idx]))
        if mrope is not None:
            forward_batch.mrope_positions = mrope[:, idx]
        if logits_buffer is not None:
            # The packed rows' logits land in the front rows of the graphs' shared logits
            # buffer; a [rows, vocab] buffer of another shape would make the logits processor
            # allocate an fp32 copy that every captured graph keeps.
            forward_batch.next_token_logits_buffer = logits_buffer[: p2d.numel()]
        spec_info = forward_batch.spec_info
        if spec_info is not None:
            spec_info.tree_pack_p2d = p2d
            spec_info.tree_pack_qo = qo
            if self.with_d2p:
                spec_info.tree_pack_d2p = self.d2p[bs]
