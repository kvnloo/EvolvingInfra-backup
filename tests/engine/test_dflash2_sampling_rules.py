#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Rule check of stock DFlash2 sampling on the engine's GPUs (lossless.md, Procedure 4).

The deployment: Qwen3.8-27B-PEAR with the Qwen3.8-27B-DFlash2 drafter (block 8, so 7
drafted tokens, selector top-k 16), TP 4, sampling at temperature 1.0, top-p 0.95, no
top-k. Each case fixes the target logits at the 8 positions of a verify block and the
selector's candidates and lattice scores at the 7 drafted positions. The test runs the
engine's own sampling code on them:

- drafting: ``_SelectorDraftSampler.stage_sampling_params`` and ``__call__``, whose walk
  is ``CandidateSelector.sample_path`` (``selector_walk_triton``), wired the way
  ``DFlashWorkerV2.forward_batch_generation`` wires the draft cuda graph's outputs; the
  draft model returns the case's candidates and scores;
- acceptance: ``DFlashWorkerV2._accept_block``: ``_selector_sampling_accept`` scatters q
  into a dense buffer and calls ``accept_sampling`` (target probabilities from
  ``build_speculative_verify_target_probs`` with FlashInfer's top-p renorm, then
  ``chain_speculative_sampling_triton``), ``SpecTpSync`` broadcasts the accepted length
  and the bonus token from rank 0, and ``_commit_accept`` builds the committed tokens.

Each GPU is one TP rank: same inputs, same seed (``set_random_seed``), one NCCL group.
The group handed to ``SpecTpSync`` gathers each value from every rank before rank 0's
broadcast and counts the ranks that differ; the drafted tokens, the q rows and the
committed tokens are compared the same way.

Position k of a draw is reached when the draw commits k tokens or more: positions 1 to 7
hold the accepted draft or the residual token there, position 8 the token after a fully
accepted draft. The expected distribution of a position is the target's after the
decoding rule, computed here in float64 from the same fp32 logits.

Four broken copies of the acceptance code run the same cases (``control``): ``no_q``
and ``residual_p`` are copies of reject_sampling.py with one expression changed,
``wrong_q`` and ``bias`` wrap its entry point. The engine's files are not changed.

    python3 test_dflash2_sampling_rules.py --out lines.jsonl [--draws N]

writes one line per case and position for token_forcing.py rules, and a summary
(``<out stem>.summary.json``). ``--mode tree`` runs the same cases through the tree verify
with the keyed sampler instead (``TreeHarness``). Under pytest the module needs torch,
decoupled_engine and 4 GPUs, and skips otherwise.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import socket
import struct
import sys
import tempfile
import time
from types import SimpleNamespace

VOCAB = 248320  # Qwen3.8-27B-PEAR
BLOCK = 8  # Qwen3.8-27B-DFlash2 block_size: the anchor and 7 drafted tokens
SLOTS = BLOCK - 1  # drafted positions per verify
TOP_K = 16  # selector_top_k: candidates per drafted position
TEMPERATURE = 1.0  # the decoding rule
TOP_P = 0.95
TOP_K_RULE = -1  # no top-k
GPUS = 4  # TP ranks of the deployment
MIN_DRAWS = 100000  # token_forcing.py rules: draws a line needs
KINDS = ("flat", "peaked", "near_tie", "draft_excess", "target_outside_draft", "top_p")
CONTROLS = ("no_q", "wrong_q", "residual_p", "bias")
BIAS = 0.01  # probability the bias control moves between two tokens

ANCHOR = 777  # the verified token a drafted block follows
BACKGROUND = -1.0e4  # logit of every token a position does not list: probability 0
TILE = 4096  # BLOCK_V of the acceptance kernel's residual and bonus scans
TILES = -(-VOCAB // TILE)
MARGIN = 2e-3  # distance of every token's preceding mass from top_p
NOISE = 0.35  # spread of the lattice rows around a position's base q, in logits

ENGINE_FILES = (
    "decoupled_engine/srt/speculative/dflash_worker_v2.py",
    "decoupled_engine/kernels/ops/speculative/dspark/dspark_accept.py",
    "decoupled_engine/kernels/ops/speculative/reject_sampling.py",
    "decoupled_engine/srt/speculative/dflash_utils.py",
    "decoupled_engine/kernels/ops/sampling/renorm.py",
    "decoupled_engine/kernels/ops/speculative/dflash.py",
    "decoupled_engine/srt/models/dflash.py",
    "decoupled_engine/srt/speculative/spec_tp_sync.py",
    "decoupled_engine/srt/sampling/sampling_params.py",
    "decoupled_engine/srt/sampling/sampling_batch_info.py",
    "decoupled_engine/srt/speculative/dspark_components/dspark_draft.py",
)


# ---------------------------------------------------------------- cases (pure Python)


def f32(x):
    """x rounded to fp32, the dtype of the engine's logits and lattice scores."""
    return struct.unpack("f", struct.pack("f", x))[0]


def rule_distribution(logits):
    """The target distribution after the decoding rule, in float64: softmax(logits / T),
    then the smallest set of most likely tokens holding top_p, renormalized.

    Unlisted tokens have logit BACKGROUND and probability 0. The case is refused when a
    token's preceding mass lies within MARGIN of top_p, when the last kept and the first
    cut token tie, when a kept token is the vocabulary's last id, or when more than two
    kept tokens share a TILE-wide block: then the nucleus or the kernel's scan would
    depend on rounding."""
    scaled = {t: x / TEMPERATURE for t, x in logits.items()}
    top = max(scaled.values())
    assert BACKGROUND / TEMPERATURE - top < -800, "unlisted tokens must have probability 0"
    weights = {t: math.exp(x - top) for t, x in scaled.items()}
    total = math.fsum(weights.values())
    ranked = sorted(((w / total, t) for t, w in weights.items()), key=lambda x: (-x[0], x[1]))
    kept, first_cut, above = [], None, 0.0
    for p, t in ranked:
        assert abs(above - TOP_P) > MARGIN, f"token {t}: mass above it {above} is at the top-p boundary"
        if above < TOP_P:
            kept.append((t, p))
        elif first_cut is None:
            first_cut = p
        above += p
    if first_cut is not None:
        assert kept[-1][1] > first_cut * 1.001, "the last kept and the first cut token tie"
    norm = math.fsum(p for _, p in kept)
    out = {t: p / norm for t, p in kept}
    assert VOCAB - 1 not in out
    assert max(collections.Counter(t // TILE for t in out).values()) <= 2
    return out


@dataclasses.dataclass
class Case:
    name: str
    kind: str
    # SLOTS lists of TOP_K token ids: the selector's candidates at each drafted position
    candidates: list
    # SLOTS x TOP_K x TOP_K fp32 lattice scores: row r scores the candidates that follow
    # candidate r of the previous position; position 1 reads row 0 (the anchor's)
    scores: list
    # BLOCK dicts {token: fp32 logit}, the target's verify rows; other tokens: BACKGROUND
    logits: list

    def expected(self):
        return [rule_distribution(row) for row in self.logits]


def _pool(rng, singles, doubles):
    """Token ids with at most two in any TILE-wide block, never the last id (the kernel's
    fallback token). The first and the last block are always used."""
    tiles = [0, TILES - 1] + rng.sample(range(1, TILES - 1), singles + doubles - 2)
    ids = []
    for k, tile in enumerate(tiles):
        width = min(TILE, VOCAB - 1 - tile * TILE)
        ids += [tile * TILE + o for o in rng.sample(range(width), 2 if k < doubles else 1)]
    rng.shuffle(ids)
    return ids


def _logits(probs):
    return {t: f32(math.log(p)) for t, p in probs.items()}


def _spread(rng, n, total, floor):
    """n probabilities summing to total, each at least floor, in random proportions."""
    w = [rng.random() + 0.2 for _ in range(n)]
    s = sum(w)
    return [floor + (total - n * floor) * x / s for x in w]


def _scores(rng, bases):
    """Lattice scores scattered around each drafted position's base q: the softmax of a
    row is the base times exp(noise). Position 1 has one row, the anchor's."""
    scores = []
    for e, base in enumerate(bases):
        logs = [math.log(b) for b in base]
        first = [f32(x + rng.uniform(-NOISE, NOISE)) for x in logs]
        scores.append([list(first) if e == 0 else [f32(x + rng.uniform(-NOISE, NOISE)) for x in logs]
                       for _ in range(TOP_K)])
    return scores


def _fill(cand, q, rest):
    """Base q over cand: q for the listed tokens, rest shared equally by the others."""
    others = [c for c in cand if c not in q]
    return [q[c] if c in q else rest / len(others) for c in cand]


def _flat(rng):
    """Every token of a position's support equally likely; the selector near uniform there."""
    core = _pool(rng, 8, 8)[:20]
    sizes = (16, 16, 12, 10, 16, 8, 14, 16)
    candidates, bases, logits = [], [], []
    for j, n in enumerate(sizes):
        if j < SLOTS:
            cand = rng.sample(core, TOP_K)
            support = cand[:n]
            candidates.append(cand)
            extra = 0.003 * (TOP_K - n)
            bases.append([(1 - extra) / n if c in support else 0.003 for c in cand])
        else:
            support = rng.sample(core, n)
        logits.append(_logits({t: 1.0 / n for t in support}))
    return Case("flat", "flat", candidates, _scores(rng, bases), logits)


def _peaked(rng):
    """One token at 0.9 or more; at positions 2 and 5 top-p cuts a small tail."""
    core = _pool(rng, 8, 8)[:20]
    profiles = ((0.93, 0.07), (0.91, 0.035, 0.022, 0.014, 0.009, 0.006, 0.004), (0.94, 0.06), (0.90, 0.10),
                (0.92, 0.026, 0.024, 0.013, 0.009, 0.008), (0.905, 0.095), (0.935, 0.065), (0.92, 0.08))
    candidates, bases, logits = [], [], []
    for j, profile in enumerate(profiles):
        if j < SLOTS:
            cand = rng.sample(core, TOP_K)
            support = cand[:len(profile)]
            candidates.append(cand)
            rest = sum(profile[1:])
            q = {support[0]: 0.78}
            q.update({t: 0.18 * p / rest for t, p in zip(support[1:], profile[1:])})
            bases.append(_fill(cand, q, 0.04))
        else:
            support = rng.sample(core, len(profile))
        logits.append(_logits(dict(zip(support, profile))))
    return Case("peaked", "peaked", candidates, _scores(rng, bases), logits)


def _near_tie(rng):
    """The two most likely tokens within 0.01; the selector prefers the second."""
    core = _pool(rng, 8, 8)[:20]
    profiles = ((0.305, 0.300, 0.13, 0.10, 0.09, 0.075), (0.42, 0.415, 0.165),
                (0.2, 0.195, 0.15, 0.12, 0.11, 0.09, 0.075, 0.06), (0.47, 0.465, 0.065),
                (0.355, 0.35, 0.18, 0.115), (0.25, 0.245, 0.17, 0.13, 0.115, 0.09), (0.405, 0.398, 0.197),
                (0.33, 0.325, 0.2, 0.145))
    candidates, bases, logits = [], [], []
    for j, profile in enumerate(profiles):
        if j < SLOTS:
            cand = rng.sample(core, TOP_K)
            support = cand[:len(profile)]
            candidates.append(cand)
            q = dict(zip(support, profile))
            q[support[0]], q[support[1]] = profile[1] - 0.04, profile[0] + 0.04
            bases.append(_fill(cand, {t: 0.97 * x for t, x in q.items()}, 0.03))
        else:
            support = rng.sample(core, len(profile))
        logits.append(_logits(dict(zip(support, profile))))
    return Case("near_tie", "near_tie", candidates, _scores(rng, bases), logits)


def _draft_excess(rng):
    """8 of the 16 candidates have target probability 0 and hold 0.16 of q."""
    core = _pool(rng, 8, 8)[:20]
    candidates, bases, logits = [], [], []
    for j in range(BLOCK):
        p = _spread(rng, 8, 1.0, 0.055)
        if j < SLOTS:
            cand = rng.sample(core, TOP_K)
            support = cand[:8]
            candidates.append(cand)
            excess = _spread(rng, 8, 0.16, 0.005)
            bases.append([0.84 * x for x in p] + excess)
        else:
            support = rng.sample(core, 8)
        logits.append(_logits(dict(zip(support, p))))
    return Case("draft_excess", "draft_excess", candidates, _scores(rng, bases), logits)


def _target_outside_draft(rng):
    """3 tokens with target probability 0.18 together are not candidates (q = 0)."""
    pool = _pool(rng, 8, 8)
    core = pool[:20]
    candidates, bases, logits = [], [], []
    for j in range(BLOCK):
        if j < SLOTS:
            cand = rng.sample(core, TOP_K)
            inside, outside = cand[:8], rng.sample([t for t in pool if t not in cand], 3)
            p_in, p_out = _spread(rng, 8, 0.82, 0.055), _spread(rng, 3, 0.18, 0.055)
            candidates.append(cand)
            bases.append(_fill(cand, {t: 0.97 * x / 0.82 for t, x in zip(inside, p_in)}, 0.03))
            logits.append(_logits(dict(zip(inside + outside, p_in + p_out))))
        else:
            logits.append(_logits(dict(zip(rng.sample(pool, 11), _spread(rng, 11, 1.0, 0.055)))))
    return Case("target_outside_draft", "target_outside_draft", candidates, _scores(rng, bases), logits)


def _top_p(rng):
    """Logits whose top-p 0.95 nucleus is a head of 4 to 9 tokens: the next head tokens
    and a tail of 1000 tokens are cut. The selector proposes cut tokens (0.12 of q) and
    leaves the least likely nucleus token out."""
    pool = _pool(rng, 8, 8)
    heads = (((0.30, 0.20, 0.14, 0.10, 0.07, 0.05, 0.04, 0.03, 0.025), (0.012, 0.008), 0.025),
             ((0.45, 0.25, 0.12, 0.08, 0.06), (0.015, 0.01), 0.015),
             ((0.22, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.045), (0.02, 0.01), 0.015),
             ((0.62, 0.21, 0.08, 0.045), (0.02, 0.01, 0.005), 0.01),
             ((0.35, 0.30, 0.15, 0.10, 0.06), (0.02,), 0.02),
             ((0.18, 0.16, 0.14, 0.12, 0.10, 0.09, 0.07, 0.05, 0.045), (0.02, 0.01), 0.015),
             ((0.50, 0.30, 0.10, 0.055), (0.025, 0.01), 0.01),
             ((0.28, 0.22, 0.17, 0.12, 0.09, 0.075), (0.02, 0.01), 0.015))
    taken = set(pool) | {VOCAB - 1}
    candidates, bases, logits = [], [], []
    for j, (kept, cut, tail_mass) in enumerate(heads):
        head = rng.sample(pool, len(kept) + len(cut))
        tail, seen = [], set(taken)
        while len(tail) < 1000:
            t = rng.randrange(VOCAB)
            if t not in seen:
                seen.add(t)
                tail.append(t)
        probs = dict(zip(head, kept + cut))
        probs.update({t: tail_mass / len(tail) for t in tail})
        logits.append(_logits(probs))
        if j < SLOTS:
            drafted = head[:len(kept) - 1]
            cut_head = head[len(kept):]
            cand = drafted + cut_head + tail[:TOP_K - len(drafted) - len(cut_head)]
            rng.shuffle(cand)
            q = {t: 0.88 * probs[t] / sum(probs[x] for x in drafted) for t in drafted}
            q.update({t: 0.08 * probs[t] / sum(probs[x] for x in cut_head) for t in cut_head})
            candidates.append(cand)
            bases.append(_fill(cand, q, 0.04))
    return Case("top_p", "top_p", candidates, _scores(rng, bases), logits)


def build_cases(seed=20261122):
    """One case per kind, the same on every rank."""
    makers = (_flat, _peaked, _near_tie, _draft_excess, _target_outside_draft, _top_p)
    cases = [make(random.Random(f"{seed}-{make.__name__}")) for make in makers]
    for case in cases:
        assert len(case.candidates) == SLOTS and len(case.logits) == BLOCK
        for cand in case.candidates:
            assert len(cand) == TOP_K == len(set(cand)) and all(0 <= t < VOCAB for t in cand)
        case.expected()
    return cases


def bias_moves(expected):
    """The bias control's move at each position (row): 0.01 from the most likely token to
    the least likely kept one."""
    moves = []
    for row, dist in enumerate(expected):
        ranked = sorted(dist, key=lambda t: (-dist[t], t))
        moves.append((row, ranked[0], ranked[-1]))
    return moves


# ---------------------------------------------------------------- engine harness (GPU)


class CheckedTpGroup:
    """The TP group SpecTpSync broadcasts through (the GroupCoordinator methods it calls),
    over one NCCL group with a rank per GPU. Before rank 0's broadcast it gathers the
    value from every rank and counts the entries where a rank differs from rank 0."""

    def __init__(self, rank, world, device):
        import torch

        self.rank_in_group = rank
        self.world_size = world
        self.differ = {}
        self.device = device
        self._torch = torch

    def compare(self, name, values):
        import torch.distributed as dist

        values = values.contiguous().view(-1)
        gathered = self._torch.empty((self.world_size * values.numel(),), dtype=values.dtype, device=self.device)
        dist.all_gather_into_tensor(gathered, values)
        gathered = gathered.view(self.world_size, -1)
        count = (gathered != gathered[:1]).sum()
        self.differ[name] = self.differ.get(name, 0) + count

    def broadcast(self, values, src=0):
        import torch.distributed as dist

        self.compare("sync", values)
        dist.broadcast(values, src=src)
        return values


class FixedLatticeDraft:
    """Stands in for DFlash2DraftModel: compute_candidates and the selector's lattice
    return the case's candidates and scores; the selector's walk is the engine's."""

    def __init__(self, selector, candidates, scores):
        self.candidate_selector = selector
        self.candidates = candidates  # [bs, SLOTS, TOP_K] int64
        self.scores = scores  # [bs, SLOTS, TOP_K, TOP_K] fp32
        self.unary = scores[:, :, 0, :].reshape(-1, TOP_K).contiguous()
        selector.build_lattice = self.build_lattice

    def compute_candidates(self, hidden):
        n = hidden.shape[0]
        return self.candidates.view(-1, TOP_K)[:n], self.unary[:n]

    def build_lattice(self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        return self.scores[: candidate_ids.shape[0]]


class Harness:
    """One TP rank: the engine's draft sampler and accept path on one GPU."""

    def __init__(self, rank, world, batch, device):
        import torch

        from decoupled_engine.kernels.ops.speculative import reject_sampling
        from decoupled_engine.kernels.ops.speculative.dspark import dspark_accept
        from decoupled_engine.srt.models.dflash import CandidateSelector
        from decoupled_engine.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
        from decoupled_engine.srt.speculative import dflash_worker_v2
        from decoupled_engine.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
        from decoupled_engine.srt.utils.common import set_random_seed

        self.torch = torch
        self.rank, self.world, self.bs, self.device = rank, world, batch, device
        self.reject_sampling, self.dspark_accept = reject_sampling, dspark_accept
        self.worker_module = dflash_worker_v2
        self.CandidateSelector = CandidateSelector
        self.set_random_seed = set_random_seed
        self.kernel = dspark_accept.chain_speculative_sampling_triton
        assert self.kernel is reject_sampling.chain_speculative_sampling_triton
        assert dflash_worker_v2.SIMULATE_ACC_LEN <= 0, "SGLANG_SIMULATE_ACC_LEN must be unset"

        # The sampling batch of B requests with the deployment's rule, as
        # SamplingBatchInfo.from_schedule_batch builds it (sampling_batch_info.py:169-187, 381-384).
        params = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K_RULE)
        params.verify(VOCAB)
        bs = batch
        self.sampling_info = SimpleNamespace(
            temperatures=torch.full((bs, 1), params.temperature, dtype=torch.float, device=device),
            top_ps=torch.full((bs,), params.top_p, dtype=torch.float, device=device),
            top_ks=torch.full((bs,), params.top_k, dtype=torch.int32, device=device),
            is_all_greedy=params.top_k <= 1,
            need_top_p_sampling=params.top_p != 1.0,
            need_top_k_sampling=params.top_k != TOP_K_ALL,
        )
        assert not self.sampling_info.is_all_greedy and self.sampling_info.need_top_p_sampling
        assert not self.sampling_info.need_top_k_sampling
        # DFlashDraftInputV2's defaults; accept_sampling reads them only for top-k.
        self.draft_input = SimpleNamespace(max_top_k=1, uniform_top_k_value=None)

        # The worker's accept path: the attributes DFlashWorkerV2.__init__ sets that
        # _accept_block and _selector_sampling_accept read (dflash_worker_v2.py:411-491).
        self.group = CheckedTpGroup(rank, world, device)
        worker = object.__new__(dflash_worker_v2.DFlashWorkerV2)
        worker._draft_probs_buf = None
        worker._block_verification = False  # --speculative-use-block-verification is off
        worker._selector_sample = None
        worker._tp_sync = SpecTpSync(self.group)
        worker.block_size = BLOCK
        assert worker._tp_sync.enabled(SpecTpSyncSite.DFLASH_SELECTOR)
        self.worker = worker
        self.tp_sync_sites = sorted(int(s) for s in worker._tp_sync._sites)

        self.hidden = torch.zeros((bs * BLOCK, 8), dtype=torch.bfloat16, device=device)
        block_ids = torch.zeros((bs, BLOCK), dtype=torch.int64, device=device)
        block_ids[:, 0] = ANCHOR
        self.block_ids = block_ids
        self.input_ids = block_ids.view(-1)
        self.prefix_lens = torch.zeros((bs,), dtype=torch.int64, device=device)
        self.draft_tokens = torch.empty((bs, BLOCK), dtype=torch.int64, device=device)
        self.positions = torch.arange(BLOCK, dtype=torch.int64, device=device)
        self.ones = torch.ones((bs * BLOCK,), dtype=torch.int64, device=device)
        self.tmp = tempfile.mkdtemp(prefix=f"p4_rank{rank}_")
        self._broken = {}

    # -- one case

    def load(self, case):
        torch = self.torch
        bs = self.bs
        cand = torch.tensor(case.candidates, dtype=torch.int64, device=self.device)
        scores = torch.tensor(case.scores, dtype=torch.float32, device=self.device)
        selector = self.CandidateSelector(hidden_size=8, vocab_size=VOCAB, state_rank=1, top_k=TOP_K)
        self.draft = FixedLatticeDraft(selector, cand.expand(bs, -1, -1).contiguous(),
                                       scores.expand(bs, -1, -1, -1).contiguous())
        self.sampler = self.worker_module._SelectorDraftSampler(
            draft_model=self.draft, block_size=BLOCK, max_bs=bs, device=self.device, sampling_enabled=True)
        rows = torch.full((BLOCK, VOCAB), BACKGROUND, dtype=torch.float32)
        for j, row in enumerate(case.logits):
            ids = torch.tensor(list(row), dtype=torch.int64)
            rows[j, ids] = torch.tensor([row[t] for t in row.keys()], dtype=torch.float32)
        # Verify logits: row b * BLOCK + j is request b's position j (fp32, as LogitsProcessor returns them).
        self.logits = rows.to(self.device).repeat(bs, 1)

    def unload(self):
        self.draft = self.sampler = self.logits = None
        self.torch.cuda.empty_cache()

    def step(self):
        """One verify of bs requests; returns (commit lengths, committed tokens)."""
        worker, sampler, bs = self.worker, self.sampler, self.bs
        # forward_batch_generation, draft part (dflash_worker_v2.py:2676-2682, 2732-2744, 2810-2812)
        worker._selector_sample = None
        sampler.stage_sampling_params(bs=bs, sampling_info=self.sampling_info)
        sampler(self.hidden, self.input_ids)
        draft_next = sampler.out[: bs * SLOTS].view(bs, SLOTS)
        worker._selector_sample = (sampler.candidate_out[:bs], sampler.q_out[:bs])
        self.draft_tokens[:, 0].copy_(self.block_ids[:, 0])
        self.draft_tokens[:, 1:].copy_(draft_next)
        self.group.compare("draft_tokens", self.draft_tokens)
        self.group.compare("q_rows", sampler.q_out[:bs])
        # forward_batch_generation, accept part (dflash_worker_v2.py:2921-2936)
        accept_len, commit_lens, bonus, out_tokens, _ = worker._accept_block(
            candidates=self.draft_tokens, next_token_logits=self.logits, sampling_info=self.sampling_info,
            draft_input=self.draft_input, prefix_lens=self.prefix_lens, bs=bs)
        self.group.compare("commit_lens", commit_lens)
        self.group.compare("committed", out_tokens)
        return commit_lens, out_tokens

    # -- broken copies

    def broken(self, control, expected):
        """The acceptance kernel's entry point of a broken copy."""
        if control == "no_q":  # accept when the uniform draw is below p(x)
            return self._patched(control, "if q_is_prob & (coin * q < p):", "if q_is_prob & (coin < p):", 1)
        if control == "residual_p":  # residual from p instead of max(0, p - q)
            return self._patched(control, "diff = residual_scale * p_val - q_val", "diff = residual_scale * p_val", 2)
        kernel = self.kernel
        if control == "wrong_q":  # every position tests and corrects with the next position's q

            def wrong_q(**kw):
                kw["draft_probs"] = kw["draft_probs"].roll(-1, dims=1)
                return kernel(**kw)

            return wrong_q
        if control == "bias":  # 0.01 of p moved from one token to another at every position
            moves = bias_moves(expected)

            def bias(**kw):
                probs = kw["target_probs"]
                for row, a, b in moves:
                    probs[:, row, a] -= BIAS
                    probs[:, row, b] += BIAS
                return kernel(**kw)

            return bias
        raise ValueError(control)

    def _patched(self, name, old, new, count):
        if name in self._broken:
            return self._broken[name]
        source = Path(inspect.getsourcefile(self.reject_sampling)).read_text()
        assert source.count(old) == count, f"{name}: {old!r} occurs {source.count(old)} times"
        path = Path(self.tmp) / f"broken_reject_sampling_{name}.py"
        path.write_text(source.replace(old, new))
        spec = importlib.util.spec_from_file_location(f"broken_reject_sampling_{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self._broken[name] = module.chain_speculative_sampling_triton
        return self._broken[name]

    # -- one run of a case

    def run(self, case, seed, control=None, min_reach=None, draws=None, max_draws=None, check_every=8):
        """Draw until every position is reached min_reach times (or max_draws), or exactly
        `draws` draws; returns per-position token counts and the rank comparison."""
        import torch.distributed as dist

        torch = self.torch
        dspark_accept = self.dspark_accept
        fn = self.kernel if control is None else self.broken(control, case.expected())
        self.set_random_seed(seed)  # every rank the same seed, as tp_worker.py does with rank 0's
        self.group.differ = {}
        counts = torch.zeros((BLOCK * VOCAB + 1,), dtype=torch.int64, device=self.device)
        batches = 0
        torch.cuda.synchronize()
        t0 = time.time()
        dspark_accept.chain_speculative_sampling_triton = fn
        try:
            while True:
                commit_lens, out_tokens = self.step()
                reached = self.positions[None, :] < commit_lens.to(torch.int64)[:, None]
                index = torch.where(reached, self.positions[None, :] * VOCAB + out_tokens, BLOCK * VOCAB)
                counts.index_add_(0, index.view(-1), self.ones)
                batches += 1
                if draws is not None:
                    if batches * self.bs >= draws:
                        break
                    continue
                if batches % check_every:
                    continue
                reach = counts[: BLOCK * VOCAB].view(BLOCK, VOCAB).sum(dim=1)
                done = torch.tensor([int(int(reach.min()) >= min_reach or batches * self.bs >= max_draws)],
                                    device=self.device)
                dist.broadcast(done, src=0)
                if int(done):
                    break
        finally:
            dspark_accept.chain_speculative_sampling_triton = self.kernel
        torch.cuda.synchronize()
        seconds = time.time() - t0
        table = counts[: BLOCK * VOCAB].view(BLOCK, VOCAB).cpu()
        per_position = []
        for j in range(BLOCK):
            ids = torch.nonzero(table[j]).view(-1)
            per_position.append({int(t): int(table[j, t]) for t in ids})
        differ = {k: int(v) for k, v in self.group.differ.items()}
        return {"draws": batches * self.bs, "batches": batches, "seconds": seconds, "counts": per_position,
                "differ": differ}


class TreeHarness(Harness):
    """Tree verify with the keyed sampler (SGLANG_PEAR_TREE=ddtree, SGLANG_PEAR_KEYED_SAMPLER=1),
    on the same cases. The engine's code runs: ``_SelectorDraftSampler.__call__`` builds the
    best-first tree of BLOCK nodes on the case's lattice (``pear_tree.build_tree``);
    ``DFlashWorkerV2._tree_predictions`` draws every node's token from the target with the
    position-keyed exponential race (``pear_keyed_sampler.sample_nodes``, seeds from the
    request ids through ``SeedTable``) and broadcasts the draws from rank 0;
    ``pear_tree.tree_accept`` keeps the longest root path whose tokens equal their parents'
    draws. A node's target logits are the case's row of its depth, so position k (the token
    after k - 1 accepted drafts) is expected to follow the case's row k - 1. Every draw is a
    request of its own (a fresh rid, so a fresh seed).

    With ``budget`` K (SGLANG_PEAR_VERIFY_BUDGET), a verify keeps bs * K nodes of the batch by
    path score (``pear_verify_budget.TreePack``, every request keeps its root): only the kept
    nodes' rows are drawn (``pear_keyed_sampler.sample_rows``) and a pruned node is never
    accepted (``mask_pruned``), as in ``DFlashWorkerV2`` with a packed verify graph.

    Broken copies (``control``): ``no_q`` accepts a child equal to its parent's argmax instead
    of its parent's draw; ``wrong_q`` draws every node from its parent's row; ``residual_p``
    takes the bonus from the leaf's parent's row; ``bias`` moves 0.01 of p between two tokens
    before the race."""

    def __init__(self, rank, world, batch, device, budget=None):
        super().__init__(rank, world, batch, device)
        from decoupled_engine.srt.speculative import pear_keyed_sampler, pear_tree, pear_verify_budget

        assert pear_tree.tree_config() is not None, "SGLANG_PEAR_TREE must be ddtree"
        self.pear_tree, self.pks, self.pvb = pear_tree, pear_keyed_sampler, pear_verify_budget
        self.budget = budget
        worker = self.worker
        worker._keyed_seeds = pear_keyed_sampler.SeedTable(batch, device)
        self.req_pool_indices = self.torch.arange(batch, dtype=self.torch.int64, device=device)
        self.draws_made = 0

    def load(self, case):
        torch = self.torch
        super().load(case)
        # node i's logits = the case's row of the node's depth (the tree is fixed per case)
        self.sampler(self.hidden, self.input_ids)
        self.depth = self.sampler.tree_out["depth"][: self.bs].clone()
        rows = self.logits[:BLOCK].clone()
        self.logits = None
        self.node_logits = rows.index_select(0, self.depth.view(-1)).contiguous()
        parent_depth = (self.depth - 1).clamp(min=0)
        self.parent_logits = rows.index_select(0, parent_depth.view(-1)).contiguous()
        self.argmax = torch.argmax(self.node_logits, dim=-1).view(self.bs, BLOCK)

    def unload(self):
        self.node_logits = self.parent_logits = None
        super().unload()

    def _batch(self):
        reqs = []
        for i in range(self.bs):
            reqs.append(SimpleNamespace(
                rid=f"{self.rank_seed}-{self.draws_made + i}", req_pool_idx=i,
                sampling_params=SimpleNamespace(sampling_seed=None)))
        self.draws_made += self.bs
        return SimpleNamespace(reqs=reqs, req_pool_indices=self.req_pool_indices, sampling_info=self.sampling_info)

    def step(self, control=None, expected=None):
        torch, worker, sampler, bs = self.torch, self.worker, self.sampler, self.bs
        sampler.stage_sampling_params(bs=bs, sampling_info=self.sampling_info)
        sampler(self.hidden, self.input_ids)
        tree = self.pear_tree.slice_buffers(sampler.tree_out, bs)
        tokens = tree["tokens"]
        self.group.compare("draft_tokens", tokens)
        batch = self._batch()
        logits = self.parent_logits if control == "wrong_q" else self.node_logits
        depth_rows = self.depth.reshape(-1, 1)  # the depth of every drawn row, in draw order
        pack = None
        if self.budget is not None:
            pack = self.pvb.TreePack.build(scores=tree["score"], bs_graph=bs, rows=bs * self.budget)
            self.group.compare("kept_nodes", pack.counts)
            # the deepest kept node: positions past it cannot be reached under the budget
            kept = torch.arange(BLOCK, device=self.device)[None, :] < pack.counts.view(-1, 1)
            self.kept_depth = int((self.depth * kept).max())
            live = min(pack.rows, bs * BLOCK)
            logits = logits.index_select(0, pack.p2d[:live]).contiguous()
            depth_rows = depth_rows[pack.p2d[:live]]
        if control == "bias":
            probs_fn = self.pks.target_probs
            moves = bias_moves(expected)
            drawn = [0]  # rows drawn so far: the sampler builds the probabilities chunk by chunk

            def biased(*args, **kw):
                p = probs_fn(*args, **kw)  # [chunk rows, 1, vocab]
                rows = p.shape[0] * p.shape[1]
                chunk_depth = depth_rows[drawn[0]:drawn[0] + rows].view(p.shape[0], p.shape[1])
                drawn[0] += rows
                for row, a, b in moves:
                    sel = chunk_depth == row
                    p[..., a] -= BIAS * sel
                    p[..., b] += BIAS * sel
                return p

            self.pks.target_probs = biased
        try:
            pred = worker._tree_predictions(
                batch=batch, logits=logits, target_predict=None, prefix_lens=self.prefix_lens,
                depth=tree["depth"], draft_input=self.draft_input, bs=bs, pack=pack)
        finally:
            if control == "bias":
                self.pks.target_probs = probs_fn
        accept_pred = pred
        if control == "no_q":
            accept_pred = self.argmax
        if pack is not None:
            tokens = self.pvb.mask_pruned(tokens, pack.counts)
        acc = self.pear_tree.alloc_accept_buffers(bs, BLOCK, self.device)
        self.pear_tree.tree_accept(tokens=tokens, parents=tree["parents"], pred=accept_pred,
                                   prefix_lens=self.prefix_lens, out=acc)
        commit_lens, out_tokens = acc["commit_lens"], acc["out_tokens"]
        if control == "no_q":
            # the bonus stays the leaf's draw
            leaf_draw = pred.gather(1, acc["leaf"].view(bs, 1)).view(bs)
            out_tokens = out_tokens.scatter(1, acc["accept_len"].long().view(bs, 1), leaf_draw.view(bs, 1))
        if control == "residual_p":
            parents = tree["parents"].gather(1, acc["leaf"].view(bs, 1)).clamp(min=0)
            parent_draw = pred.gather(1, parents).view(bs)
            out_tokens = out_tokens.scatter(1, acc["accept_len"].long().view(bs, 1), parent_draw.view(bs, 1))
        self.group.compare("commit_lens", commit_lens)
        self.group.compare("committed", out_tokens)
        return commit_lens, out_tokens

    def run(self, case, seed, control=None, min_reach=None, draws=None, max_draws=None, check_every=8):
        import torch.distributed as dist

        torch = self.torch
        self.rank_seed = seed  # rids of this run: "<seed>-<draw>", the same on every rank
        self.draws_made = 0
        self.group.differ = {}
        expected = case.expected()
        counts = torch.zeros((BLOCK * VOCAB + 1,), dtype=torch.int64, device=self.device)
        batches = 0
        torch.cuda.synchronize()
        t0 = time.time()
        while True:
            commit_lens, out_tokens = self.step(control, expected)
            reached = self.positions[None, :] < commit_lens.to(torch.int64)[:, None]
            index = torch.where(reached, self.positions[None, :] * VOCAB + out_tokens, BLOCK * VOCAB)
            counts.index_add_(0, index.view(-1), self.ones)
            batches += 1
            if draws is not None:
                if batches * self.bs >= draws:
                    break
                continue
            if batches % check_every:
                continue
            reach = counts[: BLOCK * VOCAB].view(BLOCK, VOCAB).sum(dim=1)
            # positions deeper than the tree (its kept nodes, under a budget) cannot be reached
            reachable = reach[: self.max_depth() + 2]
            done = torch.tensor([int(int(reachable.min()) >= min_reach or batches * self.bs >= max_draws)],
                                device=self.device)
            dist.broadcast(done, src=0)
            if int(done):
                break
        torch.cuda.synchronize()
        seconds = time.time() - t0
        table = counts[: BLOCK * VOCAB].view(BLOCK, VOCAB).cpu()
        per_position = []
        for j in range(BLOCK):
            ids = torch.nonzero(table[j]).view(-1)
            per_position.append({int(t): int(table[j, t]) for t in ids})
        differ = {k: int(v) for k, v in self.group.differ.items()}
        differ.setdefault("q_rows", 0)
        return {"draws": batches * self.bs, "batches": batches, "seconds": seconds, "counts": per_position,
                "differ": differ, "positions": self.max_depth() + 1}

    def max_depth(self):
        """Depth of the deepest node a verify can accept: the tree's, or its kept nodes' under a budget."""
        return self.kept_depth if self.budget is not None else int(self.depth.max())


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _worker(rank, world, port, config, out):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        if config.get("mode") == "tree":
            harness = TreeHarness(rank, world, config["batch"], device, budget=config.get("budget"))
        else:
            harness = Harness(rank, world, config["batch"], device)
        cases = build_cases()
        if config["cases"]:
            cases = [c for c in cases if c.name in config["cases"]]
        runs = []
        for k, case in enumerate(cases):
            harness.load(case)
            test = harness.run(case, config["seed"] + 100 * k, min_reach=config["draws"],
                               max_draws=config["max_draws"])
            runs.append((case, None, test))
            if rank == 0:
                _log(case.name, None, test)
            control_draws = config["control_draws"] or test["draws"]
            for c, control in enumerate(config["controls"]):
                result = harness.run(case, config["seed"] + 100 * k + 1 + c, control=control, draws=control_draws)
                runs.append((case, control, result))
                if rank == 0:
                    _log(case.name, control, result)
            harness.unload()
        if rank == 0:
            _write(out, runs, config, harness)
    finally:
        dist.destroy_process_group()


def _log(name, control, result):
    reach = [sum(c.values()) for c in result["counts"]]
    print(f"[p4] {name} {control or 'test'}: {result['draws']} draws in {result['seconds']:.0f}s "
          f"({result['draws'] / max(result['seconds'], 1e-9):.0f}/s); reached {reach}; "
          f"ranks differ {result['differ']}", flush=True)


def _write(out, runs, config, harness):
    import torch

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines, summary_runs = [], []
    for case, control, result in runs:
        expected = case.expected()
        agree = all(v == 0 for v in result["differ"].values()) and set(result["differ"]) >= {
            "sync", "draft_tokens", "q_rows", "commit_lens", "committed"}
        for j in range(BLOCK):
            counts = result["counts"][j]
            reached = sum(counts.values())
            if control is not None and reached < MIN_DRAWS:
                continue  # a broken copy that rarely reaches the position: no line
            if j >= result.get("positions", BLOCK):
                continue  # deeper than the tree: no draw can reach it
            line = {"case": case.name, "kind": case.kind, "position": j + 1,
                    "expected": {str(t): p for t, p in sorted(expected[j].items())},
                    "counts": {str(t): n for t, n in sorted(counts.items())},
                    "ranks_agree": agree, "gpus": harness.world, "draws_total": result["draws"]}
            if control is not None:
                line["control"] = control
            lines.append(line)
        summary_runs.append({"case": case.name, "kind": case.kind, "control": control, "draws": result["draws"],
                             "positions": result.get("positions", BLOCK),
                             "batches": result["batches"], "seconds": result["seconds"],
                             "reached": [sum(c.values()) for c in result["counts"]], "ranks_differ": result["differ"],
                             "ranks_agree": agree})
    with open(out, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    root = Path(inspect.getsourcefile(harness.worker_module)).parents[3]
    summary = {
        "config": config, "lines": len(lines), "runs": summary_runs,
        "gpus": [torch.cuda.get_device_name(i) for i in range(harness.world)],
        "torch": torch.__version__, "engine_root": str(root),
        "engine_files": {f: _sha256(root / f) for f in ENGINE_FILES},
        "spec_tp_sync_sites": harness.tp_sync_sites,
        "flashinfer": _version("flashinfer"), "triton": _version("triton"),
    }
    with open(out.with_suffix(".summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[p4] wrote {len(lines)} lines to {out}", flush=True)


def _version(name):
    try:
        return __import__(name).__version__
    except Exception:  # noqa: BLE001 - recorded only
        return None


def generate(out, draws=120000, max_draws=6000000, control_draws=0, batch=512, gpus=GPUS, seed=1234,
             cases=(), controls=CONTROLS, mode="stock", budget=None):
    """Run every case and control on `gpus` GPUs, one TP rank each, and write the lines.
    mode "tree": the tree verify with the keyed sampler (TreeHarness), with ``budget`` K: a
    batch-wide verify budget of K nodes per request."""
    import torch
    import torch.multiprocessing as mp

    if mode == "tree":
        os.environ["SGLANG_PEAR_TREE"] = "ddtree"
        os.environ["SGLANG_PEAR_KEYED_SAMPLER"] = "1"
    else:
        os.environ.pop("SGLANG_PEAR_TREE", None)
        os.environ.pop("SGLANG_PEAR_KEYED_SAMPLER", None)

    if torch.cuda.device_count() < gpus:
        raise RuntimeError(f"needs {gpus} GPUs, found {torch.cuda.device_count()}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = {"draws": draws, "max_draws": max_draws, "control_draws": control_draws, "batch": batch,
              "gpus": gpus, "seed": seed, "cases": list(cases), "controls": list(controls), "mode": mode,
              "budget": budget}
    mp.spawn(_worker, args=(gpus, port, config, str(out)), nprocs=gpus, join=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the JSONL lines for token_forcing.py rules")
    parser.add_argument("--draws", type=int, default=120000, help="draws that reach every position of a test case")
    parser.add_argument("--max-draws", type=int, default=6000000, help="most draws of a test case")
    parser.add_argument("--control-draws", type=int, default=0,
                        help="draws of each broken copy (default: as many as the case's test run)")
    parser.add_argument("--batch", type=int, default=512, help="requests per verify")
    parser.add_argument("--gpus", type=int, default=GPUS)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    parser.add_argument("--controls", default=",".join(CONTROLS))
    parser.add_argument("--mode", default="stock", choices=("stock", "tree"),
                        help="stock: the chain verify; tree: SGLANG_PEAR_TREE with the keyed sampler")
    parser.add_argument("--budget", type=int, default=None,
                        help="tree mode: verify K nodes per request on average, kept by path score over the batch")
    args = parser.parse_args(argv)
    generate(args.out, draws=args.draws, max_draws=args.max_draws, control_draws=args.control_draws,
             batch=args.batch, gpus=args.gpus, seed=args.seed, cases=[c for c in args.cases.split(",") if c],
             controls=[c for c in args.controls.split(",") if c], mode=args.mode, budget=args.budget)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- pytest

if "pytest" in sys.modules and __name__ not in ("__main__", "__mp_main__"):
    import pytest

    torch = pytest.importorskip("torch")
    if importlib.util.find_spec("decoupled_engine") is None:
        pytest.skip("needs decoupled-engine", allow_module_level=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() < GPUS:
        pytest.skip(f"needs {GPUS} CUDA GPUs, one per TP rank", allow_module_level=True)

    pytestmark = pytest.mark.engine
    TOKEN_FORCING = Path(__file__).resolve().parents[2] / "skills/optimize-speculative-decoding/scripts/token_forcing.py"

    def _verdict(tmp_path_factory, mode):
        out = tmp_path_factory.mktemp(f"dflash2_rules_{mode}") / "lines.jsonl"
        generate(out, mode=mode)
        spec = importlib.util.spec_from_file_location("token_forcing", TOKEN_FORCING)
        token_forcing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(token_forcing)
        return token_forcing.rules(token_forcing.read_jsonl(out))

    @pytest.fixture(scope="module")
    def verdict(tmp_path_factory):
        return _verdict(tmp_path_factory, "stock")

    @pytest.fixture(scope="module")
    def tree_verdict(tmp_path_factory):
        return _verdict(tmp_path_factory, "tree")

    def test_stock_selector_sampling_outputs_the_target_distribution(verdict):
        assert not verdict["failed"], verdict["failed"]

    def test_every_broken_copy_fails_a_line(verdict):
        assert not verdict["controls_not_rejected"], verdict["controls_not_rejected"]

    def test_tree_keyed_sampling_outputs_the_target_distribution(tree_verdict):
        assert not tree_verdict["failed"], tree_verdict["failed"]

    def test_every_broken_tree_copy_fails_a_line(tree_verdict):
        assert not tree_verdict["controls_not_rejected"], tree_verdict["controls_not_rejected"]
