# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Position-keyed exact sampling for tree verification (``SGLANG_PEAR_KEYED_SAMPLER``).

Every verify row ``i`` of request ``b`` is a tree node at depth ``d_i``; its root path is the
token prefix it conditions on. The row draws ONE token from the target distribution, built
exactly as the DFlash2 chain verify builds it (temperature, then top-k and top-p,
``build_speculative_verify_target_probs``):

    x[b, i] = argmin_v  E(seed_b, pos, v) / p[b, i, v]          pos = prefix_len_b + d_i

``E`` are i.i.d. Exp(1) variables from a counter-based generator keyed by (request seed,
absolute position, vocab id): the exponential-race form of the Gumbel-max sampler. The tree
accept then descends from a node to a child whose token equals the node's draw; the draw of
the last accepted node is the bonus token.

Exactness. The noise of position ``n`` is a fixed function of (seed, n). A committed token at
position ``n + 1`` is always ``argmin_v E(seed, n, v) / p(v | committed prefix)``: the row that
produced it lies on the committed path, so its root path IS the committed prefix. By induction
the whole output equals the output of plain autoregressive exponential-race sampling with the
same noise field, token for token, whatever the trees were. The trees only decide how many of
those tokens one step commits. Autoregressive exponential-race sampling with i.i.d. noise
samples every position exactly from p, so this does too.

Seeds. A request's seed is its ``sampling_seed`` when given, else 63 bits hashed from its
request id, so every TP rank derives the same seed without a collective. The draws are still
broadcast from rank 0 by default. With TP row sampling, every rank samples a disjoint slice
of the replicated full-vocabulary logits and all-gathers the resulting integer token IDs.

Greedy rows (top_k <= 1) take the argmax of their logits. Requests with penalties, min_p,
logit bias, grammar or a custom logit processor are rejected: the verify rows do not see
their in-tree prefix for penalties, and the others change p in ways the race does not model.
"""
from __future__ import annotations

import hashlib
import logging
from typing import List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

_M64 = (1 << 64) - 1


def _s64(x: int) -> int:
    """Python int (mod 2^64) -> the signed 64-bit integer with the same bits."""
    x &= _M64
    return x - (1 << 64) if x >= (1 << 63) else x


# splitmix64 constants (signed views of the usual unsigned ones)
GAMMA = _s64(0x9E3779B97F4A7C15)
C1 = _s64(0xBF58476D1CE4E5B9)
C2 = _s64(0x94D049BB133111EB)
KPOS = _s64(0xD6E8FEB86659FD93)
_U53 = 1.0 / float(1 << 53)


# ------------------------------------------------------------------------------------------
# request checks and seeds
# ------------------------------------------------------------------------------------------
def unsupported_reason(reqs: Sequence, sampling_info) -> Optional[str]:
    """Why this batch cannot use the keyed sampler, or None (host-side metadata only)."""
    if sampling_info is None:
        return None
    if getattr(sampling_info, "has_custom_logit_processor", False):
        return "custom logit processors"
    pen = getattr(sampling_info, "penalizer_orchestrator", None)
    if pen is not None and pen.is_required:
        return "frequency, presence or repetition penalties"
    if getattr(sampling_info, "acc_linear_penalties", None) is not None:
        return "frequency, presence or repetition penalties"
    if getattr(sampling_info, "need_min_p_sampling", False):
        return "min_p"
    if getattr(sampling_info, "logit_bias", None) is not None:
        return "logit_bias"
    if getattr(sampling_info, "grammar_mask", None) is not None:
        return "grammar"
    return None


def request_seed(req) -> int:
    """The request's 63-bit noise seed: ``sampling_seed`` when given, else a hash of the rid."""
    seed = getattr(req, "_pear_keyed_seed", None)
    if seed is None:
        given = getattr(req.sampling_params, "sampling_seed", None)
        if given is not None:
            seed = _s64(int(given)) & ((1 << 63) - 1)
        else:
            digest = hashlib.blake2b(str(req.rid).encode(), digest_size=8).digest()
            seed = int.from_bytes(digest, "little") & ((1 << 63) - 1)
        req._pear_keyed_seed = seed
    return seed


class SeedTable:
    """Per-request seeds on the GPU, indexed by req-pool row: a step gathers them with the
    batch's ``req_pool_indices``; the host writes a row only when its owner changes."""

    def __init__(self, size: int, device):
        self.seeds = torch.zeros((int(size) + 1,), dtype=torch.int64, device=device)
        self._host: List[Optional[int]] = [None] * (int(size) + 1)

    def gather(self, reqs: Sequence, req_pool_indices: torch.Tensor) -> torch.Tensor:
        rows, vals = [], []
        for req in reqs:
            row = int(req.req_pool_idx)
            seed = request_seed(req)
            if self._host[row] != seed:
                self._host[row] = seed
                rows.append(row)
                vals.append(seed)
        if rows:
            idx = torch.tensor(rows, dtype=torch.int64, pin_memory=True)
            val = torch.tensor(vals, dtype=torch.int64, pin_memory=True)
            self.seeds.index_copy_(
                0,
                idx.to(self.seeds.device, non_blocking=True),
                val.to(self.seeds.device, non_blocking=True),
            )
        return self.seeds[req_pool_indices.to(torch.int64)]


# ------------------------------------------------------------------------------------------
# target distribution
# ------------------------------------------------------------------------------------------
def target_probs(
    next_token_logits: torch.Tensor,
    sampling_info,
    *,
    bs: int,
    n_nodes: int,
    draft_input=None,
) -> torch.Tensor:
    """[bs * N, V] logits -> [bs, N, V] fp32 target probabilities, exactly as the DFlash2 chain
    verify builds them (``accept_sampling``): temperature only through ``SoftmaxTemp``, with
    top-k or top-p through ``build_speculative_verify_target_probs``."""
    from decoupled_engine.kernels.ops.speculative.dspark.dspark_accept import (
        SoftmaxTemp,
    )
    from decoupled_engine.srt.speculative.dflash_utils import (
        build_speculative_verify_target_probs,
    )

    if not sampling_info.need_top_k_sampling and not sampling_info.need_top_p_sampling:
        if next_token_logits.dtype != torch.float32:
            # bf16 verify logits (SGLANG_PEAR_VERIFY_LOGITS_BF16): the softmax kernels keep
            # their input dtype, so they get the exact fp32 widening.
            next_token_logits = next_token_logits.float()
        return SoftmaxTemp.execute(
            logits=next_token_logits,
            temperatures=sampling_info.temperatures,
            rows_per_request=n_nodes,
        ).view(bs, n_nodes, -1)
    return build_speculative_verify_target_probs(
        next_token_logits=next_token_logits,
        sampling_info=sampling_info,
        draft_token_num=n_nodes,
        bs=bs,
        max_top_k=getattr(draft_input, "max_top_k", None),
        uniform_top_k_value=getattr(draft_input, "uniform_top_k_value", None),
    )


# ------------------------------------------------------------------------------------------
# keyed exponential race: torch reference
# ------------------------------------------------------------------------------------------
def _lsr(x: torch.Tensor, s: int) -> torch.Tensor:
    return (x >> s) & ((1 << (64 - s)) - 1)


def _mix(x: torch.Tensor) -> torch.Tensor:
    """splitmix64 finalizer on int64 tensors (wrapping arithmetic, logical shifts)."""
    x = (x ^ _lsr(x, 30)) * C1
    x = (x ^ _lsr(x, 27)) * C2
    return x ^ _lsr(x, 31)


def row_keys(seeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """int64 [bs, N] row key = mix(mix(seed) ^ (pos * KPOS)): one stream per (seed, position)."""
    s = _mix(seeds.to(torch.int64).view(-1, 1))
    return _mix(s ^ (positions.to(torch.int64) * KPOS))


def exp_noise(keys: torch.Tensor, vocab: int) -> torch.Tensor:
    """float64 [..., vocab] Exp(1) noise of the rows with these keys."""
    v = torch.arange(1, vocab + 1, dtype=torch.int64, device=keys.device)
    x = _mix(keys.unsqueeze(-1) + v * GAMMA)
    u = (_lsr(x, 11).to(torch.float64) + 0.5) * _U53
    return -torch.log(u)


def keyed_sample_torch(
    probs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """[bs, N, V] probs, [bs] seeds, [bs, N] absolute positions -> [bs, N] int64 draws."""
    bs, n, v = probs.shape
    e = exp_noise(row_keys(seeds, positions), v)
    p = probs.to(torch.float64)
    r = torch.where(p > 0, e / p, torch.full_like(e, float("inf")))
    return r.argmin(dim=-1).to(torch.int64)


# ------------------------------------------------------------------------------------------
# keyed exponential race: Triton kernel (one program per (row, vocab chunk))
# ------------------------------------------------------------------------------------------
_KERNEL = None
_CHUNK = 1024


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _mix_tl(x, C1, C2):
        x = (x ^ (x.to(tl.uint64) >> 30).to(tl.int64)) * C1
        x = (x ^ (x.to(tl.uint64) >> 27).to(tl.int64)) * C2
        return x ^ (x.to(tl.uint64) >> 31).to(tl.int64)

    @triton.jit
    def _pear_race_kernel(
        probs_ptr,  # [R, V] fp32, row stride probs_stride
        seeds_ptr,  # [bs] int64
        pos_ptr,  # [R] int64
        val_out,  # [R, NCH] fp64
        idx_out,  # [R, NCH] int64
        V,
        NCH,
        N_PER_REQ,
        probs_stride,
        GAMMA,
        C1,
        C2,
        KPOS,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        ch = tl.program_id(1).to(tl.int64)
        seed = tl.load(seeds_ptr + row // N_PER_REQ)
        pos = tl.load(pos_ptr + row)
        key = _mix_tl(_mix_tl(seed, C1, C2) ^ (pos * KPOS), C1, C2)
        offs = ch * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < V
        p = tl.load(probs_ptr + row * probs_stride + offs, mask=m, other=0.0)
        big = float("inf")
        if tl.max(p, 0) > 0:  # chunks outside the support skip the noise
            x = _mix_tl(key + (offs + 1) * GAMMA, C1, C2)
            u = ((x.to(tl.uint64) >> 11).to(tl.float64) + 0.5) * 1.1102230246251565e-16
            e = -tl.log(u)
            r = tl.where(p > 0, e / p.to(tl.float64), big)
            best = tl.min(r, 0)
            bi = tl.min(tl.where(r == best, offs, V), 0)
            tl.store(val_out + row * NCH + ch, best)
            tl.store(idx_out + row * NCH + ch, bi)
        else:
            tl.store(val_out + row * NCH + ch, big + 0.0 * seed.to(tl.float64))
            tl.store(idx_out + row * NCH + ch, ch * BLOCK)

    _KERNEL = _pear_race_kernel
    return _KERNEL


def keyed_sample_triton(
    probs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    bs, n, v = probs.shape
    rows = bs * n
    nch = (v + _CHUNK - 1) // _CHUNK
    p = probs if probs.dtype == torch.float32 else probs.float()
    p = p.reshape(rows, v)
    if p.stride(-1) != 1:
        p = p.contiguous()
    val = torch.empty((rows, nch), dtype=torch.float64, device=probs.device)
    idx = torch.empty((rows, nch), dtype=torch.int64, device=probs.device)
    pos = positions.to(torch.int64).reshape(-1).contiguous()
    _kernel()[(rows, nch)](
        p,
        seeds.to(torch.int64).contiguous(),
        pos,
        val,
        idx,
        v,
        nch,
        n,
        p.stride(0),
        GAMMA,
        C1,
        C2,
        KPOS,
        BLOCK=_CHUNK,
    )
    best = val.argmin(dim=1, keepdim=True)
    return torch.gather(idx, 1, best).view(bs, n)


def keyed_sample(
    probs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    if probs.is_cuda:
        return keyed_sample_triton(probs, seeds, positions)
    return keyed_sample_torch(probs, seeds, positions)


# Rows of one target-probability chunk: the fp32 temporaries of a chunk (the tempered logits,
# the softmax and the top-p renormalization, each [rows, vocab]) stay near 3 x 128 x vocab x 4 B
# however many rows a verify draws.
SAMPLE_CHUNK_ROWS = 128


def sample_nodes(
    next_token_logits: torch.Tensor,
    sampling_info,
    *,
    bs: int,
    n_nodes: int,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    draft_input=None,
    chunk_rows: int = SAMPLE_CHUNK_ROWS,
    tp_group=None,
    vocab_sharded: bool = False,
) -> torch.Tensor:
    """The per-node draws of one verify pass: [bs, N] int64. ``positions`` [bs, N] = prefix
    length + node depth. Greedy rows (top_k <= 1) take the argmax of their logits."""
    req_of_row = torch.arange(bs, device=next_token_logits.device).repeat_interleave(n_nodes)
    return sample_rows(
        next_token_logits,
        sampling_info,
        req_of_row=req_of_row,
        seeds=seeds,
        positions=positions.reshape(-1),
        draft_input=draft_input,
        chunk_rows=chunk_rows,
        tp_group=tp_group,
        vocab_sharded=vocab_sharded,
    ).view(bs, n_nodes)


def sample_rows(
    logits: torch.Tensor,
    sampling_info,
    *,
    req_of_row: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    draft_input=None,
    chunk_rows: int = SAMPLE_CHUNK_ROWS,
    tp_group=None,
    vocab_sharded: bool = False,
) -> torch.Tensor:
    """The draws of verify rows: row r belongs to request ``req_of_row[r]`` and sits at
    ``positions[r]``. Each row's target distribution uses its request's temperature, top-k and
    top-p, as the DFlash2 chain verify builds it; the rows are drawn ``chunk_rows`` at a time
    (every row's draw depends on its own row only). Greedy rows (top_k <= 1) take the argmax."""
    from types import SimpleNamespace

    total_rows = logits.shape[0]
    if tp_group is not None:
        rows_per_rank = (total_rows + tp_group.world_size - 1) // tp_group.world_size
        start = tp_group.rank_in_group * rows_per_rank
        owned = slice(start, start + rows_per_rank)
        req_of_row = req_of_row[owned]
        positions = positions.reshape(-1)[owned]
        if vocab_sharded:
            # Sender layout [destination, row, local vocab]. The receive buffer
            # has [source, row, local vocab]; reassemble all vocab IDs of a row.
            padded_rows = rows_per_rank * tp_group.world_size
            if total_rows < padded_rows:
                logits = torch.nn.functional.pad(logits, (0, 0, 0, padded_rows - total_rows))
            send = logits.contiguous()
            received = torch.empty_like(send)
            tp_group.all_to_all_single(received.view(-1), send.view(-1))
            from decoupled_engine.srt.environ import envs

            if (
                logits.is_cuda
                and logits.dtype == torch.bfloat16
                and sampling_info.temperatures.dtype == torch.float32
                and sampling_info.need_top_p_sampling
                and not sampling_info.need_top_k_sampling
                and rows_per_rank <= chunk_rows
                and envs.SGLANG_PEAR_TP_FUSE_VOCAB_SCALE.get()
            ):
                from decoupled_engine.kernels.ops.sampling.pear_vocab_rows import scaled_owner_rows

                from decoupled_engine.srt.speculative.dflash_utils import _dflash_top_p_renorm_prob

                r = req_of_row.to(torch.int64)
                if r.numel():
                    scaled = scaled_owner_rows(
                        received, sampling_info.temperatures.view(-1)[r],
                        rows_per_rank, r.numel(), tp_group.world_size,
                    )
                    probs = _dflash_top_p_renorm_prob(
                        torch.softmax(scaled, dim=-1), sampling_info.top_ps.view(-1)[r]
                    )
                    draws = keyed_sample(
                        probs.unsqueeze(1), seeds.view(-1)[r], positions.reshape(-1, 1)
                    ).flatten()
                else:
                    draws = logits.new_empty(0, dtype=torch.int64)
                return _share_tp_row_draws(draws, rows_per_rank, total_rows, tp_group)
            logits = (
                received.view(tp_group.world_size, rows_per_rank, send.shape[1])
                .transpose(0, 1)
                .reshape(rows_per_rank, tp_group.world_size * send.shape[1])
            )[:req_of_row.numel()]
        else:
            logits = logits[owned]
    elif vocab_sharded:
        raise ValueError("TP vocab shards require a sampling group")
    rows = logits.shape[0]
    r = req_of_row.to(torch.int64)
    temperatures = sampling_info.temperatures.view(-1, 1)[r]
    top_ps = sampling_info.top_ps.view(-1)[r]
    top_ks = sampling_info.top_ks.view(-1)[r]
    row_seeds = seeds.view(-1)[r]
    row_positions = positions.reshape(rows, 1)
    draws = torch.empty((rows,), dtype=torch.int64, device=logits.device)
    step = max(1, int(chunk_rows))
    for start in range(0, rows, step):
        end = min(rows, start + step)
        chunk_info = SimpleNamespace(
            temperatures=temperatures[start:end],
            top_ps=top_ps[start:end],
            top_ks=top_ks[start:end],
            need_top_p_sampling=sampling_info.need_top_p_sampling,
            need_top_k_sampling=sampling_info.need_top_k_sampling,
        )
        probs = target_probs(
            logits[start:end], chunk_info, bs=end - start, n_nodes=1, draft_input=draft_input
        )
        draws[start:end] = keyed_sample(
            probs.view(end - start, 1, -1), row_seeds[start:end], row_positions[start:end]
        ).view(end - start)
        del probs
    if bool(sampling_info.need_top_k_sampling):
        greedy = top_ks <= 1
        draws = torch.where(greedy, torch.argmax(logits, dim=-1), draws)
    if tp_group is not None:
        return _share_tp_row_draws(draws, rows_per_rank, total_rows, tp_group)
    return draws


def _share_tp_row_draws(draws, rows_per_rank, total_rows, tp_group):
    # Contiguous row blocks keep rank order equal to the original verify order.
    # Empty and short last blocks still enter the same fixed-size collective.
    if draws.numel() < rows_per_rank:
        draws = torch.nn.functional.pad(draws, (0, rows_per_rank - draws.numel()))
    gathered = draws.new_empty(rows_per_rank * tp_group.world_size)
    tp_group.all_gather_into_tensor(gathered, draws)
    return gathered[:total_rows]
