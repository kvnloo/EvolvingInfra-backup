# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Snapshot-free GDN tree verify (kernel A), the time-major tree conv and the replay commits.

Adapted from SpecPilot (arXiv 2611.02501, Apache-2.0): ``specpilot_db_conv`` (tree conv and conv commit),
``specpilot_d8_gdn`` (verify as a conv -> prep -> state chain, here without the fused gated RMSNorm: the model
applies the norm after the backend) and ``specpilot_tree_gdn`` (replay commit, here with a separate destination).

Tree layout per request: N nodes, node 0 the root, parents precede children. The tree arrives as first-child /
next-sibling int32 links [bs, N] (-1 = none), from which the kernels rebuild the parents exactly as the stock tree
conv does, or as parents [bs, N] (the root entry is ignored).

Verify of one GDN layer (``gdn_tree_verify_a``):
  * the first GDN layer of a forward builds the tree meta (``build_tree_meta``): parents (root stored as 0), the
    three conv ancestors of every node (<= 0: a conv state column) and the strict-ancestor bits (N <= 32);
  * conv, per (request, feature block): the 4-tap conv + SiLU of every node along its root path, falling back to the
    conv state columns above the root, in the stock kernel's accumulation order (bitwise equal output); the raw node
    inputs go time-major to ``xin`` for the conv commit; the conv state is not written;
  * prep, per (request, value head): g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), L2-normalised q, k
    (eps 1e-6), q scaled by K**-0.5; the commit inputs (normalised k, raw v, g, beta); and the V-independent solve
    folded into the output operand Pf = P (I + X)^-1 = P (I - X)(I + X^2)(I + X^4)(I + X^8)[(I + X^16) when the tree
    is deeper than 15] in exact fp32, where X = diag(beta) (Anc o e^(gam_t - gam_s) o Kn Kn^T) is strictly lower
    triangular, P = AncEq o e^(gam_t - gam_s) o Qn Kn^T and gam_t sums g over the root path of t;
  * state, per (request, value head): o = e^gam (Qn h0) + Pf beta (v - e^gam Kn h0), with h0 split into three bf16
    terms so the tensor-core products are fp32-exact. The SSM state is read only.
The prep and state kernels are programmatic-dependent launches (PDL, sm_90): each starts while its producer runs and
waits for it before reading its output.

Commit after the accept (``gdn_tree_commit``, ``tree_conv_commit``): replay the accepted root path
path[b, 0..depth[b]] from the state of ``src_slots[b]`` with the stored commit inputs and write the result to
``dst_slots[b]``. The live commit uses dst = src and depth = accept_len; a track commit (the state at a cache
boundary inside the accepted path) uses dst = the track slot and depth = the boundary depth and must run before the
live commit, which overwrites the source in place. dst < 0 or depth < 0 skips the request.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


def _np2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def _np16(n: int) -> int:
    return max(16, _np2(n))


def pdl_supported(device) -> bool:
    """Programmatic dependent launch needs sm_90 or newer."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(dev)[0] >= 9


class TreeGDNScratch:
    """Scratch of the tree verify, allocated once before CUDA graph capture (kernels keep its addresses).

    rows: scratch rows (a request's row is ``rows[b]``, the batch position, clamped like
    ``build_verify_intermediate_state_indices``); max_bs: largest verify batch (per-verify tree data is indexed by
    batch position). ``commit_inputs`` allocates kernel A's per-verify temporaries and its commit inputs; the conv
    path alone (kernel B) needs only ``xin``, ``parents`` and ``meta``.

    Buffers:
      xin     [L, rows, N, conv_dim]   time-major raw node inputs of the last verify (conv commit input)
      parents [max_bs, N] int32        parents of the last verify (root stored as 0)
      meta    [max_bs * 4 * N] int32   per request: conv ancestors a1, a2, a3 and strict-ancestor bits, each [N]
      kn      [L, rows, N, H, K] fp32  L2-normalised k (commit input)
      v       [L, rows, N, HV, V]      raw v, activation dtype (commit input)
      g, beta [L, rows, N, HV] fp32    gate and beta (commit inputs)
    A verify may use fewer nodes than N: every kernel takes the buffers' strides.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        rows: int,
        n_nodes: int,
        conv_dim: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        max_bs: Optional[int] = None,
        conv_dtype: torch.dtype = torch.bfloat16,
        device="cuda",
        commit_inputs: bool = True,
    ):
        L, N = int(num_layers), int(n_nodes)
        H, HV, K, V = int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
        assert 1 <= N <= 32, "the tree meta holds at most 32 nodes"
        assert HV % H == 0 and conv_dim == 2 * H * K + HV * V, (conv_dim, H, HV, K, V)
        max_bs = int(rows if max_bs is None else max_bs)
        NP = _np16(N)
        self.num_layers, self.rows, self.max_bs, self.n_nodes = L, int(rows), max_bs, N
        self.conv_dim, self.H, self.HV, self.K, self.V = int(conv_dim), H, HV, K, V
        self.conv_dtype = conv_dtype
        self.xin = torch.zeros((L, rows, N, conv_dim), dtype=conv_dtype, device=device)
        self.parents = torch.zeros((max_bs, N), dtype=torch.int32, device=device)
        self.meta = torch.zeros((max_bs * 4 * N,), dtype=torch.int32, device=device)
        self.kn = self.v = self.g = self.beta = None
        self.conv_out = self.pf = self.fac = None
        if commit_inputs:
            self.kn = torch.zeros((L, rows, N, H, K), dtype=torch.float32, device=device)
            self.v = torch.zeros((L, rows, N, HV, V), dtype=conv_dtype, device=device)
            self.g = torch.zeros((L, rows, N, HV), dtype=torch.float32, device=device)
            self.beta = torch.zeros((L, rows, N, HV), dtype=torch.float32, device=device)
            self.conv_out = torch.zeros((max_bs * N, conv_dim), dtype=conv_dtype, device=device)
            self.pf = torch.zeros((max_bs * HV * NP * NP,), dtype=torch.float32, device=device)
            self.fac = torch.zeros((max_bs * HV * 4 * NP,), dtype=torch.float32, device=device)

    def meta_view(self, bs: int, n_nodes: int) -> torch.Tensor:
        return self.meta[: bs * 4 * n_nodes].view(bs, 4, n_nodes)

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.xin, self.parents, self.meta, self.kn, self.v, self.g, self.beta, self.conv_out,
                      self.pf, self.fac)
            if t is not None
        )


# ----------------------------------------------------------------------------------------------------------------
# tree meta
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _rebuild_parents(nt_ptr, ns_ptr, b, snt, sns, tt, vt, N: tl.constexpr, NP: tl.constexpr):
    # the stock tree conv's walk: child nt[i] gets parent i, sibling ns[i] gets the parent of i (root stays 0)
    nt = tl.load(nt_ptr + b * snt + tt, mask=vt, other=-1).to(tl.int32)
    ns = tl.load(ns_ptr + b * sns + tt, mask=vt, other=-1).to(tl.int32)
    par = tl.zeros([NP], dtype=tl.int32)
    for i in tl.static_range(N):
        nti = tl.sum(tl.where(tt == i, nt, 0), 0)
        par = tl.where((tt == nti) & (nti != -1), i, par)
        nsi = tl.sum(tl.where(tt == i, ns, 0), 0)
        pi = tl.sum(tl.where(tt == i, par, 0), 0)
        par = tl.where((tt == nsi) & (nsi != -1), pi, par)
    return par


@triton.jit
def _conv_ancestors(par, tt):
    # ancestors of the stock walk: a > 0 -> parent(a); a <= 0 -> a - 1 (0 = root input, -1/-2/-3 = state columns)
    pm = tt[None, :]
    a1 = tl.where(tt > 0, par, tt - 1)
    p_a1 = tl.sum(tl.where(pm == a1[:, None], par[None, :], 0), 1)
    a2 = tl.where(a1 > 0, p_a1, a1 - 1)
    p_a2 = tl.sum(tl.where(pm == a2[:, None], par[None, :], 0), 1)
    a3 = tl.where(a2 > 0, p_a2, a2 - 1)
    return a1, a2, a3


@triton.jit
def _tree_meta_kernel(
    nt_ptr,  # [bs, N] first child
    ns_ptr,  # [bs, N] next sibling
    par_ptr,  # [bs, N] parents: written (root = 0), or read when PARENTS_GIVEN (root entry ignored)
    meta_ptr,  # [bs, 4, N] int32 (out): a1, a2, a3, strict-ancestor bits
    snt,
    sns,
    spr,
    N: tl.constexpr,
    NP: tl.constexpr,
    PARENTS_GIVEN: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    tt = tl.arange(0, NP)
    vt = tt < N
    if PARENTS_GIVEN:
        par = tl.load(par_ptr + b * spr + tt, mask=vt, other=0).to(tl.int32)
        par = tl.where(tt == 0, 0, par)
    else:
        par = _rebuild_parents(nt_ptr, ns_ptr, b, snt, sns, tt, vt, N, NP)
        tl.store(par_ptr + b * spr + tt, par.to(par_ptr.dtype.element_ty), mask=vt)
    a1, a2, a3 = _conv_ancestors(par, tt)
    # strict ancestors by pointer jumping: bits_t |= bits_jump(t), jump_t = jump_jump(t); 5 rounds cover 31 hops
    pm = tt[None, :]
    wpar = tl.where((tt > 0) & vt, par, -1)
    bits = tl.where(wpar >= 0, (1 << tl.maximum(wpar, 0)).to(tl.int32), 0)
    jmp = wpar
    for _ in tl.static_range(5):
        sel = pm == jmp[:, None]
        bits = bits | tl.sum(tl.where(sel, bits[None, :], 0), 1)
        jmp = tl.where(jmp >= 0, tl.sum(tl.where(sel, jmp[None, :], 0), 1), -1)
        jmp = tl.where(tl.sum(sel.to(tl.int32), 1) > 0, jmp, -1)
    base = meta_ptr + b * 4 * N
    tl.store(base + tt, a1, mask=vt)
    tl.store(base + N + tt, a2, mask=vt)
    tl.store(base + 2 * N + tt, a3, mask=vt)
    tl.store(base + 3 * N + tt, bits, mask=vt)


def build_tree_meta(
    scratch: TreeGDNScratch,
    bs: int,
    n_nodes: int,
    *,
    next_token: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    parents: Optional[torch.Tensor] = None,
    parents_given: bool = False,
) -> torch.Tensor:
    """Builds the tree meta of a verify into ``scratch.meta``; returns it as [bs, 4, N].

    parents [>= bs, >= N] (any integer dtype; default ``scratch.parents``): rebuilt from the first-child /
    next-sibling links and written (root = 0), or, with ``parents_given``, read (root entry ignored) and the links
    are not read."""
    N = int(n_nodes)
    assert 1 <= N <= scratch.n_nodes and bs <= scratch.max_bs
    meta = scratch.meta_view(bs, N)
    if bs == 0:
        return meta
    par = scratch.parents if parents is None else parents
    if parents_given:
        nt = ns = par
    else:
        assert next_token is not None and next_sibling is not None
        nt, ns = next_token, next_sibling
    _tree_meta_kernel[(bs,)](
        nt, ns, par, meta, nt.stride(0), ns.stride(0), par.stride(0),
        N=N, NP=_np16(N), PARENTS_GIVEN=parents_given, num_warps=1,
    )
    return meta


# ----------------------------------------------------------------------------------------------------------------
# time-major tree conv (standalone; kernel A runs its own conv from the meta)
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _tree_conv_tm_kernel(
    x_ptr,  # node inputs, element (b, d, t) at b * sxb + d * sxd + t * sxt
    w_ptr,  # [dim, 4]
    bias_ptr,
    cs_ptr,  # conv state [slots, dim, 3]
    cs_idx_ptr,  # [bs] conv state slot (-1 = padding, skipped)
    xin_ptr,  # [rows, N', dim] time-major node inputs (out)
    row_ptr,  # [bs] scratch row
    nt_ptr,  # [bs, N] first child
    ns_ptr,  # [bs, N] next sibling
    par_ptr,  # [bs, N] parents (out; root = 0), or this verify's parents when PARENTS_GIVEN
    o_ptr,  # out, element (b, d, t) at b * sob + d * sod + t * sot
    map_ptr,  # MAPPED: [bs * N] int64 input row of each node (element (row, d) at row * sxt + d * sxd; -1 = zeros)
    dim,
    sxb,
    sxd,
    sxt,
    swd,
    sww,
    scb,
    scd,
    scw,
    sib,
    sit,
    snt,
    sns,
    spr,
    sob,
    sod,
    sot,
    N: tl.constexpr,
    NP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    PARENTS_GIVEN: tl.constexpr,
    MAPPED: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    fb = tl.program_id(1)
    slot = tl.load(cs_idx_ptr + b).to(tl.int64)
    if slot < 0:
        return
    feats = fb * BLOCK_N + tl.arange(0, BLOCK_N)
    mf = feats < dim
    tt = tl.arange(0, NP)
    vt = tt < N
    if PARENTS_GIVEN:
        par = tl.load(par_ptr + b * spr + tt, mask=vt, other=0).to(tl.int32)
    else:
        par = _rebuild_parents(nt_ptr, ns_ptr, b, snt, sns, tt, vt, N, NP)
        if fb == 0:
            tl.store(par_ptr + b * spr + tt, par.to(par_ptr.dtype.element_ty), mask=vt)
    a1, a2, a3 = _conv_ancestors(par, tt)

    cs = cs_ptr + slot * scb + feats * scd
    col0 = tl.load(cs + 0 * scw, mask=mf, other=0.0)
    col1 = tl.load(cs + 1 * scw, mask=mf, other=0.0)
    col2 = tl.load(cs + 2 * scw, mask=mf, other=0.0)
    wb = w_ptr + feats * swd
    w0 = tl.load(wb + 0 * sww, mask=mf, other=0.0)
    w1 = tl.load(wb + 1 * sww, mask=mf, other=0.0)
    w2 = tl.load(wb + 2 * sww, mask=mf, other=0.0)
    w3 = tl.load(wb + 3 * sww, mask=mf, other=0.0)

    m2 = vt[:, None] & mf[None, :]
    if MAPPED:
        # node rows of the packed input; a node without one (pruned) reads zeros, as if scattered
        # into a zero-filled dense layout
        mrow = map_ptr + b * N
        r0 = tl.load(mrow + tt, mask=vt, other=-1)
        r1 = tl.load(mrow + tl.maximum(a1, 0), mask=vt & (a1 >= 0), other=-1)
        r2 = tl.load(mrow + tl.maximum(a2, 0), mask=vt & (a2 >= 0), other=-1)
        r3 = tl.load(mrow + tl.maximum(a3, 0), mask=vt & (a3 >= 0), other=-1)
        xb = x_ptr + feats[None, :] * sxd
        x0 = tl.load(xb + tl.maximum(r0, 0)[:, None] * sxt, mask=m2 & (r0 >= 0)[:, None], other=0.0)
        x1 = tl.load(xb + tl.maximum(r1, 0)[:, None] * sxt, mask=m2 & (r1 >= 0)[:, None], other=0.0)
        x2 = tl.load(xb + tl.maximum(r2, 0)[:, None] * sxt, mask=m2 & (r2 >= 0)[:, None], other=0.0)
        x3 = tl.load(xb + tl.maximum(r3, 0)[:, None] * sxt, mask=m2 & (r3 >= 0)[:, None], other=0.0)
    else:
        xb = x_ptr + b * sxb + feats[None, :] * sxd
        x0 = tl.load(xb + tt[:, None] * sxt, mask=m2, other=0.0)
        x1 = tl.load(xb + tl.maximum(a1, 0)[:, None] * sxt, mask=m2 & (a1 >= 0)[:, None], other=0.0)
        x2 = tl.load(xb + tl.maximum(a2, 0)[:, None] * sxt, mask=m2 & (a2 >= 0)[:, None], other=0.0)
        x3 = tl.load(xb + tl.maximum(a3, 0)[:, None] * sxt, mask=m2 & (a3 >= 0)[:, None], other=0.0)
    x1 = tl.where((a1 == -1)[:, None], col2[None, :], x1)
    x2 = tl.where((a2 == -1)[:, None], col2[None, :], tl.where((a2 == -2)[:, None], col1[None, :], x2))
    x3 = tl.where(
        (a3 == -1)[:, None],
        col2[None, :],
        tl.where((a3 == -2)[:, None], col1[None, :], tl.where((a3 == -3)[:, None], col0[None, :], x3)),
    )
    # the stock accumulation order: bias, then the taps newest -> oldest
    if HAS_BIAS:
        acc = tl.load(bias_ptr + feats, mask=mf, other=0.0).to(tl.float32)[None, :] + tl.zeros([NP, BLOCK_N], tl.float32)
    else:
        acc = tl.zeros([NP, BLOCK_N], dtype=tl.float32)
    acc += x0 * w3[None, :]
    acc += x1 * w2[None, :]
    acc += x2 * w1[None, :]
    acc += x3 * w0[None, :]
    if SILU:
        acc = acc / (1 + tl.exp(-acc))
    tl.store(o_ptr + b * sob + feats[None, :] * sod + tt[:, None] * sot, acc, mask=m2)
    row = tl.load(row_ptr + b).to(tl.int64)
    tl.store(xin_ptr + row * sib + tt[:, None] * sit + feats[None, :], x0, mask=m2)


def _silu_flag(activation) -> bool:
    if isinstance(activation, bool):
        return activation
    assert activation in (None, "silu", "swish"), activation
    return activation is not None


def tree_conv_verify(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation="silu",
    *,
    conv_state_indices: torch.Tensor,
    xin: torch.Tensor,
    xin_rows: torch.Tensor,
    parents: torch.Tensor,
    next_token: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    parents_given: bool = False,
    n_nodes: Optional[int] = None,
    in_map: Optional[torch.Tensor] = None,
    block_n: int = 128,
    num_warps: int = 4,
) -> torch.Tensor:
    """Tree branch of ``causal_conv1d_update`` (width 4) with time-major node inputs instead of per-node windows.

    x: [T, dim] token-major (returns [T, dim]; pass ``n_nodes``) or the stock call's (bs, dim, N) view of it
    (returns a (bs, dim, N) view of a token-major [bs, N, dim] tensor, so ``.transpose(1, 2).view(T, dim)`` needs no
    copy); unit channel stride either way. conv_state [slots, dim, 3] of this layer (any strides; not
    written). conv_state_indices [bs] (-1 = padding, skipped; its output is left unwritten). xin [rows, >= N, dim]
    of this layer: node t of request b goes to xin[xin_rows[b], t]. parents [>= bs, >= N] (any integer dtype):
    rebuilt from the links and written (root = 0) unless ``parents_given``, in which case it holds this verify's
    parents (root entry ignored) and the links are not read.

    in_map [>= bs * N] int64 (pass ``n_nodes``): x is [rows, dim] packed rows and node t of request b reads row
    in_map[b * N + t] (-1 = zero input, as a pruned node scattered into a zero-filled dense layout); returns the
    dense token-major [bs * N, dim] output."""
    bs = conv_state_indices.shape[0]
    if in_map is not None:
        N = int(n_nodes)
        assert x.dim() == 2 and in_map.dtype == torch.int64 and in_map.is_contiguous(), (x.shape, in_map.dtype)
        assert in_map.numel() >= bs * N, (in_map.numel(), bs, N)
        dim = x.shape[1]
        out = torch.empty((bs * N, dim), dtype=x.dtype, device=x.device)
        sx = (0, x.stride(1), x.stride(0))
        so = (N * out.stride(0), out.stride(1), out.stride(0))
    elif x.dim() == 2:
        N = int(n_nodes)
        T, dim = x.shape
        assert T == bs * N, (T, bs, N)
        out = torch.empty((T, dim), dtype=x.dtype, device=x.device)
        sx = (N * x.stride(0), x.stride(1), x.stride(0))
        so = (N * out.stride(0), out.stride(1), out.stride(0))
    else:
        _, dim, N = x.shape
        assert x.shape[0] == bs and (n_nodes is None or int(n_nodes) == N)
        out = torch.empty((bs, N, dim), dtype=x.dtype, device=x.device).transpose(1, 2)
        sx = x.stride()
        so = out.stride()
    assert x.stride(-1 if x.dim() == 2 else 1) == 1, "unit channel stride"
    assert weight.shape == (dim, 4), "width-4 conv only"
    assert conv_state.shape[-2:] == (dim, 3)
    assert xin.shape[1] >= N and xin.shape[2] == dim and xin.stride(2) == 1
    if bs == 0:
        return out
    if not parents_given:
        assert next_token is not None and next_sibling is not None
        nt, ns = next_token, next_sibling
    else:
        nt = ns = parents
    _tree_conv_tm_kernel[(bs, triton.cdiv(dim, block_n))](
        x, weight, bias if bias is not None else weight, conv_state, conv_state_indices, xin, xin_rows, nt, ns, parents,
        out, in_map if in_map is not None else xin_rows, dim,
        sx[0], sx[1], sx[2],
        weight.stride(0), weight.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        xin.stride(0), xin.stride(1),
        nt.stride(0), ns.stride(0), parents.stride(0),
        so[0], so[1], so[2],
        N=N, NP=_np2(N), BLOCK_N=block_n, HAS_BIAS=bias is not None, SILU=_silu_flag(activation),
        PARENTS_GIVEN=parents_given, MAPPED=in_map is not None, num_warps=num_warps,
    )
    return out


# ----------------------------------------------------------------------------------------------------------------
# kernel A: conv -> prep -> state
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _a_conv_kernel(
    x_ptr, w_ptr, bias_ptr, cs_ptr, cs_idx_ptr, xin_ptr, row_ptr, meta_ptr, o_ptr, dim,
    sxb, sxt, swd, sww, scb, scd, scw, sib, sit, sob, sot,
    N: tl.constexpr, NP: tl.constexpr, BLOCK_N: tl.constexpr, HAS_BIAS: tl.constexpr, SILU: tl.constexpr,
    PDL: tl.constexpr,
):
    # _tree_conv_tm_kernel arithmetic with the conv ancestors from the tree meta (bitwise equal output and node-input
    # store); triggers the prep kernel's launch at once.
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0).to(tl.int64)
    fb = tl.program_id(1)
    slot = tl.load(cs_idx_ptr + b).to(tl.int64)
    if slot < 0:
        return
    feats = fb * BLOCK_N + tl.arange(0, BLOCK_N)
    mf = feats < dim
    tt = tl.arange(0, NP)
    vt = tt < N
    mb = meta_ptr + b * 4 * N
    a1 = tl.load(mb + tt, mask=vt, other=0)
    a2 = tl.load(mb + N + tt, mask=vt, other=0)
    a3 = tl.load(mb + 2 * N + tt, mask=vt, other=0)
    cs = cs_ptr + slot * scb + feats * scd
    col0 = tl.load(cs + 0 * scw, mask=mf, other=0.0)
    col1 = tl.load(cs + 1 * scw, mask=mf, other=0.0)
    col2 = tl.load(cs + 2 * scw, mask=mf, other=0.0)
    wb = w_ptr + feats * swd
    w0 = tl.load(wb + 0 * sww, mask=mf, other=0.0)
    w1 = tl.load(wb + 1 * sww, mask=mf, other=0.0)
    w2 = tl.load(wb + 2 * sww, mask=mf, other=0.0)
    w3 = tl.load(wb + 3 * sww, mask=mf, other=0.0)
    xb = x_ptr + b * sxb + feats[None, :]
    m2 = vt[:, None] & mf[None, :]
    x0 = tl.load(xb + tt[:, None] * sxt, mask=m2, other=0.0)
    x1 = tl.load(xb + tl.maximum(a1, 0)[:, None] * sxt, mask=m2 & (a1 >= 0)[:, None], other=0.0)
    x1 = tl.where((a1 == -1)[:, None], col2[None, :], x1)
    x2 = tl.load(xb + tl.maximum(a2, 0)[:, None] * sxt, mask=m2 & (a2 >= 0)[:, None], other=0.0)
    x2 = tl.where((a2 == -1)[:, None], col2[None, :], tl.where((a2 == -2)[:, None], col1[None, :], x2))
    x3 = tl.load(xb + tl.maximum(a3, 0)[:, None] * sxt, mask=m2 & (a3 >= 0)[:, None], other=0.0)
    x3 = tl.where(
        (a3 == -1)[:, None],
        col2[None, :],
        tl.where((a3 == -2)[:, None], col1[None, :], tl.where((a3 == -3)[:, None], col0[None, :], x3)),
    )
    if HAS_BIAS:
        acc = tl.load(bias_ptr + feats, mask=mf, other=0.0).to(tl.float32)[None, :] + tl.zeros([NP, BLOCK_N], tl.float32)
    else:
        acc = tl.zeros([NP, BLOCK_N], dtype=tl.float32)
    acc += x0 * w3[None, :]
    acc += x1 * w2[None, :]
    acc += x2 * w1[None, :]
    acc += x3 * w0[None, :]
    if SILU:
        acc = acc / (1 + tl.exp(-acc))
    tl.store(o_ptr + b * sob + feats[None, :] + tt[:, None] * sot, acc, mask=m2)
    row = tl.load(row_ptr + b).to(tl.int64)
    tl.store(xin_ptr + row * sib + tt[:, None] * sit + feats[None, :], x0, mask=m2)


@triton.jit
def _a_prep_kernel(
    c_ptr,  # conv output [T, 2HK + HV V] (q | k | v)
    a_ptr, b_ptr, cs_idx, row_ptr, meta_ptr, A_log, dt_bias, kn_out, v_out, g_out, beta_out, pf_ptr, fac_ptr,
    scale, softplus_beta, softplus_threshold, sct, stride_a, stride_b,
    skn_r, skn_t, sv_r, sv_t, sg_r, sg_t,
    N: tl.constexpr, NP: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    PDL: tl.constexpr,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()  # the state kernel may start loading h0 now
    i_n, i_hv = tl.program_id(0), tl.program_id(1)
    G: tl.constexpr = HV // H
    i_h = i_hv // G
    slot = tl.load(cs_idx + i_n).to(tl.int64)
    if slot < 0:
        return
    tt = tl.arange(0, NP)
    valid = tt < N
    mv = valid[:, None]
    mb = meta_ptr + i_n * 4 * N
    bits = tl.load(mb + 3 * N + tt, mask=valid, other=0)
    anc = (((bits[:, None] >> tt[None, :]) & 1) != 0) & valid[None, :]
    eye = tt[:, None] == tt[None, :]
    anc_eq = anc | (eye & valid[:, None])
    maxd = tl.max(tl.sum(anc.to(tl.int32), 1), 0)  # tree depth
    toks = (i_n * N + tt).to(tl.int64)
    b_b = tl.load(b_ptr + toks * stride_b + i_hv, mask=valid, other=0).to(tl.float32)
    b_a = tl.load(a_ptr + toks * stride_a + i_hv, mask=valid, other=0).to(tl.float32)
    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
    row = tl.load(row_ptr + i_n).to(tl.int64)
    o_k = tl.arange(0, K)
    o_vv = tl.arange(0, V)
    if PDL:
        tl.extra.cuda.gdc_wait()  # conv output ready
    cb = c_ptr + toks[:, None] * sct
    qb = tl.load(cb + i_h * K + o_k[None, :], mask=mv, other=0.0)
    kb = tl.load(cb + H * K + i_h * K + o_k[None, :], mask=mv, other=0.0)
    vb = tl.load(cb + 2 * H * K + i_hv * V + o_vv[None, :], mask=mv, other=0.0)
    tl.store(v_out + row * sv_r + tt[:, None] * sv_t + i_hv * V + o_vv[None, :], vb, mask=mv)
    x = b_a + b_dt_bias
    beta_x = softplus_beta * x
    softplus_x = tl.where(
        beta_x <= softplus_threshold,
        (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
        x,
    )
    b_g = -tl.exp(b_A_log) * softplus_x
    b_g = tl.where(valid, b_g, 0.0)
    b_beta = 1.0 / (1.0 + tl.exp(-b_b))
    b_beta = tl.where(valid, b_beta, 0.0)
    qf = qb.to(tl.float32)
    kf = kb.to(tl.float32)
    rq = 1.0 / tl.sqrt(tl.sum(qf * qf, 1) + 1e-6)
    rk = 1.0 / tl.sqrt(tl.sum(kf * kf, 1) + 1e-6)
    tl.store(g_out + row * sg_r + tt * sg_t + i_hv, b_g, mask=valid)
    tl.store(beta_out + row * sg_r + tt * sg_t + i_hv, b_beta, mask=valid)
    if i_hv % G == 0:
        tl.store(kn_out + row * skn_r + tt[:, None] * skn_t + i_h * K + o_k[None, :], kf * rk[:, None], mask=mv)
    gam = tl.sum(tl.where(anc_eq, b_g[None, :], 0.0), 1)
    kbt = tl.trans(kb)
    b_KK = tl.dot(kb, kbt) * (rk[:, None] * rk[None, :])
    b_QK = tl.dot(qb, kbt) * ((rq * scale)[:, None] * rk[None, :])
    dgam = gam[:, None] - gam[None, :]
    X = tl.where(anc, b_beta[:, None] * tl.exp(tl.where(anc, dgam, 0.0)) * b_KK, 0.0)
    P = tl.where(anc_eq, tl.exp(tl.where(anc_eq, dgam, 0.0)) * b_QK, 0.0)
    # Pf = P (I + X)^-1 = P (I - X)(I + X^2)(I + X^4)(I + X^8)[(I + X^16)]: X strictly lower (nilpotent, depth < 32)
    X2 = tl.dot(X, X, input_precision="ieee")
    P1 = P - tl.dot(P, X, input_precision="ieee")
    X4 = tl.dot(X2, X2, input_precision="ieee")
    P2 = P1 + tl.dot(P1, X2, input_precision="ieee")
    X8 = tl.dot(X4, X4, input_precision="ieee")
    P3 = P2 + tl.dot(P2, X4, input_precision="ieee")
    Pf = P3 + tl.dot(P3, X8, input_precision="ieee")
    if maxd >= 16:  # else X^16 == 0 exactly
        X16 = tl.dot(X8, X8, input_precision="ieee")
        Pf = Pf + tl.dot(Pf, X16, input_precision="ieee")
    hb = i_n * HV + i_hv
    tl.store(pf_ptr + hb * NP * NP + tt[:, None] * NP + tt[None, :], Pf)
    fb = fac_ptr + hb * 4 * NP
    tl.store(fb + tt, tl.exp(gam))
    tl.store(fb + NP + tt, b_beta)
    tl.store(fb + 2 * NP + tt, rk)
    tl.store(fb + 3 * NP + tt, rq * scale)


@triton.jit
def _a_state_kernel(
    c_ptr, o_ptr, cs_idx, h0_source, stride_h0, pf_ptr, fac_ptr, sct, sot,
    N: tl.constexpr, NP: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    PDL: tl.constexpr,
):
    # one program per (request, value head) with the full 128 x 128 state tile: the tile is loaded and split while
    # the prep kernel runs, then o = e^gam (Qn h0) + Pf beta (v - e^gam Kn h0)
    i_n, i_hv = tl.program_id(0), tl.program_id(1)
    G: tl.constexpr = HV // H
    i_h = i_hv // G
    slot = tl.load(cs_idx + i_n).to(tl.int64)
    tt = tl.arange(0, NP)
    valid = tt < N
    mv = valid[:, None]
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    toks = (i_n * N + tt).to(tl.int64)
    b_h = tl.load(h0_source + tl.maximum(slot, 0) * stride_h0 + i_hv * K * V + o_v[None, :] * K + o_k[:, None])
    h_hi = b_h.to(tl.bfloat16)
    r1 = b_h - h_hi.to(tl.float32)
    h_mid = r1.to(tl.bfloat16)
    h_lo = (r1 - h_mid.to(tl.float32)).to(tl.bfloat16)
    if PDL:
        tl.extra.cuda.gdc_wait()  # prep (and through it the conv) complete
    if slot < 0:
        return
    cb = c_ptr + toks[:, None] * sct
    qb = tl.load(cb + i_h * K + o_k[None, :], mask=mv, other=0.0)
    kb = tl.load(cb + H * K + i_h * K + o_k[None, :], mask=mv, other=0.0)
    b_vr = tl.load(cb + 2 * H * K + i_hv * V + o_v[None, :], mask=mv, other=0.0)
    hb = i_n * HV + i_hv
    Pf = tl.load(pf_ptr + hb * NP * NP + tt[:, None] * NP + tt[None, :])
    fb = fac_ptr + hb * 4 * NP
    egam = tl.load(fb + tt)
    b_beta = tl.load(fb + NP + tt)
    rk = tl.load(fb + 2 * NP + tt)
    qs = tl.load(fb + 3 * NP + tt)
    b_A = tl.dot(kb, h_hi) + tl.dot(kb, h_mid) + tl.dot(kb, h_lo)
    b_QH = tl.dot(qb, h_hi) + tl.dot(qb, h_mid) + tl.dot(qb, h_lo)
    b_A = b_A * rk[:, None]
    b_QH = b_QH * qs[:, None]
    rhs = b_beta[:, None] * (b_vr.to(tl.float32) - egam[:, None] * b_A)
    b_o = egam[:, None] * b_QH + tl.dot(Pf, rhs, input_precision="tf32x3")
    tl.store(o_ptr + toks[:, None] * sot + i_hv * V + o_v[None, :], b_o.to(o_ptr.dtype.element_ty), mask=mv)


def gdn_tree_verify_a(
    *,
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    conv_state: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    rows: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scratch: TreeGDNScratch,
    layer_idx: int,
    first_layer: bool,
    next_token: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    parents: Optional[torch.Tensor] = None,
    parents_given: bool = False,
    activation="silu",
    scale: Optional[float] = None,
    pdl: Optional[bool] = None,
    conv_block: int = 64,
    conv_warps: int = 4,
    prep_warps: int = 8,
    state_warps: int = 8,
) -> torch.Tensor:
    """Kernel A: tree verify of one GDN layer from the pre-conv node inputs; returns o [T, HV, V].

    x [T, 2HK + HV V] pre-conv q | k | v (unit channel stride, any row stride), T = bs * N in request-major node
    order; a, b [T, HV] (unit head stride); conv_state [slots, dim, 3] and ssm_states [slots, HV, V, K] fp32 of this
    layer (any slot stride; neither is written); cache_indices [bs] (-1 = padding row, skipped: its output rows are
    left unwritten); rows [bs] int32 scratch rows; layer_idx = this layer's index into the scratch (pool order).
    first_layer=True builds the tree meta of the forward (``build_tree_meta``: parents rebuilt from the links and
    written to ``parents``, default ``scratch.parents``, or read from it with ``parents_given``); the other layers
    reuse the meta and ignore the tree arguments. Writes xin and the commit inputs of this layer."""
    assert scratch.kn is not None, "TreeGDNScratch(commit_inputs=True) holds kernel A's buffers"
    T, dim = x.shape
    bs = cache_indices.shape[0]
    N = T // max(bs, 1)
    H, HV, K, V = scratch.H, scratch.HV, scratch.K, scratch.V
    assert T == bs * N and 1 <= N <= scratch.n_nodes and bs <= scratch.max_bs, (T, bs, scratch.n_nodes)
    assert dim == scratch.conv_dim and x.stride(1) == 1 and conv_weight.shape == (dim, 4)
    assert conv_state.shape[-2:] == (dim, 3)
    assert ssm_states.dtype == torch.float32 and tuple(ssm_states.shape[1:]) == (HV, V, K)
    assert ssm_states.stride(3) == 1 and ssm_states.stride(2) == K and ssm_states.stride(1) == K * V
    assert a.stride(-1) == 1 and b.stride(-1) == 1 and rows.dtype == torch.int32
    o = torch.empty((T, HV, V), dtype=x.dtype, device=x.device)
    if bs == 0:
        return o
    pdl = pdl_supported(x.device) if pdl is None else bool(pdl)
    NP = _np16(N)
    if first_layer:
        build_tree_meta(
            scratch, bs, N, next_token=next_token, next_sibling=next_sibling, parents=parents,
            parents_given=parents_given,
        )
    meta = scratch.meta_view(bs, N)
    conv_out = scratch.conv_out[:T]
    pf = scratch.pf[: bs * HV * NP * NP]
    fac = scratch.fac[: bs * HV * 4 * NP]
    xin = scratch.xin[layer_idx]
    kn, vbuf = scratch.kn[layer_idx], scratch.v[layer_idx]
    g, beta = scratch.g[layer_idx], scratch.beta[layer_idx]
    bias = conv_bias if conv_bias is not None else conv_weight
    _a_conv_kernel[(bs, triton.cdiv(dim, conv_block))](
        x, conv_weight, bias, conv_state, cache_indices, xin, rows, meta, conv_out, dim,
        N * x.stride(0), x.stride(0), conv_weight.stride(0), conv_weight.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), xin.stride(0), xin.stride(1),
        N * conv_out.stride(0), conv_out.stride(0),
        N=N, NP=NP, BLOCK_N=conv_block, HAS_BIAS=conv_bias is not None, SILU=_silu_flag(activation), PDL=pdl,
        num_warps=conv_warps,
    )
    kw = {"launch_pdl": True} if pdl else {}
    _a_prep_kernel[(bs, HV)](
        conv_out, a, b, cache_indices, rows, meta, A_log, dt_bias, kn, vbuf, g, beta, pf, fac,
        K ** -0.5 if scale is None else float(scale), 1.0, 20.0, conv_out.stride(0), a.stride(0), b.stride(0),
        kn.stride(0), kn.stride(1), vbuf.stride(0), vbuf.stride(1), g.stride(0), g.stride(1),
        N=N, NP=NP, H=H, HV=HV, K=K, V=V, PDL=pdl, num_warps=prep_warps, num_stages=1, **kw,
    )
    _a_state_kernel[(bs, HV)](
        conv_out, o, cache_indices, ssm_states, ssm_states.stride(0), pf, fac, conv_out.stride(0), o.stride(0),
        N=N, NP=NP, H=H, HV=HV, K=K, V=V, PDL=pdl, num_warps=state_warps, num_stages=1, **kw,
    )
    return o


# ----------------------------------------------------------------------------------------------------------------
# commits
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _conv_commit_kernel(
    cs_ptr,  # conv state [L, slots, dim, 3]
    xin_ptr,  # [L, rows, N', dim] time-major node inputs
    src_ptr,  # [bs] slot whose old columns fill the window above the root
    dst_ptr,  # [bs] slot written (-1 = skip)
    row_ptr,  # [bs] scratch row
    path_ptr,  # [bs, N] node per depth
    depth_ptr,  # [bs] depth d of the last input (node path[d]); -1 = skip
    dim,
    scl,
    scb,
    scd,
    scw,
    sxl,
    sxr,
    sxt,
    spb,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    layer = tl.program_id(2).to(tl.int64)
    mf = feats < dim
    src = tl.load(src_ptr + b).to(tl.int64)
    dst = tl.load(dst_ptr + b).to(tl.int64)
    d = tl.load(depth_ptr + b).to(tl.int32)
    if (src < 0) | (dst < 0) | (d < 0):
        return
    row = tl.load(row_ptr + b).to(tl.int64)
    cs = cs_ptr + layer * scl + src * scb + feats * scd
    o1 = tl.load(cs + 1 * scw, mask=mf, other=0.0)
    o2 = tl.load(cs + 2 * scw, mask=mf, other=0.0)
    xr = xin_ptr + layer * sxl + row * sxr + feats
    n_a = tl.load(path_ptr + b * spb + d).to(tl.int64)
    n_a1 = tl.load(path_ptr + b * spb + tl.maximum(d - 1, 0)).to(tl.int64)
    n_a2 = tl.load(path_ptr + b * spb + tl.maximum(d - 2, 0)).to(tl.int64)
    v2 = tl.load(xr + n_a * sxt, mask=mf, other=0.0)
    v1 = tl.load(xr + n_a1 * sxt, mask=mf & (d >= 1), other=0.0)
    v1 = tl.where(d >= 1, v1, o2)
    v0 = tl.load(xr + n_a2 * sxt, mask=mf & (d >= 2), other=0.0)
    v0 = tl.where(d >= 2, v0, tl.where(d == 1, o2, o1))
    cd = cs_ptr + layer * scl + dst * scb + feats * scd
    tl.store(cd + 0 * scw, v0, mask=mf)
    tl.store(cd + 1 * scw, v1, mask=mf)
    tl.store(cd + 2 * scw, v2, mask=mf)


def tree_conv_commit(
    conv: torch.Tensor,
    xin: torch.Tensor,
    *,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    rows: torch.Tensor,
    path: torch.Tensor,
    depth: torch.Tensor,
    block_n: int = 256,
) -> None:
    """New conv state of dst_slots[b] (all layers, one launch) = the last 3 inputs along path[b, 0..depth[b]], with
    the old columns of src_slots[b] above the root. conv [L, slots, dim, 3] (any layer / slot strides); xin
    [L, rows_cap, >= N, dim] (``TreeGDNScratch.xin``); rows [bs] scratch rows; path [bs, N] (node per depth);
    depth [bs]. dst == src is the live commit; dst != src leaves src unchanged and must run before the live commit
    of the same request. src < 0, dst < 0 or depth < 0 skips the request."""
    L, _, dim, K1 = conv.shape
    assert K1 == 3 and xin.shape[0] == L and xin.shape[3] == dim and xin.stride(3) == 1
    bs = path.shape[0]
    if bs == 0:
        return
    _conv_commit_kernel[(bs, triton.cdiv(dim, block_n), L)](
        conv, xin, src_slots, dst_slots, rows, path, depth, dim,
        conv.stride(0), conv.stride(1), conv.stride(2), conv.stride(3),
        xin.stride(0), xin.stride(1), xin.stride(2), path.stride(0),
        BLOCK_N=block_n, num_warps=4,
    )


@triton.jit
def _replay_commit_kernel(
    temporal,  # [L, slots, HV, V, K] fp32 (any layer / slot strides)
    stl,
    sts,
    src_ptr,  # [bs] slot read
    dst_ptr,  # [bs] slot written (-1 = skip)
    row_ptr,  # [bs] scratch row
    path_ptr,  # [bs, N] node per depth
    depth_ptr,  # [bs] replayed depth d (nodes path[0..d]); -1 = skip
    spb,
    kn_buf,  # [L, rows, N', H, K] fp32
    v_buf,  # [L, rows, N', HV, V]
    g_buf,  # [L, rows, N', HV] fp32
    beta_buf,  # [L, rows, N', HV] fp32 (strides of g_buf)
    skl,
    skr,
    skt,
    svl,
    svr,
    svt,
    sgl,
    sgr,
    sgt,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_n, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lay = (i_lh // HV).to(tl.int64)
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)
    src = tl.load(src_ptr + i_n).to(tl.int64)
    dst = tl.load(dst_ptr + i_n).to(tl.int64)
    d = tl.load(depth_ptr + i_n).to(tl.int32)
    if (src < 0) | (dst < 0) | (d < 0):
        return
    row = tl.load(row_ptr + i_n).to(tl.int64)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    tile = i_hv * K * V + o_v[None, :] * K + o_k[:, None]
    b_h = tl.load(temporal + lay * stl + src * sts + tile).to(tl.float32)
    kb = kn_buf + lay * skl + row * skr + i_h * K + o_k
    vb = v_buf + lay * svl + row * svr + i_hv * V + o_v
    gb = g_buf + lay * sgl + row * sgr + i_hv
    bb = beta_buf + lay * sgl + row * sgr + i_hv
    for j in range(0, d + 1):
        node = tl.load(path_ptr + i_n * spb + j).to(tl.int64)
        b_k = tl.load(kb + node * skt)
        b_v = tl.load(vb + node * svt).to(tl.float32)
        b_g = tl.load(gb + node * sgt)
        b_beta = tl.load(bb + node * sgt)
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]
    tl.store(temporal + lay * stl + dst * sts + tile, b_h.to(temporal.dtype.element_ty))


def gdn_tree_commit(
    *,
    temporal: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    rows: torch.Tensor,
    path: torch.Tensor,
    depth: torch.Tensor,
    scratch: TreeGDNScratch,
    bv: int = 32,
) -> None:
    """Replay path[b, 0..depth[b]] from temporal[:, src_slots[b]] into temporal[:, dst_slots[b]] for every layer in
    one launch, with kernel A's commit inputs of the last verify (scratch rows ``rows``). temporal [L, slots, HV, V, K]
    fp32 (any layer / slot strides). Live commit: dst = src, depth = accept_len. Track commit: dst = the track slot,
    depth = the boundary depth, launched before the live commit. src, dst or depth < 0 skips the request."""
    L, _, HV, V, K = temporal.shape
    assert scratch.kn is not None and scratch.num_layers == L and scratch.HV == HV
    assert temporal.stride(4) == 1 and temporal.stride(3) == K and temporal.stride(2) == K * V
    kn, v, g, beta = scratch.kn, scratch.v, scratch.g, scratch.beta
    assert g.stride() == beta.stride()
    bs = path.shape[0]
    if bs == 0:
        return
    BV = min(_np2(V), bv)
    _replay_commit_kernel[(triton.cdiv(V, BV), bs, L * HV)](
        temporal, temporal.stride(0), temporal.stride(1), src_slots, dst_slots, rows, path, depth, path.stride(0),
        kn, v, g, beta,
        kn.stride(0), kn.stride(1), kn.stride(2), v.stride(0), v.stride(1), v.stride(2),
        g.stride(0), g.stride(1), g.stride(2),
        H=scratch.H, HV=HV, K=K, V=V, BV=BV, num_warps=1,
    )


# ----------------------------------------------------------------------------------------------------------------
# fp64 references (tests)
# ----------------------------------------------------------------------------------------------------------------
def ref_parents(next_token: torch.Tensor, next_sibling: torch.Tensor) -> torch.Tensor:
    """Parents [bs, N] int64 (root -1) rebuilt from the links as the stock tree conv does."""
    nt = next_token.long().cpu().tolist()
    ns = next_sibling.long().cpu().tolist()
    bs, N = len(nt), len(nt[0]) if nt else 0
    par = [[0] * N for _ in range(bs)]
    for r in range(bs):
        for i in range(N):
            if nt[r][i] != -1:
                par[r][nt[r][i]] = i
            if ns[r][i] != -1:
                par[r][ns[r][i]] = par[r][i]
        if N:
            par[r][0] = -1
    return torch.tensor(par, dtype=torch.int64).view(bs, N)


def ref_root_paths(parents: torch.Tensor):
    """Per request, per node: its root path [0, .., t] (parents [bs, N], root entry ignored)."""
    par = parents.long().cpu().tolist()
    out = []
    for pr in par:
        paths = []
        for t in range(len(pr)):
            p = [t]
            while p[-1] > 0:
                p.append(pr[p[-1]])
            paths.append(p[::-1])
        out.append(paths)
    return out


def ref_tree_conv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    parents: torch.Tensor,
    silu: bool = True,
) -> torch.Tensor:
    """fp64 tree conv: x [bs, N, dim]; conv_state [bs, dim, 3] (each request's slot); returns [bs, N, dim]."""
    bs, N, dim = x.shape
    src = torch.cat([conv_state.double().transpose(1, 2), x.double()], dim=1)  # [bs, 3 + N, dim]
    idx = torch.empty((bs, N, 4), dtype=torch.int64)
    for r, paths in enumerate(ref_root_paths(parents)):
        for t, p in enumerate(paths):
            seq = [0, 1, 2] + [3 + n for n in p]
            idx[r, t] = torch.tensor(seq[-4:])
    idx = idx.to(x.device)
    win = torch.gather(src[:, :, None, :].expand(bs, 3 + N, 4, dim), 1,
                       idx[:, :, :, None].expand(bs, N, 4, dim))  # [bs, N, 4 (oldest -> newest), dim]
    acc = (win * weight.double().t()[None, None]).sum(2)
    if bias is not None:
        acc = acc + bias.double()
    return acc * torch.sigmoid(acc) if silu else acc


def ref_conv_commit(conv_state: torch.Tensor, x: torch.Tensor, path: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """New conv state [bs, dim, 3] = last 3 of [old cols, x[path[0]], .., x[path[d]]]; x [bs, N, dim]."""
    out = conv_state.clone()
    for r in range(x.shape[0]):
        d = int(depth[r])
        if d < 0:
            continue
        seq = [conv_state[r, :, j] for j in range(3)] + [x[r, int(path[r, j])] for j in range(d + 1)]
        out[r] = torch.stack(seq[-3:], dim=1)
    return out


def ref_gates(a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """g, beta [T, HV] fp64: g = -exp(A_log) softplus(a + dt_bias) (beta 1, threshold 20), beta = sigmoid(b)."""
    x = a.double() + dt_bias.double()
    sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
    return -torch.exp(A_log.double()) * sp, torch.sigmoid(b.double())


def ref_qkv(c: torch.Tensor, H: int, HV: int, K: int, V: int, scale: Optional[float] = None):
    """Post-conv [T, 2HK + HV V] -> qn (scaled), kn [T, H, K] and v [T, HV, V], fp64."""
    c = c.double()
    T = c.shape[0]
    q = c[:, : H * K].view(T, H, K)
    k = c[:, H * K: 2 * H * K].view(T, H, K)
    v = c[:, 2 * H * K:].view(T, HV, V)
    qn = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    kn = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    return qn * (K ** -0.5 if scale is None else scale), kn, v


def _delta_step(h, kn, v, g, beta):
    # h [.., HV, K, V]; kn [.., HV, K]; v [.., HV, V]; g, beta [.., HV]
    h = h * torch.exp(g)[..., None, None]
    vp = beta[..., None] * (v - torch.einsum("...kv,...k->...v", h, kn))
    return h + kn[..., :, None] * vp[..., None, :]


def ref_tree_gdn(
    c: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h0: torch.Tensor,
    parents: torch.Tensor,
    H: int,
    scale: Optional[float] = None,
    states: bool = False,
):
    """fp64 gated delta rule of every node along its root path.

    c [T, 2HK + HV V] post-conv; a, b [T, HV]; h0 [bs, HV, V, K] (the state layout); parents [bs, N].
    Returns o [T, HV, V] and, with ``states``, the state after every node [bs, N, HV, V, K]."""
    bs, N = parents.shape
    HV, V, K = h0.shape[1:]
    qn, kn, v = ref_qkv(c, H, HV, K, V, scale)
    g, beta = ref_gates(a, b, A_log, dt_bias)
    G = HV // H
    kn = kn.repeat_interleave(G, dim=1).view(bs, N, HV, K)
    qn = qn.repeat_interleave(G, dim=1).view(bs, N, HV, K)
    v, g, beta = v.view(bs, N, HV, V), g.view(bs, N, HV), beta.view(bs, N, HV)
    par = parents.long().to(h0.device).clone()
    par[:, 0] = -1
    hs = torch.empty((bs, N, HV, K, V), dtype=torch.float64, device=h0.device)
    ar = torch.arange(bs, device=h0.device)
    h_init = h0.double().transpose(-1, -2)  # [bs, HV, K, V]
    for t in range(N):
        p = par[:, t]
        prev = h_init if t == 0 else torch.where(
            (p >= 0)[:, None, None, None], hs[ar, p.clamp(min=0)], h_init)
        hs[:, t] = _delta_step(prev, kn[:, t], v[:, t], g[:, t], beta[:, t])
    o = torch.einsum("bthkv,bthk->bthv", hs, qn).reshape(bs * N, HV, V)
    if states:
        return o, hs.transpose(-1, -2).contiguous()
    return o


def ref_replay(
    h0: torch.Tensor,
    kn: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    path: torch.Tensor,
    depth: torch.Tensor,
) -> torch.Tensor:
    """fp64 replay of path[b, 0..depth[b]] from h0 [bs, HV, V, K] with per-node inputs kn [bs, N, H, K],
    v [bs, N, HV, V], g, beta [bs, N, HV]; returns [bs, HV, V, K] (requests with depth < 0 keep h0)."""
    bs, HV = h0.shape[:2]
    G = HV // kn.shape[2]
    h = h0.double().transpose(-1, -2).clone()
    for r in range(bs):
        for j in range(int(depth[r]) + 1):
            n = int(path[r, j])
            h[r] = _delta_step(h[r], kn[r, n].double().repeat_interleave(G, dim=0), v[r, n].double(),
                               g[r, n].double(), beta[r, n].double())
    return h.transpose(-1, -2).contiguous()
