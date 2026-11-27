# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""GPU tests of the PEAR GDN tree-verify kernels against fp64 references.

Loads ``pear_tree_gdn.py`` and ``pear_tree_gdn_b.py`` from their source files (no engine package import), and
checks the tree conv (bitwise against a replica of the stock tree conv kernel's arithmetic), the conv commit, kernel
A (outputs, commit inputs, replay commits) and kernel B (multi-step pending commits, flush, prefix commit, slot
reset / copy / host round trip). Trees come from first-child / next-sibling links: chains, stars, deep and random
trees, with padding rows (cache index -1), strided slot axes and scratch rows that differ from batch positions.
``test_microbenchmark`` (marker ``benchmark``) prints per-layer times of kernels A and B.
"""
import importlib.util
from pathlib import Path
import random
import sys

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
import triton.language as tl  # noqa: E402

REL = Path("decoupled_engine/srt/speculative")
H, HV, K, V = 4, 12, 128, 128
DIM = 2 * H * K + HV * V
DEV = "cuda"


def _load(name):
    candidates = []
    here = Path(__file__).resolve()
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "evolving_infra/engine" / REL / f"{name}.py")
    candidates += [Path(p) / REL / f"{name}.py" for p in sys.path if p]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(f"pear_test_{name}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
    pytest.skip(f"{REL / name}.py not found")


tg = _load("pear_tree_gdn")


# ------------------------------------------------------------------------------------------------------------------
# trees and batches
# ------------------------------------------------------------------------------------------------------------------
KINDS = ("chain", "star", "deep", "random", "heap")


def tree_parents(kind, n, rng):
    par = [-1]
    for t in range(1, n):
        if kind == "chain":
            p = t - 1
        elif kind == "star":
            p = 0
        elif kind == "deep":
            p = t - 1 if rng.random() < 0.8 else rng.randrange(t)
        elif kind == "random":
            p = rng.randrange(t)
        else:
            p = (t - 1) // 2
        par.append(p)
    return par


def links(par):
    """First-child / next-sibling links as the tree builder writes them (children in index order)."""
    n = len(par)
    nt, ns = [-1] * n, [-1] * n
    for i in range(n):
        kids = [j for j in range(1, n) if par[j] == i]
        if kids:
            nt[i] = kids[0]
            for a, b in zip(kids, kids[1:]):
                ns[a] = b
    return nt, ns


def root_path(par, t):
    p = [t]
    while p[-1] > 0:
        p.append(par[p[-1]])
    return p[::-1]


class Batch:
    """bs requests of N-node trees: links, parents, a random accepted path and a track depth per request,
    distinct live slots (padding positions -1), spare slots for track / copy targets, and scratch rows that differ
    from the batch positions. Slots, padding and rows come from ``slot_seed`` (default ``seed``), so batches of one
    multi-step test share them while their trees differ."""

    def __init__(self, bs, n, seed, slot_seed=None, n_pad=None, extra_slots=6):
        rng = random.Random(seed)
        srng = random.Random(7919 * (seed if slot_seed is None else slot_seed) + 1)
        self.bs, self.n = bs, n
        self.parents = [tree_parents(KINDS[(b + seed) % len(KINDS)], n, rng) for b in range(bs)]
        nts, nss = zip(*[links(p) for p in self.parents])
        self.next_token = torch.tensor(nts, dtype=torch.int32, device=DEV).view(bs, n)
        self.next_sibling = torch.tensor(nss, dtype=torch.int32, device=DEV).view(bs, n)
        self.parents_t = torch.tensor(self.parents, dtype=torch.int64).view(bs, n)
        if n_pad is None:
            n_pad = 0 if bs == 1 else (1 if bs < 10 else 3)
        self.pad = set(srng.sample(range(bs), n_pad)) if n_pad else set()
        self.num_slots = bs + extra_slots
        perm = srng.sample(range(self.num_slots), self.num_slots)
        self.live = [perm[b] if b not in self.pad else -1 for b in range(bs)]
        self.spare = [perm[bs + j] for j in range(extra_slots)]
        self.rows_cap = bs + 3
        self.rows = srng.sample(range(self.rows_cap), bs)
        self.slots_t = torch.tensor(self.live, dtype=torch.int32, device=DEV)
        self.rows_t = torch.tensor(self.rows, dtype=torch.int32, device=DEV)
        self.paths, self.accept, self.track_depth = [], [], []
        for b in range(bs):
            leaf = rng.randrange(n)
            p = root_path(self.parents[b], leaf)
            self.paths.append(p + [-1] * (n - len(p)))
            self.accept.append(len(p) - 1)
            self.track_depth.append(rng.randrange(len(p)))
        self.path_t = torch.tensor(self.paths, dtype=torch.int64, device=DEV).view(bs, n)
        self.accept_t = torch.tensor(self.accept, dtype=torch.int32, device=DEV)
        self.real = [b for b in range(bs) if b not in self.pad]
        self.live_real = [self.live[b] for b in self.real]
        self.slots_safe = torch.tensor([max(s, 0) for s in self.live], device=DEV)

    def leaf(self, b):
        return self.paths[b][self.accept[b]]

    def track_slots(self, offset=0, skip_every=3):
        """Track destination per request: a spare slot (from ``offset``), or -1 (no boundary) for every third
        request and for padding."""
        out = []
        j = offset
        for b in range(self.bs):
            if b in self.pad or b % skip_every == 2 or j >= len(self.spare):
                out.append(-1)
            else:
                out.append(self.spare[j])
                j += 1
        return out


def strided_conv_state(num_layers, num_slots, seed, dtype=torch.bfloat16):
    """[L, slots, DIM, 3] view with a padded per-slot entry (the pool's envelope layout)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    entry = num_layers * DIM * 3 + 64
    raw = torch.randn((num_slots * entry,), generator=g, device=DEV).to(dtype)
    return raw.as_strided((num_layers, num_slots, DIM, 3), (DIM * 3, entry, 3, 1))


def strided_temporal(num_layers, num_slots, seed, scale=0.5):
    """[L, slots, HV, V, K] fp32 view with a padded per-slot entry."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    inner = HV * V * K
    entry = num_layers * inner + 256
    raw = torch.randn((num_slots * entry,), generator=g, device=DEV) * scale
    return raw.as_strided((num_layers, num_slots, HV, V, K), (inner, entry, V * K, K, 1))


def rand_bf16(shape, seed, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(shape, generator=g, device=DEV) * scale).to(torch.bfloat16)


def strided_rows(t, pad=64):
    """The same values with a row stride larger than the row (a column slice of a wider buffer)."""
    wide = torch.zeros((t.shape[0], t.shape[1] + pad), dtype=t.dtype, device=t.device)
    wide[:, : t.shape[1]] = t
    return wide[:, : t.shape[1]]


def layer_params(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    A_log = torch.log(torch.rand((HV,), generator=g, device=DEV) * 15 + 1)
    dt_bias = torch.randn((HV,), generator=g, device=DEV) * 0.5 - 4.0
    weight = (torch.randn((DIM, 4), generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    return A_log, dt_bias, weight


# ------------------------------------------------------------------------------------------------------------------
# replica of the stock tree conv arithmetic (causal_conv1d_update's tree branch, width 4): per node a sequential walk
# up the parents, bf16 products accumulated in fp32 newest -> oldest, x / (1 + exp(-x))
# ------------------------------------------------------------------------------------------------------------------
@triton.jit
def _stock_tree_conv_replica(
    x_ptr, w_ptr, cs_ptr, cs_idx_ptr, par_ptr, o_ptr, dim, sxb, sxt, swd, scb, scd, scw, spb, sob, sot,
    N: tl.constexpr, BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mf = feats < dim
    slot = tl.load(cs_idx_ptr + b).to(tl.int64)
    if slot < 0:
        return
    cs = cs_ptr + slot * scb + feats * scd
    col0 = tl.load(cs, mask=mf, other=0.0)
    col1 = tl.load(cs + scw, mask=mf, other=0.0)
    col2 = tl.load(cs + 2 * scw, mask=mf, other=0.0)
    w0 = tl.load(w_ptr + feats * swd + 0, mask=mf, other=0.0)
    w1 = tl.load(w_ptr + feats * swd + 1, mask=mf, other=0.0)
    w2 = tl.load(w_ptr + feats * swd + 2, mask=mf, other=0.0)
    w3 = tl.load(w_ptr + feats * swd + 3, mask=mf, other=0.0)
    xb = x_ptr + b * sxb + feats
    for t in tl.static_range(N):
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        idx = tl.full([], t, tl.int32)
        mx = tl.load(xb + t * sxt, mask=mf, other=0.0)
        for j in tl.static_range(4):
            if j == 0:
                mw = w3
            elif j == 1:
                mw = w2
            elif j == 2:
                mw = w1
            else:
                mw = w0
            acc += mx * mw
            if idx > 0:
                idx = tl.load(par_ptr + b * spb + idx).to(tl.int32)
                mx = tl.load(xb + idx * sxt, mask=mf, other=0.0)
            else:
                if idx == 0:
                    mx = col2
                elif idx == -1:
                    mx = col1
                else:
                    mx = col0
                idx = idx - 1
        acc = acc / (1 + tl.exp(-acc))
        tl.store(o_ptr + b * sob + t * sot + feats, acc, mask=mf)


def stock_conv(x_tok, conv_state, weight, slots, parents, n):
    """x_tok [T, DIM] -> [T, DIM] bf16 (padding rows zero); conv_state [slots, DIM, 3]; parents [bs, N]."""
    T = x_tok.shape[0]
    bs = T // n
    out = torch.zeros((T, DIM), dtype=x_tok.dtype, device=DEV)
    par = parents.clamp(min=0).to(device=DEV, dtype=torch.int32).contiguous()
    _stock_tree_conv_replica[(bs, triton.cdiv(DIM, 256))](
        x_tok, weight, conv_state, slots, par, out, DIM, n * x_tok.stride(0), x_tok.stride(0), weight.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), par.stride(0),
        n * out.stride(0), out.stride(0), N=n, BLOCK_N=256,
    )
    return out


def rel_err(x, ref):
    return float((x.double() - ref).abs().max() / ref.abs().max().clamp(min=1e-30))


def row_rel_err(x, ref):
    """Max over rows of max |x - ref| / max |ref| within the row (last dim)."""
    num = (x.double() - ref).abs().amax(-1)
    den = ref.abs().amax(-1).clamp(min=1e-6)
    return float((num / den).max())


# ------------------------------------------------------------------------------------------------------------------
# tree conv
# ------------------------------------------------------------------------------------------------------------------
CONV_CASES = [(bs, n) for bs in (1, 5, 36) for n in (2, 8, 16, 32)]


@pytest.mark.parametrize("bs,n", CONV_CASES)
def test_conv_verify(bs, n):
    """Output bitwise equal to the stock arithmetic and close to fp64; node inputs and parents stored;
    the parents-given call of a later layer gives the same output."""
    bt = Batch(bs, n, seed=11 * bs + n)
    L = 2
    conv = strided_conv_state(L, bt.num_slots, seed=bs + n)
    scratch = tg.TreeGDNScratch(num_layers=L, rows=bt.rows_cap, n_nodes=32, num_k_heads=H, num_v_heads=HV,
                                head_k_dim=K, head_v_dim=V, conv_dim=DIM, conv_dtype=torch.bfloat16, device=DEV,
                                commit_inputs=False)
    parents = torch.full((bs, n), -7, dtype=torch.int32, device=DEV)
    T = bs * n
    real = bt.real
    worst = 0.0
    for layer in range(L):
        _, _, weight = layer_params(100 * layer + n)
        x = strided_rows(rand_bf16((T, DIM), seed=layer * 7 + bs))
        view = x.view(bs, n, DIM).transpose(1, 2)
        out = tg.tree_conv_verify(
            view, conv[layer], weight, None, "silu", conv_state_indices=bt.slots_t, xin=scratch.xin[layer],
            xin_rows=bt.rows_t, next_token=bt.next_token, next_sibling=bt.next_sibling, parents=parents,
            parents_given=layer > 0,
        )
        assert out.shape == (bs, DIM, n)
        out_tok = out.transpose(1, 2).reshape(T, DIM)
        ref_stock = stock_conv(x, conv[layer], weight, bt.slots_t, bt.parents_t, n)
        got = out_tok.view(bs, n, DIM)[real]
        assert torch.equal(got, ref_stock.view(bs, n, DIM)[real]), "not bitwise equal to the stock arithmetic"
        state_rows = conv[layer][torch.tensor([max(s, 0) for s in bt.live], device=DEV)]
        ref = tg.ref_tree_conv(x.view(bs, n, DIM), state_rows, weight, None, bt.parents_t)
        err = (got.double() - ref[real]).abs() - 0.01 * ref[real].abs()
        worst = max(worst, float(err.max()))
        assert float(err.max()) < 0.03
        xin = scratch.xin[layer][bt.rows_t.long()]  # [bs, Ncap, DIM]
        assert torch.equal(xin[real, :n], x.view(bs, n, DIM)[real])
        if layer == 0:
            assert torch.equal(parents[real, 1:].cpu().long(), bt.parents_t[real, 1:])
            assert bool((parents[real, 0] == 0).all())
    # token-major input gives the same output
    x = strided_rows(rand_bf16((T, DIM), seed=5))
    _, _, weight = layer_params(n)
    out_v = tg.tree_conv_verify(x.view(bs, n, DIM).transpose(1, 2), conv[0], weight, None, True,
                                conv_state_indices=bt.slots_t, xin=scratch.xin[0], xin_rows=bt.rows_t,
                                parents=parents, parents_given=True)
    out_t = tg.tree_conv_verify(x, conv[0], weight, None, "silu", conv_state_indices=bt.slots_t,
                                xin=scratch.xin[0], xin_rows=bt.rows_t, parents=parents, parents_given=True,
                                n_nodes=n)
    assert torch.equal(out_v.transpose(1, 2).reshape(bs, n, DIM)[real], out_t.view(bs, n, DIM)[real])
    print(f"[conv] bs={bs} N={n}: bitwise equal to stock; max(|err| - 1% |ref|) vs fp64 {worst:.2e}")


def test_conv_verify_bias():
    bt = Batch(5, 16, seed=3)
    conv = strided_conv_state(1, bt.num_slots, seed=4)
    scratch = tg.TreeGDNScratch(num_layers=1, rows=bt.rows_cap, n_nodes=16, num_k_heads=H, num_v_heads=HV,
                                conv_dim=DIM, device=DEV, commit_inputs=False)
    parents = torch.zeros((5, 16), dtype=torch.int32, device=DEV)
    x = rand_bf16((80, DIM), seed=9)
    _, _, weight = layer_params(1)
    bias = rand_bf16((DIM,), seed=10, scale=0.3)
    out = tg.tree_conv_verify(x.view(5, 16, DIM).transpose(1, 2), conv[0], weight, bias, "silu",
                              conv_state_indices=bt.slots_t, xin=scratch.xin[0], xin_rows=bt.rows_t,
                              next_token=bt.next_token, next_sibling=bt.next_sibling, parents=parents)
    state_rows = conv[0][torch.tensor([max(s, 0) for s in bt.live], device=DEV)]
    ref = tg.ref_tree_conv(x.view(5, 16, DIM), state_rows, weight, bias, bt.parents_t)
    got = out.transpose(1, 2)[bt.real]
    assert float(((got.double() - ref[bt.real]).abs() - 0.01 * ref[bt.real].abs()).max()) < 0.03


@pytest.mark.parametrize("bs,n", [(1, 8), (5, 16), (36, 16), (5, 32)])
def test_conv_commit(bs, n):
    """Track commit into other slots (before the live commit) and live commit in place, all layers, equal to the
    last three inputs along the path with the old state columns above the root; dst -1 and padding skip."""
    bt = Batch(bs, n, seed=bs * 3 + n)
    L = 3
    conv = strided_conv_state(L, bt.num_slots, seed=n)
    scratch = tg.TreeGDNScratch(num_layers=L, rows=bt.rows_cap, n_nodes=n, num_k_heads=H, num_v_heads=HV,
                                conv_dim=DIM, device=DEV, commit_inputs=False)
    parents = torch.zeros((bs, n), dtype=torch.int32, device=DEV)
    T = bs * n
    xs = []
    for layer in range(L):
        _, _, weight = layer_params(layer)
        x = rand_bf16((T, DIM), seed=layer + 50)
        xs.append(x.view(bs, n, DIM))
        tg.tree_conv_verify(x.view(bs, n, DIM).transpose(1, 2), conv[layer], weight, None, "silu",
                            conv_state_indices=bt.slots_t, xin=scratch.xin[layer], xin_rows=bt.rows_t,
                            next_token=bt.next_token, next_sibling=bt.next_sibling, parents=parents,
                            parents_given=layer > 0)
    before = conv.clone()
    track = bt.track_slots()
    track_t = torch.tensor(track, dtype=torch.int32, device=DEV)
    depth_t = torch.tensor(bt.track_depth, dtype=torch.int32, device=DEV)
    tg.tree_conv_commit(conv, scratch.xin, src_slots=bt.slots_t, dst_slots=track_t, rows=bt.rows_t,
                        path=bt.path_t, depth=depth_t)
    live = [s for s in bt.live if s >= 0]
    assert torch.equal(conv[:, live], before[:, live]), "a track commit changed its source"
    tg.tree_conv_commit(conv, scratch.xin, src_slots=bt.slots_t, dst_slots=bt.slots_t, rows=bt.rows_t,
                        path=bt.path_t, depth=bt.accept_t)
    written = set()
    for layer in range(L):
        for b in bt.real:
            src = bt.live[b]
            want = tg.ref_conv_commit(before[layer, src][None], xs[layer][b][None], bt.path_t[b][None].cpu(),
                                      torch.tensor([bt.accept[b]]))[0]
            assert torch.equal(conv[layer, src], want)
            written.add(src)
            if track[b] >= 0:
                want = tg.ref_conv_commit(before[layer, src][None], xs[layer][b][None], bt.path_t[b][None].cpu(),
                                          torch.tensor([bt.track_depth[b]]))[0]
                assert torch.equal(conv[layer, track[b]], want)
                written.add(track[b])
    untouched = [s for s in range(bt.num_slots) if s not in written]
    assert torch.equal(conv[:, untouched], before[:, untouched])
    print(f"[conv commit] bs={bs} N={n}: track + live exact over {L} layers")


# ------------------------------------------------------------------------------------------------------------------
# kernel A
# ------------------------------------------------------------------------------------------------------------------
A_CASES = [(bs, n) for bs in (1, 5, 36) for n in (2, 8, 16, 32)]


def make_a_scratch(num_layers, bt, n_nodes=32):
    return tg.TreeGDNScratch(num_layers=num_layers, rows=bt.rows_cap, n_nodes=n_nodes, num_k_heads=H,
                             num_v_heads=HV, head_k_dim=K, head_v_dim=V, conv_dim=DIM, conv_dtype=torch.bfloat16,
                             device=DEV, commit_inputs=True)


@pytest.mark.parametrize("bs,n", A_CASES)
def test_kernel_a(bs, n):
    """Kernel A outputs of every node and its commit inputs against fp64; the replay commit into a track slot at an
    intermediate depth (before the live commit) and in place at the accepted depth, all layers."""
    seed = 13 * bs + n
    bt = Batch(bs, n, seed=seed, extra_slots=bs + 6)
    L, T, real = 2, bs * n, bt.real
    conv = strided_conv_state(L, bt.num_slots, seed=seed)
    temporal = strided_temporal(L, bt.num_slots, seed=seed)
    start = temporal.clone()
    scratch = make_a_scratch(L, bt)
    parents = torch.full((bs, n), -5, dtype=torch.int32, device=DEV)
    hs_by_layer, e_out, e_kn, e_g = [], 0.0, 0.0, 0.0
    for layer in range(L):
        A_log, dt_bias, weight = layer_params(seed + 31 * layer)
        x = strided_rows(rand_bf16((T, DIM), seed=seed + layer))
        a = rand_bf16((T, HV), seed=seed + 100 + layer)
        b = rand_bf16((T, HV), seed=seed + 200 + layer)
        o = tg.gdn_tree_verify_a(
            x=x, a=a, b=b, conv_weight=weight, conv_bias=None, conv_state=conv[layer], ssm_states=temporal[layer],
            cache_indices=bt.slots_t, rows=bt.rows_t, A_log=A_log, dt_bias=dt_bias, scratch=scratch,
            layer_idx=layer, first_layer=layer == 0, next_token=bt.next_token, next_sibling=bt.next_sibling,
            parents=parents, activation="silu",
        )
        assert o.shape == (T, HV, V) and o.dtype == torch.bfloat16
        c = scratch.conv_out[:T].clone()
        stock = stock_conv(x, conv[layer], weight, bt.slots_t, bt.parents_t, n)
        assert torch.equal(c.view(bs, n, DIM)[real], stock.view(bs, n, DIM)[real]), "conv not bitwise stock"
        r = bt.rows_t.long()
        assert torch.equal(scratch.xin[layer][r][real, :n], x.view(bs, n, DIM)[real])
        h0 = start[layer][bt.slots_safe]
        o_ref, hs = tg.ref_tree_gdn(c, a, b, A_log, dt_bias, h0, bt.parents_t, H, states=True)
        e_out = max(e_out, row_rel_err(o.view(bs, n, HV, V)[real], o_ref.view(bs, n, HV, V)[real]))
        _, kn_ref, v_ref = tg.ref_qkv(c, H, HV, K, V)
        g_ref, beta_ref = tg.ref_gates(a, b, A_log, dt_bias)
        e_kn = max(e_kn, rel_err(scratch.kn[layer][r][real, :n], kn_ref.view(bs, n, H, K)[real]))
        assert torch.equal(scratch.v[layer][r][real, :n], c[:, 2 * H * K:].reshape(bs, n, HV, V)[real])
        e_g = max(e_g, rel_err(scratch.g[layer][r][real, :n], g_ref.view(bs, n, HV)[real]),
                  rel_err(scratch.beta[layer][r][real, :n], beta_ref.view(bs, n, HV)[real]))
        hs_by_layer.append(hs)
    assert torch.equal(temporal, start), "the verify wrote the state"
    assert torch.equal(parents[real, 1:].cpu().long(), bt.parents_t[real, 1:])
    assert e_out < 1e-2 and e_kn < 1e-5 and e_g < 1e-5, (e_out, e_kn, e_g)
    track = bt.track_slots()
    track_t = torch.tensor(track, dtype=torch.int32, device=DEV)
    depth_t = torch.tensor(bt.track_depth, dtype=torch.int64, device=DEV)
    tg.gdn_tree_commit(temporal=temporal, src_slots=bt.slots_t, dst_slots=track_t, rows=bt.rows_t, path=bt.path_t,
                       depth=depth_t, scratch=scratch)
    assert torch.equal(temporal[:, bt.live_real], start[:, bt.live_real]), "a track commit changed its source"
    tg.gdn_tree_commit(temporal=temporal, src_slots=bt.slots_t, dst_slots=bt.slots_t, rows=bt.rows_t,
                       path=bt.path_t, depth=bt.accept_t, scratch=scratch)
    e_state, written = 0.0, set()
    for layer in range(L):
        for b in real:
            src = bt.live[b]
            e_state = max(e_state, rel_err(temporal[layer, src], hs_by_layer[layer][b, bt.leaf(b)]))
            written.add(src)
            if track[b] >= 0:
                node = bt.paths[b][bt.track_depth[b]]
                e_state = max(e_state, rel_err(temporal[layer, track[b]], hs_by_layer[layer][b, node]))
                written.add(track[b])
    untouched = [s for s in range(bt.num_slots) if s not in written]
    assert torch.equal(temporal[:, untouched], start[:, untouched])
    assert e_state < 1e-4, e_state
    print(f"[A] bs={bs} N={n}: out {e_out:.1e} kn {e_kn:.1e} g/beta {e_g:.1e} committed state {e_state:.1e}")


def test_kernel_a_parents_given():
    """The meta built from given parents (any dtype, root -1) equals the one rebuilt from the links."""
    bt = Batch(5, 16, seed=21)
    scratch = make_a_scratch(1, bt, n_nodes=16)
    tg.build_tree_meta(scratch, 5, 16, next_token=bt.next_token, next_sibling=bt.next_sibling)
    from_links = scratch.meta_view(5, 16).clone()
    tg.build_tree_meta(scratch, 5, 16, parents=bt.parents_t.to(DEV), parents_given=True)
    assert torch.equal(scratch.meta_view(5, 16), from_links)


# ------------------------------------------------------------------------------------------------------------------
# kernel B
# ------------------------------------------------------------------------------------------------------------------
def load_b():
    tb = _load("pear_tree_gdn_b")
    if not tb.supported(16, H, HV, K, V):
        pytest.skip("kernel B needs sm_90")
    tb.ensure_built()
    return tb


def ref_anc_bits(parents):
    out = []
    for par in parents:
        bits = []
        for t in range(len(par)):
            bits.append(sum(1 << s for s in root_path(par, t)))
        out.append(bits)
    return out


class BRun:
    """Kernel B over several steps of one batch of requests, with the fp64 state each slot should hold."""

    def __init__(self, tb, bs, n, seed, num_layers=2):
        self.tb, self.bs, self.n, self.seed, self.L = tb, bs, n, seed, num_layers
        self.bt0 = Batch(bs, n, seed=seed, extra_slots=2 * bs + 8)
        S = self.bt0.num_slots
        self.temporal = strided_temporal(num_layers, S, seed=seed)
        self.logical = self.temporal.double()
        self.pc = tb.PendingCommits(num_slots=S, num_layers=num_layers, n_nodes=n, num_k_heads=H, num_v_heads=HV,
                                    head_k_dim=K, head_v_dim=V, device=DEV, temporal=self.temporal)
        self.params = [layer_params(seed + 17 * layer) for layer in range(num_layers)]

    def verify(self, step, packed=False):
        """One verify of every layer; returns the batch, the fp64 node states per layer and the errors of the
        outputs (vs fp64 from the expected state) and of the written-back states."""
        tb, bs, n = self.tb, self.bs, self.n
        bt = Batch(bs, n, seed=self.seed + 1000 * step, slot_seed=self.seed, extra_slots=2 * bs + 8)
        T, real = bs * n, bt.real
        anc = tb.ancestor_bits(next_token=bt.next_token, next_sibling=bt.next_sibling, n_nodes=n)
        assert anc.cpu().tolist() == ref_anc_bits(bt.parents)
        anc_p = tb.ancestor_bits(parents=bt.parents_t.clamp(min=0).to(device=DEV, dtype=torch.int32), n_nodes=n)
        assert torch.equal(anc, anc_p)
        e_out, e_wb, hs_all = 0.0, 0.0, []
        for layer in range(self.L):
            sd = self.seed + 1000 * step + 10 * layer
            c = rand_bf16((T, DIM), seed=sd)
            a, b = rand_bf16((T, HV), seed=sd + 1), rand_bf16((T, HV), seed=sd + 2)
            A_log, dt_bias, _ = self.params[layer]
            kw = {}
            if packed:
                g = torch.Generator().manual_seed(sd)
                rows_out = torch.randperm(T, generator=g)
                rows_out[torch.rand(T, generator=g) < 0.15] = -1
                kw = dict(out_rows=rows_out.to(DEV), out_tokens=T)
            o = tb.gdn_tree_verify_b(
                q=c[:, : H * K].view(T, H, K), k=c[:, H * K: 2 * H * K].view(T, H, K),
                v=c[:, 2 * H * K:].view(T, HV, V), a=a, b=b, A_log=A_log, dt_bias=dt_bias, anc=anc,
                ssm_states=self.temporal[layer], cache_indices=bt.slots_t, pending=self.pc, layer_idx=layer, **kw,
            )
            o_ref, hs = tg.ref_tree_gdn(c, a, b, A_log, dt_bias, self.logical[layer][bt.slots_safe],
                                        bt.parents_t, H, states=True)
            if packed:
                ro = kw["out_rows"].view(bs, n)
                for bb in real:
                    keep = ro[bb] >= 0
                    if bool(keep.any()):
                        e_out = max(e_out, row_rel_err(o[ro[bb][keep]], o_ref.view(bs, n, HV, V)[bb][keep]))
            else:
                e_out = max(e_out, row_rel_err(o.view(bs, n, HV, V)[real], o_ref.view(bs, n, HV, V)[real]))
            e_wb = max(e_wb, rel_err(self.temporal[layer][bt.live_real], self.logical[layer][bt.live_real]))
            hs_all.append(hs)
        return bt, hs_all, e_out, e_wb

    def accept(self, bt, hs_all):
        """The fp64 state each verified slot holds after its accepted path."""
        for layer in range(self.L):
            for b in bt.real:
                self.logical[layer, bt.live[b]] = hs_all[layer][b, bt.leaf(b)]

    def state_err(self, slots):
        return rel_err(self.temporal[:, slots], self.logical[:, slots])


B_CASES = [(bs, n) for bs in (1, 5, 36) for n in (2, 8, 16)]


@pytest.mark.parametrize("bs,n", B_CASES)
def test_kernel_b_steps(bs, n):
    """Verify / prefix commit / mark over four steps: each verify starts from the previous accepted state (its
    pending commit applied and written back), prefix commits before and after mark, flush (with a repeat and a
    padding entry), reset_slots drops a pending commit, copy_slots and the host round trip hand over full states,
    and packed output rows."""
    tb = load_b()
    run = BRun(tb, bs, n, seed=7 * bs + n)
    pc, temporal = run.pc, run.temporal
    errs = {"out": 0.0, "writeback": 0.0, "state": 0.0}

    def track(bt, hs_all, offset, marked):
        dst = bt.track_slots(offset=offset)
        depth = torch.tensor(bt.track_depth, dtype=torch.int64, device=DEV)
        tb.prefix_commit(pc, src_slots=bt.slots_t, dst_slots=torch.tensor(dst, device=DEV), path=bt.path_t,
                         depth=depth, marked=marked)
        for layer in range(run.L):
            for b in bt.real:
                if dst[b] >= 0:
                    want = hs_all[layer][b, bt.paths[b][bt.track_depth[b]]]
                    errs["state"] = max(errs["state"], rel_err(temporal[layer, dst[b]], want))
        used = [d for d in dst if d >= 0]
        assert bool((pc.leaf[used] == -1).all())

    def step(k, packed=False):
        bt, hs, e_out, e_wb = run.verify(k, packed=packed)
        errs["out"] = max(errs["out"], e_out)
        errs["writeback"] = max(errs["writeback"], e_wb)
        return bt, hs

    bt, hs_all = step(1)
    parity0 = pc.parity.clone()
    track(bt, hs_all, 0, marked=False)
    tb.mark(pc, slots=bt.slots_t, path=bt.path_t, accept_len=bt.accept_t)
    for b in bt.real:
        s = bt.live[b]
        assert int(pc.leaf[s]) == bt.leaf(b)
        assert int(pc.mask[s]) == sum(1 << x for x in bt.paths[b][: bt.accept[b] + 1])
        assert int(pc.parity[s]) == 1 - int(parity0[s])
    run.accept(bt, hs_all)

    bt, hs_all = step(2)
    tb.mark(pc, slots=bt.slots_t, path=bt.path_t, accept_len=bt.accept_t)
    track(bt, hs_all, bs, marked=True)
    run.accept(bt, hs_all)

    live = bt.live_real
    flushed = live[: max(1, len(live) // 2)]
    tb.flush(pc, slots=torch.tensor(flushed + flushed[:1] + [-1], device=DEV))
    errs["state"] = max(errs["state"], run.state_err(flushed))
    assert bool((pc.leaf[flushed] == -1).all())

    bt, hs_all = step(3)
    tb.mark(pc, slots=bt.slots_t, path=bt.path_t, accept_len=bt.accept_t)
    run.accept(bt, hs_all)

    spare = bt.spare[2 * bs:]
    r, c, m = live[0], live[-1], live[len(live) // 2]
    pc.reset_slots(torch.tensor([r], device=DEV))
    run.logical[:, r] = temporal[:, r].double()
    if c != r:
        d = spare[0]
        temporal[:, d] = temporal[:, c]  # MambaPool.copy_from copies temporal, then calls copy_slots
        pc.copy_slots(torch.tensor([c], device=DEV), torch.tensor([d], device=DEV))
        run.logical[:, d] = run.logical[:, c]
        errs["state"] = max(errs["state"], run.state_err([c, d]))
        assert int(pc.leaf[c]) == -1 and int(pc.leaf[d]) == -1
    if m not in (r, c):
        e = spare[1]
        data = pc.get_cpu_slots(torch.tensor([m], device=DEV))
        host = temporal[:, [m]].cpu()
        torch.cuda.synchronize()
        temporal[:, [e]] = host.to(DEV)  # MambaPool.load_cpu_copy restores temporal, then calls load_cpu_slots
        pc.load_cpu_slots(data, torch.tensor([e], device=DEV))
        errs["state"] = max(errs["state"], rel_err(temporal[:, e], run.logical[:, m]))
        run.logical[:, e] = run.logical[:, m]
        assert int(pc.leaf[e]) == -1 and int(pc.leaf[m]) >= 0

    bt, hs_all = step(4, packed=True)
    assert errs["out"] < 1e-2 and errs["writeback"] < 1e-4 and errs["state"] < 1e-4, errs
    print(f"[B] bs={bs} N={n}: out {errs['out']:.1e} written-back state {errs['writeback']:.1e} "
          f"prefix/flush/copy state {errs['state']:.1e}")


class PackedCase:
    """A budgeted verify of bs requests: request b keeps its first counts[b] nodes (ancestor-closed: a parent's index is
    below its child's), packed rows request-major; padding requests keep their root. p2d [R] packed -> dense node,
    d2p [bs * n] dense -> packed row (-1 = pruned)."""

    def __init__(self, bt, seed):
        rng = random.Random(seed)
        n = bt.n
        self.counts = [1 if b in bt.pad else rng.randint(1, n) for b in range(bt.bs)]
        p2d, d2p = [], [-1] * (bt.bs * n)
        for b, c in enumerate(self.counts):
            for i in range(c):
                d2p[b * n + i] = len(p2d)
                p2d.append(b * n + i)
        self.ends = torch.tensor([0, *self.counts], dtype=torch.int32, device=DEV).cumsum(0, dtype=torch.int32)
        p2d.extend([-1] * 3)
        self.R = len(p2d)
        self.p2d = torch.tensor(p2d, dtype=torch.int64, device=DEV)
        self.d2p = torch.tensor(d2p, dtype=torch.int64, device=DEV)
        # an accepted path inside the kept nodes of each request
        self.paths, self.accept = [], []
        for b in range(bt.bs):
            leaf = rng.randrange(self.counts[b])
            path = root_path(bt.parents[b], leaf)
            self.paths.append(path + [-1] * (n - len(path)))
            self.accept.append(len(path) - 1)
        self.path_t = torch.tensor(self.paths, dtype=torch.int64, device=DEV).view(bt.bs, n)
        self.accept_t = torch.tensor(self.accept, dtype=torch.int32, device=DEV)

    def real_rows(self, bt):
        return [r for r, d in enumerate(self.p2d.tolist()) if d >= 0 and d // bt.n not in bt.pad]


@pytest.mark.parametrize("bs,n", [(5, 16), (16, 16), (36, 16), (36, 8)])
def test_kernel_b_packed_rows(bs, n):
    """SGLANG_PEAR_GDN_PACKED_ROWS: the tree conv reading packed rows through the dense-to-packed map and kernel B
    reading packed gate inputs and writing packed outputs give bitwise the outputs, written-back states, commit inputs,
    node inputs and parents of scattering the rows into a zero-filled dense layout and gathering the outputs back,
    over three verify / mark steps of two layers."""
    tb = load_b()
    L, seed = 2, 13 * bs + n
    bt0 = Batch(bs, n, seed=seed, extra_slots=2 * bs + 8)
    S = bt0.num_slots
    temporal = {k: strided_temporal(L, S, seed=seed) for k in ("scatter", "packed")}
    conv = {k: strided_conv_state(L, S, seed=seed) for k in ("scatter", "packed")}
    pend = {k: tb.PendingCommits(num_slots=S, num_layers=L, n_nodes=n, num_k_heads=H, num_v_heads=HV, head_k_dim=K,
                                 head_v_dim=V, device=DEV, temporal=temporal[k]) for k in ("scatter", "packed")}
    scratch = {k: tg.TreeGDNScratch(num_layers=L, rows=bt0.rows_cap, n_nodes=n, num_k_heads=H, num_v_heads=HV,
                                    head_k_dim=K, head_v_dim=V, conv_dim=DIM, conv_dtype=torch.bfloat16, device=DEV,
                                    commit_inputs=False) for k in ("scatter", "packed")}
    params = [layer_params(seed + 17 * layer) for layer in range(L)]
    T = bs * n
    for step in range(1, 4):
        bt = Batch(bs, n, seed=seed + 1000 * step, slot_seed=seed, extra_slots=2 * bs + 8)
        pk = PackedCase(bt, seed + step)
        rows = pk.real_rows(bt)
        real = bt.real
        anc = tb.ancestor_bits(parents=bt.parents_t.clamp(min=0).to(device=DEV, dtype=torch.int32), n_nodes=n)
        parents = {k: torch.full((bs, n), -7, dtype=torch.int32, device=DEV) for k in ("scatter", "packed")}
        for layer in range(L):
            sd = seed + 1000 * step + 10 * layer
            x = strided_rows(rand_bf16((pk.R, DIM), seed=sd))
            a, b = rand_bf16((pk.R, HV), seed=sd + 1), rand_bf16((pk.R, HV), seed=sd + 2)
            A_log, dt_bias, weight = params[layer]
            # scatter / gather (the path with SGLANG_PEAR_GDN_PACKED_ROWS off)
            idx = torch.where(pk.p2d >= 0, pk.p2d, torch.full_like(pk.p2d, T))

            def to_dense(t):
                out = t.new_zeros((T + 1,) + tuple(t.shape[1:]))
                out.index_copy_(0, idx, t)
                return out[:T]

            xd = to_dense(x)
            cv = tg.tree_conv_verify(
                xd.view(bs, n, DIM).transpose(1, 2), conv["scatter"][layer], weight, None, "silu",
                conv_state_indices=bt.slots_t, xin=scratch["scatter"].xin[layer], xin_rows=bt.rows_t,
                next_token=bt.next_token, next_sibling=bt.next_sibling, parents=parents["scatter"],
                parents_given=layer > 0,
            ).transpose(1, 2).reshape(T, DIM)
            o_dense = tb.gdn_tree_verify_b(
                q=cv[:, : H * K].view(T, H, K), k=cv[:, H * K: 2 * H * K].view(T, H, K),
                v=cv[:, 2 * H * K:].view(T, HV, V), a=to_dense(a), b=to_dense(b), A_log=A_log, dt_bias=dt_bias,
                anc=anc, ssm_states=temporal["scatter"][layer], cache_indices=bt.slots_t, pending=pend["scatter"],
                layer_idx=layer,
            )
            o_scatter = o_dense.index_select(0, pk.p2d.clamp(min=0))
            # packed rows
            cp = tg.tree_conv_verify(
                x, conv["packed"][layer], weight, None, "silu", conv_state_indices=bt.slots_t,
                xin=scratch["packed"].xin[layer], xin_rows=bt.rows_t, next_token=bt.next_token,
                next_sibling=bt.next_sibling, parents=parents["packed"], parents_given=layer > 0, n_nodes=n,
                in_map=pk.d2p,
            )
            assert cp.shape == (T, DIM)
            o_packed = tb.gdn_tree_verify_b(
                q=cp[:, : H * K].view(T, H, K), k=cp[:, H * K: 2 * H * K].view(T, H, K),
                v=cp[:, 2 * H * K:].view(T, HV, V), a=a, b=b, A_log=A_log, dt_bias=dt_bias, anc=anc,
                ssm_states=temporal["packed"][layer], cache_indices=bt.slots_t, pending=pend["packed"],
                layer_idx=layer, out_rows=pk.d2p, out_tokens=pk.R, in_rows=pk.d2p, packed_ends=pk.ends,
            )
            assert o_packed.shape == (pk.R, HV, V)
            tail_bits = o_packed[-3:].view(torch.int16)
            # With a padded first request the convolution leaves its output unwritten.
            # Gathers still replicate its exact bits, including any NaN payload.
            assert torch.equal(tail_bits, o_packed[0].view(torch.int16).expand_as(tail_bits))
            if 0 not in bt.pad:
                assert torch.equal(tail_bits, o_dense[0].view(torch.int16).expand_as(tail_bits))
            sel = torch.tensor(rows, dtype=torch.int64, device=DEV)
            assert torch.equal(o_packed[sel], o_scatter[sel]), f"outputs differ (step {step}, layer {layer})"
            dense_real = torch.tensor([b_ * n + i for b_ in real for i in range(n)], dtype=torch.int64, device=DEV)
            assert torch.equal(cp[dense_real], cv[dense_real]), "conv outputs differ"
            xr = bt.rows_t.long()[torch.tensor(real, device=DEV)]
            assert torch.equal(scratch["packed"].xin[layer][xr, :n], scratch["scatter"].xin[layer][xr, :n])
            assert torch.equal(temporal["packed"][layer][bt.live_real], temporal["scatter"][layer][bt.live_real])
        assert torch.equal(parents["packed"][real], parents["scatter"][real])
        live = torch.tensor(bt.live_real, dtype=torch.int64, device=DEV)
        for k in ("kn", "vp", "gam"):
            ps, pp = getattr(pend["scatter"], k), getattr(pend["packed"], k)
            for par in (0, 1):
                assert torch.equal(pp[:, par * S + live], ps[:, par * S + live]), f"pending {k} differs"
        for k in ("scatter", "packed"):
            tb.mark(pend[k], slots=bt.slots_t, path=pk.path_t, accept_len=pk.accept_t)
    print(f"[B packed rows] bs={bs} N={n}: bitwise equal to scatter / gather over 3 steps")


# ------------------------------------------------------------------------------------------------------------------
# microbenchmark
# ------------------------------------------------------------------------------------------------------------------
BENCH_LAYERS = 48


def graph_time_us(fn, reps=20):
    """Mean time of one replay of a CUDA graph of ``fn`` (after one eager warm-up call)."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(3):
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / reps)
    return sorted(times)[1]


def bench_inputs(bs, n, seed):
    bt = Batch(bs, n, seed=seed, n_pad=0, extra_slots=1)
    L, T = BENCH_LAYERS, bs * n
    conv = strided_conv_state(L, bt.num_slots, seed=seed)
    temporal = strided_temporal(L, bt.num_slots, seed=seed, scale=0.05)
    A_log, dt_bias, weight = layer_params(seed)
    x = rand_bf16((T, DIM), seed=seed)
    a, b = rand_bf16((T, HV), seed=seed + 1), rand_bf16((T, HV), seed=seed + 2)
    return bt, conv, temporal, A_log, dt_bias, weight, x, a, b


def bench_a(bs, n):
    bt, conv, temporal, A_log, dt_bias, weight, x, a, b = bench_inputs(bs, n, seed=bs + n)
    scratch = make_a_scratch(BENCH_LAYERS, bt, n_nodes=n)
    parents = torch.zeros((bs, n), dtype=torch.int32, device=DEV)

    def forward():
        for layer in range(BENCH_LAYERS):
            tg.gdn_tree_verify_a(
                x=x, a=a, b=b, conv_weight=weight, conv_bias=None, conv_state=conv[layer],
                ssm_states=temporal[layer], cache_indices=bt.slots_t, rows=bt.rows_t, A_log=A_log, dt_bias=dt_bias,
                scratch=scratch, layer_idx=layer, first_layer=layer == 0, next_token=bt.next_token,
                next_sibling=bt.next_sibling, parents=parents,
            )

    def commit():
        tg.gdn_tree_commit(temporal=temporal, src_slots=bt.slots_t, dst_slots=bt.slots_t, rows=bt.rows_t,
                           path=bt.path_t, depth=bt.accept_t, scratch=scratch)
        tg.tree_conv_commit(conv, scratch.xin, src_slots=bt.slots_t, dst_slots=bt.slots_t, rows=bt.rows_t,
                            path=bt.path_t, depth=bt.accept_t)

    verify_us = graph_time_us(forward) / BENCH_LAYERS
    commit_us = graph_time_us(commit)
    mean_accept = sum(bt.accept) / bs
    return verify_us, commit_us, mean_accept


def bench_b(tb, bs, n):
    bt, conv, temporal, A_log, dt_bias, weight, x, a, b = bench_inputs(bs, n, seed=bs + n + 1)
    scratch = tg.TreeGDNScratch(num_layers=BENCH_LAYERS, rows=bt.rows_cap, n_nodes=n, num_k_heads=H,
                                num_v_heads=HV, conv_dim=DIM, device=DEV, commit_inputs=False)
    pc = tb.PendingCommits(num_slots=bt.num_slots, num_layers=BENCH_LAYERS, n_nodes=n, num_k_heads=H,
                           num_v_heads=HV, device=DEV, temporal=temporal)
    # every slot has a pending commit (its accepted path), with bounded commit inputs
    tb.mark(pc, slots=bt.slots_t, path=bt.path_t, accept_len=bt.accept_t)
    pc.kn.normal_(0, 0.05)
    pc.vp.normal_(0, 0.01)
    pc.gam.uniform_(-0.5, 0.0)
    parents = torch.zeros((bs, n), dtype=torch.int32, device=DEV)
    T = bs * n
    out = {}

    def conv_layers():
        for layer in range(BENCH_LAYERS):
            out[layer] = tg.tree_conv_verify(
                x.view(bs, n, DIM).transpose(1, 2), conv[layer], weight, None, "silu", conv_state_indices=bt.slots_t,
                xin=scratch.xin[layer], xin_rows=bt.rows_t, next_token=bt.next_token, next_sibling=bt.next_sibling,
                parents=parents, parents_given=layer > 0,
            )

    conv_layers()
    c = out[0].transpose(1, 2).reshape(T, DIM)
    anc = tb.ancestor_bits(parents=parents, n_nodes=n)

    def b_layers():
        for layer in range(BENCH_LAYERS):
            tb.gdn_tree_verify_b(
                q=c[:, : H * K].view(T, H, K), k=c[:, H * K: 2 * H * K].view(T, H, K),
                v=c[:, 2 * H * K:].view(T, HV, V), a=a, b=b, A_log=A_log, dt_bias=dt_bias, anc=anc,
                ssm_states=temporal[layer], cache_indices=bt.slots_t, pending=pc, layer_idx=layer,
            )

    def commit():
        tb.mark(pc, slots=bt.slots_t, path=bt.path_t, accept_len=bt.accept_t)
        tg.tree_conv_commit(conv, scratch.xin, src_slots=bt.slots_t, dst_slots=bt.slots_t, rows=bt.rows_t,
                            path=bt.path_t, depth=bt.accept_t)

    b_us = graph_time_us(b_layers) / BENCH_LAYERS
    conv_us = graph_time_us(conv_layers) / BENCH_LAYERS
    # one mark per graph replay flips the parity back and forth: the verify reads and writes both rows alike
    commit_us = graph_time_us(commit)
    assert bool(torch.isfinite(temporal[:, bt.live_real]).all())
    return b_us, conv_us, commit_us


@pytest.mark.benchmark
def test_microbenchmark():
    """Per-layer verify time (CUDA graph of 48 layers, distinct state per layer) and per-step commit time."""
    lines = []
    for bs, n in ((15, 16), (24, 16), (36, 16), (1, 32)):
        verify_us, commit_us, mean_accept = bench_a(bs, n)
        lines.append(f"[bench] A bs={bs:2d} N={n}: verify {verify_us:6.1f} us/layer (conv+prep+state); "
                     f"commit {commit_us:7.1f} us/step (replay + conv, 48 layers, mean accept {mean_accept:.1f})")
    try:
        tb = load_b()
    except pytest.skip.Exception:
        tb = None
    if tb is not None:
        for bs in (15, 24, 36):
            b_us, conv_us, commit_us = bench_b(tb, bs, 16)
            lines.append(f"[bench] B bs={bs:2d} N=16: verify {b_us:6.1f} us/layer + tree conv {conv_us:5.1f} "
                         f"us/layer = {b_us + conv_us:6.1f}; commit {commit_us:6.1f} us/step (mark + conv)")
    print("\n" + "\n".join(lines))
