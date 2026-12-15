# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tree verification building blocks (SGLANG_PEAR_TREE): tree construction, accept, the KV
path commit and the keyed sampler, each against a plain-Python or torch reference.

The Triton tests need a CUDA GPU; the reference and helper tests run on CPU."""
from __future__ import annotations

import heapq
import importlib.util
import math
import random

import pytest

torch = pytest.importorskip("torch")
if importlib.util.find_spec("decoupled_engine") is None:
    pytest.skip("needs decoupled-engine", allow_module_level=True)

from decoupled_engine.srt.speculative import pear_keyed_sampler as pks  # noqa: E402
from decoupled_engine.srt.speculative import pear_tree as ptree  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


# ------------------------------------------------------------------ references
def ref_build_tree(scores, cands, anchor, n_nodes, inv_temp, calib_scores=None):
    """Best-first tree of one request: node 0 = anchor; a node's score is the sum of its
    edges' log-softmax (or the given calibrated edge scores); ties go to the lowest pool
    entry (parent * K + candidate)."""
    S, K = len(cands), len(cands[0])

    def edges(slot, row):
        if calib_scores is not None:
            return calib_scores[slot][row]
        x = [v * inv_temp for v in scores[slot][row]]
        m = max(x)
        lse = m + math.log(sum(math.exp(v - m) for v in x))
        return [v - lse for v in x]

    tokens, parents, depth, score = [anchor], [-1], [0], [0.0]
    heap = [(-s, 0 * K + c, 0, c, 1) for c, s in enumerate(edges(0, 0))]
    heapq.heapify(heap)
    while len(tokens) < n_nodes:
        neg, entry, parent, c, d = heapq.heappop(heap)
        node = len(tokens)
        tokens.append(cands[d - 1][c])
        parents.append(parent)
        depth.append(d)
        score.append(-neg)
        if d < S:
            for cc, s in enumerate(edges(d, c)):
                heapq.heappush(heap, (neg - s, node * K + cc, node, cc, d + 1))
    return tokens, parents, depth, score


def ref_accept(tokens, parents, pred):
    """Longest accepted root path (lowest node index among the deepest)."""
    n = len(tokens)
    acc = [False] * n
    acc[0] = True
    dep = [0] * n
    for i in range(1, n):
        p = parents[i]
        dep[i] = dep[p] + 1
        acc[i] = acc[p] and tokens[i] >= 0 and tokens[i] == pred[p]
    best = max(range(n), key=lambda i: (acc[i], dep[i] if acc[i] else -1, -i))
    path = []
    cur = best
    while cur >= 0:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    a = len(path) - 1
    out = [tokens[path[d + 1]] for d in range(a)] + [pred[best]]
    return a, best, path, out


def random_lattice(rng, bs, S, K, vocab=1000):
    cands = [[rng.sample(range(vocab), K) for _ in range(S)] for _ in range(bs)]
    scores = [
        [[[rng.gauss(0, 2.0) for _ in range(K)] for _ in range(K)] for _ in range(S)]
        for _ in range(bs)
    ]
    return cands, scores


# ------------------------------------------------------------------ CPU tests
def test_keyed_race_reference_is_exponential_race():
    """The torch reference picks argmin E / p with E ~ Exp(1): its draws follow p."""
    probs = torch.tensor([[[0.5, 0.3, 0.2, 0.0]]], dtype=torch.float64)
    counts = torch.zeros(4)
    seeds = torch.arange(20000, dtype=torch.int64)
    for s in range(0, 20000, 4000):
        draws = pks.keyed_sample_torch(
            probs.expand(4000, 1, 4), seeds[s : s + 4000], torch.zeros((4000, 1))
        )
        counts += torch.bincount(draws.view(-1), minlength=4).double()
    freq = counts / counts.sum()
    assert counts[3] == 0
    assert torch.allclose(freq[:3], torch.tensor([0.5, 0.3, 0.2], dtype=freq.dtype), atol=0.015)


def test_keyed_noise_is_a_function_of_seed_and_position():
    """Same (seed, position): the same draw; across 2000 seeds the draws spread out."""
    probs = torch.full((2000, 2, 64), 1.0 / 64, dtype=torch.float64)
    seeds = torch.arange(2000, dtype=torch.int64)
    pos = torch.tensor([[10, 11]]).expand(2000, 2)
    a = pks.keyed_sample_torch(probs, seeds, pos)
    b = pks.keyed_sample_torch(probs, seeds, pos)
    assert torch.equal(a, b)
    assert len(set(a[:, 0].tolist())) > 50
    assert (a[:, 0] != a[:, 1]).float().mean() > 0.9  # positions draw independently


def test_request_seed_is_rank_independent():
    class P:
        sampling_seed = None

    class R:
        def __init__(self, rid):
            self.rid = rid
            self.sampling_params = P()

    s1, s2 = pks.request_seed(R("abc")), pks.request_seed(R("abc"))
    assert s1 == s2 and 0 <= s1 < (1 << 63)
    assert pks.request_seed(R("abd")) != s1


def test_path_rows_repeat_the_leaf_past_it():
    path = torch.tensor([[0, 2, 5, -1, -1], [0, -1, -1, -1, -1]])
    assert ptree.path_rows(path).tolist() == [[0, 2, 5, 5, 5], [0, 0, 0, 0, 0]]


def test_tree_mask_rows_pads_with_identity():
    m = torch.tensor([[[1, 0], [1, 1]]], dtype=torch.bool)
    rows = ptree.tree_mask_rows(m, 2)
    assert rows.tolist() == [[True, False], [True, True], [True, False], [False, True]]


# ------------------------------------------------------------------ GPU tests
@cuda
@pytest.mark.parametrize("n_nodes,S", [(16, 15), (32, 15), (8, 7)])
def test_build_tree_matches_best_first_reference(n_nodes, S):
    rng = random.Random(n_nodes * 100 + S)
    bs, K = 5, 16
    cands, scores = random_lattice(rng, bs, S, K)
    anchor = [rng.randrange(1000) for _ in range(bs)]
    dev = "cuda"
    out = ptree.alloc_tree_buffers(bs, n_nodes, dev)
    inv = torch.full((S,), 1.0, dtype=torch.float32, device=dev)
    ptree.build_tree(
        torch.tensor(scores, dtype=torch.float32, device=dev),
        torch.tensor(cands, dtype=torch.int64, device=dev),
        torch.tensor(anchor, dtype=torch.int64, device=dev),
        n_nodes=n_nodes,
        inv_temps=inv,
        calib=False,
        out=out,
    )
    for b in range(bs):
        tok, par, dep, sc = ref_build_tree(scores[b], cands[b], anchor[b], n_nodes, 1.0)
        assert out["tokens"][b].tolist() == tok
        assert out["parents"][b].tolist() == par
        assert out["depth"][b].tolist() == dep
        assert torch.allclose(out["score"][b].cpu(), torch.tensor(sc, dtype=torch.float32), atol=1e-4)
        # links and the ancestor-or-self mask
        for i in range(n_nodes):
            kids = [j for j in range(1, n_nodes) if par[j] == i]
            assert out["next_token"][b, i].item() == (kids[0] if kids else -1)
            sibs = [j for j in range(i + 1, n_nodes) if par[i] >= 0 and par[j] == par[i]]
            assert out["next_sibling"][b, i].item() == (sibs[0] if sibs else -1)
            anc, cur = set(), i
            while cur >= 0:
                anc.add(cur)
                cur = par[cur]
            assert [bool(x) for x in out["mask"][b, i].tolist()] == [j in anc for j in range(n_nodes)]


@cuda
def test_calibrated_build_uses_the_table():
    tab = ptree.calib_module()
    rng = random.Random(3)
    bs, S, K, N = 3, 15, 16, 16
    cands, scores = random_lattice(rng, bs, S, K)
    dev = "cuda"
    st = torch.tensor(scores, dtype=torch.float32, device=dev)
    inv = torch.full((S,), 1.0, dtype=torch.float32, device=dev)
    cal = ptree.calibrate(st, inv).cpu()
    edges = list(tab.BIN_EDGES)
    for b in range(bs):
        for s in range(S):
            for r in range(K):
                row = scores[b][s][r]
                m = max(row)
                e = [math.exp(v - m) for v in row]
                p = [v / sum(e) for v in e]
                for c in range(K):
                    rank = sum(1 for j in range(K) if p[j] > p[c] or (p[j] == p[c] and j < c))
                    pb = sum(1 for x in edges if p[c] >= x)
                    lq = tab.LOG_Q[(min(s, tab.N_SLOT - 1) * tab.N_RANK + ptree.rank_bucket(rank)) * tab.N_BIN + pb]
                    want = (1 - tab.BLEND) * math.log(max(p[c], 1e-12)) + tab.BLEND * lq
                    assert abs(cal[b, s, r, c].item() - want) < 2e-4
    out = ptree.alloc_tree_buffers(bs, N, dev)
    ptree.build_tree(st, torch.tensor(cands, device=dev), torch.zeros(bs, dtype=torch.int64, device=dev),
                     n_nodes=N, inv_temps=inv, calib=True, out=out)
    for b in range(bs):
        tok, par, dep, _ = ref_build_tree(scores[b], cands[b], 0, N, 1.0, calib_scores=cal[b].tolist())
        assert out["parents"][b].tolist() == par and out["tokens"][b].tolist() == tok


@cuda
@pytest.mark.parametrize("n_nodes", [8, 16, 32])
def test_tree_accept_matches_reference(n_nodes):
    rng = random.Random(n_nodes)
    bs, S, K = 7, 15, 4
    dev = "cuda"
    cands, scores = random_lattice(rng, bs, S, K, vocab=6)
    out = ptree.alloc_tree_buffers(bs, n_nodes, dev)
    ptree.build_tree(torch.tensor(scores, dtype=torch.float32, device=dev), torch.tensor(cands, device=dev),
                     torch.zeros(bs, dtype=torch.int64, device=dev), n_nodes=n_nodes,
                     inv_temps=torch.ones(S, dtype=torch.float32, device=dev), calib=False, out=out)
    tokens = out["tokens"].clone()
    tokens[0, n_nodes - 1] = -1  # a pruned node is never accepted
    for trial in range(20):
        pred = torch.tensor([[rng.randrange(6) for _ in range(n_nodes)] for _ in range(bs)], device=dev)
        prefix = torch.tensor([rng.randrange(1000) for _ in range(bs)], device=dev)
        acc = ptree.alloc_accept_buffers(bs, n_nodes, dev)
        ptree.tree_accept(tokens=tokens, parents=out["parents"], pred=pred, prefix_lens=prefix, out=acc)
        for b in range(bs):
            a, leaf, path, toks = ref_accept(tokens[b].tolist(), out["parents"][b].tolist(), pred[b].tolist())
            assert acc["accept_len"][b].item() == a
            assert acc["commit_lens"][b].item() == a + 1
            assert acc["leaf"][b].item() == leaf
            assert acc["path"][b, : a + 1].tolist() == path
            assert all(x == -1 for x in acc["path"][b, a + 1 :].tolist())
            assert acc["out_tokens"][b, : a + 1].tolist() == toks
            assert acc["bonus"][b].item() == toks[-1]
            assert acc["new_seq_lens"][b].item() == prefix[b].item() + a + 1


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.uint8])
def test_path_kv_commit_moves_accepted_rows_only(dtype):
    dev = "cuda"
    L, slots, heads, dim, N, bs = 3, 400, 1, 256, 16, 4

    def make_buffer():
        if dtype == torch.uint8:
            return torch.randint(256, (slots, heads, dim), device=dev, dtype=dtype)
        return torch.randn(slots, heads, dim, device=dev, dtype=dtype)

    class Pool:
        k_buffer = [make_buffer() for _ in range(L)]
        v_buffer = [make_buffer() for _ in range(L)]

    pool = Pool()
    before_k = [t.clone() for t in pool.k_buffer]
    before_v = [t.clone() for t in pool.v_buffer]
    write_ids = torch.randperm(slots, device=dev)[: bs * N].view(bs, N)
    path = torch.full((bs, N), -1, dtype=torch.int64, device=dev)
    path_rows = [[0, 3, 4, 9], [0, 1, 2], [0], [0, 2, 3, 5, 6, 7, 8, 10, 15]]
    for b, p in enumerate(path_rows):
        path[b, : len(p)] = torch.tensor(p)
    alen = torch.tensor([len(p) - 1 for p in path_rows], dtype=torch.int32, device=dev)
    ptree.PathKVCommitter(pool).commit(write_ids, path, alen)
    for layer in range(L):
        want_k, want_v = before_k[layer].clone(), before_v[layer].clone()
        for b, p in enumerate(path_rows):
            for d, node in enumerate(p):
                want_k[write_ids[b, d]] = before_k[layer][write_ids[b, node]]
                want_v[write_ids[b, d]] = before_v[layer][write_ids[b, node]]
        assert torch.equal(pool.k_buffer[layer], want_k)
        assert torch.equal(pool.v_buffer[layer], want_v)


@cuda
def test_keyed_triton_equals_torch_reference():
    torch.manual_seed(0)
    dev = "cuda"
    bs, n, v = 3, 16, 248320
    logits = torch.randn(bs * n, v, device=dev) * 3
    probs = torch.softmax(logits, -1).view(bs, n, v)
    probs[:, :, ::7] = 0.0  # zeros never win
    probs[1, 3] = 0.0
    probs[1, 3, 12345] = 1.0
    seeds = torch.tensor([5, 1 << 40, 123456789], dtype=torch.int64, device=dev)
    pos = torch.randint(0, 200000, (bs, n), device=dev)
    got = pks.keyed_sample_triton(probs, seeds, pos)
    want = pks.keyed_sample_torch(probs.cpu().double(), seeds.cpu(), pos.cpu())
    assert torch.equal(got.cpu(), want)
    assert got[1, 3].item() == 12345
    assert torch.all(got.cpu() % 7 != 0)


# ------------------------------------------------------------------ verify budget
def test_budget_table_lookup_and_clamp():
    from decoupled_engine.srt.speculative import pear_verify_budget as vb

    table = tuple(vb.parse_table("8:x16;16:192;24:192;48:384"))
    assert vb.rows_for(4, 16, table) == 64
    assert vb.rows_for(8, 16, table) == 128
    assert vb.rows_for(12, 16, table) == 192
    assert vb.rows_for(20, 16, table) == 192
    assert vb.rows_for(36, 16, table) == 384
    assert vb.rows_for(60, 16, table) == 384
    assert vb.rows_for(9, 8, table) == 72  # clamped to bs * N
    assert vb.rows_for(400, 16, table) == 400  # at least one row per request
    assert vb.rows_for(5, 16, None) == 80 or vb.budget_table() is not None


def test_budget_keeps_roots_and_best_nodes_as_prefixes():
    from decoupled_engine.srt.speculative import pear_verify_budget as vb

    scores = torch.tensor([
        [0.0, -0.1, -0.2, -3.0, -4.0],
        [0.0, -0.05, -0.5, -0.6, -0.7],
        [0.0, -5.0, -6.0, -7.0, -8.0],
    ])
    counts = vb.select_counts(scores, rows=3 + 4)
    # best four non-root scores: -0.05, -0.1, -0.2, -0.5
    assert counts.tolist() == [3, 3, 1]
    assert vb.select_counts(scores, rows=3).tolist() == [1, 1, 1]
    assert vb.select_counts(scores, rows=15).tolist() == [5, 5, 5]
    tokens = torch.arange(15).view(3, 5)
    masked = vb.mask_pruned(tokens, counts)
    assert masked.tolist() == [[0, 1, 2, -1, -1], [5, 6, 7, -1, -1], [10, -1, -1, -1, -1]]


@cuda
def test_packed_layout_maps_rows_both_ways():
    from decoupled_engine.srt.speculative import pear_verify_budget as vb

    counts = torch.tensor([3, 1, 4], dtype=torch.int32, device="cuda")
    qo, p2d, d2p = vb.packed_layout(counts, rows=8, n_nodes=4)
    assert qo.tolist() == [0, 3, 4, 8]
    assert p2d.tolist() == [0, 1, 2, 4, 8, 9, 10, 11]
    assert d2p.tolist() == [0, 1, 2, -1, 3, -1, -1, -1, 4, 5, 6, 7]


def test_a_packed_verify_graph_writes_its_logits_into_the_shared_buffer():
    import types

    from decoupled_engine.srt.environ import envs
    from decoupled_engine.srt.layers.logits_processor import LogitsProcessor
    from decoupled_engine.srt.speculative import pear_verify_budget as vb

    shared = torch.zeros((16, 10), dtype=torch.bfloat16)  # the verify graphs' shared logits
    forward_batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_target_verify=lambda: True),
        batch_size=2,
        input_ids=torch.arange(8),
        positions=torch.arange(8),
        out_cache_loc=torch.arange(8),
        mrope_positions=None,
        next_token_logits_buffer=shared[:8],  # bs * N dense rows
        spec_info=types.SimpleNamespace(),
    )
    runner = types.SimpleNamespace(model_runner=types.SimpleNamespace(is_draft_worker=False))
    with envs.SGLANG_PEAR_VERIFY_BUDGET.override("8:x2"):
        vb.budget_table.cache_clear()
        try:
            packer = vb.TreePacker(4, "cpu")
            # The capture layout of bs 2 with 4 of its 8 rows (built on the GPU in serving).
            packer.p2d[2], packer.qo[2] = torch.tensor([0, 1, 4, 5]), torch.tensor([0, 2, 4])
            for _ in range(2):  # warmup, then capture
                packer.head_hook(runner, forward_batch)
        finally:
            vb.budget_table.cache_clear()
    assert forward_batch.input_ids.tolist() == [0, 1, 4, 5]
    lp = LogitsProcessor.__new__(LogitsProcessor)
    lp.__dict__.update(vocab_size=10, _pear_direct_logits=False, final_logit_softcapping=None)
    logits = torch.randn(4, 10).to(torch.bfloat16)  # the packed rows' gathered logits
    out = lp._copy_logits_to_buffer(
        logits,
        types.SimpleNamespace(
            next_token_logits_buffer=forward_batch.next_token_logits_buffer,
            forward_mode=forward_batch.forward_mode,
        ),
    )
    assert out.data_ptr() == shared.data_ptr() and out.dtype == torch.bfloat16
    assert torch.equal(out, logits)


# ------------------------------------------------------------------ kernel B slot owners
def test_slot_owners_report_changed_owners_only():
    from decoupled_engine.srt.speculative.pear_tree_backend import SlotOwners

    owners = SlotOwners(8, "cpu")
    reqs = [types_ns(rid="a"), types_ns(rid="b")]
    slots = torch.tensor([3, 5])
    assert owners.claim(slots, reqs, extended=True).tolist() == [True, True]
    assert owners.claim(slots, reqs, extended=False).tolist() == [False, False]
    # request b moved to slot 6 (a reload), request c took slot 3 (an import)
    reqs2 = [types_ns(rid="c"), types_ns(rid="b")]
    assert owners.claim(torch.tensor([3, 6]), reqs2, extended=False).tolist() == [True, True]
    assert owners.claim(torch.tensor([3, 6]), reqs2, extended=False).tolist() == [False, False]
    # padding rows never report
    assert owners.claim(torch.tensor([-1, 6]), reqs2, extended=True).tolist() == [False, True]


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)


# ------------------------------------------------------------------ lattice replay and fit
def test_replay_counts_confirmed_drafts_and_fit_writes_a_table(tmp_path):
    import json

    from decoupled_engine.srt.speculative import pear_tree_replay as rp

    K = 2
    lattice = {
        "id": "r1", "pos": 2, "anchor": 11, "seq": 9, "plen": 8,
        "cands": [[20, 21], [30, 31], [40, 41]],
        "logp": [[0.0, 0.0]] * 3,
        "pair": [[2.0, 0.0], [[3.0, 0.0], [0.0, 3.0]], [[0.0, 3.0], [3.0, 0.0]]],
    }
    out = {"rid": "r1", "output_ids": [10, 11, 21, 31, 40, 99]}
    lp, op = tmp_path / "l.jsonl", tmp_path / "o.jsonl"
    lp.write_text(json.dumps(lattice) + "\n")
    op.write_text(json.dumps(out) + "\n")
    res, n = rp.replay([str(lp)], rp.load_outputs([str(op)]), [2, 4, 7])
    assert n == 1
    # best-first: 20 (slot 0) first, then 21; the target says 21, 31, 40
    assert res[(2, None)] == 1.0  # tree {root, 20}: nothing confirmed
    assert res[(7, None)] >= 3.0
    table = tmp_path / "t.py"
    rc = rp.main(["fit", "--lattices", str(lp), "--outputs", str(op), "--table-out", str(table), "--nodes", "4"])
    assert rc == 0 and "LOG_Q = (" in table.read_text()
    assert K == 2


@cuda
def test_build_tree_caps_depth_at_each_requests_drafted_slots():
    rng = random.Random(11)
    bs, S, K, N = 4, 15, 16, 16
    cands, scores = random_lattice(rng, bs, S, K)
    dev = "cuda"
    caps = [15, 11, 7, 3]
    out = ptree.alloc_tree_buffers(bs, N, dev)
    ptree.build_tree(
        torch.tensor(scores, dtype=torch.float32, device=dev),
        torch.tensor(cands, dtype=torch.int64, device=dev),
        torch.zeros(bs, dtype=torch.int64, device=dev),
        n_nodes=N, inv_temps=torch.ones(S, dtype=torch.float32, device=dev), calib=False, out=out,
        slots=torch.tensor(caps, dtype=torch.int32, device=dev),
    )
    for b in range(bs):
        capped = [row for row in cands[b][: caps[b]]]
        tok, par, dep, _ = ref_build_tree(scores[b][: caps[b]], capped, 0, N, 1.0)
        assert out["parents"][b].tolist() == par and out["depth"][b].tolist() == dep
        assert max(dep) <= caps[b]


# ------------------------------------------------------------------ bf16 verify logits
@cuda
@pytest.mark.parametrize("temperature,top_p", [(1.0, 1.0), (0.7, 1.0), (1.0, 0.95), (0.7, 0.8)])
def test_target_probs_of_bf16_logits_equal_their_fp32_widening(temperature, top_p):
    """SGLANG_PEAR_VERIFY_LOGITS_BF16: the bf16 lm_head output, kept as is, gives the same
    target probabilities as its fp32 widening (what the verify writes without the switch)."""
    import types

    torch.manual_seed(5)
    bs, n, v = 3, 16, 248320
    logits = (torch.randn(bs * n, v, device="cuda") * 4).to(torch.bfloat16)
    info = types.SimpleNamespace(
        temperatures=torch.full((bs, 1), temperature, device="cuda"),
        top_ps=torch.full((bs,), top_p, device="cuda"),
        top_ks=torch.full((bs,), 1 << 30, dtype=torch.int32, device="cuda"),
        need_top_p_sampling=top_p < 1.0,
        need_top_k_sampling=False,
    )
    got = pks.target_probs(logits, info, bs=bs, n_nodes=n)
    want = pks.target_probs(logits.float(), info, bs=bs, n_nodes=n)
    assert got.dtype == torch.float32
    assert torch.equal(got, want)


# ------------------------------------------------------------------ batch-wide budget replay
def test_budget_replay_keeps_roots_and_matches_uniform_at_full_trees(tmp_path):
    import json

    from decoupled_engine.srt.speculative import pear_tree_replay as rp

    rng = random.Random(4)
    recs, outs = [], []
    for r in range(8):
        ids = [rng.randrange(40) for _ in range(12)]
        cands = [[ids[2 + s]] + [100 + rng.randrange(50) for _ in range(2)] for s in range(3)]
        pair = [[rng.gauss(0, 1) for _ in range(3)]] + [
            [[rng.gauss(0, 1) for _ in range(3)] for _ in range(3)] for _ in range(2)]
        recs.append({"id": f"r{r}", "pos": 2, "anchor": ids[1], "cands": cands, "pair": pair})
        outs.append({"rid": f"r{r}", "output_ids": ids})
    lp, op = tmp_path / "l.jsonl", tmp_path / "o.jsonl"
    lp.write_text("".join(json.dumps(x) + "\n" for x in recs))
    op.write_text("".join(json.dumps(x) + "\n" for x in outs))
    res, n = rp.budget([str(lp)], rp.load_outputs([str(op)]), [4], [1, 2, 7], 7)
    assert n == 8 and res["4:1"]["batches"] == 2
    assert res["4:1"]["budget"] == res["4:1"]["uniform"] == 1.0  # roots only
    assert res["4:7"]["budget"] == res["4:7"]["uniform"]  # every node kept
    assert res["4:2"]["budget"] >= 1.0


@cuda
@pytest.mark.parametrize("top_p", [1.0, 0.95])
def test_chunked_keyed_sampling_draws_the_same_tokens_with_less_memory(top_p):
    """48 requests x 16 nodes, bf16 logits: drawing 128 rows at a time gives the draws of one
    pass over all 768 rows, and the fp32 temporaries shrink with the chunk."""
    import types

    torch.manual_seed(7)
    bs, n, v = 48, 16, 248320
    logits = (torch.randn(bs * n, v, device="cuda") * 4).to(torch.bfloat16)
    info = types.SimpleNamespace(
        temperatures=torch.ones((bs, 1), device="cuda"),
        top_ps=torch.full((bs,), top_p, device="cuda"),
        top_ks=torch.full((bs,), 1 << 30, dtype=torch.int32, device="cuda"),
        need_top_p_sampling=top_p < 1.0,
        need_top_k_sampling=False,
    )
    seeds = torch.randint(0, 1 << 62, (bs,), device="cuda")
    pos = torch.randint(0, 100000, (bs, n), device="cuda")
    draws, peaks = {}, {}
    for chunk in (bs * n, pks.SAMPLE_CHUNK_ROWS):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        draws[chunk] = pks.sample_nodes(
            logits, info, bs=bs, n_nodes=n, seeds=seeds, positions=pos, chunk_rows=chunk
        )
        torch.cuda.synchronize()
        peaks[chunk] = torch.cuda.max_memory_allocated() - base
    print(f"\n[memory] top_p {top_p}: sampling peak above the logits, all 768 rows at once "
          f"{peaks[bs * n] / 2**20:.0f} MiB, {pks.SAMPLE_CHUNK_ROWS} rows at a time "
          f"{peaks[pks.SAMPLE_CHUNK_ROWS] / 2**20:.0f} MiB")
    assert torch.equal(draws[bs * n], draws[pks.SAMPLE_CHUNK_ROWS])
    assert peaks[pks.SAMPLE_CHUNK_ROWS] * 4 < peaks[bs * n]


def _check_tp_sampled_rows(rank, rendezvous):
    from types import SimpleNamespace

    import torch.distributed as dist

    from decoupled_engine.srt.speculative import dflash_utils

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        group = SimpleNamespace(
            rank_in_group=rank,
            world_size=4,
            device_group=dist.group.WORLD,
            all_gather_into_tensor=dist.all_gather_into_tensor,
            all_to_all_single=dist.all_to_all_single,
        )
        # This CPU test uses the engine's torch nucleus implementation even on
        # machines whose default top-p kernel requires a CUDA tensor.
        dflash_utils.top_p_renorm_prob = None
        seeds = torch.tensor([19, 8192, 55, 967, 1234, 112, 718])
        generator = torch.Generator().manual_seed(52)
        for rows in (5, 64, 127, 128, 129, 193):
            # Packed tree rows need not be adjacent for the same request.
            request_rows = torch.randint(len(seeds), (rows,), generator=generator)
            positions = torch.randint(262144, (rows,), generator=generator)
            logits = torch.randn(rows, 260, generator=generator).to(torch.bfloat16)
            shard = logits.chunk(4, dim=-1)[rank].contiguous()
            for mixed_k in (False, True):
                info = SimpleNamespace(
                    temperatures=torch.linspace(0.5, 1.2, len(seeds)).view(-1, 1),
                    top_ps=torch.linspace(0.7, 0.95, len(seeds)),
                    top_ks=torch.tensor([1, 2, 8, 4, 1, 3, 8]) if mixed_k else torch.full((7,), 260),
                    need_top_k_sampling=mixed_k,
                    need_top_p_sampling=True,
                )
                kwargs = dict(
                    req_of_row=request_rows, positions=positions, seeds=seeds,
                    draft_input=SimpleNamespace(max_top_k=8 if mixed_k else None),
                )
                replicated = pks.sample_rows(logits, info, **kwargs)
                partitioned = pks.sample_rows(logits, info, tp_group=group, **kwargs)
                assert torch.equal(replicated, partitioned), (rank, rows, mixed_k)
                exchanged = pks.sample_rows(
                    shard, info, tp_group=group, vocab_sharded=True, **kwargs
                )
                assert torch.equal(replicated, exchanged), (rank, rows, mixed_k)
        _check_live_verify_predictions(group)
    finally:
        dist.destroy_process_group()


def _check_live_verify_predictions(group):
    from types import MethodType, SimpleNamespace

    import torch.distributed as dist

    from decoupled_engine.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    bs, nodes, vocab, rows = 4, 8, 260, 25
    generator = torch.Generator().manual_seed(187)
    logits = torch.randn(rows, vocab, generator=generator).to(torch.bfloat16)
    shard = logits.chunk(group.world_size, dim=-1)[group.rank_in_group].contiguous()
    prefix_lens = torch.tensor([995, 64783, 18742, 10761])
    depths = torch.randint(nodes, (bs, nodes), generator=generator)
    seeds = torch.tensor([5551, 65, 123, 6697])
    pack = SimpleNamespace(bs_graph=bs + 1, rows=rows + 1,
                           p2d=torch.randperm(bs * nodes, generator=generator)[:rows])
    info = SimpleNamespace(is_all_greedy=False, temperatures=torch.ones(bs, 1),
                           top_ps=torch.full((bs,), 0.95), top_ks=torch.full((bs,), vocab),
                           need_top_p_sampling=True, need_top_k_sampling=False)
    batch = SimpleNamespace(sampling_info=info, reqs=[], req_pool_indices=torch.arange(bs))

    def restore(local):
        pieces = [torch.empty_like(local) for _ in range(group.world_size)]
        dist.all_gather(pieces, local)
        return torch.cat(pieces, dim=-1)

    worker = SimpleNamespace(
        block_size=nodes, _tp_sample_group=group, _tp_sample_logged=True,
        _tp_sample_vocab_logged=True, _tp_sample_checks_left=2,
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: dist.broadcast(tensor, src=0)),
        _keyed_seeds=SimpleNamespace(gather=lambda reqs, indices: seeds),
        _target_logits_processor=SimpleNamespace(gather_pear_verify_logits=restore),
    )
    worker._tree_predictions = MethodType(DFlashWorkerV2._tree_predictions, worker)
    pred = worker._tree_predictions(
        batch=batch, logits=shard, target_predict=None, prefix_lens=prefix_lens,
        depth=depths, draft_input=None, bs=bs, pack=pack, sample_group=group, vocab_sharded=True,
    )
    run_check = DFlashWorkerV2._check_vocab_sharded_predictions
    run_check(worker, pred, shard, batch, prefix_lens, depths, None, bs, pack)
    assert worker._tp_sample_checks_left == 1
    if group.rank_in_group == 2:
        pred.view(-1)[pack.p2d[0]] = -2
    with pytest.raises(RuntimeError, match="1 token IDs across 4 TP ranks"):
        run_check(worker, pred, shard, batch, prefix_lens, depths, None, bs, pack)


def test_tp_keyed_sampling_preserves_full_and_packed_rows(tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("needs Gloo")
    torch.multiprocessing.spawn(
        _check_tp_sampled_rows, args=((tmp_path / "tp-sampler").as_uri(),), nprocs=4
    )


def test_verify_vocab_shard_stages_into_the_existing_graph_buffer(monkeypatch):
    from types import SimpleNamespace

    from decoupled_engine.srt.layers import logits_processor as lp

    monkeypatch.setattr(lp, "get_parallel", lambda: SimpleNamespace(tp_size=4))
    processor = SimpleNamespace(
        pear_verify_vocab_min_rows=4,
        vocab_size=48,
        final_logit_softcapping=None,
        do_tensor_parallel_all_gather_dp_attn=False,
        use_attn_tp_group=False,
    )
    head = SimpleNamespace(tp_size=4)
    logits = torch.arange(72, dtype=torch.bfloat16).reshape(6, 12)
    buffer = torch.full((6, 48), float("-inf"), dtype=torch.bfloat16)
    stage = lp.LogitsProcessor._stage_pear_verify_vocab_shard
    shard = stage(processor, logits, head, buffer)
    assert shard.data_ptr() == buffer.data_ptr()
    assert torch.equal(shard, logits)
    assert torch.isneginf(buffer.view(-1)[logits.numel():]).all()
    assert torch.equal(shard[:5], logits[:5])  # graph replay trims row padding
    assert stage(processor, logits[:3], head, buffer[:3]) is None
    assert stage(processor, logits, head, buffer.float()) is None
    assert stage(processor, logits, head, None) is None
    assert stage(processor, logits, SimpleNamespace(tp_size=1), buffer) is None
    processor.final_logit_softcapping = 4
    assert stage(processor, logits, head, buffer) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("valid_rows", [0, 1, 7, 14])
def test_tempered_owner_rows_preserve_vocabulary_order_and_division(valid_rows):
    from decoupled_engine.kernels.ops.sampling.pear_vocab_rows import scaled_owner_rows

    world_size, owned_rows, shard_width = 4, 14, 137
    generator = torch.Generator(device="cuda").manual_seed(4723)
    received = torch.randn(
        (world_size * owned_rows, shard_width), dtype=torch.bfloat16,
        device="cuda", generator=generator,
    )
    temperatures = torch.linspace(0.61, 1.6, owned_rows, device="cuda")[:valid_rows]
    dense = received.view(world_size, owned_rows, shard_width).transpose(0, 1).reshape(owned_rows, -1)
    expected = dense[:valid_rows].float() / temperatures[:, None]
    actual = scaled_owner_rows(received, temperatures, owned_rows, valid_rows, world_size)
    assert torch.equal(actual, expected)


def test_verify_vocab_fallback_for_requests_that_consume_full_logits():
    from types import SimpleNamespace

    from decoupled_engine.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    group = object()
    worker = SimpleNamespace(
        _tp_sample_group=group,
        _tp_sample_min_rows=64,
        model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=260)),
    )
    info = SimpleNamespace(is_all_greedy=False, need_top_k_sampling=False)
    batch = SimpleNamespace(sampling_info=info, return_logprob=False, has_grammar=False)
    logits = torch.zeros(64, 65)
    choose = DFlashWorkerV2._tree_sample_group
    assert choose(worker, batch, 64, logits, None, True) is group
    assert choose(worker, batch, 63, logits, None, True) is None
    assert choose(worker, batch, 64, logits, None, False) is None
    for owner, attr, value in (
        (info, "is_all_greedy", True),
        (batch, "return_logprob", True),
        (batch, "has_grammar", True),
        (info, "sampling_mask_batch_indices", [0]),
        (info, "need_top_k_sampling", True),
    ):
        old = getattr(owner, attr, None)
        setattr(owner, attr, value)
        assert choose(worker, batch, 64, logits, None, True) is None
        setattr(owner, attr, old)


@pytest.mark.parametrize(
    "tree,gdn,skips",
    [("ddtree", "a", True), (" DDTree ", "B ", True), ("ddtree", "snapshot", False), ("ddtree", "", False),
     ("", "a", False), ("off", "b", False)],
)
def test_pool_skips_the_per_node_gdn_states_only_for_kernels_a_and_b(monkeypatch, tree, gdn, skips):
    """One decision for MambaPool (no allocation) and the pool sizing (no reservation), parsed as
    the tree verify parses its switches."""
    monkeypatch.setenv("SGLANG_PEAR_TREE", tree)
    monkeypatch.setenv("SGLANG_PEAR_TREE_GDN", gdn)
    ptree.tree_config.cache_clear()
    try:
        assert ptree.skips_gdn_intermediate() is skips
    finally:
        ptree.tree_config.cache_clear()


@cuda
@pytest.mark.parametrize(("live_bs", "graph_bs", "nodes"), [(1, 1, 1), (3, 4, 7), (16, 16, 16), (12, 16, 16), (7, 8, 32), (2, 2, 64)])
def test_packed_expand_metadata(live_bs, graph_bs, nodes):
    """The fused FA3 suffix table and both length arrays match the eager backend."""
    from types import SimpleNamespace
    from decoupled_engine.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    rng = torch.Generator().manual_seed(407)
    p2d = torch.randperm(graph_bs * nodes, generator=rng, dtype=torch.int64)
    p2d = torch.cat((p2d, torch.tensor([-1, -1]))).cuda()
    rows = p2d.numel()
    seq_lens = torch.randint(32, 150, (graph_bs,), generator=rng, dtype=torch.int32).cuda()
    reqs = torch.randperm(graph_bs + 5, generator=rng)[:graph_bs].cuda()
    req_to_token = torch.randint(0, 700000, (graph_bs + 5, 512), generator=rng, dtype=torch.int32).cuda()[:, ::2]

    def buffers():
        return SimpleNamespace(
            page_table=torch.full((rows + 1, nodes * 2), -5, dtype=torch.int32, device="cuda")[:, ::2],
            cache_seqlens_int32=torch.full((rows + 1,), -7, dtype=torch.int32, device="cuda"),
            cu_seqlens_k=torch.full((rows + 2,), -9, dtype=torch.int32, device="cuda"),
        )

    reference, actual = buffers(), buffers()
    pack = SimpleNamespace(rows=rows, p2d=p2d)
    backend = SimpleNamespace(speculative_num_draft_tokens=nodes, req_to_token=req_to_token)
    for _ in range(3):
        tree_mask = (torch.rand((live_bs, nodes, nodes * 2), generator=rng) > 0.5).cuda()[:, :, ::2]
        for enabled, dst in ((False, reference), (True, actual)):
            backend._fused_expand_metadata = enabled
            FlashAttentionBackend._tree_packed_expand_metadata(
                backend, dst, pack, tree_mask, seq_lens, reqs
            )
        for key in vars(reference):
            assert torch.equal(getattr(reference, key), getattr(actual, key)), key
        p2d.copy_(p2d.roll(1))
        reqs.copy_(reqs.roll(1))
        seq_lens.add_(1)
