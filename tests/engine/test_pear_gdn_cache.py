# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""PEAR GDN cache rules (SGLANG_PEAR_GDN_CACHE=1) on the unified radix tree.

Each test drives a Full + Mamba tree through insert, match, lock and evict
sequences and checks which GDN (Mamba) states and which KV stay cached:
checkpoints every 16 tokens here (the interval is a setting), a tail state per
text, states evicted only with their KV, tail segments evicted back to the
previous state, and old tails freed when a text grows.
"""
from array import array
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from decoupled_engine.srt.mem_cache.unified_cache import pear_gdn_policy  # noqa: E402
from decoupled_engine.srt.mem_cache.unified_cache.components.base import (  # noqa: E402
    ComponentType,
)
from decoupled_engine.test.kits.unified_radix_cache import fixtures  # noqa: E402
from decoupled_engine.test.kits.unified_radix_cache.config import CacheConfig  # noqa: E402
from decoupled_engine.test.kits.unified_radix_cache.fixtures import build_fixture  # noqa: E402

MAMBA = ComponentType.MAMBA
FULL = ComponentType.FULL
INTERVAL = 16


@pytest.fixture(autouse=True)
def device(monkeypatch):
    # The tree logic is device independent; without an accelerator the pools
    # live on the CPU.
    if not torch.cuda.is_available():
        monkeypatch.setattr(fixtures, "get_device", lambda: "cpu")


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.setenv("SGLANG_PEAR_GDN_CACHE", "1")
    monkeypatch.setenv("SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL", str(INTERVAL))
    pear_gdn_policy.reload()
    pear_gdn_policy.DROPS.internal_states_dropped = 0
    pear_gdn_policy.DROPS.checkpoint_inserts_skipped = 0
    yield
    monkeypatch.delenv("SGLANG_PEAR_GDN_CACHE")
    monkeypatch.delenv("SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL")
    pear_gdn_policy.reload()


class Tree:
    """A Full + Mamba unified radix cache with page 1 and its pools."""

    def __init__(self, mamba_slots=24, kv_size=1024, rules_on=True):
        cfg = CacheConfig(
            page_size=1,
            components=(FULL, MAMBA),
            enable_mamba_extra_buffer=True,
            mamba_cache_size=mamba_slots,
            kv_size=kv_size,
            max_num_reqs=4,
            max_context_len=1024,
        )
        self.cache, self.allocator, self.pool = build_fixture(cfg)
        self.core = self.cache.tree_core
        assert self.core.pear_gdn == rules_on

    def insert(self, tokens):
        """Insert a text with a fresh state at its end (what a request donates)."""
        key = RadixKey(array("q", tokens))
        value = self.allocator.alloc(len(tokens))
        params = InsertParams(key=key, value=value)
        params.mamba_value = self.pool.mamba_allocator.alloc(1)
        assert params.mamba_value is not None
        return self.cache.insert(params)

    def match(self, tokens):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )

    def node_at(self, tokens):
        """The node that ends exactly after ``tokens`` (None when absent)."""
        node = self.core.root_node
        depth = 0
        while depth < len(tokens):
            child = None
            for c in node.children.values():
                n = len(c.key)
                if list(c.key.token_ids[:n]) == list(tokens[depth : depth + n]):
                    child = c
                    break
            if child is None:
                return None
            node = child
            depth += len(node.key)
        return node if depth == len(tokens) else None

    def states(self):
        """Sorted end positions of every node holding a device state."""
        out = []
        stack = [(self.core.root_node, 0)]
        while stack:
            node, end = stack.pop()
            for child in node.children.values():
                child_end = end + len(child.key)
                if child.component_data[MAMBA].value is not None:
                    out.append(child_end)
                stack.append((child, child_end))
        return sorted(out)

    def cached_tokens(self):
        """Full KV tokens on the device."""
        total = 0
        stack = [self.core.root_node]
        while stack:
            node = stack.pop()
            for child in node.children.values():
                if child.component_data[FULL].value is not None:
                    total += len(child.component_data[FULL].value)
                stack.append(child)
        return total

    def free_states(self):
        return self.pool.mamba_allocator.available_size()

    def back_up_all(self):
        """Give every node a host copy of its KV and state (what write-through does)."""
        stack = [self.core.root_node]
        while stack:
            node = stack.pop()
            for child in node.children.values():
                for ct in (FULL, MAMBA):
                    value = child.component_data[ct].value
                    if value is not None and child.component_data[ct].host_value is None:
                        self.core.set_component_host_value_raw(child.id, ct, value.clone())
                stack.append(child)

    def host_states(self):
        """Sorted end positions of every node holding a host state."""
        out = []
        stack = [(self.core.root_node, 0)]
        while stack:
            node, end = stack.pop()
            for child in node.children.values():
                child_end = end + len(child.key)
                if child.component_data[MAMBA].host_value is not None:
                    out.append(child_end)
                stack.append((child, child_end))
        return sorted(out)

    def host_only_nodes(self):
        out = 0
        stack = [self.core.root_node]
        while stack:
            node = stack.pop()
            for child in node.children.values():
                out += child.evicted
                stack.append(child)
        return out


def seq(n, start=0):
    return list(range(start, start + n))


def grow(tree, text, ends):
    """Insert ``text[:end]`` for each end in order, like the inserts of one session."""
    for end in ends:
        tree.insert(text[:end])


def test_growing_text_keeps_checkpoints_and_tail(rules):
    tree = Tree()
    text = seq(60, start=1000)
    grow(tree, text, [10, 16, 24, 32, 41, 47])
    # 10, 24 and 41 were tails that the text outgrew; 16 and 32 are checkpoints.
    assert tree.states() == [16, 32, 47]
    assert tree.free_states() == tree.pool.mamba_allocator.size - 3
    audit = tree.core.pear_gdn_audit()
    assert audit["device_states"] == 3 and audit["device_checkpoints"] == 2
    assert audit["internal_off_grid_device"] == 0 and audit["stateless_leaves"] == 0


def test_text_extended_past_the_tail_frees_the_old_tail(rules):
    tree = Tree()
    text = seq(40, start=2000)
    tree.insert(text[:20])
    free_before = tree.free_states()
    tree.insert(text[:30])
    assert tree.states() == [30]
    # The new tail took one slot and the old tail at 20 gave one back.
    assert tree.free_states() == free_before


def test_locked_old_tail_is_freed_when_its_lock_goes(rules):
    tree = Tree()
    text = seq(40, start=3000)
    tree.insert(text[:20])
    holder = tree.cache.lock(tree.node_at(text[:20]).id)
    tree.insert(text[:30])
    assert tree.states() == [20, 30]  # a request still holds the old tail
    tree.cache.unlock(holder)
    assert tree.states() == [30]


def test_state_eviction_takes_the_lru_text_tail_segment_with_its_kv(rules):
    tree = Tree()
    old = seq(44, start=4000)
    new = seq(20, start=5000)
    grow(tree, old, [16, 32, 44])
    tree.insert(new)
    kv_before = tree.cached_tokens()
    tree.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
    # The least recently used text loses its tail segment (32, 44] with the
    # state at 44; its checkpoints and the other text stay.
    assert tree.states() == [16, 20, 32]
    assert tree.cached_tokens() == kv_before - 12
    tree.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
    assert tree.states() == [16, 20]
    assert tree.match(old).device_prefix_len == 16


def test_kv_eviction_runs_back_to_the_previous_state(rules):
    tree = Tree()
    a = seq(40, start=6000)
    b = a[:24] + seq(16, start=7000)
    grow(tree, a, [16, 40])
    tree.insert(b)  # splits a at 24: a stateless node (16, 24] and two tails
    assert tree.states() == [16, 40, 40]
    tree.match(b)  # b is now more recent than a
    tree.cache.evict(EvictParams(num_tokens=1))
    # a's tail (24, 40] goes; (16, 24] stays for b.
    assert tree.states() == [16, 40]
    assert tree.match(b).device_prefix_len == 40
    tree.cache.evict(EvictParams(num_tokens=1))
    # b's tail goes, and with it the stateless (16, 24] that no state ends.
    assert tree.states() == [16]
    assert tree.cached_tokens() == 16


def test_checkpoints_on_a_locked_text_are_not_evicted_separately(rules):
    tree = Tree()
    text = seq(40, start=8000)
    grow(tree, text, [16, 32, 40])
    leaf = tree.node_at(text[:40]).id
    holder = tree.cache.lock(leaf)
    # Every state lies on the locked path: nothing is evictable with its KV.
    assert tree.cache.mamba_evictable_size() == 0
    assert tree.cache.mamba_protected_size() == 3
    # Admission charges the states a new lock pins, once.
    assert tree.core.pear_gdn_states_locked_only_by(leaf) == 3
    second = tree.cache.lock(leaf)
    assert tree.core.pear_gdn_states_locked_only_by(leaf) == 0
    tree.cache.unlock(second)
    tree.cache.unlock(holder)
    assert tree.cache.mamba_evictable_size() == 3


def test_last_resort_drops_internal_checkpoints_and_counts_them(rules):
    tree = Tree(mamba_slots=6)
    text = seq(70, start=9000)
    grow(tree, text, [16, 32, 48, 64, 70])
    holder = tree.cache.lock(tree.node_at(text[:70]).id)
    assert tree.states() == [16, 32, 48, 64, 70]
    free = tree.free_states()
    # One slot short of free + 1: no text tail can go (the only text is
    # locked), so the oldest internal checkpoint is dropped, without its KV.
    tree.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
    assert tree.free_states() == free + 1
    assert pear_gdn_policy.DROPS.internal_states_dropped == 1
    assert tree.states() == [32, 48, 64, 70]
    assert tree.cached_tokens() == 70
    tree.cache.unlock(holder)


def test_rules_off_keep_the_engine_behavior(monkeypatch):
    monkeypatch.delenv("SGLANG_PEAR_GDN_CACHE", raising=False)
    pear_gdn_policy.reload()
    tree_cfg = CacheConfig(
        page_size=1,
        components=(FULL, MAMBA),
        enable_mamba_extra_buffer=True,
        mamba_cache_size=24,
        kv_size=1024,
        max_num_reqs=4,
        max_context_len=1024,
    )
    cache, allocator, pool = build_fixture(tree_cfg)
    assert not cache.tree_core.pear_gdn
    text = seq(40, start=10000)
    for end in (10, 20):
        params = InsertParams(
            key=RadixKey(array("q", text[:end])), value=allocator.alloc(end)
        )
        params.mamba_value = pool.mamba_allocator.alloc(1)
        cache.insert(params)
    # Without the rules the old tail at 10 stays as an internal state.
    assert len(cache.tree_core.lru_lists[MAMBA].cache) == 2


def test_policy_counts_and_pool_size(rules, monkeypatch):
    assert pear_gdn_policy.checkpoints_in(0, 15) == 0
    assert pear_gdn_policy.checkpoints_in(15, 16) == 1
    assert pear_gdn_policy.checkpoints_in(16, 48) == 2
    assert pear_gdn_policy.last_checkpoint_in(16, 47) == 32
    assert pear_gdn_policy.last_checkpoint_in(16, 31) is None
    monkeypatch.setenv("SGLANG_PEAR_GDN_POOL_CACHED_TEXTS", "10")
    monkeypatch.setenv("SGLANG_PEAR_GDN_POOL_AVG_TEXT_LEN", "40")
    pear_gdn_policy.reload()
    # 8 running x 3 + 10 texts x (40 // 16 + 1)
    assert pear_gdn_policy.device_pool_slots(8) == 24 + 30


def test_rules_without_pool_parameters_warn(rules, monkeypatch, caplog):
    monkeypatch.delenv("SGLANG_PEAR_GDN_POOL_CACHED_TEXTS", raising=False)
    monkeypatch.delenv("SGLANG_PEAR_GDN_POOL_AVG_TEXT_LEN", raising=False)
    pear_gdn_policy.reload()
    with caplog.at_level("WARNING", logger=pear_gdn_policy.__name__):
        assert pear_gdn_policy.device_pool_slots(8) is None
    assert "not by rule 4" in caplog.text


def test_prefill_chunks_end_on_checkpoints(rules, monkeypatch):
    from decoupled_engine.srt.managers.schedule_policy import PrefillAdder

    monkeypatch.setenv("SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL", "8192")
    pear_gdn_policy.reload()
    adder = SimpleNamespace(page_size=256)
    cut = PrefillAdder.pear_gdn_cut
    # A cut chunk ends at the last checkpoint inside it.
    assert cut(adder, 19200, 8192, 60000) == 24576 - 19200
    # A chunk with no checkpoint inside keeps its cut.
    assert cut(adder, 16384, 4096, 60000) == 4096
    # The chunk that ends the prompt stops at a checkpoint before its tail...
    assert cut(adder, 7936, 900, 900) == 8192 - 7936
    # ...but not when the tail itself is the checkpoint.
    assert cut(adder, 16384, 8200, 8200) == 8200


def test_host_state_eviction_takes_host_text_tails_with_their_kv(rules):
    tree = Tree()
    text = seq(40, start=11000)
    grow(tree, text, [16, 32, 40])
    tree.back_up_all()
    tree.cache.evict(EvictParams(num_tokens=40))  # all three nodes move to the host
    assert tree.states() == [] and tree.host_states() == [16, 32, 40]
    assert tree.host_only_nodes() == 3
    freed = tree.cache.evict_host(1, MAMBA)
    # The host tail segment (32, 40] goes with its state; the checkpoints stay.
    assert freed == 1
    assert tree.host_states() == [16, 32]
    assert tree.host_only_nodes() == 2


def test_host_tail_eviction_runs_back_to_the_previous_state(rules):
    tree = Tree()
    a = seq(40, start=12000)
    b = a[:24] + seq(16, start=13000)
    grow(tree, a, [16, 40])
    tree.insert(b)  # stateless (16, 24] with two tails below it
    tree.back_up_all()
    tree.cache.evict(EvictParams(num_tokens=64))
    assert tree.host_states() == [16, 40, 40]
    tree.cache.evict_host(2, MAMBA)
    # Both tails go, and with them the stateless (16, 24] that no state ends.
    assert tree.host_states() == [16]
    assert tree.host_only_nodes() == 1


def test_old_tail_host_copy_goes_with_the_device_state(rules):
    tree = Tree()
    text = seq(40, start=14000)
    tree.insert(text[:20])
    tree.back_up_all()
    assert tree.host_states() == [20]
    tree.insert(text[:30])
    assert tree.states() == [30]
    assert tree.host_states() == []


def test_old_tail_waits_for_its_write_through(rules):
    tree = Tree()
    text = seq(40, start=15000)
    tree.insert(text[:20])
    old_tail = tree.node_at(text[:20])
    old_tail.write_through_pending_id = 7  # its D->H copy is in flight
    tree.insert(text[:30])
    assert tree.states() == [20, 30]  # the copy still reads the state
    tree.core.finish_write_through([old_tail.id], 7)
    assert tree.states() == [30]


def test_one_eviction_walk_reaches_checkpoints_exposed_by_a_segment(rules):
    """A walk that evicts a tail segment deletes the stateless nodes above it,
    exposing the previous checkpoint as a new leaf; the same walk must be able
    to evict that leaf too, or admission's evictable count overstates what one
    allocation-time eviction frees."""
    tree = Tree()
    text = seq(40, start=16000)
    grow(tree, text, [16, 24, 40])  # the state at 24 is released: (16, 24] is stateless
    assert tree.states() == [16, 40]
    evictable = tree.cache.full_evictable_size()
    assert evictable == 40
    tree.cache.evict(EvictParams(num_tokens=evictable))
    assert tree.cached_tokens() == 0
    assert tree.cache.full_evictable_size() == 0


def test_allocation_eviction_frees_what_admission_counts(rules):
    """Prefill admission takes free plus evictable KV as its budget; the
    eviction the allocation runs before allocating must free all of it."""
    from decoupled_engine.srt.mem_cache.common import evict_from_tree_cache

    tree = Tree()
    text = seq(40, start=17000)
    grow(tree, text, [16, 24, 40])
    budget = tree.allocator.available_size() + tree.cache.full_evictable_size()
    evict_from_tree_cache(tree.cache, budget)
    assert tree.allocator.available_size() == budget


def test_one_host_eviction_walk_reaches_checkpoints_exposed_by_a_segment(rules):
    tree = Tree()
    text = seq(40, start=18000)
    grow(tree, text, [16, 24, 40])
    tree.back_up_all()
    tree.cache.evict(EvictParams(num_tokens=40))  # all three nodes move to the host
    assert tree.host_only_nodes() == 3 and tree.host_states() == [16, 40]
    assert tree.cache.evict_host(40, FULL) == 40
    assert tree.host_only_nodes() == 0


def test_one_host_state_eviction_walk_reaches_exposed_checkpoints(rules):
    tree = Tree()
    text = seq(40, start=19000)
    grow(tree, text, [16, 24, 40])
    tree.back_up_all()
    tree.cache.evict(EvictParams(num_tokens=40))
    assert tree.cache.evict_host(2, MAMBA) == 2
    assert tree.host_states() == [] and tree.host_only_nodes() == 0


@pytest.mark.parametrize("rules_on", [True, False])
@pytest.mark.parametrize("seed", range(8))
def test_evictable_count_equals_what_one_eviction_frees(monkeypatch, rules_on, seed):
    """Random sessions that grow, branch, back up to the host, lock, unlock
    and partly evict; at the end one allocation-time eviction must free all
    of the evictable KV, with the rules on and (as the control) off."""
    import random

    from decoupled_engine.srt.mem_cache.common import evict_from_tree_cache

    if rules_on:
        monkeypatch.setenv("SGLANG_PEAR_GDN_CACHE", "1")
        monkeypatch.setenv("SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL", str(INTERVAL))
    else:
        monkeypatch.delenv("SGLANG_PEAR_GDN_CACHE", raising=False)
    pear_gdn_policy.reload()
    rng = random.Random(seed)
    tree = Tree(mamba_slots=512, kv_size=16384, rules_on=rules_on)
    fresh = iter(range(100000 + seed * 100000, 200000 + seed * 100000))
    texts, locks = [], []
    try:
        for _ in range(80):
            op = rng.random()
            if op < 0.55 or not texts:
                if texts and rng.random() < 0.6:
                    i = rng.randrange(len(texts))
                    texts[i] = texts[i] + [next(fresh) for _ in range(rng.randint(1, 40))]
                    tree.insert(texts[i])
                else:
                    base = texts[rng.randrange(len(texts))] if texts else []
                    head = base[: rng.randint(0, len(base))]
                    texts.append(head + [next(fresh) for _ in range(rng.randint(1, 40))])
                    tree.insert(texts[-1])
            elif op < 0.65:
                node = tree.node_at(rng.choice(texts))
                if node is not None and node.component_data[FULL].value is not None:
                    locks.append(tree.cache.lock(node.id))
            elif op < 0.75 and locks:
                tree.cache.unlock(locks.pop(rng.randrange(len(locks))))
            elif op < 0.8:
                tree.back_up_all()
            elif op < 0.9:
                tree.match(rng.choice(texts))
            else:
                tree.cache.evict(EvictParams(num_tokens=rng.randint(1, 60)))
        budget = tree.allocator.available_size() + tree.cache.full_evictable_size()
        evict_from_tree_cache(tree.cache, budget)
        assert tree.allocator.available_size() == budget
    finally:
        for lock in locks:
            tree.cache.unlock(lock)
        monkeypatch.delenv("SGLANG_PEAR_GDN_CACHE", raising=False)
        monkeypatch.delenv("SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL", raising=False)
        pear_gdn_policy.reload()


def test_admission_queues_a_request_when_eviction_falls_short(rules):
    """Admission makes a request's prefill KV real before admitting it. When
    eviction cannot free what the request needs, the request stays queued and
    the shortfall is counted; nothing is left to fail in the allocation."""
    from decoupled_engine.srt.managers.schedule_policy import PrefillAdder

    pear_gdn_policy.DROPS.kv_admission_shortfalls = 0
    tree = Tree()
    text = seq(40, start=20000)
    grow(tree, text, [16, 24, 40])
    adder = SimpleNamespace(
        _pear_gdn_slots=8,
        token_to_kv_pool_allocator=tree.allocator,
        tree_cache=tree.cache,
        cur_rem_token_offset=0,
        per_req_token_overhead=1,
        ceil_paged_tokens=lambda n: n,
    )
    realized = PrefillAdder._pear_gdn_kv_realized
    free = tree.allocator.available_size()
    # The whole text is evictable, its checkpoint at 16 included.
    assert realized(adder, free + 40 - 1)
    assert tree.allocator.available_size() == free + 40
    # A locked text cannot be evicted: a request that would need its KV waits.
    other = seq(30, start=21000)
    tree.insert(other)
    holder = tree.cache.lock(tree.node_at(other).id)
    free = tree.allocator.available_size()
    assert not realized(adder, free + 10)
    assert pear_gdn_policy.DROPS.kv_admission_shortfalls == 1
    assert tree.cached_tokens() == 30
    tree.cache.unlock(holder)


def test_an_import_evicts_cached_states_before_it_takes_its_state_slots(rules):
    """A symmetric D admits an import by giving it a request row, which takes a GDN state
    slot and a tracking slot. With cached states in every free slot but one, the import
    evicts cached states first, as every other allocation of a request row does, instead
    of failing the allocation. With every cached state locked it stays queued."""
    import_queue = pytest.importorskip("decoupled_engine.srt.disaggregation.symmetric.import_queue")
    from decoupled_engine.srt.managers.schedule_batch import Req
    from decoupled_engine.srt.sampling.sampling_params import SamplingParams

    tree = Tree(mamba_slots=12)
    texts = []
    while tree.free_states() > 1:
        texts.append(seq(20, start=30000 + 100 * len(texts)))
        tree.insert(texts[-1])
    begun = []
    queue = import_queue.ImportQueue(
        SimpleNamespace(begin_import=lambda mark, rid, pages: begun.append(rid)),
        num_active_reqs=lambda: 0, stream_output=lambda *a: None,
        req_to_token_pool=tree.pool, token_to_kv_pool_allocator=tree.allocator, tree_cache=tree.cache,
        metadata_buffers=None, req_to_metadata_buffer_idx_allocator=None, num_reserved_decode_tokens=0,
        max_total_num_tokens=1024, page_size=1, prefix_reuse=False, swa_tail_import=False, budget_fraction=0.0)

    def importing(rid, start):
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", seq(10, start=start)),
                  sampling_params=SamplingParams(temperature=0, max_new_tokens=4))
        req.import_mark = SimpleNamespace(transfer_id=start, expected_tokens=None)
        return req

    cached = len(tree.states())
    first = importing("import-1", 50000)
    queue.add(first)
    assert begun == ["import-1"] and first.req_pool_idx is not None
    assert len(tree.states()) < cached  # cached states made room for the request row

    # Every slot taken and every cached state locked: nothing to evict, the import waits.
    while tree.free_states() > 0:
        texts.append(seq(20, start=30000 + 100 * len(texts)))
        tree.insert(texts[-1])
    locks = [tree.cache.lock(tree.node_at(t).id) for t in texts if tree.node_at(t) is not None]
    second = importing("import-2", 60000)
    queue.add(second)
    assert begun == ["import-1"] and second.req_pool_idx is None
    assert [e.req.rid for e in queue.pending] == ["import-2"] and queue.stats_state_slot_holds == 1
    for lock in locks:
        tree.cache.unlock(lock)
    assert queue.admit_pending() == 1 and begun == ["import-1", "import-2"]


@pytest.fixture
def retained_tree(rules, monkeypatch):
    from functools import partial

    monkeypatch.setattr(
        fixtures,
        "CacheInitParams",
        partial(fixtures.CacheInitParams, enable_kv_session_retention=True),
    )
    return Tree()


def register_branch(tree, session_id, tokens, version=1):
    ids = array("q", tokens)
    request = SimpleNamespace(
        rid=f"{session_id}-{version}",
        kv_session={"session_id": session_id, "version": version},
        origin_input_ids=ids,
        extra_key=None,
        cache_salt=None,
    )
    tree.cache.kv_sessions.admit(request, RadixKey(ids))
    tree.cache.kv_sessions.refresh_request(request, finished=True)
    return request


def branch_control(tree, op, session_id, version=1):
    return tree.cache.kv_sessions.control(
        {"op": op, "session_id": session_id, "version": version}
    )


def test_kv_retention_requires_acknowledged_host_state_at_endpoint(retained_tree):
    tree = retained_tree
    text = seq(32)
    tree.insert(text[:16])
    tree.insert(text)
    tree.back_up_all()
    register_branch(tree, "a", text)
    tip = tree.node_at(text)
    assert branch_control(tree, "status", "a")["ready_tokens"] == 32
    tip.write_through_pending_id = 12
    assert branch_control(tree, "status", "a")["ready_tokens"] == 16
    tip.write_through_pending_id = None
    tip.component_data[MAMBA].host_value = None
    status = branch_control(tree, "status", "a")
    assert (status["status"], status["ready_tokens"]) == ("pending", 16)
    assert tree.core.retention_ready_tokens([tip, tip.parent], required_tokens=24) == 16
    tip.component_data[MAMBA].host_value = tip.component_data[MAMBA].value.clone()
    assert tree.core.retention_ready_tokens([tip, tip.parent], required_tokens=24) == 16
    tip.parent.write_through_pending_id = 13
    assert branch_control(tree, "status", "a")["ready_tokens"] == 0


def test_kv_retention_keeps_live_off_grid_branch_until_last_end(retained_tree):
    tree = retained_tree
    text = seq(40)
    tree.insert(text[:20])
    tree.back_up_all()
    register_branch(tree, "a", text[:20])
    register_branch(tree, "b", text[:20])
    tree.insert(text)
    tree.back_up_all()
    assert tree.host_states() == [20, 40]
    assert branch_control(tree, "status", "a")["status"] == "ready"
    branch_control(tree, "end", "a")
    assert tree.host_states() == [20, 40]
    branch_control(tree, "release", "b")
    assert tree.host_states() == [40]
    assert tree.states() == [40]


def test_kv_retention_preserves_prompt_and_output_through_version_change(retained_tree):
    tree = retained_tree
    text = seq(60)
    tree.insert(text[:20])
    first = register_branch(tree, "a", text[:20])
    tree.insert(text[:40])
    registry = tree.cache.kv_sessions
    registry.refresh_request(
        first, finished=True, key=RadixKey(array("q", text[:40])),
        node_id=tree.node_at(text[:40]).id,
    )
    tree.back_up_all()
    assert tree.host_states() == [20, 40]
    assert tree.node_at(text[:20]).host_session_input_ends == 1

    # The client supplies a different answer after the same prompt.
    second_prompt = text[:20] + seq(20, 1400)
    newer = register_branch(tree, "a", second_prompt, version=2)
    tree.insert(second_prompt)
    registry.refresh_request(newer, finished=True)
    tree.back_up_all()
    status = branch_control(tree, "release", "a", version=1)
    assert status["status"] == "stale"
    assert branch_control(tree, "status", "a", version=2)["ready_tokens"] == 40
    registry.refresh_request(
        first, finished=True, key=RadixKey(array("q", text[:40])),
        node_id=tree.node_at(text[:40]).id,
    )
    assert newer._kv_session_registration.anchor is tree.node_at(second_prompt)
    assert tree.node_at(text[:20]).host_session_input_ends == 0


@pytest.mark.parametrize("pool, amount", [(MAMBA, 1), (FULL, 16)])
def test_kv_retention_preserves_live_tail_during_host_pressure(retained_tree, pool, amount):
    tree = retained_tree
    live, other = seq(32, 1000), seq(32, 5000)
    grow(tree, live, [16, 32])
    grow(tree, other, [16, 32])
    tree.back_up_all()
    tree.cache.evict(EvictParams(num_tokens=64))
    register_branch(tree, "a", live)
    assert tree.cache.evict_host(amount, pool) >= amount
    assert branch_control(tree, "status", "a")["ready_tokens"] == 32
    assert tree.node_at(other) is None


def test_kv_retention_walk_crosses_removed_stateless_ancestor(retained_tree):
    tree = retained_tree
    text = seq(40, 4500)
    other = text[:24] + seq(16, 6500)
    tree.insert(text[:16])
    tree.insert(text)
    tree.insert(other)
    tree.back_up_all()
    tree.cache.evict(EvictParams(num_tokens=64))
    assert tree.cache.evict_host(3, MAMBA) == 3
    assert tree.host_states() == []


def test_kv_retention_host_floor_counts_state_slots(retained_tree, monkeypatch):
    from decoupled_engine.srt.mem_cache.hicache_storage import PoolName

    cache = retained_tree.cache
    sizes = {None: 262144, PoolName.MAMBA: 96}
    monkeypatch.setenv("SGLANG_KV_SESSION_HOST_EVICT_MIN_FRACTION", "0.125")
    monkeypatch.setattr(cache, "page_size", 256)
    monkeypatch.setattr(cache, "host_pool_group", SimpleNamespace(
        entry_map=sizes, get_pool=lambda name: SimpleNamespace(size=sizes[name]),
    ))
    assert cache._retention_host_evict_floor(MAMBA) == 12
    assert cache._retention_host_evict_floor(FULL) == 32768
