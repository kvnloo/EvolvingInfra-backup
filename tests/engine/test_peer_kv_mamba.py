# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""PeerKVServicer serves the recurrent (Mamba/GDN) state of a hybrid model at exact endpoints,
and the reader stages a host slot for that state when it admits the endpoint.

The servicer's own exact-endpoint LOOKUP, lease and delta code runs on CPU host pools: a real
PageSlotAllocator backs the KV anchor, a stand-in with MambaPoolHost's free / lock /
get_page_buffer_meta backs the state pool. The reader side runs
UnifiedRadixCache._allocate_exact_storage_hit on stand-in host pools, one thread per TP rank.
The reader's pull admission rules run on the same stand-ins: a pull without host room waits for
room, a lost pull is pulled again when that beats prefilling it, a timeout spares a pull every
rank has read, and small pulls take their own IO lane.
Needs the engine (torch, zmq, msgspec).
"""
from queue import Queue
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zmq")
servicer_mod = pytest.importorskip("decoupled_engine.srt.mem_cache.peer_kv_servicer")
from decoupled_engine.srt.mem_cache.hicache_storage import (  # noqa: E402
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from decoupled_engine.srt.mem_cache.pool_host.mamba import MambaPoolHost  # noqa: E402
from decoupled_engine.srt.mem_cache.pool_host.slot_allocator import PageSlotAllocator  # noqa: E402

PAGE = 4
STATE_BYTES = (96, 1024)  # per slot: conv window, SSM state


class KVHost:
    def __init__(self, pages=16):
        self.lock = threading.RLock()
        self.slot_allocator = PageSlotAllocator(pages * PAGE, PAGE, reserve_pages=4, lock=self.lock)
        self.slot_allocator._ensure_pin_state()
        self.buffer = torch.zeros(pages * PAGE * 8, dtype=torch.uint8)

    def get_page_buffer_meta(self, indices):
        first = int(indices[0])
        return [self.buffer.data_ptr() + first * 8], [indices.numel() * 8]

    def get_hybrid_pool_buffer(self):
        return [self.buffer]


class StateHost:
    """MambaPoolHost's surface the servicer uses: lock, free, buffers, page meta."""

    def __init__(self, slots=8):
        self.lock = threading.RLock()
        self.freed = []
        self.buffers = [torch.zeros(slots * n, dtype=torch.uint8) for n in STATE_BYTES]

    def free(self, indices):
        self.freed.extend(int(x) for x in indices.reshape(-1).tolist())
        return indices.numel()

    def clear(self):
        self.cleared = True

    def get_hybrid_pool_buffer(self):
        return list(self.buffers)

    def get_page_buffer_meta(self, indices):
        slot = int(indices[0])
        return ([b.data_ptr() + slot * n for b, n in zip(self.buffers, STATE_BYTES)], list(STATE_BYTES))


class StatePool(MambaPoolHost):
    """MambaPoolHost's free list and peer serving (SGLANG_PEER_KV_MAMBA_RESERVE_SLOTS > 0),
    with CPU byte buffers in place of the device state."""

    def __init__(self, slots=8, reserve=2):
        self.lock = threading.RLock()
        self.size, self.page_size, self.device = slots, 1, "cpu"
        self.buffers = [torch.zeros(slots * n, dtype=torch.uint8) for n in STATE_BYTES]
        self.clear()
        self.enable_peer_serving(reserve_pages=reserve)

    def get_hybrid_pool_buffer(self):
        return list(self.buffers)

    def get_page_buffer_meta(self, indices):
        slot = int(indices[0])
        return ([b.data_ptr() + slot * n for b, n in zip(self.buffers, STATE_BYTES)], list(STATE_BYTES))


def make_servicer(state=None):
    s = servicer_mod.PeerKVServicer.__new__(servicer_mod.PeerKVServicer)
    kv, state = KVHost(), state if state is not None else StateHost()
    group = SimpleNamespace(entry_map={PoolName.MAMBA: SimpleNamespace(host_pool=state)})
    s.__dict__.update(
        _deltas=Queue(), _shadow={}, _pin_leaks=0, _kv_anchor=kv, _swa_anchor=None,
        _swa_trailing_pages=0, _pool_plan=[("kv", kv, False, True)], _lease_mutex=threading.Lock(),
        _leases={}, _leased_bytes_total=0, _max_leased_bytes=1 << 40, _verify_checksums=False,
        _poison_installed=False, _lookup_deadline=False, _demote_tick=None, _touch_outbox=None,
        _demote_outbox=None, _trace_file=None, _te_endpoint="owner:1", _notice_fields=False,
        _late_at_start=0, _late_at_grant=0, _expiry_cooling_s=0.0, _push_fast=False,
        _budget_partial_grant=False, _budget_precheck=False, _demote_counters=False,
    )
    s._init_mamba_serving(group)
    return s, kv, state


def store_pages(s, kv, keys):
    pages = [kv.slot_allocator.alloc(PAGE) for _ in keys]
    s.push_store(keys, pages, [None] * len(keys))
    return pages


def lookup(s, keys):
    return s._handle_complete_lookup(dict(hashes=list(keys)))


def test_endpoint_gets_the_state_published_for_its_page():
    s, kv, state = make_servicer()
    keys = ["k0", "k1", "k2", "k3"]
    store_pages(s, kv, keys)
    s.push_mamba_store("k1", torch.tensor([2]))
    s.push_mamba_store("k3", torch.tensor([5]))
    reply = lookup(s, keys)
    assert reply["num_pages"] == 4 and reply["exact_endpoint"]
    mamba = reply["pools"]["mamba"]
    assert mamba[:3] == [None, None, None]
    assert [n for _, n in mamba[3]] == list(STATE_BYTES)
    assert [p for p, _ in mamba[3]] == [b.data_ptr() + 5 * n for b, n in zip(state.buffers, STATE_BYTES)]

    # The state at k3 is withdrawn while its KV stays served: the endpoint moves back to k1.
    s.push_mamba_removed("k3")
    reply = lookup(s, keys)
    assert reply["num_pages"] == 2 and len(reply["pools"]["mamba"]) == 2
    assert reply["pools"]["mamba"][1][0][0] == state.buffers[0].data_ptr() + 2 * STATE_BYTES[0]


def test_a_freed_state_slot_is_never_served():
    s, kv, state = make_servicer()
    keys = ["k0", "k1"]
    store_pages(s, kv, keys)
    s.push_mamba_store("k1", torch.tensor([3]))
    state.free(torch.tensor([3]))  # freed without a withdrawal (generation moves)
    reply = lookup(s, keys)
    assert reply["num_pages"] == 0 and reply["refused_reason"] == "no_mamba_endpoint"
    assert state.freed == [3]


def test_a_leased_state_slot_is_freed_only_when_the_lease_ends():
    s, kv, state = make_servicer()
    keys = ["k0", "k1"]
    store_pages(s, kv, keys)
    s.push_mamba_store("k1", torch.tensor([6]))
    reply = lookup(s, keys)
    assert reply["num_pages"] == 2
    s.push_mamba_removed("k1")
    state.free(torch.tensor([6]))  # the tree releases the tail during the read
    assert state.freed == []  # held by the lease
    s._release_lease(reply["lease_id"], reason="release", complete=True)
    assert state.freed == [6]
    assert lookup(s, keys)["num_pages"] == 0


def test_no_state_pool_serves_kv_endpoints_unchanged():
    s, kv, _ = make_servicer()
    s._mamba_pool = None
    keys = ["k0", "k1", "k2"]
    store_pages(s, kv, keys)
    reply = lookup(s, keys)
    assert reply["num_pages"] == 3 and "mamba" not in reply["pools"]


def test_a_flush_makes_published_states_stale_and_frees_no_held_slot_twice():
    s, kv, state = make_servicer()
    keys = ["k0", "k1"]
    store_pages(s, kv, keys)
    s.push_mamba_store("k1", torch.tensor([4]))
    reply = lookup(s, keys)
    state.free(torch.tensor([4]))  # parked: the lease holds it
    state.clear()  # flush: the pool's free list holds every slot again
    assert state.cleared
    s._release_lease(reply["lease_id"], reason="release", complete=True)
    assert state.freed == []  # not freed a second time
    s.push_mamba_store("k1", torch.tensor([4]))  # republished after the flush
    assert lookup(s, keys)["num_pages"] == 2


def test_a_state_slot_leased_on_one_rank_leaves_available_size_equal_on_every_rank():
    # Two TP ranks hold the same node state in the same slot; a peer leases it on rank 0 only.
    ranks = [make_servicer(StatePool(slots=8, reserve=2)) for _ in range(2)]
    keys = ["k0", "k1"]
    for s, kv, state in ranks:
        store_pages(s, kv, keys)
        slot = state.alloc(1)
        s.push_mamba_store("k1", slot)
    leased = lookup(ranks[0][0], keys)
    assert leased["num_pages"] == 2
    # The tree evicts the state on both ranks while rank 0's read is in flight.
    for s, _, state in ranks:
        s.push_mamba_removed("k1")
        state.free(slot)
    assert [state.available_size() for _, _, state in ranks] == [6, 6]
    # Rank 0 still allocates every available slot: the leased slot waits in the reserve.
    taken = [state.alloc(6) for _, _, state in ranks]
    assert all(t is not None and int(slot) not in t.tolist() for t in taken)
    ranks[0][0]._release_lease(leased["lease_id"], reason="release", complete=True)
    for (_, _, state), t in zip(ranks, taken):
        state.free(t)
    assert [state.available_size() for _, _, state in ranks] == [6, 6]
    for _, _, state in ranks:
        state.slot_allocator.check_invariants()
    assert "mamba_quarantined_total=1" in ranks[0][0]._counters_line()


def test_the_reserve_bounds_the_state_slots_leased_at_once():
    s, kv, state = make_servicer(StatePool(slots=8, reserve=1))
    store_pages(s, kv, ["a0", "a1", "b0", "b1"])
    s.push_mamba_store("a1", state.alloc(1))
    s.push_mamba_store("b1", state.alloc(1))
    first = lookup(s, ["a0", "a1"])
    assert first["num_pages"] == 2
    refused = lookup(s, ["b0", "b1"])
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "mamba_reserve"
    s._release_lease(first["lease_id"], reason="release", complete=True)
    assert lookup(s, ["b0", "b1"])["num_pages"] == 2


def test_a_kv_reserve_that_cuts_the_prefix_short_of_its_state_refuses_as_kv_reserve():
    # The KV pin reserve (4 pages) holds the first lease's 2 pages, so the second lookup pins
    # only 2 of its 4 pages, short of b3, its only page with a state. The state exists: once
    # the first lease ends the same lookup gets all 4 pages.
    s, kv, state = make_servicer()
    store_pages(s, kv, ["a0", "a1", "b0", "b1", "b2", "b3"])
    s.push_mamba_store("a1", torch.tensor([2]))
    s.push_mamba_store("b3", torch.tensor([5]))
    first = lookup(s, ["a0", "a1"])
    assert first["num_pages"] == 2
    refused = lookup(s, ["b0", "b1", "b2", "b3"])
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "kv_reserve"
    s._release_lease(first["lease_id"], reason="release", complete=True)
    assert lookup(s, ["b0", "b1", "b2", "b3"])["num_pages"] == 4


def test_a_full_kv_reserve_refuses_as_kv_reserve():
    s, kv, state = make_servicer()
    store_pages(s, kv, ["a0", "a1", "a2", "a3", "b0", "b1"])
    s.push_mamba_store("a3", torch.tensor([2]))
    s.push_mamba_store("b1", torch.tensor([5]))
    assert lookup(s, ["a0", "a1", "a2", "a3"])["num_pages"] == 4
    refused = lookup(s, ["b0", "b1"])
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "kv_reserve"


def test_a_missing_state_still_refuses_as_no_mamba_endpoint():
    s, kv, state = make_servicer()
    store_pages(s, kv, ["a0", "a1"])
    refused = lookup(s, ["a0", "a1"])
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "no_mamba_endpoint"


def test_an_expired_lease_keeps_the_freed_state_slot_out_of_the_free_lists_while_cooling():
    s, kv, state = make_servicer(StatePool(slots=4, reserve=1))
    s._expiry_cooling_s = 12.0
    store_pages(s, kv, ["k0", "k1"])
    slot = int(state.alloc(1))
    s.push_mamba_store("k1", torch.tensor([slot]))
    assert lookup(s, ["k0", "k1"])["num_pages"] == 2
    s.push_mamba_removed("k1")
    state.free(torch.tensor([slot]))
    slots = state.slot_allocator
    free_lists = lambda: torch.cat([slots.free_slots, *slots.release_slots]).tolist()  # noqa: E731
    now = servicer_mod.time.monotonic()
    s._expire_leases(now + 31)  # no RELEASE: the 30 s TTL ran out
    s._mamba_drain_cooling(now + 5)  # inside the 12 s cooling window
    assert slot not in free_lists() and state.available_size() == 3
    s._mamba_drain_cooling(now + 13)
    assert slot in free_lists() and state.available_size() == 3
    slots.check_invariants()


# ------------------------------------------------------------------ dynamic reserve (owner side)


def make_dynamic_servicer(kv_margin=1, state_reserve=2, state_margin=1):
    """SGLANG_PEER_KV_DYNAMIC_RESERVE: the KV anchor (reserve 4 pages) and the state pool
    re-agree their reserve; the reserve set at init is the upper bound."""
    s, kv, state = make_servicer(StatePool(slots=8, reserve=state_reserve))
    kv.slot_allocator.enable_dynamic_reserve(kv_margin)
    state.slot_allocator.enable_dynamic_reserve(state_margin)
    return s, kv, state


def agree(*allocators):
    """One step sync over TP ranks: every rank proposes, every rank installs the MAX."""
    agreed = max(a.propose_reserve() for a in allocators)
    for a in allocators:
        a.install_reserve(agreed)
    return agreed


def test_a_dynamic_reserve_agreed_by_max_keeps_available_size_equal_on_every_rank():
    ranks = [make_dynamic_servicer() for _ in range(2)]
    keys = ["k0", "k1"]
    stored = []
    for s, kv, state in ranks:
        stored.append(store_pages(s, kv, keys))
        s.push_mamba_store("k1", state.alloc(1))
    leased = lookup(ranks[0][0], keys)  # a peer reads on rank 0 only
    assert leased["num_pages"] == 2
    kvs = [kv.slot_allocator for _, kv, _ in ranks]
    # Rank 0 proposes its 2 protected pages + the 1-page margin, rank 1 only the margin.
    assert agree(*kvs) == 3
    assert [a.available_size() for a in kvs] == [(16 - 2 - 3) * PAGE] * 2
    # The tree evicts the pages on both ranks during rank 0's read.
    for (s, kv, _), pages in zip(ranks, stored):
        s.push_removed(keys, pages)
        kv.slot_allocator.free(torch.cat(pages))
    assert [a.available_size() for a in kvs] == [(16 - 3) * PAGE] * 2
    taken = [a.alloc(a.available_size()) for a in kvs]  # rank 0 still has real pages for all
    assert all(t is not None for t in taken)
    ranks[0][0]._release_lease(leased["lease_id"], reason="release", complete=True)
    assert agree(*kvs) == 1  # nothing protected: the reserve shrinks to the margin
    assert [a.available_size() for a in kvs] == [(16 - 13 - 1) * PAGE] * 2
    for a in kvs:
        a.check_invariants()


def test_a_lookup_cut_by_the_dynamic_reserve_is_refused_and_granted_after_the_next_agreement():
    s, kv, state = make_dynamic_servicer(kv_margin=1)
    keys = ["k0", "k1", "k2"]
    store_pages(s, kv, keys)
    s.push_mamba_store("k2", state.alloc(1))
    slots = kv.slot_allocator
    assert agree(slots) == 1
    refused = lookup(s, keys)
    # Refused, not granted a shorter endpoint; no pin is left behind.
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "kv_reserve"
    assert slots.num_protected == 0
    assert agree(slots) == 3  # the next proposal covers the refused pages
    assert lookup(s, keys)["num_pages"] == 3
    assert "kv_pin_refused_reserve=1" in s._counters_line()


def test_a_legacy_lookup_cut_by_the_dynamic_reserve_is_refused_not_shortened():
    s, kv, _ = make_dynamic_servicer(kv_margin=1)
    keys = ["k0", "k1", "k2"]
    store_pages(s, kv, keys)
    agree(kv.slot_allocator)
    refused = s._handle_lookup(dict(hashes=keys))
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "kv_reserve"
    assert kv.slot_allocator.num_protected == 0
    agree(kv.slot_allocator)
    assert s._handle_lookup(dict(hashes=keys))["num_pages"] == 3


def test_a_state_pin_cut_by_the_dynamic_reserve_is_refused_and_granted_after_the_next_agreement():
    s, kv, state = make_dynamic_servicer(kv_margin=4, state_reserve=2, state_margin=1)
    store_pages(s, kv, ["a0", "a1", "b0", "b1"])
    s.push_mamba_store("a1", state.alloc(1))
    s.push_mamba_store("b1", state.alloc(1))
    agree(kv.slot_allocator)
    assert agree(state.slot_allocator) == 1
    assert lookup(s, ["a0", "a1"])["num_pages"] == 2
    refused = lookup(s, ["b0", "b1"])
    assert refused["num_pages"] == 0 and refused["refused_reason"] == "mamba_reserve"
    assert kv.slot_allocator.num_protected == 2  # only the first lease's pages
    assert agree(state.slot_allocator) == 2
    assert lookup(s, ["b0", "b1"])["num_pages"] == 2


def test_a_larger_agreed_reserve_is_made_room_for_by_host_eviction_at_the_install():
    cache_mod = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    kv = KVHost()
    slots = kv.slot_allocator
    slots.enable_dynamic_reserve(1)
    cache = cache_mod.UnifiedRadixCache.__new__(cache_mod.UnifiedRadixCache)
    cache._peer_reserve_entries = [(PoolName.KV, kv, slots, "full")]
    cache._peer_reserve_seq = 0
    evicted = []
    cache.evict_host = lambda n, component: evicted.append((n, component)) or n
    seq, fields = cache._propose_peer_reserve()
    cache._install_peer_reserve(seq, fields)  # one rank: the reduction is the proposal
    assert slots.reserve_pages == 1 and evicted == []
    pages = slots.alloc(slots.available_size())  # the pool is full
    gens = slots.page_generation(pages[:PAGE])
    assert slots.try_pin(pages[:PAGE], gens) == 1
    stale_seq, stale = cache._propose_peer_reserve()
    seq, fields = cache._propose_peer_reserve()
    cache._install_peer_reserve(stale_seq, stale)  # older than the latest proposal: dropped
    assert slots.reserve_pages == 1
    cache._install_peer_reserve(seq, fields)
    assert slots.reserve_pages == 2 and evicted == [(PAGE, "full")]
    assert slots.stats_deficit_evictions == 1 and slots.alloc(PAGE) is None
    slots.check_invariants()


# ---------------------------------------------------------------------------- reader side


class SlotPool:
    """A host pool's alloc / free over numbered slots."""

    def __init__(self, slots, page_size):
        self.page_size = page_size
        self.free_slots = list(range(slots))
        self.slots = slots

    def alloc(self, n):
        if n > len(self.free_slots):
            return None
        out, self.free_slots = self.free_slots[:n], self.free_slots[n:]
        return torch.tensor(out, dtype=torch.int64)

    def free(self, indices):
        self.free_slots.extend(int(x) for x in indices.reshape(-1).tolist())
        return indices.numel()

    def in_use(self):
        return self.slots - len(self.free_slots)


class Ranks:
    """MIN / MAX all-reduce across reader threads, one per TP rank."""

    def __init__(self, n):
        self.barrier = threading.Barrier(n)
        self.values = [None] * n

    def all_reduce(self, rank):
        def reduce(tensor, op, *_):
            self.values[rank] = tensor.clone()
            self.barrier.wait()
            stacked = torch.stack(self.values)
            out = stacked.min(0).values if op == torch.distributed.ReduceOp.MIN else stacked.max(0).values
            self.barrier.wait()
            tensor.copy_(out)

        return reduce


def make_reader(state_slots, all_reduce=lambda tensor, op, *_: None, kv_slots=8192, protect=False):
    """One rank's cache with a pulled 2048-token endpoint whose hit was agreed on every rank.
    ``protect``: SGLANG_QUEUED_KV_PROTECT (a pull without host room waits for it)."""
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    kv_pool, state_pool = SlotPool(kv_slots, 256), SlotPool(state_slots, 1)
    pools = {PoolName.KV: kv_pool, PoolName.MAMBA: state_pool}
    host = SimpleNamespace(
        alloc=lambda n, pool=None, reclaim=None: pools[pool or PoolName.KV].alloc(n),
        free=lambda indices, pool=None: pools[pool or PoolName.KV].free(indices),
        entry_map={PoolName.MAMBA: SimpleNamespace(host_pool=state_pool)},
    )
    queued, revoked = [], []
    cc = SimpleNamespace(
        mem_pool_host=host,
        prefetch_buffer=SimpleNamespace(put=queued.append),
        enqueue_prefetch_io=queued.append,
        prefetch_tokens_occupied=0,
        terminate_prefetch=lambda op: revoked.append("terminated"),
        append_host_mem_release=lambda host_indices=None, extra_pools=None: None,
    )
    # The state pool's prefetch transfer as MambaComponent builds it before the hit is known.
    state = PoolTransfer(name=PoolName.MAMBA, keys=["__placeholder__"], hit_policy=PoolHitPolicy.TRAILING_PAGES)
    handle = radix._host_return_handle("host-return:1:1")
    operation = SimpleNamespace(handle=handle, storage_hit_count=2048, storage_start=0, host_indices=None,
                                pool_transfers=[state], is_terminated=lambda: False)
    poll_misses = []
    cache = SimpleNamespace(
        cache_controller=cc, host_memory_mode="cache", prefetch_threshold=256, page_size=256,
        buffer_pipeline=None, enable_storage_metrics=False, storage_metrics_collector=None,
        components={radix.ComponentType.MAMBA: SimpleNamespace(alloc_prefetch_staging=state_pool.alloc)},
        storage_prefetch_retries=SimpleNamespace(poll_miss=lambda *a: poll_misses.append(a)),
        revoke_pending_prefetch=revoked.append,
        _invalidate_absent_from_hit_query=lambda op: None,
        _account_prefetch_outcome=lambda op, revoked: None,
        evict_host=lambda n, exclude_rid=None: 0,
        _all_reduce=all_reduce,
        _queued_kv_protect_on=lambda: protect,
        _SPACE_RETRY_PASSES=radix.UnifiedRadixCache._SPACE_RETRY_PASSES,
        storage_space_waits={}, storage_space_wait_pass=0, _space_wait_since={},
        _count_prefetch_outcome=lambda key: None,
    )
    cache._wait_for_host_space = lambda *a: radix.UnifiedRadixCache._wait_for_host_space(cache, *a)
    cache._alloc_prefetch_aux_staging = lambda info, tokens: radix.UnifiedRadixCache._alloc_prefetch_aux_staging(
        cache, info, tokens)
    cache.ongoing_prefetch = {handle: radix._OngoingPrefetch(
        anchor_node_id=1, prefetch_key=None, host_indices=None, operation=operation, anchor_lock_params=None,
        comp_xfers={radix.ComponentType.MAMBA: [state]})}

    def admit():
        radix.UnifiedRadixCache._allocate_exact_storage_hit(cache, operation)

    return SimpleNamespace(admit=admit, operation=operation, state=state, kv_pool=kv_pool,
                           state_pool=state_pool, queued=queued, revoked=revoked, cache=cache,
                           poll_misses=poll_misses)


def test_an_admitted_endpoint_stages_a_slot_for_its_state():
    r = make_reader(state_slots=4)
    r.admit()
    assert r.queued == [r.operation] and r.revoked == []
    assert r.operation.host_indices.numel() == 2048
    # The IO thread reads the endpoint's state into this slot (MambaPoolHost.get_page_buffer_meta).
    assert r.state.host_indices is not None, "the state transfer was queued without a host slot"
    assert r.state.host_indices.numel() == 1 and r.state_pool.in_use() == 1


def test_a_rank_without_a_state_slot_revokes_the_endpoint_on_every_rank():
    ranks = Ranks(2)
    readers = [make_reader(state_slots=4, all_reduce=ranks.all_reduce(0)),
               make_reader(state_slots=0, all_reduce=ranks.all_reduce(1))]
    threads = [threading.Thread(target=r.admit) for r in readers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "the ranks fell out of step"
    for r in readers:
        assert r.queued == [] and r.revoked == [r.operation.handle]
        assert r.operation.host_indices is None and r.state.host_indices is None
        assert r.kv_pool.in_use() == 0 and r.state_pool.in_use() == 0


# ---- Pull admission rules of the reader (SGLANG_QUEUED_KV_PROTECT, SGLANG_REPULL_BY_COST,
# SGLANG_PREFETCH_NO_TIMEOUT_AFTER_READS, SGLANG_PREFETCH_SMALL_LANE_PAGES) ----


def test_a_pull_without_host_room_waits_for_room_instead_of_recomputing():
    r = make_reader(state_slots=4, kv_slots=1024, protect=True)
    r.admit()
    assert r.queued == [] and r.revoked == [r.operation.handle] and r.poll_misses == []
    # Issued again with the same span after the retry delay, from its own pass.
    assert r.cache.storage_space_waits == {r.operation.handle.rid: (2048, 8)}
    assert r.kv_pool.in_use() == 0 and r.state_pool.in_use() == 0


def test_without_protection_a_pull_without_host_room_falls_back_to_the_paced_retry():
    r = make_reader(state_slots=4, kv_slots=1024)
    r.admit()
    assert r.revoked == [r.operation.handle] and len(r.poll_misses) == 1
    assert r.cache.storage_space_waits == {}


def test_a_lost_pull_is_pulled_again_only_when_that_beats_prefilling_it():
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    cache = SimpleNamespace(page_size=256)

    def cheaper(missing, prefix):
        return radix.UnifiedRadixCache.repull_cheaper(cache, missing, prefix)

    assert not cheaper(0, 0)
    # 4 pages: 0.39 s to pull, 0.11 s to prefill.
    assert not cheaper(1000, 0)
    # 40 pages: 0.52 s to pull, 1.15 s to prefill.
    assert cheaper(10000, 0)
    # A long local prefix makes the prefill of the same span slower (attention pairs).
    assert not cheaper(3000, 0) and cheaper(3000, 400000)


def make_deadline_rank(rank, ranks, reads_done):
    """One rank's live prefetches whose timeout budget ran out on that rank."""
    operations = [SimpleNamespace(deadline_expired=False, io_reads_done=done) for done in reads_done]
    outcomes = []
    cache = SimpleNamespace(
        prefetch_stop_policy="timeout", pp_rank=0,
        ongoing_prefetch={i: SimpleNamespace(operation=op) for i, op in enumerate(operations)},
        _prefetch_deadline_expired=lambda op: True,
        _all_reduce=ranks.all_reduce(rank),
        _count_prefetch_outcome=outcomes.append,
    )
    return SimpleNamespace(cache=cache, operations=operations, outcomes=outcomes)


def test_a_timeout_spares_a_pull_every_rank_has_read(monkeypatch):
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    monkeypatch.setenv("SGLANG_PREFETCH_NO_TIMEOUT_AFTER_READS", "1")
    ranks = Ranks(2)
    # Pull 0: both ranks read it. Pull 1: rank 1 still reads it.
    tp = [make_deadline_rank(0, ranks, [True, True]), make_deadline_rank(1, ranks, [True, False])]
    threads = [threading.Thread(target=radix.UnifiedRadixCache._vote_prefetch_deadlines, args=(r.cache,))
               for r in tp]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "the ranks fell out of step"
    for r in tp:
        assert [op.deadline_expired for op in r.operations] == [False, True]
        assert r.outcomes == ["timeout_spared_reads_done"]


def test_without_the_switch_a_timeout_ends_a_pull_that_was_read(monkeypatch):
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    monkeypatch.delenv("SGLANG_PREFETCH_NO_TIMEOUT_AFTER_READS", raising=False)
    r = make_deadline_rank(0, Ranks(1), [True])
    radix.UnifiedRadixCache._vote_prefetch_deadlines(r.cache)
    assert r.operations[0].deadline_expired and r.outcomes == []


def test_host_room_leaves_out_device_resident_host_copies_locked_queued_kv_and_pulls_in_flight():
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    root = SimpleNamespace(id=0, key=[], parent=None, evicted=False, deleted=False)
    # n1 is on the device and the host; n2 (host only) holds a queued request's pulled KV.
    n1 = SimpleNamespace(id=1, key=[0] * 1000, parent=root, evicted=False, deleted=False)
    n2 = SimpleNamespace(id=2, key=[0] * 500, parent=n1, evicted=True, deleted=False)
    nodes = {0: root, 1: n1, 2: n2}
    core = SimpleNamespace(root_node=root, node_by_id=nodes.__getitem__, full_host_duplicates={1: n1},
                           _is_settled_full_host_duplicate=lambda node: True)
    slots = SimpleNamespace(num_slots=4096, reserve_slots=512)
    cache = SimpleNamespace(
        tree_core=core,
        host_pool_group=SimpleNamespace(get_pool=lambda name: SimpleNamespace(slot_allocator=slots)),
        queued_prefix_guard=SimpleNamespace(locks={"queued": SimpleNamespace(node_id=2)}),
        ongoing_prefetch={},
        cache_controller=SimpleNamespace(prefetch_tokens_occupied=200),
        storage_space_wait_pass=0, _host_duplicate_tokens_cache=None,
    )
    for name in ("_host_duplicate_tokens", "_count_host_duplicate_tokens", "_queued_kv_union_tokens"):
        setattr(cache, name, getattr(radix.UnifiedRadixCache, name).__get__(cache))
    # 4096 - 512 reserve - 1000 on the device too - 500 locked - 200 in flight = 1884.
    assert radix.UnifiedRadixCache.host_space_ok(cache, 1884)
    assert not radix.UnifiedRadixCache.host_space_ok(cache, 1885)


def test_the_rank0_pull_rules_line_leaves_host_room_equal_on_every_rank():
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    root = SimpleNamespace(id=0, key=[], parent=None, evicted=False, deleted=False)
    n1 = SimpleNamespace(id=1, key=[0] * 1000, parent=root, evicted=False, deleted=False)

    def make_rank(rank0):
        cache = object.__new__(radix.UnifiedRadixCache)
        duplicates = {1: n1}
        slots = SimpleNamespace(num_slots=4096, reserve_slots=512)
        cache.__dict__.update(
            tree_core=SimpleNamespace(root_node=root, node_by_id={0: root, 1: n1}.__getitem__,
                                      full_host_duplicates=duplicates,
                                      _is_settled_full_host_duplicate=lambda node: True),
            host_pool_group=SimpleNamespace(get_pool=lambda name: SimpleNamespace(slot_allocator=slots)),
            queued_prefix_guard=SimpleNamespace(locks={}),
            ongoing_prefetch={},
            cache_controller=SimpleNamespace(prefetch_tokens_occupied=0, prefetch_io_lane_ops=[0, 0]),
            storage_space_wait_pass=0,
            _host_duplicate_tokens_cache=None,
            _pull_rules_last_log=float("-inf"),
            _prefetch_outcome_stats={},
            storage_space_waits={},
            _repull_pending=set(),
            _is_tp_rank0=lambda: rank0,
            _queued_kv_protect_on=lambda: True,
        )
        return cache, duplicates

    ranks = [make_rank(rank == 0) for rank in range(2)]
    for cache, duplicates in ranks:
        cache.tick_space_waits()  # rank 0 logs the pull rules line in this pass
        duplicates.clear()  # later in the pass the device evicts n1: its host copy is host-only now
    # 4096 - 512 reserve = 3584 tokens of room on every rank once n1 left the device.
    assert [cache.host_space_ok(3584) for cache, _ in ranks] == [True, True]


def test_small_pulls_take_their_own_io_lane():
    cc_mod = pytest.importorskip("decoupled_engine.srt.managers.cache_controller")
    cc = SimpleNamespace(small_lane_pages=32, prefetch_buffer=Queue(), prefetch_buffer_small=Queue())
    small, big = SimpleNamespace(hash_value=["h"] * 32), SimpleNamespace(hash_value=["h"] * 33)
    for operation in (small, big):
        cc_mod.HiCacheController.enqueue_prefetch_io(cc, operation)
    assert cc.prefetch_buffer_small.get_nowait() is small and small.io_lane == 1
    assert cc.prefetch_buffer.get_nowait() is big and big.io_lane == 0
    cc.small_lane_pages = 0
    cc_mod.HiCacheController.enqueue_prefetch_io(cc, small)
    assert cc.prefetch_buffer.get_nowait() is small and small.io_lane == 0
