# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""PeerKVServicer serves the recurrent (Mamba/GDN) state of a hybrid model at exact endpoints,
and the reader stages a host slot for that state when it admits the endpoint.

The servicer's own exact-endpoint LOOKUP, lease and delta code runs on CPU host pools: a real
PageSlotAllocator backs the KV anchor, a stand-in with MambaPoolHost's free / lock /
get_page_buffer_meta backs the state pool. The reader side runs
UnifiedRadixCache._allocate_exact_storage_hit on stand-in host pools, one thread per TP rank.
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


def make_servicer():
    s = servicer_mod.PeerKVServicer.__new__(servicer_mod.PeerKVServicer)
    kv, state = KVHost(), StateHost()
    group = SimpleNamespace(entry_map={PoolName.MAMBA: SimpleNamespace(host_pool=state)})
    s.__dict__.update(
        _deltas=Queue(), _shadow={}, _pin_leaks=0, _kv_anchor=kv, _swa_anchor=None,
        _swa_trailing_pages=0, _pool_plan=[("kv", kv, False, True)], _lease_mutex=threading.Lock(),
        _leases={}, _leased_bytes_total=0, _max_leased_bytes=1 << 40, _verify_checksums=False,
        _poison_installed=False, _lookup_deadline=False, _demote_tick=None, _touch_outbox=None,
        _demote_outbox=None, _trace_file=None, _te_endpoint="owner:1", _notice_fields=False,
        _late_at_start=0, _late_at_grant=0, _expiry_cooling_s=0.0, _push_fast=False,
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


def make_reader(state_slots, all_reduce=lambda tensor, op, *_: None):
    """One rank's cache with a pulled 2048-token endpoint whose hit was agreed on every rank."""
    radix = pytest.importorskip("decoupled_engine.srt.mem_cache.unified_radix_cache")
    kv_pool, state_pool = SlotPool(8192, 256), SlotPool(state_slots, 1)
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
        prefetch_tokens_occupied=0,
        terminate_prefetch=lambda op: revoked.append("terminated"),
        append_host_mem_release=lambda host_indices=None, extra_pools=None: None,
    )
    # The state pool's prefetch transfer as MambaComponent builds it before the hit is known.
    state = PoolTransfer(name=PoolName.MAMBA, keys=["__placeholder__"], hit_policy=PoolHitPolicy.TRAILING_PAGES)
    handle = radix._host_return_handle("host-return:1:1")
    operation = SimpleNamespace(handle=handle, storage_hit_count=2048, host_indices=None,
                                pool_transfers=[state], is_terminated=lambda: False)
    cache = SimpleNamespace(
        cache_controller=cc, host_memory_mode="cache", prefetch_threshold=256, page_size=256,
        buffer_pipeline=None, enable_storage_metrics=False, storage_metrics_collector=None,
        components={radix.ComponentType.MAMBA: SimpleNamespace(alloc_prefetch_staging=state_pool.alloc)},
        storage_prefetch_retries=SimpleNamespace(poll_miss=lambda *a: None),
        revoke_pending_prefetch=revoked.append,
        _invalidate_absent_from_hit_query=lambda op: None,
        _account_prefetch_outcome=lambda op, revoked: None,
        evict_host=lambda n, exclude_rid=None: 0,
        _all_reduce=all_reduce,
    )
    cache._alloc_prefetch_aux_staging = lambda info, tokens: radix.UnifiedRadixCache._alloc_prefetch_aux_staging(
        cache, info, tokens)
    cache.ongoing_prefetch = {handle: radix._OngoingPrefetch(
        anchor_node_id=1, prefetch_key=None, host_indices=None, operation=operation, anchor_lock_params=None,
        comp_xfers={radix.ComponentType.MAMBA: [state]})}

    def admit():
        radix.UnifiedRadixCache._allocate_exact_storage_hit(cache, operation)

    return SimpleNamespace(admit=admit, operation=operation, state=state, kv_pool=kv_pool,
                           state_pool=state_pool, queued=queued, revoked=revoked)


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
