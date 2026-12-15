# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Exercise the symmetric import walk with different allocator capacities on four TP ranks."""

from array import array
from datetime import timedelta
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation import decode
from decoupled_engine.srt.disaggregation.late_d import (
    ADMITTED,
    HELD,
    LateDConfig,
    LateDDecode,
)
from decoupled_engine.srt.disaggregation.symmetric.consensus import RankConsensus
from decoupled_engine.srt.disaggregation.symmetric.import_queue import ImportQueue
from decoupled_engine.srt.disaggregation.symmetric.late_d_sym import SymReaderPort
from decoupled_engine.srt.managers.schedule_batch import Req
from decoupled_engine.srt.sampling.sampling_params import SamplingParams


def _run_walk(rank, init_file):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=8),
    )
    try:
        _check_walk(rank)
    finally:
        dist.destroy_process_group()


def _check_walk(rank):
    capacities = {"kv": 130048 if rank >= 2 else 65536, "row": 2}
    begun = []
    consensus = RankConsensus(dist.group.WORLD, 4)
    queue = ImportQueue(
        SimpleNamespace(begin_import=lambda mark, rid, pages: begun.append(rid)),
        num_active_reqs=lambda: 0,
        stream_output=lambda *args: None,
        req_to_token_pool=SimpleNamespace(
            available_size=lambda: capacities["row"], req_to_token=torch.empty(0)
        ),
        token_to_kv_pool_allocator=SimpleNamespace(
            available_size=lambda: capacities["kv"]
        ),
        tree_cache=SimpleNamespace(evictable_size=lambda: 0),
        metadata_buffers=None,
        req_to_metadata_buffer_idx_allocator=None,
        num_reserved_decode_tokens=0,
        max_total_num_tokens=140000,
        page_size=256,
        rank_consensus=consensus,
        prefix_reuse=False,
        budget_fraction=0,
        swa_tail_import=False,
    )
    port = SymReaderPort(queue, is_leader=rank == 0)
    late = LateDDecode(port, LateDConfig(claim_iters=1))
    queue.enable_late_d(late, port, aux_reserve=0)

    def request(room, length):
        req = Req(
            rid=f"import-{room}",
            origin_input_text="",
            origin_input_ids=array("q", [1]) * length,
            sampling_params=SamplingParams(temperature=0, max_new_tokens=4),
        )
        req.import_mark = SimpleNamespace(
            transfer_id=room, expected_tokens=length, owner_addr="P"
        )
        return req

    long = request(1, 73984)
    queue.add(long)
    assert queue.admit_pending() == 0 and consensus.stats_rounds == 0  # all DEFERRED
    queue.pending[0].late_d_state = ADMITTED
    queue.pending[0].late_d_admit_order = 1

    # Cross the ordinary next-tick request broadcast after each fit decision. Without
    # group admission, ranks 2/3 enter _reserve_state_slots and ranks 0/1 reach this broadcast.
    def tick(expected):
        admitted = queue.admit_pending()
        dist.broadcast(torch.tensor([0], dtype=torch.int32), src=0)
        assert admitted == expected

    tick(0)
    assert queue.pending[0].late_d_state == HELD and not begun
    tick(0)
    assert late.claim is queue.pending[0] and late.claim_memory_blocked

    capacities["kv"] = 130048
    capacities["row"] = int(rank >= 2)
    tick(0)
    assert queue.stats_late_gate["no_req_slot"] == 1 and not begun

    # The advertised capacity can be adequate, yet allocating the fresh suffix can
    # fail. No BEGIN is visible and every rank must release its row and any new pages.
    capacities["row"] = 2
    queue.export_aux_reserve = 1
    queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
        available_size=lambda: 1 if rank < 2 else 2
    )
    tick(0)
    assert queue.stats_late_gate["no_aux"] == 1 and not begun
    queue.req_to_metadata_buffer_idx_allocator = None
    rows, pages, states = set(), set(), set()

    def alloc_row(reqs):
        [req] = reqs
        assert not rows and req.req_pool_idx is None
        assert not states
        rows.add(1)
        states.add(1)
        req.kv.mamba_pool_idx = torch.tensor(1)
        req.req_pool_idx = 1
        return [1]

    def free_row(req):
        rows.remove(req.req_pool_idx)
        req.req_pool_idx = None

    def free_mamba(req):
        states.remove(req.kv.mamba_pool_idx.item())
        req.kv.mamba_pool_idx = None

    def allocate(allocator, *, req, **kwargs):
        if rank < 2 and not allow_everywhere:
            return None
        pages.add(1)
        return torch.tensor([1])

    def free_pages(loc):
        pages.remove(int(loc.item()))

    queue.req_to_token_pool.alloc = alloc_row
    queue.req_to_token_pool.free = free_row
    queue.req_to_token_pool.free_mamba_cache = free_mamba
    queue.req_to_token_pool.write = lambda *_: None
    queue.token_to_kv_pool_allocator.free = free_pages
    queue._local_state_indices = lambda *_: {}
    allow_everywhere = False
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(decode, "alloc_for_decode_prealloc", allocate)
        tick(0)
        assert not rows and not pages and not states and not begun
        assert long.req_pool_idx is None and not long.kv.holds_mamba
        assert long.kv_committed_len == long.kv.kv_allocated_len == 0
        assert queue.stats_prealloc_retries == 1
        allow_everywhere = True
        tick(1)
    assert rows == pages == states == {1}
    assert not queue.pending and set(queue.active) == {1} and begun == ["import-1"]
    rounds = consensus.stats_rounds
    tick(0)
    assert consensus.stats_rounds == rounds

    # Several held entries consume one budget vote until the allocator changes.
    capacities["kv"] = 0
    for room in (2, 3):
        queue.add(request(room, 2048))
        queue.pending[-1].late_d_state = ADMITTED
        queue.pending[-1].late_d_admit_order = room
    tick(0)
    assert consensus.stats_rounds == rounds + 1
    assert all(entry.late_d_state == HELD for entry in queue.pending)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU TP requires Gloo")
def test_four_ranks_retry_and_commit_the_same_import(tmp_path):
    torch.multiprocessing.start_processes(
        _run_walk,
        args=(str(tmp_path / "store"),),
        nprocs=4,
        join=True,
        start_method="fork",
    )


def _run_recompute(rank, init_file):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=12),
    )
    try:
        _check_recompute(rank)
    finally:
        dist.destroy_process_group()


def _check_recompute(rank):
    from collections import Counter
    from types import MethodType
    from decoupled_engine.srt.disaggregation.symmetric.recompute import (
        RecomputeAdmission,
    )
    from decoupled_engine.srt.disaggregation.symmetric.scheduler_mixin import (
        SchedulerSymmetricMixin,
    )
    from decoupled_engine.srt.managers.schedule_batch import MultimodalInputs
    from decoupled_engine.srt.managers import scheduler as scheduler_module
    from decoupled_engine.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from decoupled_engine.srt.managers.scheduler import Scheduler
    from decoupled_engine.srt.mem_cache.base_prefix_cache import MatchResult

    state = dict(rows=1, kv=True, device=8, host_aux=False, pages=1000, states=10)
    evictions = []
    slots, locks = set(), []

    def alloc(_):
        assert not slots
        slots.add(1)
        return torch.tensor([1])

    allocator = SimpleNamespace(
        alloc=alloc,
        schedulable_available_size=lambda: state["states"],
        free=lambda t: slots.remove(t.item()),
        alloc_group_begin=lambda n: None,
        alloc_group_end=lambda: None,
    )

    def match(params):
        prefix = min(len(params.key), state["device"])
        root_or_leaf = prefix
        aux = int(bool(prefix) and state["host_aux"])
        if params.cow_mamba and prefix and not aux:
            if not params.req.kv.holds_mamba:
                params.req.kv.mamba_pool_idx = alloc(1)[0]
            params.req.kv.mamba_cow_src_index = torch.tensor(75)
            if state.get("cow_changed"):
                prefix = root_or_leaf = 0
        return MatchResult(
            prefix, root_or_leaf, root_or_leaf, root_or_leaf, mamba_host_hit_length=aux
        )

    def evict(params):
        evictions.append((params.num_tokens, params.mamba_num))
        if state.get("reclaim"):
            state["pages"] += params.num_tokens
            state["states"] += params.mamba_num

    def lock(node):
        handle = object()
        locks.append(handle)
        return handle

    cache = SimpleNamespace(
        match_prefix=match,
        supports_mamba=lambda: True,
        symmetric_decode_capacity=object(),
        evict_for_alloc=evict,
        swa_reprefill_tail_tokens=lambda req: 0,
        disable=False,
        lock=lock,
        unlock=locks.remove,
        buffer_pipeline=None,
        storage_prefetch_retries=None,
    )
    token_pool = SimpleNamespace(
        page_size=1,
        available_size=lambda: state["pages"],
        request_slot_reserve=lambda **kw: 0,
    )

    class Adder(PrefillAdder):
        def __init__(
            self, page, tree, allocator, running, ratio, limit, chunk, *args, **kwargs
        ):
            self.page_size = self.per_req_token_overhead = page
            self.mamba_chunk_grid = 1
            self.tree_cache, self.running_batch, self.token_to_kv_pool_allocator = (
                tree,
                running,
                allocator,
            )
            self.can_run_list, self.preempt_list, self.load_back_stats = (
                [],
                [],
                Counter(),
            )
            self.new_chunked_req = self.chunked_req_limit = None
            self.rem_chunk_tokens, self.rem_input_tokens = chunk, limit
            self.kv_shard_granule = self._mamba_slot_cost = 0
            self.kv_shard_scratch_spec = self._pear_gdn_slots = self.rem_mamba_slots = (
                None
            )
            self.dllm_config = self.prefill_delayer_single_pass = (
                self.prefill_max_requests
            ) = None
            self.exact_chunk_fill = False
            self.memory_budget = SimpleNamespace(
                remaining_total=10000,
                remaining_current=10000,
                available_chunk_tokens=lambda c: c if state["kv"] else None,
                check_prefill=lambda **kw: (state["kv"], kw["chunk_limit"]),
                fit_chunk=lambda **kw: kw["chunk_limit"],
            )

        def _update_prefill_budget(self, *args, **kwargs):
            pass

        def _account_prefill_cache_admission(self, *args):
            pass

        def _check_prefill_tile_budget(self, n):
            return None

        def _replay_len(self, req, prefix):
            return 0

        def budget_state(self):
            return AddReqResult.CONTINUE

    def make_request(rid, prompt_len=94):
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", range(prompt_len)),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=8),
        )
        req.output_ids.extend([80, 75])
        req.is_retracted = req.retracted_stain = True
        req.import_mark = object()
        positions = torch.arange(prompt_len).expand(3, -1).clone()
        positions[1, 10:14] = torch.tensor([10, 10, 11, 11])
        positions[2, 10:14] = torch.tensor([10, 11, 10, 11])
        req.multimodal_inputs = MultimodalInputs(mm_items=[], mrope_positions=positions)
        return req

    req = make_request("retracted-D")
    group = RankConsensus(dist.group.WORLD, 4)
    running = SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: True)
    sched = SimpleNamespace(
        waiting_queue=[],
        chunked_req=None,
        tree_cache=cache,
        _abort_on_queued_limit=lambda req: False,
        _prefetch_kvcache=lambda req: None,
        import_queue=SimpleNamespace(consensus=group, late_d=None),
        req_to_token_pool=SimpleNamespace(
            mamba_allocator=allocator, mamba_initial_tracking_slots=2
        ),
        token_to_kv_pool_allocator=token_pool,
        enable_priority_preemption=False,
        is_hybrid_swa=False,
        min_free_slots_delayer=None,
        grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
        policy=SimpleNamespace(
            calc_priority=lambda *a, **kw: None,
            shortest_prefill_chunk_limit=lambda r, w, b, p: b,
        ),
        processed_tokens_counter=0,
        chunked_prefill_size=32,
        dynamic_chunk_sizer=None,
        page_size=1,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=None, prefill_aware_swa=False)
        ),
        new_token_ratio_tracker=SimpleNamespace(current=1.0),
        max_prefill_tokens=256,
        is_mixed_chunk=False,
        priority_scheduling_preemption_threshold=0,
        max_prefill_bs=1,
        max_running_requests=4,
        dllm_config=None,
        enable_lora=False,
        enable_hicache_storage=False,
        enable_lmcache=False,
        truncation_align_size=None,
        load_back_admission_stats=Counter(),
        prefill_delayer=None,
        enable_hierarchical_cache=False,
        enable_unified_cache_external_linker=False,
        enable_overlap=False,
        model_config=None,
        spec_algorithm=None,
        hisparse_coordinator=None,
        enable_priority_scheduling=False,
        load_inquirer=SimpleNamespace(_get_num_pending_tokens=lambda **kw: 0),
        get_prefill_adder_class=lambda: Adder,
        get_num_allocatable_reqs=lambda *args, **kw: state["rows"],
    )
    sched._symmetric_materialize_images = MethodType(
        SchedulerSymmetricMixin._symmetric_materialize_images, sched
    )
    sched._sym_recover_deferred_images = MethodType(
        SchedulerSymmetricMixin._sym_recover_deferred_images, sched
    )
    register = MethodType(SchedulerSymmetricMixin.symmetric_add_request, sched)
    register(req, is_retracted=True)
    assert req.import_mark is None and sched._symmetric_recompute_pending == {
        req.rid: req
    }
    cache.req_to_token_pool = sched.req_to_token_pool
    sched._get_new_batch_prefill_raw = MethodType(
        Scheduler._get_new_batch_prefill_raw, sched
    )
    sched._revert_unadded_mamba = MethodType(Scheduler._revert_unadded_mamba, sched)

    def fake_batch(reqs, *args, **kw):
        return SimpleNamespace(reqs=reqs, prepare_for_extend=lambda: None)

    def tick(expected):
        vote = RecomputeAdmission.begin(sched)
        ret = Scheduler.get_new_batch_prefill(sched, running, recompute=vote)
        batch = ret.batch_to_run
        # A failed attempt is remembered for SGLANG_SYMMETRIC_RECOMPUTE_RETRY_PASSES.
        assert (getattr(sched, "_sym_recompute_failed", None) is None) == (batch is not None)
        actual = (
            None
            if batch is None
            else (batch.reqs[0].prefix_len, batch.reqs[0].extend_end)
        )
        dist.broadcast(torch.tensor([0], dtype=torch.int32), src=0)
        assert actual == expected
        prompt_len = len(req.origin_input_ids)
        assert req.multimodal_inputs.mrope_positions.shape == (3, prompt_len + 2)
        assert (
            req.multimodal_inputs.mrope_positions[:, -2:].tolist()
            == [[prompt_len, prompt_len + 1]] * 3
        )
        assert req.multimodal_inputs.mrope_positions[:, 10:14].tolist() == [
            [10, 11, 12, 13],
            [10, 10, 11, 11],
            [10, 11, 10, 11],
        ]
        if batch is not None:
            req.prefix_len = (
                req.extend_end
            )  # scheduler checkpoints the previous chunk here

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            scheduler_module,
            "get_schedule",
            lambda: SimpleNamespace(prefill_max_requests=None),
        )
        patch.setattr(
            scheduler_module.ScheduleBatch, "init_new", staticmethod(fake_batch)
        )
        patch.setattr(
            scheduler_module.PrefillStats,
            "from_adder",
            staticmethod(lambda *args, **kwargs: None),
        )
        # An early return before a local prefill adder meets the peers' shape vote.
        state["rows"] = int(rank != 2)
        tick(None)
        assert not locks and not slots and sched.waiting_queue == [req]
        # All rows exist. A single allocator still cannot afford the new EXTEND.
        state.update(rows=1, kv=rank != 1)
        tick(None)
        assert not locks and not slots and sched.chunked_req is None
        # Every rank makes the same physical reclaim request. A short rank
        # must not fall into prepare_for_extend's fail-loud row/state allocation.
        state.update(
            kv=True, pages=3 if rank == 3 else 1000, states=0 if rank == 1 else 10
        )
        tick(None)
        assert evictions == [(30, 3)] and not locks and not slots
        assert req.kv.mamba_cow_src_index is None and req.kv.cache_protected_len == 0
        state.update(pages=1000, states=10)
        # A rank can match attention pages while its auxiliary state is on the host.
        state.update(kv=True, host_aux=rank == 3)
        tick(None)
        assert req._sym_recompute_cold and not locks and not slots
        state.update(host_aux=False, device=8 if rank < 2 else 16)
        tick((0, 32))
        assert len(locks) == 1 and not sched.waiting_queue and sched.chunked_req is req
        # An existing chunk keeps its lock and old end as a short rank defers.
        state["kv"] = rank != 2
        tick(None)
        assert len(locks) == 1 and req.extend_end == 32 and sched.chunked_req is req
        # Different available chunk lengths are retried at the common safe bound.
        state["kv"] = True
        sched.chunked_prefill_size = 16 if rank == 0 else 32
        tick(None)
        assert req._sym_recompute_chunk_limit == 16 and req.extend_end == 32
        tick((32, 48))
        sched.chunked_prefill_size = 64
        tick((48, 96))
        assert not sched._symmetric_recompute_pending and sched.chunked_req is None
        assert len(locks) == 1
        cache.unlock(req.lock)
        # Different local hits can reuse a common device checkpoint. A warm
        # retry preserves the original axes and releases its private GDN state
        # on WAIT, then retains that state when the EXTEND is committed.
        req = make_request("warm-D")
        register(req, is_retracted=True)
        sched.chunked_prefill_size = 128
        state.update(kv=rank != 2, device=8 if rank < 2 else 16)
        tick(None)
        assert not slots and not locks
        state.update(kv=True, reclaim=True, pages=3 if rank == 2 else 1000)
        tick((8, 96))
        assert evictions[-1] == (86, 0)
        assert (
            slots == {1} and len(locks) == 1 and req.kv.mamba_cow_src_index.item() == 75
        )
        cache.unlock(req.lock)
        allocator.free(req.kv.mamba_pool_idx)
        # One rank invalidates its candidate while binding the private COW.
        # Every rank rolls its private slot and temporary prefix pin back before
        # the next ordinary input broadcast. The accepted retry starts cold.
        req = make_request("changed-D")
        register(req, is_retracted=True)
        state.update(cow_changed=rank == 1, reclaim=False, pages=1000)
        tick(None)
        assert not slots and not locks and req.kv.mamba_cow_src_index is None
        assert req._sym_recompute_cold and req.kv.cache_protected_len == 0
        state["cow_changed"] = False
        tick((0, 96))
        cache.unlock(req.lock)
        # The scheduler's broadcast abort removed the queued request. Its
        # pending marker cannot recreate it or leak the previous attempt.
        req = make_request("aborted-D")
        register(req, is_retracted=True)
        sched.waiting_queue.remove(req)
        assert RecomputeAdmission.begin(sched) is None
        assert not sched._symmetric_recompute_pending and not locks and not slots
        # An optimistic logical budget can only reclaim ten physical token
        # slots on one rank. The next pass consumes the shared nine-token chunk.
        req = make_request("small-pool-D")
        register(req, is_retracted=True)
        state.update(device=0, pages=10 if rank == 0 else 1000, states=10)
        tick(None)
        assert req._sym_recompute_chunk_limit == 9 and not locks and not slots
        tick((0, 9))
        state["pages"] = 1000
        tick((9, 96))
        cache.unlock(req.lock)
        # The production divergence had 72,448 prefix tokens and an 845-token
        # local EXTEND with 256-token KV pages. The short rank holds every
        # peer for that exact shape, then all four admit the same final tail.
        req = make_request("long-D", prompt_len=73_291)
        register(req, is_retracted=True)
        sched.page_size = token_pool.page_size = 256
        sched.chunked_prefill_size = 8_192
        state.update(device=72_448, pages=100_000, states=10, rows=int(rank != 1))
        tick(None)
        assert not slots and not locks
        state["rows"] = 1
        tick((72_448, 73_293))
        cache.unlock(req.lock)
        allocator.free(req.kv.mamba_pool_idx)
        # Detect a different ID even with the same byte lengths before any forward.
        req = make_request("bad-A" if rank == 3 else "bad-B")
        register(req, is_retracted=True)
        with pytest.raises(RuntimeError, match="different local recompute requests"):
            RecomputeAdmission.begin(sched)
        sched.waiting_queue.clear()
        sched._symmetric_recompute_pending.clear()
        # Exercise the normal scheduler entry point and its decode fallback.
        resident = SimpleNamespace(
            reqs=[object()],
            batch_is_full=False,
            batch_size=lambda: 1,
            filter_batch=lambda: None,
            is_empty=lambda: False,
            is_prefill_only=False,
        )
        sched.scheduler_stage_metrics = None
        sched.process_pending_chunked_abort = lambda: None
        sched._process_hicache_events = lambda: None
        sched.enable_hisparse = sched.require_mlp_sync = False
        sched.disaggregation_mode = scheduler_module.DisaggregationMode.SYMMETRIC
        sched.symmetric_pre_schedule = lambda batch: batch
        sched.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch, **kw: batch,
            maybe_convert_decode_to_extend=lambda batch: batch,
        )
        sched._arm_prefill_decode_interval = lambda batch: None
        sched.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, **kw: batch
        )
        sched.update_running_batch = lambda batch: batch
        sched.get_new_batch_prefill = MethodType(Scheduler.get_new_batch_prefill, sched)
        patch.setattr(scheduler_module, "set_schedule_time_batch", lambda batch: None)
        sched._should_defer_prefill = lambda batch: False
        rounds = group.stats_rounds
        for _ in range(3):
            assert (
                Scheduler.get_next_batch_to_run(sched, resident, None).batch_to_run
                is resident
            )
        assert group.stats_rounds == rounds
        req = make_request("cadence-D")
        register(req, is_retracted=True)
        sched._should_defer_prefill = lambda batch: rank == 2
        assert (
            Scheduler.get_next_batch_to_run(sched, resident, None).batch_to_run
            is resident
        )
        assert group.stats_rounds == rounds + 1 and sched.waiting_queue == [req]
        dist.broadcast(torch.tensor([0], dtype=torch.int32), src=0)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU TP requires Gloo")
def test_four_ranks_readmit_the_same_local_recompute(tmp_path):
    torch.multiprocessing.start_processes(
        _run_recompute,
        args=(str(tmp_path / "store"),),
        nprocs=4,
        join=True,
        start_method="fork",
    )


def test_failed_recompute_retries_after_a_request_leaves(monkeypatch):
    from decoupled_engine.srt.managers.scheduler import (
        _symmetric_recompute_gate_key,
        _symmetric_recompute_gated,
    )

    sched = SimpleNamespace(chunked_req=None, _sym_recompute_epoch=3, _sym_pass_no=10)
    pending = {"a": object()}

    def gated():
        return _symmetric_recompute_gated(sched, pending)

    monkeypatch.setenv("SGLANG_SYMMETRIC_RECOMPUTE_RETRY_PASSES", "4")
    assert not gated()  # no failed attempt yet
    sched._sym_recompute_failed = (_symmetric_recompute_gate_key(sched, pending), 10)
    sched._sym_pass_no = 11
    assert gated()  # nothing changed since the failure
    sched._sym_pass_no = 14
    assert not gated()  # retry after the configured number of passes
    sched._sym_pass_no = 12
    sched._sym_recompute_epoch = 4
    assert not gated()  # a request left the running batch
    sched._sym_recompute_epoch = 3
    pending["b"] = object()
    assert not gated()  # another request was retracted
    del pending["b"]
    sched.chunked_req = object()
    assert not gated()  # a recompute chunk in progress always continues
    sched.chunked_req = None
    assert gated()
    monkeypatch.setenv("SGLANG_SYMMETRIC_RECOMPUTE_RETRY_PASSES", "0")
    assert not gated()  # off: retry in every pass


def _run_image_recovery(rank, init_file, outcome):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        _check_image_recovery(rank, outcome)
    finally:
        dist.destroy_process_group()


def _check_image_recovery(rank, outcome):
    import os
    import threading
    from types import MethodType

    from decoupled_engine.srt.disaggregation.symmetric.scheduler_mixin import (
        SchedulerSymmetricMixin,
    )
    from decoupled_engine.srt.managers.schedule_batch import (
        MultimodalDataItem,
        MultimodalInputs,
    )
    from decoupled_engine.srt.multimodal.modality import Modality

    os.environ["SGLANG_SYMMETRIC_ASYNC_IMAGE_RECOVERY"] = "1"
    req = Req(
        rid="retracted-with-images",
        origin_input_text="",
        origin_input_ids=array("q", range(64)),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=8),
    )
    req.import_mark = object()
    image = MultimodalDataItem(
        modality=Modality.IMAGE,
        model_specific_data={
            "prepared_image_source": "tokenizer",
            "image_config": {"layout_type": "qwen3_5"},
        },
    )
    req.multimodal_inputs = MultimodalInputs(mm_items=[image])
    released = threading.Event()  # this rank's background recovery may finish

    def recover(sched, r):
        assert released.wait(30)
        return not (outcome == "fail" and rank == 2)

    from decoupled_engine.srt.disaggregation.symmetric import scheduler_mixin

    scheduler_mixin._recover_images = recover  # this forked rank only

    aborted = []
    sched = SimpleNamespace(
        waiting_queue=[],
        tree_cache=SimpleNamespace(symmetric_decode_capacity=object()),
        _abort_on_queued_limit=lambda r: False,
        _prefetch_kvcache=lambda r: None,
        import_queue=SimpleNamespace(consensus=RankConsensus(dist.group.WORLD, 4)),
        output_streamer=SimpleNamespace(stream_output=lambda reqs, lp: aborted.extend(reqs)),
    )
    for name in ("_symmetric_start_image_recovery", "symmetric_poll_image_recoveries"):
        setattr(sched, name, MethodType(getattr(SchedulerSymmetricMixin, name), sched))

    MethodType(SchedulerSymmetricMixin.symmetric_add_request, sched)(req, is_retracted=True)
    # The loop goes on: the request waits outside the queue and the recompute registry.
    assert sched.waiting_queue == [] and sched._symmetric_recompute_pending == {}
    # Every rank but rank 1 finishes its recovery first.
    if rank != 1:
        released.set()
        sched._sym_image_recoveries[0][2].result(30)
    sched.symmetric_poll_image_recoveries()
    if outcome == "fail":
        # Rank 2 failed: every rank aborts at this vote, rank 1 still recovering included.
        assert aborted == [req] and req.finished_reason is not None
        assert sched.waiting_queue == [] and sched._symmetric_recompute_pending == {}
        released.set()
        return
    # Rank 1 has not finished: every rank keeps waiting.
    assert sched.waiting_queue == [] and not aborted
    released.set()
    sched._sym_image_recoveries[0][2].result(30)
    sched.symmetric_poll_image_recoveries()
    assert sched.waiting_queue == [req] and not aborted
    assert sched._symmetric_recompute_pending == {req.rid: req}
    assert sched._sym_image_recoveries == []


@pytest.mark.parametrize("outcome", ["ok", "fail"])
def test_four_ranks_recover_retracted_images_off_the_loop(tmp_path, outcome):
    torch.multiprocessing.start_processes(
        _run_image_recovery,
        args=(str(tmp_path / "store"), outcome),
        nprocs=4,
        join=True,
        start_method="fork",
    )
