# SPDX-License-Identifier: MIT
"""Drive the real PEAR FULL/Mamba radix and peer lease with separate host pools."""

import ctypes
import logging
from array import array
from collections import Counter
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
from decoupled_engine.srt.mem_cache.base_prefix_cache import InsertParams
from decoupled_engine.srt.mem_cache.hicache_storage import PoolName
from decoupled_engine.srt.mem_cache.pear_input_host_mirror import PearInputHostMirror
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
from decoupled_engine.srt.mem_cache.storage.peer_kv.peer_kv_backend import PeerKVBackend
from test_pear_gdn_cache import FULL, MAMBA, Tree, device, rules  # noqa: F401
from test_peer_kv_mamba import PAGE, KVHost, make_servicer, store_pages


def test_source_lease_reads_both_pools_without_a_gdn_endpoint_and_rejects_old_epoch():
    # Use the actual generation-checked owner, lease and segmented reader.
    # Only the byte-transport syscall is replaced with CPU memmove.
    owner, target, _ = make_servicer()
    draft = KVHost()
    owner._pool_plan.append(("draft", draft, False, True))
    owner._budget_precheck = False
    owner._budget_partial_grant = False
    owner.mirror_cache_epoch = lambda: "boot:1"
    pages = store_pages(owner, target, ["a", "b"])
    for i, indices in enumerate(pages):
        start, end = int(indices[0]) * 8, (int(indices[-1]) + 1) * 8
        target.buffer[start:end] = 31 + i
        draft.buffer[start:end] = 71 + i
    msg = {"hashes": ["a", "b", "missing"], "expected_owner_cache_epoch": "boot:0"}
    assert owner._handle_lookup(msg)["ok"] is False
    assert owner._leases == {}
    msg["expected_owner_cache_epoch"] = "boot:1"
    reply = owner._handle_lookup(msg)
    assert reply["num_pages"] == 2
    assert set(reply["pools"]) == {"kv", "draft"}
    reader = object.__new__(PeerKVBackend)
    ct = Counter()

    def read(session_id, local_ptrs, remote_ptrs, lengths):
        for local, remote, size in zip(local_ptrs, remote_ptrs, lengths, strict=True):
            ctypes.memmove(local, remote, size)
            ct["bytes"] += size
        return True

    reader._ensure_te = lambda: SimpleNamespace(batch_read=read)
    lease = SimpleNamespace(
        pools=reply["pools"], te_endpoint="src", sums=None, poison_check=False
    )
    for name, value in [("kv", 31), ("draft", 71)]:
        out = torch.zeros((2, PAGE * 8), dtype=torch.uint8)
        assert reader._read_pages(
            lease=lease,
            pool_name=name,
            page_idxs=[0, 1],
            local_ptrs=[out[0].data_ptr(), out[1].data_ptr()],
            local_sizes=[PAGE * 8] * 2,
        )
        assert out[0].tolist() == [value] * (PAGE * 8)
        assert out[1].tolist() == [value + 1] * (PAGE * 8)
    assert ct["bytes"] == 4 * PAGE * 8
    owner._release_lease(reply["lease_id"], reason="release", complete=True)
    assert owner._leases == {} and owner._leased_bytes_total == 0


def setup_mirror(monkeypatch, tree, loaded):
    c, core = tree.cache, tree.core
    tree.core.enable_hicache = True
    core.write_through_threshold = 1
    c.prefetch_threshold = 1
    sizes = {PoolName.KV: 8, PoolName.DRAFT: 3}
    c.host_pool_group = SimpleNamespace(
        get_pool=lambda n: SimpleNamespace(size_per_token=sizes[n])
    )
    c.cache_controller = SimpleNamespace(prefetch_rate_limited=lambda: False)
    c.ongoing_prefetch = {}
    c.prefetch_loaded_tokens_by_reqid = {}
    c.prefetch_loaded_storage_start_by_reqid = {}
    c.pear_input_host_mirror = mirror = PearInputHostMirror(c)
    c._has_tp_peers = lambda: False
    cleared, starts, local = [], [], []
    monkeypatch.setattr(c, "release_aborted_request", cleared.append)

    def read(handle, anchor_id, tokens, **kw):
        assert kw["kv_pull_hint"] == {
            "source_servicer_addr": "p:31200",
            "owner_cache_epoch": "boot:4",
            "allow_gpu_export": False,
        }
        assert kw["pear_input_full_only"] and kw["extra_key"] is None
        starts.append(list(tokens))
        if loaded:
            indices = torch.arange(len(tokens), dtype=torch.int64) + 10000
            result = core.insert_host(
                anchor_id, RadixKey(tokens[:loaded]), indices[:loaded], ["h"] * loaded
            )
            c._apply_cache_actions(result.cache_actions)
            c.prefetch_loaded_tokens_by_reqid[handle] = loaded - result.prefix_len

    def write(node_id, device_indices, comps, sidecars):
        local.append(
            (
                node_id,
                len(device_indices),
                sum(len(x.device_indices) for x in comps.get(MAMBA, [])),
            )
        )
        for transfers in comps.values():
            for transfer in transfers:
                transfer.host_indices = transfer.device_indices.clone() + 400
        return device_indices.clone() + 1000

    monkeypatch.setattr(c, "prefetch_from_storage", read)
    monkeypatch.setattr(c, "_execute_kv_backup", write)
    monkeypatch.setattr(c, "_build_backup_sidecar", lambda *a: [])
    # No CUDA DMA is enqueued in the CPU fixture; commit/lock tracking remains real.
    return mirror, starts, local, cleared


def import_insert(cache, params, source):
    req = SimpleNamespace(rid=source[-2], pear_input_mirror_source=source)
    results = []

    def checkpoint(request, c):
        results.append(
            c.insert(params, mirror_capture=request.pear_input_mirror_capture)
        )

    cache.pear_input_host_mirror.checkpoint_import(req, checkpoint)
    return results[0]


@pytest.mark.parametrize("loaded", [0, 4, 8])
@pytest.mark.usefixtures("rules")
def test_radix_backup_after_miss_partial_or_full(monkeypatch, loaded, caplog):
    tree = Tree()
    c = tree.cache
    tokens = list(range(8))
    mirror, starts, local, cleared = setup_mirror(monkeypatch, tree, loaded)
    src = ("p:31200", "boot:4", 0xAB, 2, "request", len(tokens))
    value = tree.allocator.alloc(len(tokens))
    params = InsertParams(key=RadixKey(array("q", tokens)), value=value)
    params.mamba_value = tree.pool.mamba_allocator.alloc(1)
    with caplog.at_level(logging.INFO):
        result = import_insert(c, params, src)
        assert mirror.job is not None and local == []
        tip = tree.core.node_by_id(result.last_device_node)
        assert not tip.backuped and tip.component_data[MAMBA].host_value is None
        for _ in range(17):
            mirror.advance()
    assert mirror.job is None and len(cleared) == 1
    assert len(starts) == (1 if loaded else 2)
    assert all(s == tokens for s in starts)
    assert sum(n for _, n, _ in local) == len(tokens) - loaded
    assert sum(n for _, _, n in local) == 1
    assert tip.backuped and tip.component_data[MAMBA].host_value is not None
    record = next(
        r.getMessage()
        for r in caplog.records
        if "PEAR_INPUT_HOST_MIRROR" in r.getMessage()
    )
    assert f"target_committed_bytes={loaded * 8} " in record
    assert f"draft_committed_bytes={loaded * 3} " in record
    assert f"local_d2h_pages={8 - loaded} " in record
    assert "local_gdn_d2h_slots=1" in record
    if loaded:
        host_node = tree.node_at(tokens[:loaded])
        assert host_node.component_data[FULL].host_value.tolist() == list(
            range(10000, 10000 + loaded)
        )


@pytest.mark.usefixtures("rules")
def test_unavailable_source_and_suffix_take_normal_writer(monkeypatch, caplog):
    tree = Tree()
    mirror, starts, local, _ = setup_mirror(monkeypatch, tree, 99)
    for i, source in enumerate(
        [
            (None, "boot:4", 1, 0, "no-source", 8),
            ("p:31200", "boot:4", 2, 0, "includes-output", 6),
        ]
    ):
        values = array("q", range(100 * i, 100 * i + 8))
        p = InsertParams(key=RadixKey(values), value=tree.allocator.alloc(len(values)))
        p.mamba_value = tree.pool.mamba_allocator.alloc(1)
        with caplog.at_level(logging.INFO):
            import_insert(tree.cache, p, source)
        assert mirror.job is None
    assert not starts and sum(n for _, n, _ in local) == 16
    lines = [
        r.getMessage()
        for r in caplog.records
        if "PEAR_INPUT_HOST_MIRROR" in r.getMessage()
    ]
    assert len(lines) == 2 and all(
        "status=ineligible" in line and "target_committed_pages=0 " in line
        for line in lines
    )


def _offer(tree, tokens, tid):
    p = InsertParams(key=RadixKey(array("q", tokens)), value=tree.allocator.alloc(len(tokens)))
    p.mamba_value = tree.pool.mamba_allocator.alloc(1)
    source = ("p:31200", "boot:4", tid, 0, f"r{tid}", len(tokens))
    return tree.core.node_by_id(import_insert(tree.cache, p, source).last_device_node)


def _statuses(caplog):
    return [
        r.getMessage().split("status=")[1].split()[0]
        for r in caplog.records
        if "PEAR_INPUT_HOST_MIRROR rid" in r.getMessage()
    ]


@pytest.mark.usefixtures("rules")
def test_several_imports_are_mirrored_at_once(monkeypatch, caplog):
    tree = Tree()
    mirror, starts, local, cleared = setup_mirror(monkeypatch, tree, 8)
    mirror.max_jobs = 2
    with caplog.at_level(logging.INFO):
        tips = [_offer(tree, list(range(100 * i, 100 * i + 8)), i + 1) for i in range(3)]
        # The first two hold both jobs; the third is written back by D right away.
        assert len(mirror.jobs) == 2 and sum(n for _, n, _ in local) == 8
        for _ in range(17):
            mirror.advance()
    assert mirror.jobs == {} and len(cleared) == 2 and len(starts) == 2
    assert all(tip.backuped for tip in tips)
    # Mirrored imports wrote no KV locally, only their GDN slot.
    assert sum(n for _, n, _ in local) == 8 and sum(n for _, _, n in local) == 3
    assert _statuses(caplog) == ["busy", "complete", "complete"]


@pytest.mark.usefixtures("rules")
def test_expiry_waits_for_io_ownership_before_local_fallback(monkeypatch):
    tree = Tree()
    mirror, _, local, cleared = setup_mirror(monkeypatch, tree, 0)
    c = tree.cache
    pending = object()
    cancelled = []
    c.cache_controller.terminate_prefetch = cancelled.append

    def start(handle, *args, **kwargs):
        c.ongoing_prefetch[handle] = SimpleNamespace(operation=pending)

    monkeypatch.setattr(c, "prefetch_from_storage", start)
    p = InsertParams(key=RadixKey(array("q", range(8))), value=tree.allocator.alloc(8))
    p.mamba_value = tree.pool.mamba_allocator.alloc(1)
    import_insert(c, p, ("p:1", "epoch", 1, 0, "r", 8))
    for _ in range(4):
        mirror.advance()
    handle = mirror.job.handle
    assert handle in c.ongoing_prefetch
    mirror.expire(handle.rid)
    mirror.advance()
    assert cancelled == [pending] and local == [] and cleared == []
    del c.ongoing_prefetch[handle]  # the final native IO ACK
    mirror.advance()
    assert mirror.job is None and cleared == [handle]
    assert sum(n for _, n, _ in local) == 8


def _four_rank_votes(rank, group_path):
    import datetime

    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=f"file://{group_path}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        calls = []

        def reduce(tensor, op):
            calls.append(1)
            dist.all_reduce(tensor, op)

        c = SimpleNamespace(_has_tp_peers=lambda: True, _all_reduce_attn_groups=reduce)
        mirror = PearInputHostMirror(c)
        mirror.advance()
        assert calls == []
        assert mirror._same_nonnegative(256, 1024)
        assert not mirror._same_nonnegative(256 if rank != 2 else -1, 1024)
        assert not mirror._same_nonnegative(256 if rank != 1 else 128, 1024)
        assert mirror._same_nonnegative(0)
        assert len(calls) == 4
        # Real checkpoint entry: rank 2 got no extension metadata and rank 3
        # never inserted a GDN checkpoint. Both must reach the common vote.
        source = ("p:31200", "epoch", 7, 0, "rid", 8)
        req = SimpleNamespace(
            rid="rid", pear_input_mirror_source=None if rank == 2 else source
        )
        c.tree_core = SimpleNamespace(node_by_id=lambda x: x)
        c.prefetch_threshold = 1
        action = SimpleNamespace(node_ids=[9])
        submitted = []
        c._execute_and_commit_kv_backup = lambda action, mirror_writes: (
            submitted.append(action)
        )
        mirror._missing = lambda tip, length: (None, 8)
        mirror._record = lambda *args: None

        def checkpoint(request, cache):
            if rank in (0, 1):
                request.pear_input_mirror_capture.append(
                    (RadixKey(array("q", range(8))), 9, action)
                )

        mirror.checkpoint_import(req, checkpoint)
        assert len(calls) == 5 and mirror.job is None
        assert len(submitted) == int(rank in (0, 1))
    finally:
        dist.destroy_process_group()


def test_four_tp_ranks_agree_partial_eligibility_and_idle_has_no_collective(tmp_path):
    torch.multiprocessing.start_processes(
        _four_rank_votes,
        args=(str(tmp_path / "gloo"),),
        nprocs=4,
        join=True,
        start_method="fork",
    )
