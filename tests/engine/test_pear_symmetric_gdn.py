# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Import, back up and restore the GDN rows of a symmetric worker."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.pull.api import FinalMeta
from decoupled_engine.srt.disaggregation.symmetric.export_table import POOL_MAMBA
from decoupled_engine.srt.disaggregation.symmetric.import_queue import ImportQueue
from decoupled_engine.srt.mem_cache.memory_pool import MambaPool
from decoupled_engine.srt.speculative.pear_tree_gdn_b import PendingCommits


@pytest.mark.parametrize("boundary, protected, expected_length", [
    (768, 256, 768), (None, 256, None), (512, 768, None),
])
def test_import_replaces_only_pending_paths_in_received_rows(monkeypatch, boundary, protected, expected_length):
    monkeypatch.setenv("SGLANG_PEAR_GDN_CACHE", "1")
    temporal = torch.arange(6 * 4, dtype=torch.float32).view(1, 6, 1, 2, 2)
    pending = PendingCommits(num_slots=6, num_layers=1, n_nodes=8, num_k_heads=1,
                             num_v_heads=1, head_k_dim=2, head_v_dim=2,
                             device="cpu", temporal=temporal)
    pending.leaf[:6].copy_(torch.arange(6, dtype=torch.int32))
    before = temporal.clone()
    pool = MambaPool.__new__(MambaPool)
    pool.register_slot_state(pending)
    queue = ImportQueue.__new__(ImportQueue)
    queue.swa_window = False
    queue.swa_tail_import = False
    queue.req_to_token_pool = SimpleNamespace(
        mamba_pool=pool, enable_mamba_extra_buffer_lazy=False,
        get_mamba_ping_pong_other_idx=lambda idx: 1 - idx,
    )
    mark = SimpleNamespace(cache_policy="retain", local_state_indices={POOL_MAMBA: [1]},
                           local_gdn_checkpoint_slot=4, host_return=None)
    state = SimpleNamespace(cache_protected_len=protected, mamba_next_track_idx=0,
                            mamba_last_track_idx=None, mamba_last_track_seqlen=None)
    req = SimpleNamespace(import_mark=mark, kv=state)
    final = FinalMeta(transfer_id=3, total_tokens=900, aux_index=0,
                      state_indices={POOL_MAMBA: [3]},
                      gdn_checkpoint=(boundary, 2) if boundary else None)
    queue._apply_ready(req, final)
    assert pending.leaf[:6].tolist() == [0, -1, 2, 3, -1 if boundary else 4, 5]
    assert torch.equal(temporal, before)
    assert state.mamba_last_track_seqlen == expected_length
    assert state.mamba_next_track_idx == (1 if expected_length else 0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="needs CUDA")
@pytest.mark.parametrize("host_index_device", ["cpu", "cuda"])
def test_gdn_host_backup_round_trip_reuses_one_slot(monkeypatch, host_index_device):
    from decoupled_engine.srt.mem_cache.device_pool_info import MambaStateBufferInfo
    from decoupled_engine.srt.mem_cache.pool_host.mamba import MambaPoolHost

    monkeypatch.setenv("SGLANG_PEAR_GDN_STAGED_HOST_BACKUP", "1")
    layers, slots = 4, 7
    temporal = torch.randn(layers, slots, 2, 16, 16, device="cuda")
    conv = torch.randn(layers, slots, 64, 3, device="cuda", dtype=torch.bfloat16)
    side = torch.arange(slots * 16, device="cuda", dtype=torch.int32).view(slots, 16)
    pool = MambaPoolHost(
        MambaStateBufferInfo(temporal=temporal, conv=(conv,), extra_checkpoint_buffers=(side,)),
        host_size=0, host_to_device_ratio=1, device_capacity=slots, layout="page_first",
    )
    source = torch.tensor([4, 1, 3], device="cuda")
    host = torch.tensor([1, 4, 2], device=host_index_device)
    dest = torch.tensor([5, 2, 0], device="cuda")
    expected = [temporal[:, source].clone(), conv[:, source].clone(), side[source].clone()]
    try:
        assert pool.temporal_staging_buffer.shape[0] == 1
        for buf in (pool.temporal_buffer, pool.conv_buffer[0], pool.slot_state_buffers[0]):
            buf.fill_(-97)
        pool.backup_from_device_all_layer(None, host, source, io_backend="kernel")
        torch.cuda.synchronize()
        for buf in (pool.temporal_buffer, pool.conv_buffer[0], pool.slot_state_buffers[0]):
            assert torch.all(buf[6] == -97)
        for layer in range(layers):
            pool.load_to_device_per_layer(None, host.cuda(), dest, layer, io_backend="kernel")
        for restored, original in zip((temporal[:, dest], conv[:, dest], side[dest]), expected):
            assert torch.equal(restored, original)
    finally:
        torch.cuda.synchronize()
        pool.destroy()
