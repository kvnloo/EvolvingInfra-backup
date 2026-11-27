# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Clearing GDN (Mamba) state slots never waits for the host.

Admission clears a new request's state slot on the forward stream. The clear
gathers the slot ids, translates them, and zeroes the conv and temporal rows
and every registered sibling state with device-side fills. A host-device
synchronization there would stall the scheduler behind the forward in flight.
The fused clear kernel waits for the device at its first launch, so the pool
loads it at initialization (under SGLANG_PEAR_GDN_CACHE). Each test queues GPU
work first and checks that the first clear returns before it, while a known
synchronizing read (the control) waits for it.
"""
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from decoupled_engine.srt.mem_cache.unified_cache.components.base import (  # noqa: E402
    ComponentType,
)
from decoupled_engine.test.kits.unified_radix_cache.config import CacheConfig  # noqa: E402
from decoupled_engine.test.kits.unified_radix_cache.fixtures import build_fixture  # noqa: E402

QUEUED_CYCLES = int(5e8)


class Flags:
    """A sibling slot state like a speculative-verify pending-commit flag."""

    def __init__(self, size, device):
        self.flags = torch.ones(size + 1, dtype=torch.int32, device=device)

    def reset_slots(self, indices):
        self.flags.index_fill_(0, indices.to(torch.int64), 0)

    def copy_slots(self, src, dst):
        self.flags[dst] = self.flags[src]


def host_ms(fn):
    torch.cuda.synchronize()
    torch.cuda._sleep(QUEUED_CYCLES)
    start = time.perf_counter()
    fn()
    elapsed = (time.perf_counter() - start) * 1e3
    torch.cuda.synchronize()
    return elapsed


@pytest.fixture
def gdn_rules(monkeypatch):
    from decoupled_engine.srt.mem_cache.unified_cache import pear_gdn_policy

    monkeypatch.setenv("SGLANG_PEAR_GDN_CACHE", "1")
    pear_gdn_policy.reload()
    yield
    monkeypatch.delenv("SGLANG_PEAR_GDN_CACHE")
    pear_gdn_policy.reload()


@pytest.mark.parametrize("fused", [True, False])
def test_slot_clear_returns_before_queued_gpu_work(monkeypatch, gdn_rules, fused):
    # The pool loads the fused clear kernel at its initialization; the first
    # clear below is the first one this process issues.
    monkeypatch.setenv("SGLANG_DISABLE_FUSED_MAMBA_SLOT_OPS", "0" if fused else "1")
    cfg = CacheConfig(
        page_size=1,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        mamba_cache_size=16,
        kv_size=256,
        max_num_reqs=4,
        max_context_len=256,
    )
    _, _, pool = build_fixture(cfg)
    mamba = pool.mamba_pool
    flags = Flags(mamba.size, mamba.mamba_cache.temporal.device)
    mamba.register_slot_state(flags)
    slots = [pool.mamba_allocator.alloc(1) for _ in range(3)]
    for slot in slots:
        mamba.mamba_cache.temporal[:, slot] = 1.0
        for conv in mamba.mamba_cache.conv:
            conv[:, slot] = 1
    ids = torch.cat([slot.reshape(1) for slot in slots])

    queued = host_ms(torch.cuda.synchronize)
    clear = host_ms(lambda: mamba.clear_slots(pool.translate_mamba_indices(ids)))
    control = host_ms(lambda: mamba.mamba_cache.temporal[0, 0].sum().item())

    assert control > 0.5 * queued  # the measurement sees a synchronizing call
    assert clear < 0.5 * queued
    for slot in slots:
        assert float(mamba.mamba_cache.temporal[:, slot].abs().sum()) == 0.0
        for conv in mamba.mamba_cache.conv:
            assert float(conv[:, slot].abs().sum()) == 0.0
        assert int(flags.flags[slot].sum()) == 0
