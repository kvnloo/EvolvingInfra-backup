# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""M-RoPE positions of a speculative forward with multimodal requests
(``ForwardBatch.compute_spec_mrope_positions``) and ``SGLANG_SPEC_MROPE_DELTA_ASYNC_COPY``.

The positions are each request's draft positions plus its M-RoPE delta (0 for a text-only
request), repeated for the three M-RoPE sections. Stock copies the deltas to the GPU with a
blocking copy, so the host waits until every kernel queued before it has run; with the
option the copy is ordered on the stream from pinned memory and the host goes on. The
positions are the same either way.

Needs torch, decoupled_engine and a CUDA GPU; skips otherwise.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
try:
    from decoupled_engine.srt.environ import envs
    from decoupled_engine.srt.model_executor.forward_batch_info import ForwardBatch
except ImportError:
    pytest.skip("needs decoupled-engine", allow_module_level=True)

DRAFT_TOKENS = 8
DELTAS = [None, -1500, 0, 2048]  # None: a text-only request in a multimodal batch


def _positions(async_copy: bool, busy_stream: bool):
    """(positions, whether the kernels queued before the call were still running when
    the call returned)."""
    requests = len(DELTAS)
    mm_inputs = [
        None if d is None else SimpleNamespace(mrope_position_delta=torch.tensor([[d]]))
        for d in DELTAS
    ]
    start = torch.tensor([100, 7, 4096, 31], device="cuda")
    positions = (start[:, None] + torch.arange(DRAFT_TOKENS, device="cuda")).flatten()
    batch = SimpleNamespace(
        multimodal_inputs=mm_inputs, spec_info=SimpleNamespace(positions=positions)
    )
    forward = SimpleNamespace(seq_lens=torch.zeros(requests, device="cuda"))
    runner = SimpleNamespace(device="cuda")
    torch.cuda.synchronize()
    if busy_stream:
        torch.cuda._sleep(200_000_000)  # about 0.1 s of GPU time
    queued_done = torch.cuda.Event()
    queued_done.record()
    with envs.SGLANG_SPEC_MROPE_DELTA_ASYNC_COPY.override(async_copy):
        ForwardBatch.compute_spec_mrope_positions(forward, runner, batch)
    still_busy = not queued_done.query()
    torch.cuda.synchronize()
    return forward.mrope_positions, still_busy


def test_async_copy_gives_the_stock_positions():
    stock, _ = _positions(async_copy=False, busy_stream=False)
    fast, _ = _positions(async_copy=True, busy_stream=True)
    deltas = torch.tensor([0 if d is None else d for d in DELTAS], device="cuda")
    start = torch.tensor([100, 7, 4096, 31], device="cuda")
    expected = (
        (start[:, None] + deltas[:, None] + torch.arange(DRAFT_TOKENS, device="cuda"))
        .flatten()
        .unsqueeze(0)
        .repeat(3, 1)
    )
    assert torch.equal(stock, expected)
    assert torch.equal(fast, expected)


def test_async_copy_does_not_wait_for_queued_kernels():
    _positions(async_copy=True, busy_stream=False)  # the first pinned block
    _, busy_stock = _positions(async_copy=False, busy_stream=True)
    _, busy_async = _positions(async_copy=True, busy_stream=True)
    assert not busy_stock, "the stock copy returns only after the queued kernels ran"
    assert busy_async, "the copy waited for the queued kernels"


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-q", "-rs"]))
