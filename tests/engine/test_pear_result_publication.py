# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DFLASH linear verify: early result publication from the reused accept buffers."""

from types import MethodType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from decoupled_engine.srt.managers.scheduler_components import pear_result_publication as prp
from decoupled_engine.srt.speculative.dflash_worker_v2 import DFlashWorkerV2


def publish_steps(monkeypatch, bs=12, block=16, steps=6):
    """Fill the worker's accept buffers for `steps` verify steps while a target DMA runs.

    Returns the expected (ids, lengths) per step, the publications, and the publisher.
    """
    publisher = prp.PearResultPublisher(1, torch.cuda.Stream(), 0)
    launch = prp.PearResultPublisher._launch

    def late_launch(*args):
        # Each publication runs well after its step, so the worker reaches the same
        # buffer again first; only before_accept keeps the stores on that step's values.
        torch.cuda._sleep(20_000_000)
        launch(*args)

    monkeypatch.setattr(prp.PearResultPublisher, "_launch", staticmethod(late_launch))
    worker = SimpleNamespace(
        pear_result_publisher=publisher, device="cuda", block_size=block,
        _accept_bonus_buffer_cap=0, _accept_bonus_buffer_slot=0,
    )
    worker._ensure_accept_bonus_buffers = MethodType(DFlashWorkerV2._ensure_accept_bonus_buffers, worker)
    next_buffers = MethodType(DFlashWorkerV2._next_accept_bonus_buffers, worker)

    expected = [
        (torch.arange(bs * block) + 1000 * s, torch.full((bs,), s + 1, dtype=torch.int32))
        for s in range(steps)
    ]
    on_gpu = [(i.cuda().view(bs, block), n.cuda()) for i, n in expected]
    src = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    dst = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=True)
    # The first launch of the sleep kernel loads it and waits for a running DMA.
    torch.cuda._sleep(1)
    torch.cuda.synchronize()

    # A target KV DMA in progress on the writer stream, as the staged write-back marks it.
    window = publisher.reserve_dma(src.numel())
    with torch.cuda.stream(torch.cuda.Stream()):
        window.begin.record()
        dst.copy_(src, non_blocking=True)
        publisher.submit_dma(window)
    window.begin.synchronize()

    publications = []
    for ids, lengths in on_gpu:
        _, commit_lens, _, out_tokens, _ = next_buffers(bs)
        out_tokens.copy_(ids)
        commit_lens.copy_(lengths)
        publications.append(publisher.after_accept(out_tokens, commit_lens))
    torch.cuda.synchronize()
    return expected, publications, publisher


def test_linear_accept_buffers_are_published_during_a_target_dma(monkeypatch):
    expected, publications, publisher = publish_steps(monkeypatch)
    assert all(p is not None for p in publications)
    for (ids, lengths), p in zip(expected, publications):
        assert torch.equal(p.ids, ids)
        assert torch.equal(p.lengths, lengths)
    # Steps 2.. found the previous publication of their buffer still pending.
    assert publisher.waits == len(expected) - 2


def test_always_mode_publishes_without_a_target_dma():
    ids = torch.arange(24, device="cuda").view(2, 12)
    lengths = torch.tensor([3, 5], dtype=torch.int32, device="cuda")
    assert prp.PearResultPublisher(1, torch.cuda.Stream(), 0).after_accept(ids, lengths) is None
    publication = prp.PearResultPublisher(1, torch.cuda.Stream(), 0, always=True).after_accept(ids, lengths)
    torch.cuda.synchronize()
    assert publication is not None and publication.dma_bytes == 0
    assert torch.equal(publication.ids, ids.cpu().reshape(-1))
    assert torch.equal(publication.lengths, lengths.cpu())
