"""Publish already accepted PEAR tokens through SM stores during a target KV DMA."""

import logging
from collections import deque
from dataclasses import dataclass
from threading import Lock

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["n_ids", "n_lengths"])
def _publish_pear_results(ids, lengths, host_ids, host_lengths, n_ids, n_lengths, WIDTH: tl.constexpr):
    i = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    tl.store(host_ids + i, tl.load(ids + i, mask=i < n_ids, other=0), mask=i < n_ids)
    tl.store(host_lengths + i, tl.load(lengths + i, mask=i < n_lengths, other=0), mask=i < n_lengths)


@dataclass
class _DMAWindow:
    begin: torch.cuda.Event
    done: torch.cuda.Event
    nbytes: int = 0


@dataclass
class HostPublication:
    ids: torch.Tensor
    lengths: torch.Tensor
    ready: torch.cuda.Event
    dma_bytes: int


class PearResultPublisher:
    """All target DMA windows are on one writer stream; publications use a dedicated stream."""

    def __init__(self, min_mib, stream, rank, always=False):
        self.min_bytes = min_mib << 20
        self.always = always
        self.stream = stream
        self.rank = rank
        self.dma_lock = Lock()
        self.free = []
        self.dma = deque()
        self.pending = deque()
        self.source_fences = {}
        self.verifies = self.published = self.writes = self.target_bytes = 0
        self.waits = self.marker_exhausted = self.pending_limit = 0
        # torch creates a native event lazily. Touch these handles at startup only.
        # Each handle is recycled after its previous D2H has completed.
        with torch.cuda.stream(stream):
            for _ in range(32):
                window = _DMAWindow(torch.cuda.Event(), torch.cuda.Event())
                window.begin.record()
                self.free.append(window)
            # Compile the one fixed-width store kernel before serving.
            ids = torch.zeros(8, dtype=torch.int64, device="cuda")
            lens = torch.zeros(1, dtype=torch.int32, device="cuda")
            cpu_ids = torch.empty_like(ids, device="cpu", pin_memory=True)
            cpu_lens = torch.empty_like(lens, device="cpu", pin_memory=True)
            self._launch(ids, lens, cpu_ids, cpu_lens)
        stream.synchronize()

    @staticmethod
    def _launch(ids, lengths, host_ids, host_lengths):
        n_ids, n_lengths = ids.numel(), lengths.numel()
        _publish_pear_results[(triton.cdiv(n_ids, 256),)](
            ids, lengths, host_ids, host_lengths, n_ids, n_lengths, WIDTH=256, num_warps=1
        )

    def _retire_dma(self):
        while self.dma and self.dma[0].done.query():
            self.free.append(self.dma.popleft())

    def reserve_dma(self, nbytes):
        if nbytes < self.min_bytes:
            return None
        with self.dma_lock:
            self._retire_dma()
            if not self.free:
                self.marker_exhausted += 1
                return None
            window = self.free.pop()
            window.nbytes = nbytes
            return window

    def submit_dma(self, window):
        # Called directly after the target DMA. GDN/draft backups later on this
        # same stream are outside this interval.
        window.done.record()
        with self.dma_lock:
            self.dma.append(window)
            self.writes += 1
            self.target_bytes += window.nbytes

    def _active_dma_bytes(self):
        with self.dma_lock:
            self._retire_dma()
            # The native begin is after the GPU relayout, directly before memcpy;
            # completion of the whole HiCache backup is deliberately not consulted.
            if self.dma and self.dma[0].begin.query():
                return self.dma[0].nbytes
            return 0

    def _reap(self):
        while self.pending and self.pending[0][0].ready.query():
            pub, ids, _ = self.pending.popleft()
            key = ids.data_ptr()
            if self.source_fences.get(key) is pub.ready:
                self.source_fences.pop(key)

    def before_accept(self, ids):
        if self.source_fences:
            previous = self.source_fences.pop(ids.data_ptr(), None)
            if previous is not None and not previous.query():
                # The worker reuses two GPU result buffers. Wait only before
                # overwriting this particular still-published buffer.
                torch.cuda.current_stream().wait_event(previous)
                self.waits += 1

    def after_accept(self, ids, lengths):
        self.verifies += 1
        if self.pending:
            self._reap()
        if self.verifies % 512 == 0:
            self._log()
        size = self._active_dma_bytes() if self.dma else 0
        if not size and not self.always:
            return None
        if len(self.pending) >= 8:
            self.pending_limit += 1
            return None

        # Each result owns its pinned storage. The pending queue also owns the
        # storage (both host and GPU) through the last store, even on cancellation
        # or tree-buffer growth. CPU aliases retain the storage after that event.
        n_ids = ids.numel()
        cpu_ids = torch.empty(n_ids, dtype=ids.dtype, device="cpu", pin_memory=True)
        cpu_lengths = torch.empty_like(lengths, device="cpu", pin_memory=True)
        accepted = torch.cuda.Event()
        accepted.record()
        ready = torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(accepted)
            self._launch(ids, lengths, cpu_ids, cpu_lengths)
            ready.record()
        publication = HostPublication(cpu_ids, cpu_lengths, ready, size)
        self.pending.append((publication, ids, lengths))
        self.source_fences[ids.data_ptr()] = ready
        self.published += 1
        if self.published <= 3:
            self._log()
        return publication

    def _log(self):
        logger.info(
            "PEAR early result rank=%d verifies=%d published=%d target_dma_chunks=%d "
            "target_dma_bytes=%d reused_source_waits=%d marker_exhausted=%d pending_limit=%d",
            self.rank, self.verifies, self.published, self.writes, self.target_bytes,
            self.waits, self.marker_exhausted, self.pending_limit,
        )

    def close(self):
        self.stream.synchronize()
        self._reap()
        self._log()


def configure_pear_result_publication(scheduler, min_mib, rank):
    from decoupled_engine.srt.managers.utils import allocate_distinct_stream
    from decoupled_engine.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

    worker = scheduler.draft_worker
    controller = getattr(scheduler.tree_cache, "cache_controller", None)
    group = getattr(controller, "mem_pool_host", None)
    pool = getattr(getattr(group, "anchor_entry", None), "host_pool", None)
    # Only DFLASH verify (tree or linear) and the actual target MHA page-first staged
    # writer participate. Other algorithms, pool types and transfer backends keep their path.
    if not hasattr(worker, "pear_result_publisher") or not (
        isinstance(pool, MHATokenToKVPoolHost)
        and pool.layout == "page_first" and pool.can_use_write_back_jit
        and controller.l2_transfer_engine.io_backend == "kernel"
    ):
        logger.info("PEAR early result inactive rank=%d target_pool=%s", rank, type(pool).__name__)
        return
    transfers = controller.l2_transfer_engine
    stream = allocate_distinct_stream(torch.cuda, (
        scheduler.forward_stream, scheduler.copy_stream, scheduler.schedule_stream,
        transfers.device_to_host_stream, transfers.host_to_device_stream,
    ))
    from decoupled_engine.srt.environ import envs

    publisher = PearResultPublisher(min_mib, stream, rank, always=envs.SGLANG_PEAR_EARLY_RESULT_ALWAYS.get())
    pool.pear_result_publisher = publisher
    worker.pear_result_publisher = publisher
    logger.info("PEAR early result ready rank=%d min_mib=%d always=%s target_pool=%s", rank, min_mib, publisher.always, type(pool).__name__)
