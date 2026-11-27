# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A failed pull READ of the symmetric P/D reader.

Mooncake reports a failed batch as soon as one of its transfers fails, while the others may still
write into the reader's pages. The patched engine (docker/patches/mooncake-sync-read-fence.patch)
returns READ_FAILED_QUIESCENT only once none of them moves data: the reader then reads again and,
if the READ keeps failing, fails the import so its pages are released and the request falls back.
Any other failure still keeps the pages (quarantine); when the transport kept the timed-out batch, the
reader releases the import once that batch's transfers all ended.

An import that fails on one TP rank ends on every rank: the scheduler asks each rank's reader to
stop the import's READs without waiting, and every rank releases the import in the same tick once
the vote says no rank still has a READ of it in flight.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("zmq")
read_engine = pytest.importorskip("decoupled_engine.srt.disaggregation.pull.read_engine")
importer = pytest.importorskip("decoupled_engine.srt.disaggregation.pull.importer")
import_queue = pytest.importorskip("decoupled_engine.srt.disaggregation.symmetric.import_queue")
from decoupled_engine.srt.disaggregation.pull.api import (  # noqa: E402
    ReadNotQuiescentError,
    TransferState,
)
from decoupled_engine.srt.disaggregation.symmetric.consensus import RankConsensus  # noqa: E402

# The patched engine's code for a failed batch none of whose transfers still moves data.
READ_FAILED_QUIESCENT = -2


class FakeTransferEngine:
    """MooncakeTransferEngine.batch_transfer_sync_read returning the given codes in turn; its
    engine kept `retained` after a timed-out READ."""

    def __init__(self, *codes, retained=0):
        self.codes = list(codes)
        self.calls = 0
        self.engine = SimpleNamespace(take_retained_batch=lambda: retained)

    def batch_transfer_sync_read(self, session, local, remote, lengths):
        self.calls += 1
        return self.codes.pop(0)


def read_once(te):
    return read_engine.MooncakeReadEngine(te=te).batch_read("owner:1", [0x1000], [0x2000], [4096])


def test_a_failed_read_whose_transfers_stopped_is_returned_to_the_reader():
    assert read_once(FakeTransferEngine(READ_FAILED_QUIESCENT)) == READ_FAILED_QUIESCENT


def test_a_failed_read_without_that_proof_keeps_the_pages():
    with pytest.raises(ReadNotQuiescentError):
        read_once(FakeTransferEngine(-1))


def test_a_quiescent_failure_is_read_again_after_a_pause_until_it_succeeds():
    te, pauses = FakeTransferEngine(READ_FAILED_QUIESCENT, READ_FAILED_QUIESCENT, 0), []
    engine = read_engine.MooncakeReadEngine(te=te)
    rc = importer._read_with_retries(lambda: engine.batch_read("owner:1", [0x1000], [0x2000], [4096]),
                                     sleep=pauses.append)
    assert rc == 0 and te.calls == 3
    assert pauses == list(importer._QUIESCENT_READ_PAUSES_S[:2])


def test_a_read_that_keeps_failing_quiescently_ends_with_the_failure():
    attempts = len(importer._QUIESCENT_READ_PAUSES_S) + 1
    te = FakeTransferEngine(*[READ_FAILED_QUIESCENT] * attempts)
    engine = read_engine.MooncakeReadEngine(te=te)
    rc = importer._read_with_retries(lambda: engine.batch_read("owner:1", [0x1000], [0x2000], [4096]),
                                     sleep=lambda s: None)
    assert rc == READ_FAILED_QUIESCENT and te.calls == attempts


def test_a_timed_out_read_carries_the_batch_the_transport_kept():
    with pytest.raises(ReadNotQuiescentError) as failure:
        read_once(FakeTransferEngine(-1, retained=7))
    assert failure.value.fence == 7


def test_a_quarantined_import_is_released_once_its_transfers_stop():
    stopped, freed, finished = set(), [], []
    engine = SimpleNamespace(fence_quiescent=lambda fence: fence in stopped, release_fence=freed.append)
    plane = SimpleNamespace(_mutex=threading.Lock(), _engine=engine, _quarantine_checked_mono=0.0,
                            stats_quarantined=2, stats_quarantine_recovered=0,
                            _quarantined={11: ("import-11", 7), 12: ("import-12", 8)},
                            _read_finished=finished.append)
    importer.ReaderPlane._recover_quarantined(plane, now=100.0)
    assert finished == [] and freed == [] and len(plane._quarantined) == 2  # still moving data

    stopped.add(7)
    importer.ReaderPlane._recover_quarantined(plane, now=100.1)  # checked again only after the interval
    assert finished == []
    importer.ReaderPlane._recover_quarantined(plane, now=101.0)
    assert finished == ["import-11"] and freed == [7]
    assert list(plane._quarantined) == [12] and plane.stats_quarantine_recovered == 1


def test_retries_stop_once_the_import_was_asked_to_end():
    te = FakeTransferEngine(READ_FAILED_QUIESCENT, 0)
    engine = read_engine.MooncakeReadEngine(te=te)
    rc = importer._read_with_retries(lambda: engine.batch_read("owner:1", [0x1000], [0x2000], [4096]),
                                     sleep=lambda s: None, cancelled=lambda: True)
    assert rc == READ_FAILED_QUIESCENT and te.calls == 1


def reading_import(transfer_id=5):
    return SimpleNamespace(mark=SimpleNamespace(transfer_id=transfer_id), req_id="r-5",
                           lock=threading.Lock(), pending_terminal=None,
                           state=TransferState.TRANSFERRING)


def fault_plane(fail, timeout, engine):
    return SimpleNamespace(_faults=importer._ReadFaults(fail, timeout), _engine=engine,
                           _mutex=threading.Lock(), stats_faults_injected={"fail": 0, "timeout": 0})


def test_an_injected_read_failure_fails_without_moving_data():
    engine = SimpleNamespace(batch_read=lambda *a: pytest.fail("an injected failure moves no data"))
    plane = fault_plane(1.0, 0.0, engine)
    rc = importer.ReaderPlane._read(plane, reading_import(), "owner:1", ([1], [2], [4096]))
    assert rc == READ_FAILED_QUIESCENT and plane.stats_faults_injected == {"fail": 1, "timeout": 0}


def test_an_injected_timeout_leaves_its_read_in_flight_as_the_fence():
    submitted = []
    engine = SimpleNamespace(batch_read_async=lambda *a: submitted.append(a) or 42,
                             batch_read=lambda *a: pytest.fail("the READ is submitted without waiting"))
    plane = fault_plane(0.0, 1.0, engine)
    with pytest.raises(ReadNotQuiescentError) as timed_out:
        importer.ReaderPlane._read(plane, reading_import(), "owner:1", ([1], [2], [4096]))
    assert timed_out.value.fence == 42 and submitted == [("owner:1", [1], [2], [4096])]
    assert plane.stats_faults_injected == {"fail": 0, "timeout": 1}


def test_a_requested_end_is_reported_while_its_read_is_in_flight():
    imp = reading_import()
    plane = SimpleNamespace(_mutex=threading.Lock(), _imports={5: imp})
    assert importer.ReaderPlane.stopping_reason(plane, 5) is None
    imp.pending_terminal = (TransferState.FAILED, "Mooncake READ failed: rc=-1", True)
    assert importer.ReaderPlane.stopping_reason(plane, 5) == "Mooncake READ failed: rc=-1"
    imp.state = TransferState.FAILED  # the READ stopped and the import concluded
    assert importer.ReaderPlane.stopping_reason(plane, 5) is None


class RankReader:
    """A rank's reader holding one import: its state, and whether a READ of it is still
    in flight until the test ends that READ."""

    def __init__(self, state, reason=None, reading=False):
        self.state, self.reason, self.end_reason = state, reason, None
        self.read_ended = threading.Event()
        if not reading:
            self.read_ended.set()

    def poll(self, transfer_id):
        if self.end_reason is not None:
            return TransferState.ABORTED if self.read_ended.is_set() else TransferState.TRANSFERRING
        return self.state

    def failure_reason(self, transfer_id):
        return self.end_reason or self.reason

    def stopping_reason(self, transfer_id):
        return None if self.read_ended.is_set() else self.end_reason

    def request_abort(self, transfer_id, reason):
        if self.state in (TransferState.WAITING, TransferState.TRANSFERRING) and self.end_reason is None:
            self.end_reason = reason

    def abort_import(self, transfer_id, reason):  # waits until the READ in flight ends
        self.request_abort(transfer_id, reason)
        if not self.read_ended.wait(timeout=6):
            raise RuntimeError(f"Import {transfer_id} failed to quiesce after abort")

    def forget(self, transfer_id):
        pass


class TwoRankMin:
    """The MIN all-reduce of two ranks' votes, each rank voting from its own thread."""

    def __init__(self):
        self.votes, self.barrier = {}, threading.Barrier(2, timeout=20)

    def __call__(self, states, rank):
        self.votes[rank] = list(states)
        self.barrier.wait()
        agreed = [min(pair) for pair in zip(self.votes[0], self.votes[1])]
        self.barrier.wait()
        return agreed


def rank_queues(*readers):
    reduce = TwoRankMin()
    queues = []
    for rank, reader in enumerate(readers):
        queue = import_queue.ImportQueue(
            reader, num_active_reqs=lambda: 0, stream_output=lambda *a: None, req_to_token_pool=None,
            token_to_kv_pool_allocator=None, tree_cache=None, metadata_buffers=None,
            req_to_metadata_buffer_idx_allocator=None, num_reserved_decode_tokens=0,
            max_total_num_tokens=1 << 20, page_size=16, waiting_timeout_s=1500.0,
            rank_consensus=RankConsensus(rank, 2, reduce_fn=reduce), prefix_reuse=False,
            swa_tail_import=False, budget_fraction=0.0)
        req = SimpleNamespace(rid="r-7", transfer_id=7)
        queue.active[7] = import_queue.ImportEntry(req=req, transfer_id=7, added_at=queue.clock())
        queues.append(queue)
    return queues


def one_tick(queues, call=lambda queue: queue.pop_ready()):
    """Each rank's call in its own thread; fails if a rank does not return within 3 s."""
    with ThreadPoolExecutor(len(queues)) as pool:
        futures = [pool.submit(call, queue) for queue in queues]
        return [future.result(timeout=3) for future in futures]


def failure_reasons(results):
    return [[reason for _, reason in failed] for _, failed in results]


def test_an_import_one_rank_failed_ends_on_every_rank_once_no_read_of_it_is_in_flight():
    failed = RankReader(TransferState.FAILED, reason="read_failed:rc=-2")
    reading = RankReader(TransferState.TRANSFERRING, reading=True)
    queues = rank_queues(failed, reading)
    # The scheduler of the rank still reading is not held up by its READ, and no
    # rank frees the import's pages while that READ may still write into them.
    assert failure_reasons(one_tick(queues)) == [[], []]
    assert reading.end_reason == import_queue.IMPORT_PEER_FAILED  # asked to stop its READ
    assert failure_reasons(one_tick(queues)) == [[], []]
    reading.read_ended.set()
    assert failure_reasons(one_tick(queues)) == [
        ["read_failed:rc=-2"], [import_queue.IMPORT_PEER_FAILED]]
    assert all(not queue.active for queue in queues)


def test_a_quarantined_read_ends_its_import_on_every_rank_once_that_read_stops():
    quarantined = RankReader(TransferState.TRANSFERRING, reading=True)
    quarantined.end_reason = "Mooncake READ failed: rc=-1"  # the reader quarantined its READ
    reading = RankReader(TransferState.TRANSFERRING, reading=True)
    queues = rank_queues(quarantined, reading)
    assert failure_reasons(one_tick(queues)) == [[], []]
    assert reading.end_reason == import_queue.IMPORT_PEER_FAILED  # the other rank stops reading
    reading.read_ended.set()
    assert failure_reasons(one_tick(queues)) == [[], []]  # the quarantined READ may still write
    quarantined.read_ended.set()  # the transport fence says the READ stopped
    assert failure_reasons(one_tick(queues)) == [
        ["Mooncake READ failed: rc=-1"], [import_queue.IMPORT_PEER_FAILED]]


def test_a_client_abort_of_an_import_whose_read_is_in_flight_does_not_wait_for_the_read():
    readers = [RankReader(TransferState.TRANSFERRING, reading=True) for _ in range(2)]
    queues = rank_queues(*readers)
    aborted = one_tick(queues, lambda queue: queue.abort_matching("r-7", False))
    assert aborted == [[], []]  # released once the READs stopped, not now
    assert failure_reasons(one_tick(queues)) == [[], []]
    for reader in readers:
        reader.read_ended.set()
    client = import_queue.IMPORT_CLIENT_ABORT
    assert failure_reasons(one_tick(queues)) == [[client], [client]]
