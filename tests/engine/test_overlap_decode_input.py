# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Check that early socket reads preserve the ordinary scheduler input order."""
import pickle
from array import array
from collections import deque
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

component = Path(__file__).resolve().parents[2] / (
    "evolving_infra/engine/decoupled_engine/srt/managers/"
    "scheduler_components/overlap_decode_input.py"
)
spec = spec_from_file_location("overlap_decode_input", component)
module = module_from_spec(spec)
spec.loader.exec_module(module)


def make_stage(initial):
    source = deque(initial)
    reads, active = [], []

    def read_one():
        reads.append(True)
        if not source:
            raise BlockingIOError
        return source.popleft()

    stage = module.OverlapDecodeInput(
        read_one, BlockingIOError, SimpleNamespace(record_scheduler_active=active.append)
    )
    return stage, source, reads, active


def test_prefetch_leaves_one_message_for_the_ordinary_tick():
    ids = [-2**31, 3, 2**31 - 1]
    request = SimpleNamespace(kv_import={}, mm_inputs=SimpleNamespace(padded_input_ids=ids))
    stage, source, reads, active = make_stage([request, "control"])
    stage.prefetch()
    stage.prefetch()
    assert list(source) == ["control"]
    assert len(reads) == len(active) == 1
    packed = stage.pending.popleft().mm_inputs.padded_input_ids
    assert packed == array("i", ids)
    received = pickle.loads(pickle.dumps(packed))
    result = module.widen_decode_ids(received)
    assert result == array("q", ids)
    result[0] = 8
    assert list(received) == ids == list(packed)
    stage.prefetch()
    assert stage.pending.popleft() == "control"
    assert (stage.ticks, stage.messages, stage.padded) == (3, 2, 1)


@pytest.mark.parametrize("kv_import,ids", [(None, [1]), ({}, [2**48])])
def test_unmodified_inputs_and_recovery_after_empty_socket(kv_import, ids):
    stage, source, _, active = make_stage([])
    stage.prefetch()
    assert not stage.pending and not active
    req = SimpleNamespace(kv_import=kv_import, mm_inputs=SimpleNamespace(padded_input_ids=ids))
    source.append(req)
    stage.prefetch()
    assert stage.pending.popleft().mm_inputs.padded_input_ids is ids
    assert not stage.padded and len(active) == 1


def test_leader_stages_only_tokenizer_socket_and_preserves_control_order(monkeypatch):
    receiver_module = pytest.importorskip(
        "decoupled_engine.srt.managers.scheduler_components.request_receiver"
    )
    events = []
    queues = {"tokenizer": deque(["first", "second"]), "rpc": deque(["rpc-request"])}
    demotes, touches = deque(["demote"]), deque(["touch"])

    def read_socket(name, flags):
        assert flags == receiver_module.zmq.NOBLOCK
        events.append(name)
        if not queues[name]:
            raise receiver_module.zmq.Again
        return queues[name].popleft()

    def pull(queue, name):
        events.append(name)
        return queue.popleft() if queue else None

    def control(requests):
        events.append(("late-d", tuple(requests)))
        return ["admit"]

    def broadcast(self, requests, local):
        events.append(("broadcast", tuple(requests)))
        return requests

    monkeypatch.setattr(receiver_module, "sock_recv", read_socket)
    monkeypatch.setattr(receiver_module, "get_parallel", lambda: SimpleNamespace(
        pp_rank=0, attn_tp_rank=0, attn_cp_rank=0))
    monkeypatch.setattr(receiver_module, "get_disagg", lambda: SimpleNamespace(language_only=False))
    monkeypatch.setattr(receiver_module.SchedulerRequestReceiver, "_broadcast_reqs_across_ranks", broadcast)
    receiver = receiver_module.SchedulerRequestReceiver(
        recv_from_tokenizer="tokenizer", recv_from_rpc="rpc", max_recv_per_poll=2,
        recv_skipper=None, input_blocker=None, mm_receiver=None, server_args=None,
        model_config=SimpleNamespace(is_multimodal=False), stream_output=None, get_last_batch=None,
        peer_kv_demote_source=lambda: pull(demotes, "demote-source"),
        peer_kv_touch_source=lambda: pull(touches, "touch-source"),
        late_d_control_source=control, kv_session_clock_source=lambda requests: "clock",
    )
    receiver, stage = receiver.stage_decode_tokenizer_input(
        SimpleNamespace(record_scheduler_active=lambda start: None)
    )
    stage.prefetch()
    assert events == ["tokenizer"]
    assert receiver.recv_requests() == ["clock", "demote", "touch", "admit"]
    assert list(stage.pending) == ["first"]
    assert receiver.recv_requests() == ["clock", "first", "second", "admit"]
    assert receiver.recv_requests() == ["clock", "rpc-request", "admit"]
    assert [event[1] for event in events if isinstance(event, tuple) and event[0] == "late-d"] == [
        ("demote", "touch"), ("first", "second"), ("rpc-request",),
    ]
    assert sum(isinstance(event, tuple) and event[0] == "broadcast" for event in events) == 3


@pytest.mark.parametrize("prefix", [[], [81, 82]])
def test_real_processor_output_survives_tp_pickle_and_admission(prefix):
    schedule = pytest.importorskip("decoupled_engine.srt.managers.schedule_batch")
    scheduler = pytest.importorskip("decoupled_engine.srt.managers.scheduler").Scheduler
    ids = [23, 536870913, 26]
    mm = schedule.MultimodalProcessorOutput(mm_items=[], padded_input_ids=ids)
    req = SimpleNamespace(input_ids=array("q", [23, 24, 26]), kv_import={"mode": "pull"}, mm_inputs=mm)
    stage, _, _, _ = make_stage([req])
    stage.prefetch()
    broadcast = pickle.dumps([stage.pending.popleft()])
    for rank in range(4):
        delivered, = pickle.loads(broadcast)
        output = SimpleNamespace(origin_input_ids=array("q", prefix) + delivered.input_ids)
        image_inputs = schedule.MultimodalInputs.from_processor_output(delivered.mm_inputs)
        assert scheduler._try_apply_padded_mm_input_ids(delivered, output, image_inputs)
        assert output.origin_input_ids == array("q", prefix + ids)
        output.origin_input_ids[-1] = rank
        assert list(delivered.mm_inputs.padded_input_ids) == ids
