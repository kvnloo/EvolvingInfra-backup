# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""CPU-only tests for ordering of a prefetched decode input tick."""
from array import array
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace


component = Path(__file__).resolve().parents[2] / (
    "evolving_infra/engine/decoupled_engine/srt/managers/"
    "scheduler_components/overlap_decode_input.py"
)
spec = spec_from_file_location("overlap_decode_input", component)
module = module_from_spec(spec)
spec.loader.exec_module(module)


@dataclass
class Receiver:
    batches: list
    step_sync_flag_sink: object

    def recv_requests(self):
        flag, batch = self.batches.pop(0)
        self.step_sync_flag_sink(flag)
        return batch


def test_each_tick_is_delivered_once_and_applies_its_flag_at_dispatch():
    flags, active = [], []
    req = SimpleNamespace(kv_import={"room": 1}, mm_inputs=SimpleNamespace(padded_input_ids=[11, 12]))
    release = object()
    receiver = Receiver([(True, [req, release]), (False, [])], flags.append)
    stage = module.OverlapDecodeInput(receiver, SimpleNamespace(record_scheduler_active=active.append))
    assert stage.take() is None
    stage.prefetch()
    assert flags == []
    assert req.mm_inputs._decode_padded_ids == array("q", [11, 12])
    assert req.mm_inputs.padded_input_ids == [11, 12]
    assert stage.take() == [req, release]
    assert flags == [True]
    stage.prefetch()
    assert flags == [True]
    assert stage.take() == []
    assert stage.take() is None
    assert flags == [True, False]
    assert len(active) == 1
