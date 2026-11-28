# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
from array import array
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

source = (
    Path(__file__).resolve().parents[2]
    / "evolving_infra/engine/decoupled_engine/srt/managers/shared_decode_input.py"
)
spec = spec_from_file_location("shared_decode_input", source)
shared = module_from_spec(spec)
spec.loader.exec_module(shared)


def make_request(rid="robot", transfer=98):
    inputs = array("q", [5, 99, 99, 7])
    item = SimpleNamespace(
        feature=None,
        precomputed_embeddings=None,
        model_specific_data={
            "raw_input_ids": [-1, 99, 2**40],
            "prepared_image_layout": {"revision": 1},
            "prepared_image_source": {"image_index": 0},
        },
    )
    return SimpleNamespace(
        rid=rid,
        kv_import={"transfer_id": transfer},
        session_params=None,
        input_embeds=None,
        input_ids=inputs,
        shared_decode_input=None,
        mm_inputs=SimpleNamespace(
            mm_items=[item],
            input_ids=None,
            padded_input_ids=[5, -(2**40), -(2**40), 7],
            mrope_positions=None,
            prepared_mrope_length=4,
        ),
    )


@pytest.fixture
def publisher(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "_ROOT", tmp_path)
    pub = shared.SharedDecodeInputPublisher(min_tokens=4, capacity=1024)
    yield pub
    pub.close()


def test_reads_are_private_and_keep_rebootstrap_input(publisher):
    req = make_request()
    wire = publisher.prepare(req)
    ref = wire.shared_decode_input
    assert wire.input_ids is None and wire.mm_inputs.padded_input_ids is None
    assert "raw_input_ids" not in wire.mm_inputs.mm_items[0].model_specific_data
    shared.materialize(wire)
    assert wire.input_ids == req.input_ids
    assert list(wire.mm_inputs.padded_input_ids) == req.mm_inputs.padded_input_ids
    assert list(wire.mm_inputs.mm_items[0].model_specific_data["raw_input_ids"]) == [
        -1,
        99,
        2**40,
    ]
    wire.mm_inputs.padded_input_ids[1] = 42
    shared.materialize(wire)
    assert wire.mm_inputs.padded_input_ids[1] == -(2**40)
    assert shared._path(ref).stat().st_mode & 0o222 == 0
    publisher.discard_unsent((wire,))
    assert not shared._path(ref).exists() and publisher.pending_bytes == 0


def test_stale_body_cannot_open_new_incarnation(publisher):
    old = publisher.prepare(make_request())
    publisher.discard_unsent((old,))
    new = publisher.prepare(make_request())
    assert new.shared_decode_input.generation != old.shared_decode_input.generation
    with pytest.raises(FileNotFoundError):
        shared.materialize(old)
    old.shared_decode_input = new.shared_decode_input
    old.kv_import = {"transfer_id": 99}
    with pytest.raises(ValueError, match="identity"):
        shared.materialize(old)
    shared.materialize(new)


def test_bounded_fallback_keeps_original_request_and_controls(publisher):
    pub = publisher
    req = make_request()
    pub.capacity = 152
    wire = pub.prepare(req)
    assert wire is not req
    assert pub.prepare(req) is req and pub.counts["inline_capacity"] == 1
    pub.discard_unsent((wire,))
    assert pub.prepare(req) is not req
    req.input_ids = array("q", [1])
    assert pub.prepare(req) is req and pub.counts["inline_short"] == 1
    req = make_request()
    req.mm_inputs.mm_items[0].feature = b"pixels"
    assert pub.prepare(req) is req and pub.counts["inline_unsupported"] == 1
    req.kv_import = None
    assert pub.prepare(req) is req


def test_clean_orphaned_publishers_leaves_active_files(publisher):
    wire = publisher.prepare(make_request())
    root = shared._ROOT
    orphan = root / (shared._PREFIX + "abcd1234")
    orphan.mkdir()
    (orphan / ".owner").touch()
    (orphan / "older-generation").write_bytes(b"undelivered")
    shared._remove_abandoned_directories()
    assert not orphan.exists()
    assert shared._path(wire.shared_decode_input).is_file()


def test_different_model_ids_and_recovery_attempts(publisher):
    request = make_request()
    request.mm_inputs.input_ids = [0, 0, 0, 0]
    assert publisher.prepare(request) is request
    request.mm_inputs.input_ids = list(request.input_ids)
    request.kv_import["attempt_id"] = 1
    wire = publisher.prepare(request)
    wire.kv_import = dict(wire.kv_import, attempt_id=2)
    with pytest.raises(ValueError, match="identity"):
        shared.materialize(wire)
    wire.kv_import["attempt_id"] = 1
    shared.materialize(wire)
    assert wire.mm_inputs.input_ids == request.input_ids
