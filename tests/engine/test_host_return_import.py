# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The P side accepts a D->P host-return event whose key holds image pad values.

A cache key of a request with images carries, at every image position, a pad
value of MM_PAD_SHIFT_VALUE plus 62 bits of a SHA-256 digest (up to about
2^62). The event's token ids build a RadixKey of signed 64-bit integers, so
the event's validation bounds them by 2^63.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.mem_cache.storage.peer_kv.peer_kv_backend import (  # noqa: E402
    PeerKVBackend,
)
from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402

# MM_PAD_SHIFT_VALUE plus the widest 62-bit digest (_MM_WIDE_PAD_MASK).
WIDEST_IMAGE_PAD = 1_000_000 + (1 << 62) - 1


class PassedValidation(Exception):
    pass


def begin_import(token_ids):
    """Run the P-side import of one event until its first tree lookup."""
    stats = []

    def match_prefix(params):
        raise PassedValidation(params)

    cache = SimpleNamespace(
        host_return_epoch="epoch-1",
        _host_return_stat=lambda name, n=1: stats.append(name),
        _host_return_imports={},
        enable_storage=True,
        host_memory_mode="cache",
        cache_controller=SimpleNamespace(storage_backend=object.__new__(PeerKVBackend)),
        ongoing_prefetch={},
        page_size=256,
        tree_core=SimpleNamespace(is_eagle=False),
        match_prefix=match_prefix,
    )
    event = {
        "operation_id": "op-1",
        "owner_cache_epoch": "epoch-1",
        "source_servicer_addr": "d0.example:30800",
        "token_ids": token_ids,
        "prompt_tokens": 256,
        "timeout_ms": 1000,
        "max_tokens": 4096,
        "page_size": 256,
        "is_bigram": False,
        "cache_salt": None,
        "extra_key": None,
    }
    try:
        UnifiedRadixCache._begin_host_return_import(cache, event)
    except PassedValidation:
        return True, stats
    return False, stats


def test_event_with_image_pad_token_ids_is_imported():
    passed, stats = begin_import([1, 2, WIDEST_IMAGE_PAD, 3] * 128)
    assert passed, f"the import stopped at validation: {stats}"
    assert "p_drop_invalid" not in stats


def test_event_with_token_ids_past_int64_is_dropped():
    passed, stats = begin_import([1, 2, 1 << 63, 3] * 128)
    assert not passed
    assert stats[-1] == "p_drop_invalid"


def test_a_host_return_step_logs_one_key_value_line_on_the_control_leader(caplog):
    lines = []
    for leader in (True, False):
        cache = SimpleNamespace(_peer_control_leader=lambda leader=leader: leader)
        with caplog.at_level("INFO", logger="decoupled_engine.srt.mem_cache.unified_radix_cache"):
            caplog.clear()
            UnifiedRadixCache._log_host_return_event(
                cache, "import_done", "host-return:a:1", status="anchor_pending", loaded=0)
            lines.append([r.getMessage() for r in caplog.records])
    assert lines[1] == []
    [line] = lines[0]
    fields = dict(part.split("=", 1) for part in line.split()[1:])
    assert line.startswith("host_return ")
    assert fields["event"] == "import_done" and fields["oid"] == "host-return:a:1"
    assert fields["status"] == "anchor_pending" and fields["loaded"] == "0" and int(fields["t_ms"]) > 0
