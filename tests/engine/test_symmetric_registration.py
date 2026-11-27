# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Native registration and bounded page copies without CUDA import dependencies.

Compile the GPU-independent definitions from their source files. The address
math and copy engine are the production implementations, not test replicas.
"""
import ast
import enum
import logging
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import typing

import pytest

msgspec = pytest.importorskip("msgspec")
SRT = Path(__file__).resolve().parents[2] / "evolving_infra/engine/decoupled_engine/srt"


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in selected} == names
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *selected,
    ], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


@pytest.fixture(scope="module")
def native():
    ns = dict(vars(typing), msgspec=msgspec, math=math, enum=enum, threading=threading,
              PROTOCOL_VERSION=1, logger=logging.getLogger(__name__))
    definitions(SRT / "mem_cache/memory_pool.py", {"KvBufferDesc"}, ns)
    definitions(SRT / "disaggregation/pull/protocol.py", {
        "ProtocolError", "PoolRegion", "ItemRegion", "PoolLayout", "Registration",
        "_pool_region_from_layout", "_contiguous_runs", "build_page_read_plan",
    }, ns)
    ns.update(POOL_FULL="full", POOL_SWA="swa", POOL_C4="c4", POOL_C128="c128")
    definitions(SRT / "disaggregation/symmetric/export_table.py",
                {"_is_dsv4_pool", "registration_pools_for"}, ns)
    definitions(SRT / "disaggregation/pull/read_engine.py", {"FakeMemory", "FakeReadEngine"}, ns)
    return SimpleNamespace(**ns)


@pytest.mark.parametrize("page_size", [1, 4, 64, 128])
@pytest.mark.parametrize("pool_classes", [
    ("MHATokenToKVPool",),
    ("MHATokenToKVPool", "MHATokenToKVPoolFP4"),
    ("MLATokenToKVPool",),
    # Wrappers whose get_contiguous_buf_infos returns their inner pool's values.
    ("HybridLinearKVPool",),
    ("SWAKVPool",),
    ("MiniMaxSparseKVPool",),
], ids=lambda names: names[-1])
@pytest.mark.parametrize(("source_pages", "target_pages"), [
    ([1], [8]), ([1, 2, 4, 5], [5, 6, 1, 2]), ([8, 3], [1, 7]),
])
def test_registration_copies_pages_within_the_registered_span(
        native, page_size, pool_classes, source_pages, target_pages):
    cls = object
    for name in pool_classes:
        cls = type(name, (cls,), {})
    pool = cls()
    row_bytes, size = 2, 8 * page_size
    descriptor = native.KvBufferDesc("k", (size + page_size, 1), row_bytes=row_bytes, tokens_per_row=1)
    span = descriptor.final_span_bytes(size, page_size)
    stride = descriptor.item_len_bytes(page_size)

    def register(engine, fill):
        ptrs = [engine.memory.alloc(span, fill=fill) for _ in range(2)]
        args = SimpleNamespace(
            page_size=page_size, kv_data_ptrs=ptrs, kv_item_lens=[stride, stride],
            kv_layer_ids=[0, 0], aux_data_ptrs=[], aux_item_lens=[],
            state_types=[], state_data_ptrs=[], state_item_lens=[], engine_rank=0,
        )
        layouts, extra = native.registration_pools_for(kvcache=pool, kv_args=args)
        assert not extra
        registration = native.Registration.from_kv_args(
            kv_args=args, session_id=engine.session_id, attn_tp_size=1, pool_layouts=layouts)
        return registration.pools["full"], ptrs

    owner = native.FakeReadEngine(session_id="owner")
    reader = native.FakeReadEngine(session_id="reader")
    try:
        remote, source_ptrs = register(owner, 0)
        local, target_ptrs = register(reader, 255)
        for entry, ptr in enumerate(source_ptrs):
            for page in range(9):
                owner.memory.view(ptr + page * stride, stride)[:] = bytes([16 * entry + page]) * stride
        local_ptrs, remote_ptrs, lengths = native.build_page_read_plan(
            local=local, remote=remote, local_pages=target_pages, remote_pages=source_pages)
        assert sum(lengths) == len(source_pages) * page_size * row_bytes * 2
        assert reader.batch_read("owner", local_ptrs, remote_ptrs, lengths) == 0
        mapping = dict(zip(target_pages, source_pages))
        for entry, ptr in enumerate(target_ptrs):
            for page in range(9):
                value = 16 * entry + mapping[page] if page in mapping else 255
                assert bytes(reader.memory.view(ptr + page * stride, stride)) == bytes([value]) * stride
    finally:
        owner.close()
        reader.close()


@pytest.fixture(scope="module")
def final_read():
    """The FINAL item path: owner/reader state rows (export_table.py), the read
    plan (importer.py _final_plan) and the fake RDMA engine."""
    ns = dict(vars(typing), msgspec=msgspec, math=math, enum=enum, threading=threading,
              PROTOCOL_VERSION=1, logger=logging.getLogger(__name__))
    definitions(SRT / "disaggregation/pull/protocol.py", {
        "ProtocolError", "PoolRegion", "ItemRegion", "PoolLayout", "Registration",
        "_pool_region_from_layout", "_contiguous_runs", "build_item_read_plan",
    }, ns)
    ns["wire"] = SimpleNamespace(build_item_read_plan=ns["build_item_read_plan"],
                                 ProtocolError=ns["ProtocolError"])
    definitions(SRT / "disaggregation/pull/importer.py", {"_final_plan"}, ns)
    # str(StateType.X) of the engine's str-valued enum (base/conn.py).
    State = enum.Enum("StateType", {"MAMBA": "mamba", "DSV4_REQUEST_STATE": "c128_state"}, type=str)
    ns.update(StateType=State)
    definitions(SRT / "disaggregation/symmetric/export_table.py",
                {"state_pool_key", "_is_dsv4_pool", "mamba_state_slots", "state_indices_for"}, ns)
    ns.update(POOL_STATE=ns["state_pool_key"](State.DSV4_REQUEST_STATE),
              POOL_MAMBA=ns["state_pool_key"](State.MAMBA))
    definitions(SRT / "disaggregation/pull/read_engine.py", {"FakeMemory", "FakeReadEngine"}, ns)
    return SimpleNamespace(**ns)


@pytest.mark.parametrize("with_checkpoint", [False, True])
def test_final_reads_the_owner_gdn_state_slot_into_the_reader_slot(final_read, with_checkpoint, monkeypatch):
    """A hybrid GDN model: FINAL names the owner's recurrent-state slot and the
    reader READs every layer's conv window and SSM state of that slot into the
    slot it allocated; other slots stay as they were."""
    n_slots, items = 8, [96, 4096, 96, 4096]  # per layer: conv window, SSM state
    key = final_read.POOL_MAMBA

    def side(engine, fill, slot):
        ptrs = [engine.memory.alloc(n * n_slots, fill=fill) for n in items]
        args = SimpleNamespace(
            page_size=256, kv_data_ptrs=[], kv_item_lens=[], kv_layer_ids=[],
            aux_data_ptrs=[engine.memory.alloc(64 * n_slots)], aux_item_lens=[64],
            state_types=[final_read.StateType.MAMBA], state_data_ptrs=[ptrs],
            state_item_lens=[items], engine_rank=0,
        )
        registration = final_read.Registration.from_kv_args(
            kv_args=args, session_id=engine.session_id, attn_tp_size=1, pool_layouts=[])
        pool = SimpleNamespace(mamba_pool=object(), translate_mamba_indices=lambda ids: ids)
        allocator = SimpleNamespace(get_kvcache=lambda: type("HybridLinearKVPool", (), {})())
        req = SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=slot))
        rows = final_read.state_indices_for(token_to_kv_pool_allocator=allocator, req=req,
                                            total_tokens=1000, req_to_token_pool=pool)
        return registration, ptrs, rows

    owner = final_read.FakeReadEngine(session_id="owner")
    reader = final_read.FakeReadEngine(session_id="reader")
    try:
        remote, source, owner_rows = side(owner, 0, 3)
        local, target, reader_rows = side(reader, 255, 5)
        assert owner_rows == {key: [3]} and reader_rows == {key: [5]}
        for i, (ptr, n) in enumerate(zip(source, items)):
            for slot in range(n_slots):
                owner.memory.view(ptr + slot * n, n)[:] = bytes([16 * i + slot]) * n
        final = SimpleNamespace(aux_index=2, state_indices=owner_rows)
        kwargs = {}
        if with_checkpoint:
            monkeypatch.setitem(sys.modules, "decoupled_engine.srt.disaggregation.base.conn",
                                SimpleNamespace(StateType=final_read.StateType))
            final.gdn_checkpoint = (768, 1)
            kwargs["local_gdn_checkpoint_slot"] = 7
        local_ptrs, remote_ptrs, lengths = final_read._final_plan(
            final=final, local_aux_index=1, local_state_indices=reader_rows,
            local=local, remote=remote, **kwargs)
        assert sum(lengths) == 64 + (2 if with_checkpoint else 1) * sum(items)
        assert reader.batch_read("owner", local_ptrs, remote_ptrs, lengths) == 0
        for i, (ptr, n) in enumerate(zip(target, items)):
            for slot in range(n_slots):
                want = bytes([16 * i + 3]) * n if slot == 5 else bytes([255]) * n
                if with_checkpoint and slot == 7:
                    want = bytes([16 * i + 1]) * n
                assert bytes(reader.memory.view(ptr + slot * n, n)) == want
    finally:
        owner.close()
        reader.close()


def test_state_rows_without_a_recurrent_state(final_read):
    """A model whose request pool keeps no recurrent state, or a request without
    a slot, publishes no state rows (the FINAL of a pure-attention model)."""
    allocator = SimpleNamespace(get_kvcache=lambda: type("MHATokenToKVPool", (), {})())
    req = SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=4))
    assert final_read.state_indices_for(token_to_kv_pool_allocator=allocator, req=req, total_tokens=8,
                                        req_to_token_pool=SimpleNamespace(mamba_pool=None)) == {}
    no_slot = SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=None))
    assert final_read.state_indices_for(token_to_kv_pool_allocator=allocator, req=no_slot, total_tokens=8,
                                        req_to_token_pool=SimpleNamespace(mamba_pool=object())) == {}
