# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Local tokenizer-to-TP transport for prepared Qwen decode prompts.

Only the named spans leave the ordinary, ordered request envelope. All TP
ranks own their arrays before the leader unlinks the immutable publication.
"""

from __future__ import annotations

import atexit
import copy
import fcntl
import hashlib
import json
import logging
import mmap
import os
import re
import shutil
import struct
import tempfile
import uuid
from array import array
from collections import Counter
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)
_ROOT = Path("/dev/shm")
_PREFIX = f"pear-decode-{os.getuid()}-"
_HEADER = struct.Struct("<8s16s16sQQBB6x")
_MAGIC = b"PEARIN01"
_MIN_TOKENS = 8192
_MAX_PENDING_BYTES = 128 * 1024 * 1024


class SharedDecodeInputRef(NamedTuple):
    directory: str
    generation: str
    prompt_tokens: int
    raw_tokens: int
    dense_positions: bool
    mm_input_ids: bool

    def size(self):
        fields = 5 if self.dense_positions else 2
        return _HEADER.size + 8 * (fields * self.prompt_tokens + self.raw_tokens)


def _path(ref):
    if not re.fullmatch(re.escape(_PREFIX) + r"[a-z0-9_]{8}", ref.directory):
        raise ValueError("invalid shared decode directory")
    if not re.fullmatch(r"[a-f0-9]{32}", ref.generation):
        raise ValueError("invalid shared decode generation")
    return _ROOT / ref.directory / ref.generation


def _remove_abandoned_directories():
    # Multiple colocated workers can create publications. An exclusive lock
    # protects each live writer, including PID reuse or separate PID namespaces.
    for directory in _ROOT.glob(_PREFIX + "*"):
        try:
            if directory.is_symlink() or directory.stat().st_uid != os.getuid():
                continue
            with (directory / ".owner").open("rb") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(directory)
        except (FileNotFoundError, BlockingIOError):
            continue


def _header(req, ref):
    mark = req.kv_import
    identity = hashlib.blake2b(
        json.dumps(
            [
                req.rid,
                mark["transfer_id"],
                mark.get("attempt_id"),
                mark.get("owner_worker"),
                mark.get("owner_addr"),
            ],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode(),
        digest_size=16,
    ).digest()
    return _HEADER.pack(
        _MAGIC,
        bytes.fromhex(ref.generation),
        identity,
        ref.prompt_tokens,
        ref.raw_tokens,
        ref.dense_positions,
        ref.mm_input_ids,
    )


def _ids(values):
    return (
        values
        if isinstance(values, array) and values.typecode == "q"
        else array("q", values)
    )


class SharedDecodeInputPublisher:
    def __init__(self, min_tokens=_MIN_TOKENS, capacity=_MAX_PENDING_BYTES):
        self.min_tokens = min_tokens
        self.capacity = capacity
        self.directory = None
        self.owner_lock = None
        self.pending = {}
        self.pending_bytes = 0
        self.counts = Counter()
        atexit.register(self.close)

    def close(self):
        if self.counts:
            logger.info("PEAR decode ingress tokenizer final %s", dict(self.counts))
            self.counts.clear()
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
        if self.owner_lock is not None:
            self.owner_lock.close()
            self.owner_lock = None
        self.pending.clear()
        self.pending_bytes = 0

    def _open_directory(self):
        _remove_abandoned_directories()
        directory = tempfile.TemporaryDirectory(dir=_ROOT, prefix=_PREFIX)
        path = Path(directory.name)
        owner = (path / ".creating").open("xb")
        try:
            fcntl.flock(owner, fcntl.LOCK_EX)
            # Scanners only see .owner after we have locked it.
            (path / ".creating").rename(path / ".owner")
        except BaseException:
            owner.close()
            directory.cleanup()
            raise
        self.directory = directory
        self.owner_lock = owner

    def _record(self, route, size=0):
        self.counts[route] += 1
        self.counts["shared_bytes"] += size
        if self.counts[route] == 1 or self.counts[route] % 32 == 0:
            logger.info("PEAR decode ingress tokenizer %s", dict(self.counts))

    def _has_capacity(self, size):
        if size > self.capacity:
            return False
        if self.pending_bytes + size > self.capacity or (
            self.pending and self.counts["shared"] % 64 == 0
        ):
            for path, nbytes in tuple(self.pending.items()):
                if not path.exists():
                    del self.pending[path]
                    self.pending_bytes -= nbytes
        return self.pending_bytes + size <= self.capacity

    def prepare(self, req):
        mm = req.mm_inputs
        if req.kv_import is None:
            return req
        if req.input_ids is None or len(req.input_ids) < self.min_tokens:
            self._record("inline_short")
            return req

        if (
            not isinstance(req.kv_import, dict)
            or "transfer_id" not in req.kv_import
            or req.session_params is not None
            or req.input_embeds is not None
            or mm is None
            or not mm.mm_items
            or mm.padded_input_ids is None
            or len(mm.padded_input_ids) != len(req.input_ids)
            or any(
                item.feature is not None
                or item.precomputed_embeddings is not None
                or "prepared_image_source" not in (item.model_specific_data or {})
                for item in mm.mm_items
            )
        ):
            self._record("inline_unsupported")
            return req
        meta = mm.mm_items[0].model_specific_data
        raw = meta.get("raw_input_ids")
        positions = mm.mrope_positions
        count = len(req.input_ids)
        if positions is not None:
            import torch

        if (
            raw is None
            or "prepared_image_layout" not in meta
            or (positions is None and mm.prepared_mrope_length != count)
            or (
                positions is not None
                and (
                    positions.device.type != "cpu"
                    or positions.dtype != torch.int64
                    or tuple(positions.shape) != (3, count)
                )
            )
        ):
            self._record("inline_unsupported")
            return req

        # The original request stays intact for disconnection, logging, and
        # inline fallback if local tmpfs is unavailable or full.
        path = None
        created = False
        try:
            if (
                mm.input_ids is not None
                and mm.input_ids is not req.input_ids
                and _ids(mm.input_ids) != req.input_ids
            ):
                self._record("inline_unsupported")
                return req
            if self.directory is None:
                self._open_directory()
            ref = SharedDecodeInputRef(
                Path(self.directory.name).name,
                uuid.uuid4().hex,
                count,
                len(raw),
                positions is not None,
                mm.input_ids is not None,
            )
            size = ref.size()
            if not self._has_capacity(size):
                self._record("inline_capacity")
                return req
            path = _path(ref)
            with path.open("xb") as fp:
                created = True
                fp.write(_header(req, ref))
                for values in (req.input_ids, mm.padded_input_ids, raw):
                    fp.write(memoryview(_ids(values)).cast("B"))
                if positions is not None:
                    fp.write(memoryview(positions.contiguous().numpy()).cast("B"))
                if fp.tell() != size:
                    raise ValueError("inconsistent shared decode input lengths")
            path.chmod(0o400)
            wire = copy.copy(req)
            wire.input_ids = None
            wire.shared_decode_input = ref
            wire.mm_inputs = copy.copy(mm)
            wire.mm_inputs.padded_input_ids = None
            wire.mm_inputs.input_ids = None
            wire.mm_inputs.mrope_positions = None
            wire.mm_inputs.mm_items = list(mm.mm_items)
            first = copy.copy(mm.mm_items[0])
            first.model_specific_data = dict(meta)
            del first.model_specific_data["raw_input_ids"]
            wire.mm_inputs.mm_items[0] = first
            self.pending[path] = size
            self.pending_bytes += size
        except (OSError, ValueError, TypeError, OverflowError):
            if created:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Failed to remove incomplete shared decode input")
            self._record("inline_publish_failure")
            return req
        self._record("shared", size)
        return wire

    def discard_unsent(self, requests):
        for req in requests:
            ref = getattr(req, "shared_decode_input", None)
            if ref is not None:
                path = _path(ref)
                path.unlink(missing_ok=True)
                self.pending_bytes -= self.pending.pop(path, 0)


def materialize(req):
    """Copy into private writable buffers. No request borrows the mmap."""
    ref = req.shared_decode_input
    with _path(ref).open("rb") as fp:
        if (
            ref.prompt_tokens < 1
            or ref.raw_tokens < 1
            or os.fstat(fp.fileno()).st_size != ref.size()
        ):
            raise ValueError("shared decode input length mismatch")
        with mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as body:
            if body[: _HEADER.size] != _header(req, ref):
                raise ValueError("shared decode input identity mismatch")
            offset = _HEADER.size

            def read_ids(n):
                nonlocal offset
                ids = array("q")
                end = offset + 8 * n
                with memoryview(body)[offset:end] as span:
                    ids.frombytes(span)
                offset = end
                return ids

            prompt = read_ids(ref.prompt_tokens)
            padded = read_ids(ref.prompt_tokens)
            raw = read_ids(ref.raw_tokens)
            positions = None
            if ref.dense_positions:
                import torch

                data = read_ids(3 * ref.prompt_tokens)
                positions = torch.frombuffer(data, dtype=torch.int64).reshape(
                    3, ref.prompt_tokens
                )

    req.input_ids = prompt
    mm = req.mm_inputs
    mm.padded_input_ids = padded
    mm.input_ids = prompt if ref.mm_input_ids else None
    mm.mrope_positions = positions
    mm.mm_items[0].model_specific_data["raw_input_ids"] = raw


def materialize_received(batch, parallel):
    """Agree on the same payload or rejection before the scheduler sees it."""
    from decoupled_engine.srt.managers.io_struct import (
        BatchTokenizedGenerateReqInput,
        MMInputsProcessError,
    )

    requests = [
        sub
        for obj in batch
        for sub in (
            obj.batch if isinstance(obj, BatchTokenizedGenerateReqInput) else (obj,)
        )
        if getattr(sub, "shared_decode_input", None) is not None
    ]
    if not requests:
        return

    import torch
    import torch.distributed as dist

    tp = parallel.tp_group
    rank = parallel.tp_rank
    size = parallel.tp_size
    ok = []
    for req in requests:
        try:
            materialize(req)
        except Exception:
            logger.exception("PEAR decode ingress local read failed rid=%s", req.rid)
            ok.append(0)
        else:
            ok.append(1)

    # Row 0 detects any failing rank. Row 1 elects a good source on failure.
    # This fence also proves no rank still needs the publication's name.
    votes = torch.tensor(
        [ok, [rank if value else size for value in ok]], dtype=torch.int32, device="cpu"
    )
    dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    complete, sources = votes.tolist()
    for idx, req in enumerate(requests):
        ref = req.shared_decode_input
        if complete[idx]:
            result = "materialized"
        elif sources[idx] < size:
            payload = [(req.input_ids, req.mm_inputs) if rank == sources[idx] else None]
            dist.broadcast_object_list(
                payload, src=tp.ranks[sources[idx]], group=tp.cpu_group
            )
            req.input_ids, req.mm_inputs = payload[0]
            result = "recovered_full_broadcast"
        else:
            # Keep the descriptor as a marker for the pre-admission abort:
            # no destination buffers or KV READs exist for this request.
            req.input_ids = array("q", [0])
            req.mm_inputs = MMInputsProcessError(
                "All TP ranks failed to read the shared decode input."
            )
            result = "failed"
        if rank == 0:
            try:
                path = _path(ref)
                if ok[idx]:
                    path.unlink(missing_ok=True)
                elif path.exists():
                    # A damaged or stale descriptor must never unlink a
                    # different publication, even when every opener rejected it.
                    with path.open("rb") as fp:
                        own_body = fp.read(_HEADER.size) == _header(req, ref)
                    if own_body:
                        path.unlink(missing_ok=True)
            except (OSError, ValueError):
                logger.exception("PEAR decode ingress cleanup failed rid=%s", req.rid)
            logger.info(
                "PEAR decode ingress scheduler %s rid=%s bytes=%d",
                result,
                req.rid,
                ref.size(),
            )
        if result != "failed":
            req.shared_decode_input = None


def reject_unreadable_import(scheduler, req, message):
    from http import HTTPStatus

    from decoupled_engine.srt.disaggregation.utils import prepare_abort
    from decoupled_engine.srt.mem_cache.unified_cache.session_ref_tracker import (
        forget_kv_session_request,
    )

    # No destination pages or READs exist for this new request. A late duplicate
    # cannot cancel another live copy or replace its terminal transfer record.
    queue = scheduler.import_queue
    mark = req.import_mark
    if mark is not None:
        known = mark.transfer_id in queue.active or any(
            entry.transfer_id == mark.transfer_id for entry in queue.pending
        )
        if queue.late_port is not None:
            known |= queue.late_port.key_state(mark.transfer_id) != "unknown"
        if not known:
            try:
                queue.reader_plane.abort_pending(
                    mark, "shared_decode_input_unavailable"
                )
            except (ValueError, RuntimeError):
                # The reader I/O thread can already own another attempt, or
                # have an active import after the scheduler removed its entry.
                logger.warning(
                    "PEAR decode ingress kept an existing reader transfer rid=%s transfer=%d",
                    req.rid,
                    mark.transfer_id,
                    exc_info=True,
                )
            else:
                if queue.late_port is not None:
                    queue.late_port.note_ended(mark.transfer_id)
    prepare_abort(req, message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
    scheduler.output_streamer.stream_output([req], req.return_logprob)
    forget_kv_session_request(scheduler, req)
