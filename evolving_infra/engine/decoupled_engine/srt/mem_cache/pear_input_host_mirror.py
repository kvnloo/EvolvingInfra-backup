# SPDX-License-Identifier: MIT
"""Copy an imported PEAR prompt's target and draft KV from P host to D host."""

from __future__ import annotations

import hashlib
import logging
import time
from collections import Counter
from dataclasses import dataclass

import torch
from decoupled_engine.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from decoupled_engine.srt.mem_cache.hicache_storage import PoolName
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
from decoupled_engine.srt.mem_cache.unified_cache.component_type import ComponentType

logger = logging.getLogger(__name__)


@dataclass
class _MirrorJob:
    handle: CacheRequestHandle
    rid: str
    address: str
    epoch: str
    key: RadixKey
    tip_id: int
    locks: list
    planned_nodes: list[int]
    offered: int
    deadline: float
    delay: int = 3
    attempts: int = 0
    reading: bool = False
    expired: bool = False


class PearInputHostMirror:
    """Scheduler-owned. The native storage prefetch owns staging and its final ACK.

    At most ``max_jobs`` imports are mirrored at once (SGLANG_PEAR_INPUT_HOST_MIRROR_JOBS);
    an import that finds them all taken is backed up by D's own writer ("busy")."""

    def __init__(self, cache, max_jobs: int = 1):
        self.cache = cache
        # Active jobs by operation id, in the order every TP rank created them.
        self.jobs: dict[str, _MirrorJob] = {}
        self.max_jobs = max(1, int(max_jobs))

    @property
    def job(self) -> _MirrorJob | None:
        """The oldest active job, None when no import is being mirrored."""
        return next(iter(self.jobs.values()), None)

    @staticmethod
    def supported(cache):
        from decoupled_engine.srt.mem_cache.storage.peer_kv.peer_kv_backend import (
            PeerKVBackend,
        )

        ctl = cache.cache_controller
        group = cache.host_pool_group
        return (
            getattr(cache.tree_core, "pear_gdn", False)
            and cache.pp_size == 1
            and cache.host_memory_mode == "cache"
            and cache.enable_storage
            and cache.linker is None
            and ctl.write_policy == "write_through"
            and isinstance(ctl.storage_backend, PeerKVBackend)
            and group is not None
            and getattr(group, "host_dedup", None) is None
            and PoolName.DRAFT in group.entry_map
            and group.get_entry(PoolName.DRAFT).indices_from_pool == PoolName.KV
        )

    def _same_nonnegative(self, *values):
        """Agree exact span/admission on the already common imported-request path."""
        c = self.cache
        if not c._has_tp_peers():
            return min(values) >= 0
        vote = torch.tensor([v for x in values for v in (x, -x)], dtype=torch.int64)
        c._all_reduce_attn_groups(vote, torch.distributed.ReduceOp.MIN)
        result = vote.tolist()
        return all(
            result[i] >= 0 and result[i] == -result[i + 1]
            for i in range(0, len(result), 2)
        )

    def _missing(self, tip, key_length):
        """Find the contiguous unbacked path above D's last completed host write."""
        root = self.cache.tree_core.root_node
        node = tip
        missing = 0
        while node is not root and not node.backuped:
            if node.evicted:
                return None, -1
            missing += len(node.key)
            node = node.parent
        anchor = node
        depth = missing
        while node is not root:
            if not node.backuped or node.write_through_pending_id is not None:
                return None, -1
            depth += len(node.key)
            node = node.parent
        return (anchor, missing) if depth == key_length else (None, -1)

    def checkpoint_import(self, req, checkpoint):
        """Consensus point for the TP-agreed READY cohort, outside the tree walk.

        Even missing FINAL extension fields, no matching GDN checkpoint or
        a skipped local insert cannot stop a participating rank from voting.
        """
        source = getattr(req, "pear_input_mirror_source", None)
        capture = [] if source is not None else None
        req.pear_input_mirror_capture = capture
        try:
            checkpoint(req, self.cache)
        finally:
            req.pear_input_mirror_capture = None
            req.pear_input_mirror_source = None
        key, tip_id, action = capture[0] if capture else (None, None, None)
        self.offer_or_backup(req.rid, source, key, tip_id, action)

    def offer_or_backup(self, rid, source, key, tip_id, action):
        c = self.cache
        if source is None:
            address = epoch = None
            input_tokens = 0
            oid = f"pear-input-mirror:unmarked:{rid}"
        else:
            address, epoch, tid, attempt, _rid, input_tokens = source
            oid = f"pear-input-mirror:{tid:x}:{attempt}"
        handle = CacheRequestHandle(oid, 0)
        key_length = len(key) if key is not None else 0
        # At most max_jobs bounded GPU holds/peer operations per D. Jobs are
        # installed and retired on TP-agreed transitions, independent of a rank's action.
        available = len(self.jobs) < self.max_jobs
        if available:
            missing = -1
            if (
                address
                and epoch
                and action is not None
                and action.node_ids
                and action.node_ids[-1] == tip_id
                and 0 < key_length <= input_tokens - int(key.is_bigram)
            ):
                _, missing = self._missing(c.tree_core.node_by_id(tip_id), len(key))
                if not (c.prefetch_threshold <= missing <= 262144):
                    missing = -1
            # The token stream is replicated by the scheduler. Also require the
            # same owner lifetime, operation and cache namespace on every rank.
            identity = (
                int.from_bytes(
                    hashlib.blake2b(
                        repr(
                            (address, epoch, oid, key.extra_key, key.cache_salt)
                        ).encode(),
                        digest_size=7,
                    ).digest(),
                    "little",
                )
                if missing >= 0
                else -1
            )
            if self._same_nonnegative(missing, key_length, identity):
                locks = []
                for node_id in dict.fromkeys(action.node_ids):
                    node = c.tree_core.node_by_id(node_id)
                    # FULL locks protect the entire path; keep every original
                    # endpoint's GDN slot alive until local backup takes it.
                    if (
                        node_id == tip_id
                        or node.component_data[ComponentType.MAMBA].value is not None
                    ):
                        locks.append((node_id, c.inc_lock_ref(node_id).to_dec_params()))
                self.jobs[oid] = _MirrorJob(
                    handle,
                    rid,
                    address,
                    epoch,
                    key,
                    tip_id,
                    locks,
                    list(action.node_ids),
                    missing,
                    time.monotonic() + 2.0,
                )
                return
        local = Counter()
        if action is not None:
            c._execute_and_commit_kv_backup(action, mirror_writes=local)
        self._record(rid, handle, "ineligible" if available else "busy", 0, 0, local, 0)

    def expired_event(self):
        """The timeout event of the oldest job past its deadline (one per pass)."""
        if not self.jobs or not self.cache._peer_control_leader():
            return None
        now = time.monotonic()
        for job in self.jobs.values():
            if not job.expired and now >= job.deadline:
                return {"type": "pear_input_mirror_timeout", "operation_id": job.handle.rid}
        return None

    def expire(self, oid):
        job = self.jobs.get(oid)
        if job is None or job.expired:
            return
        job.expired = True
        info = self.cache.ongoing_prefetch.get(job.handle)
        if info is not None:
            # The IO owner must ACK before the destination pages can be reused.
            self.cache.cache_controller.terminate_prefetch(info.operation)

    def _start(self, job):
        c = self.cache
        anchor, missing = self._missing(
            c.tree_core.node_by_id(job.tip_id), len(job.key)
        )
        eligible = (
            missing >= c.prefetch_threshold
            and not c.cache_controller.prefetch_rate_limited()
        )
        if not self._same_nonnegative(missing if eligible else -1):
            return False
        matched = len(job.key) - missing
        c.prefetch_from_storage(
            job.handle,
            anchor.id,
            job.key[matched:].raw_token_ids(),
            last_hash=c.tree_core.get_last_hash_value(anchor.id),
            prefix_keys=c.tree_core.get_prefix_hash_values(anchor.id),
            matched_prefix_tokens=job.key.token_ids[:matched],
            extra_key=job.key.extra_key,
            cache_salt=job.key.cache_salt,
            kv_pull_hint={
                "source_servicer_addr": job.address,
                "owner_cache_epoch": job.epoch,
                "allow_gpu_export": False,
            },
            pear_input_full_only=True,
        )
        job.attempts += 1
        job.reading = True
        return True

    def advance(self):
        # Every rank walks the jobs in creation order, so their votes pair up.
        for job in list(self.jobs.values()):
            self._advance_job(job)

    def _advance_job(self, job):
        if job.reading:
            # Native existing prefetch sync retires or discards the operation
            # on every rank at the same scheduler boundary.
            if job.handle in self.cache.ongoing_prefetch:
                return
            loaded = self.cache.pop_prefetch_loaded_tokens(job.handle)
            if not self._same_nonnegative(loaded):
                self._finish(job, loaded, "rank_commit_difference")
                return
            if loaded or job.expired or job.attempts >= 2:
                self._finish(job, loaded, "expired" if job.expired else "complete")
                return
            # P normally writes fresh pages as it releases the GPU export.
            job.reading = False
            job.delay = 6
        elif job.expired:
            self._finish(job, 0, "expired")
            return
        if job.delay:
            job.delay -= 1
        elif not self._start(job):
            self._finish(job, 0, "declined")

    def _finish(self, job, loaded, status):
        c = self.cache
        local = Counter()
        self.jobs.pop(job.handle.rid, None)
        try:
            # A partial hit can split an edge. Rebuild each action so the
            # uncovered tail and each independently owned GDN state are saved.
            for node_id in job.planned_nodes:
                c._execute_and_commit_kv_backup(
                    c.tree_core.build_backup_kv_action(node_id), mirror_writes=local
                )
        finally:
            for node_id, lock in reversed(job.locks):
                c.dec_lock_ref(node_id, lock)
        c.release_aborted_request(job.handle)  # no IO remains; forget synthetic handle
        self._record(
            job.rid, job.handle, status, job.offered, loaded, local, job.attempts
        )

    def _record(self, rid, handle, status, offered, loaded, local, attempts):
        c = self.cache
        target_size = int(c.host_pool_group.get_pool(PoolName.KV).size_per_token)
        draft_size = int(c.host_pool_group.get_pool(PoolName.DRAFT).size_per_token)
        local_tokens = local["local_kv_d2h_tokens"]
        logger.info(
            "PEAR_INPUT_HOST_MIRROR rid=%s op=%s rank=%d status=%s attempts=%d offered_pages=%d "
            "target_committed_pages=%d target_committed_bytes=%d "
            "draft_committed_pages=%d draft_committed_bytes=%d "
            "local_d2h_pages=%d local_target_d2h_bytes=%d local_draft_d2h_bytes=%d "
            "local_gdn_d2h_slots=%d",
            rid,
            handle.rid,
            c._lockstep_tp_rank(),
            status,
            attempts,
            offered // c.page_size,
            loaded // c.page_size,
            loaded * target_size,
            loaded // c.page_size,
            loaded * draft_size,
            local_tokens // c.page_size,
            local_tokens * target_size,
            local_tokens * draft_size,
            local["local_gdn_d2h_slots"],
        )

    def clear(self):
        jobs, self.jobs = list(self.jobs.values()), {}
        for job in jobs:
            self.cache.release_aborted_request(job.handle)
            for node_id, lock in reversed(job.locks):
                self.cache.dec_lock_ref(node_id, lock)
