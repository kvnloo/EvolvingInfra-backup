# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Switches and helpers of the PEAR GDN cache rules (off by default).

With ``SGLANG_PEAR_GDN_CACHE=1`` the radix tree keeps GDN (Mamba) states under
five rules:

1. A cached text keeps a state at every multiple of the checkpoint interval
   (``SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL``, 8,192 tokens) and one at its tail,
   the last page boundary the text reaches.
2. A state leaves the cache only together with KV. KV is evicted from a text's
   tail backward, one segment at a time: a segment ends at a state and starts
   right after the previous state, so evicting it frees the state at its end.
   A checkpoint stays as long as all KV before it is cached.
3. When a text is extended, its old tail state is freed at once, unless it lies
   on a checkpoint position.
4. The device and host state pools are sized from the expected number of
   running requests, cached texts and their average length
   (``SGLANG_PEAR_GDN_POOL_*``); KV takes the rest.
5. When the state pool runs out before KV does, eviction takes the least
   recently used text's tail segment, KV with its state.
"""
from __future__ import annotations

import logging
from typing import Optional

from decoupled_engine.srt.environ import envs

logger = logging.getLogger(__name__)

# Slots a running request holds: its working state and two tracking slots.
SLOTS_PER_RUNNING_REQUEST = 3


class _Settings:
    """Read once per process; tests rebuild it with ``reload()``."""

    def __init__(self) -> None:
        self.enabled = envs.SGLANG_PEAR_GDN_CACHE.get()
        self.interval = envs.SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL.get()
        if self.interval <= 0:
            raise ValueError(
                f"SGLANG_PEAR_GDN_CHECKPOINT_INTERVAL must be positive, got {self.interval}"
            )
        self.cached_texts = envs.SGLANG_PEAR_GDN_POOL_CACHED_TEXTS.get()
        self.avg_text_len = envs.SGLANG_PEAR_GDN_POOL_AVG_TEXT_LEN.get()
        self.host_cached_texts = envs.SGLANG_PEAR_GDN_HOST_CACHED_TEXTS.get()
        self.host_avg_text_len = envs.SGLANG_PEAR_GDN_HOST_AVG_TEXT_LEN.get()


_settings = _Settings()


def reload() -> None:
    """Re-read the environment (unit tests switch the rules per case)."""
    global _settings
    _settings = _Settings()


def enabled() -> bool:
    return _settings.enabled


def checkpoint_interval() -> int:
    return _settings.interval


def is_checkpoint(position: int) -> bool:
    """A state at ``position`` is a checkpoint: it stays when its text grows."""
    return position > 0 and position % _settings.interval == 0


def checkpoints_in(start: int, end: int) -> int:
    """Number of checkpoint positions in ``(start, end]``."""
    if end <= start:
        return 0
    interval = _settings.interval
    return end // interval - start // interval


def last_checkpoint_in(start: int, end: int) -> Optional[int]:
    """Largest checkpoint position in ``(start, end]``, or None."""
    interval = _settings.interval
    position = end // interval * interval
    return position if position > start else None


def state_slots_for_texts(texts: int, avg_text_len: int) -> int:
    """States cached texts hold under rule 1: one per checkpoint plus the tail."""
    return texts * (avg_text_len // _settings.interval + 1)


def device_pool_slots(max_running_requests: int) -> Optional[int]:
    """Rule 4 on the device: running requests x 3 + cached texts x (L / 8192 + 1).

    None when the cached-text parameters are not set (the engine's own sizing);
    with the rules on, that case logs a warning, because the pools then do not
    follow rule 4.
    """
    if _settings.cached_texts is None or _settings.avg_text_len is None:
        if _settings.enabled:
            logger.warning(
                "SGLANG_PEAR_GDN_CACHE=1 without SGLANG_PEAR_GDN_POOL_CACHED_TEXTS and "
                "SGLANG_PEAR_GDN_POOL_AVG_TEXT_LEN: the GDN state pool is sized by "
                "--mamba-full-memory-ratio, not by rule 4"
            )
        return None
    return SLOTS_PER_RUNNING_REQUEST * max_running_requests + state_slots_for_texts(
        _settings.cached_texts, _settings.avg_text_len
    )


def host_pool_params() -> Optional[tuple[int, int]]:
    """(cached texts, average length) of the host tier, or None when unset."""
    texts = _settings.host_cached_texts
    avg = _settings.host_avg_text_len
    if texts is None:
        return None
    if avg is None:
        avg = _settings.avg_text_len
    if avg is None:
        return None
    return texts, avg


class DropCounter:
    """Counts the last-resort drops of checkpoint states (rule 2 broken to stay
    up), and the admissions held back because eviction freed less KV than the
    evictable count promised."""

    def __init__(self) -> None:
        self.internal_states_dropped = 0
        self.checkpoint_inserts_skipped = 0
        self.kv_admission_shortfalls = 0

    def note_internal_drop(self, n: int = 1) -> None:
        self.internal_states_dropped += n
        total = self.internal_states_dropped
        if total <= 10 or total % 100 == 0:
            logger.warning(
                "PEAR GDN cache: the state pool is full of states on locked paths; "
                "dropped an internal checkpoint state by LRU (total dropped %d)",
                total,
            )

    def note_skipped_insert(self, n: int = 1) -> None:
        self.checkpoint_inserts_skipped += n
        total = self.checkpoint_inserts_skipped
        if total <= 10 or total % 100 == 0:
            logger.warning(
                "PEAR GDN cache: no free state slot for a checkpoint insert; "
                "the state stays with the request (total skipped %d)",
                total,
            )

    def note_kv_admission_shortfall(self, missing_tokens: int) -> None:
        self.kv_admission_shortfalls += 1
        total = self.kv_admission_shortfalls
        if total <= 10 or total % 100 == 0:
            logger.warning(
                "PEAR GDN cache: eviction freed %d KV tokens fewer than admission "
                "counted as evictable; the request stays queued (total %d)",
                missing_tokens,
                total,
            )


DROPS = DropCounter()
