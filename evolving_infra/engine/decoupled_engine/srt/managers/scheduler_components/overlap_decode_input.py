# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Receive the next TP input tick while a symmetric decode forward is running."""
import dataclasses
import logging
import time
from array import array


logger = logging.getLogger(__name__)


class OverlapDecodeInput:
    def __init__(self, receiver, metrics):
        self.sink = receiver.step_sync_flag_sink
        self.flag = None
        self.receiver = (
            dataclasses.replace(receiver, step_sync_flag_sink=self._save_flag)
            if self.sink is not None else receiver
        )
        self.metrics = metrics
        self.pending = None
        self.ticks = 0
        self.messages = 0
        self.padded = 0

    def _save_flag(self, flag):
        # A HiCache flag belongs to the step that dispatches the requests.
        # The result currently being retired still uses this step's flag.
        self.flag = flag

    def prefetch(self):
        if self.pending is not None:
            raise RuntimeError("decode input tick already prefetched")
        start = time.monotonic_ns()
        self.pending = self.receiver.recv_requests()
        for req in self.pending:
            mm = getattr(req, "mm_inputs", None)
            if getattr(req, "kv_import", None) is not None and getattr(mm, "padded_input_ids", None) is not None:
                # Keep the source list intact, as on the ordinary dispatch
                # path. Each TP rank needs its own mutable array on admission.
                mm._decode_padded_ids = array("q", mm.padded_input_ids)
                self.padded += 1
        if self.pending:
            self.metrics.record_scheduler_active(start)
        self.ticks += 1
        self.messages += len(self.pending)
        if self.ticks == 1 or self.ticks % 1024 == 0:
            logger.info("PEAR decode input overlap ticks=%d messages=%d prepared_arrays=%d",
                        self.ticks, self.messages, self.padded)

    def take(self):
        requests = self.pending
        if requests is not None:
            if self.sink is not None:
                self.sink(self.flag)
            self.pending = None
            self.flag = None
        return requests
