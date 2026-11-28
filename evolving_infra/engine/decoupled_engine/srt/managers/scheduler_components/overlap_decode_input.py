# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Stage one local tokenizer message on the TP leader during a decode forward."""
import logging
import time
from array import array
from collections import deque

logger = logging.getLogger(__name__)


def widen_decode_ids(padded):
    # The scheduler owns a writable int64 array on each rank. Convert the
    # packed native int32 input without boxing every token in Python.
    import numpy as np

    ids = array("q", [0]) * len(padded)
    np.copyto(np.frombuffer(ids, dtype=np.int64), np.frombuffer(padded, dtype=np.intc))
    return ids


class OverlapDecodeInput:
    def __init__(self, read_one, would_block, metrics):
        self.read_one = read_one
        self.would_block = would_block
        self.metrics = metrics
        self.pending = deque()
        self.ticks = 0
        self.messages = 0
        self.padded = 0

    def prefetch(self):
        self.ticks += 1
        if not self.pending:
            start = time.monotonic_ns()
            try:
                req = self.read_one()
            except self.would_block:
                req = None
            else:
                self.pending.append(req)
                self.messages += 1
        else:
            req = None
        if req is not None:
            mm = getattr(req, "mm_inputs", None)
            ids = getattr(mm, "padded_input_ids", None)
            if getattr(req, "kv_import", None) is not None and isinstance(ids, list):
                try:
                    mm.padded_input_ids = array("i", ids)
                except OverflowError:
                    # A model can supply 64-bit pad values. The ordinary
                    # admission path already supports them.
                    pass
                else:
                    self.padded += 1
            self.metrics.record_scheduler_active(start)
        if self.ticks == 1 or self.ticks % 1024 == 0:
            logger.info(
                "PEAR decode input overlap ticks=%d messages=%d prepared_arrays=%d",
                self.ticks, self.messages, self.padded,
            )
