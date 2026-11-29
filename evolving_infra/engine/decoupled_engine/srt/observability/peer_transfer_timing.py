"""Request-attributed P2P observations. No transport, device, or TP operations."""
import json
import logging
import os
import threading
import time


ENABLED = os.environ.get("SGLANG_PEAR_P2P_TIMING") == "1"
logger = logging.getLogger(__name__)
_local = threading.local()


def clear_binding():
    _local.binding = None


def last_binding():
    return getattr(_local, "binding", None)


def timed_binding(method, *args):
    """Arguments are already packed; end is the synchronous native return."""
    start = time.time_ns()
    try:
        return method(*args)
    finally:
        _local.binding = (start, time.time_ns())


def emit(event, **fields):
    logger.info("pear_p2p %s", json.dumps({"event": event, **fields}, separators=(",", ":")))


class AdmissionPolls:
    """Emit exact eligible-but-pending poll timestamps in bounded chunks.

    A busy idle loop can poll a RID thousands of times. Keep the first
    observed poll per 2 ms, and the final one per contiguous open-slot run.
    Stored points are actual observations. Never interpolate an eligible poll.
    """

    def __init__(self, rid, room):
        self.rid = rid
        self.room = room
        self.points = []
        self.first_us = 0
        self.last_us = 0
        self.polls = 0

    def observe(self, stamp_us):
        if not self.points:
            self.first_us = stamp_us
            self.points.append(0)
        elif stamp_us >= self.first_us + self.points[-1] + 2000:
            self.points.append(stamp_us - self.first_us)
        self.last_us = stamp_us
        self.polls += 1
        if len(self.points) >= 256:
            self.flush()

    def flush(self):
        if not self.points:
            return
        if self.first_us + self.points[-1] != self.last_us:
            self.points.append(self.last_us - self.first_us)
        emit("handoff_pending", rid=self.rid, room=self.room,
             first_us=self.first_us, offsets_us=self.points, polls=self.polls)
        self.points = []
        self.polls = 0
