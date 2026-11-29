"""Observe TP0's actual waiting list and already-computed prefill matches, without touching the cache."""
from __future__ import annotations

import atexit
import json
import logging
import queue
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)
record_matches = False


def remember_match(req, device_hit, host_hit, matched_tokens):
    # One assignment makes the timestamp and three integers coherent for the reader.
    req._observed_waiting_match = (time.monotonic(), device_hit, host_hit, matched_tokens)


class PrefillQueueProbe:
    def __init__(self, trace_dir, scheduler):
        global record_matches
        self.scheduler = scheduler
        self.output = (Path(trace_dir) / "prefill-queue.jsonl").open("a", encoding="utf-8")
        self.pending = queue.SimpleQueue()
        self.stopping = threading.Event()
        record_matches = True
        self.thread = threading.Thread(target=self.run, name="prefill-queue-observer", daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)

    def on_launch(self, batch):
        if batch.forward_mode.name not in ("EXTEND", "MIXED"):
            return
        for req, prefix, extend in zip(batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True):
            if getattr(req, "_observed_first_prefill", False):
                continue
            prompt_len = len(req.origin_input_ids)
            if not extend or prefix >= prompt_len:
                continue
            req._observed_first_prefill = True
            self.pending.put({
                "event": "first_prefill", "ts": time.time(), "mono": time.monotonic(),
                "rid": req.rid, "prompt_tokens": prompt_len, "prefix_tokens": int(prefix),
                "extend_tokens": int(extend), "forward_iter": batch.forward_iter,
            })

    def snapshot(self):
        ts, mono = time.time(), time.monotonic()
        # CPython copies the list with the GIL held. This works during an outstanding
        # forward/collective and does not include held, chunked or bootstrap queues.
        requests = tuple(self.scheduler.waiting_queue)
        rows = []
        for req in requests:
            match = getattr(req, "_observed_waiting_match", None)
            if match is None or match[0] > mono:
                stamp = device = host = matched = None
            else:
                stamp, device, host, matched = match
            rows.append({"rid": req.rid, "prompt_tokens": len(req.origin_input_ids),
                         "last_match_mono": stamp, "device_hit": device, "host_hit": host,
                         "matched_tokens": matched})
        return {"event": "queue", "ts": ts, "mono": mono, "rows": rows,
                "sample_cpu_wall_ms": (time.monotonic() - mono) * 1000}

    def flush(self, sample):
        records = []
        while True:
            try:
                records.append(self.pending.get_nowait())
            except queue.Empty:
                break
        if sample:
            records.append(self.snapshot())
        for record in records:
            self.output.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.output.flush()

    def run(self):
        try:
            while not self.stopping.wait(max(0.0, int(time.time()) + 1 - time.time())):
                self.flush(sample=True)
            self.flush(sample=False)
        except Exception:
            logger.exception("Prefill queue observer stopped")
        finally:
            self.output.close()

