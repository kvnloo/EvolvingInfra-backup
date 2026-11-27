# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Join router reservations to actual scheduler cache usage, off the serving path."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

from evolving_infra.planner import envs
from evolving_infra.planner.utils import complete_lines, http_json, open_url


def reservation(line):
    if b'"reserve"' not in line:
        return None
    event = json.loads(line)
    if event.get("event") != "reserve":
        return None
    entry = event["entry"]
    session = (event.get("session_move") or {}).get("session_key")
    return entry["rid"], entry["worker_url"], event["ts_unix_s"], entry["input_tokens"], session


def completion(node, row):
    reason = (row.get("finish_reason") or {}).get("type")
    if reason not in ("length", "stop") or row.get("num_prefill_chunks", 0) < 1:
        return None
    given, saved = row["input_len"], row["cached_tokens"]
    if not (given > 0 and 0 <= saved <= given):
        return None
    return row["rid"], node, given, saved


class CacheTraceReader:
    """One background caller owns the cursors. Return only complete, previously unread lines."""

    def __init__(self, placement, workers):
        self.placement = Path(placement)
        self.workers = workers
        self.placement_offset = 0
        self.placement_inode = None
        self.cursors = {}

    def read_reservations(self):
        out = []
        with self.placement.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            if self.placement_inode != stat.st_ino or self.placement_offset > stat.st_size:
                self.placement_offset = 0
            self.placement_inode = stat.st_ino
            stream.seek(self.placement_offset)
            for line in complete_lines(stream, stat.st_size):
                if item := reservation(line):
                    out.append(item)
                self.placement_offset = stream.tell()
        return out

    def read_worker(self, worker):
        node, url = worker["node"], worker["trace_url"]
        names = http_json(
            f"{url}/list?dir={worker['name']}", timeout=envs.EVOLVING_INFRA_PLANNER_TRACE_LIST_TIMEOUT_SECS
        )
        files = [name for name in names if re.fullmatch(r"req_trace\.dp0_pp0\.pid\d+\.jsonl", name)]
        if len(files) != 1:
            raise ValueError(f"{node}: expected one request trace, found {len(files)}")
        key = (node, files[0])
        offset = self.cursors.get(key, 0)
        query = urlencode({"path": f"{worker['name']}/{files[0]}", "offset": offset})
        with open_url(f"{url}/read?{query}", envs.EVOLVING_INFRA_PLANNER_TRACE_READ_TIMEOUT_SECS) as response:
            data = response.read()
        end = data.rfind(b"\n") + 1
        rows = [item for line in data[:end].splitlines() if (item := completion(node, json.loads(line)))]
        self.cursors[key] = offset + end
        return rows

    def read(self):
        errors = {}
        try:
            admissions = self.read_reservations()
        except (OSError, ValueError, KeyError) as error:
            admissions = []
            errors["router"] = str(error)
        completions = []
        with ThreadPoolExecutor(max_workers=min(8, len(self.workers))) as pool:
            tasks = [(w["node"], pool.submit(self.read_worker, w)) for w in self.workers]
            for node, task in tasks:
                try:
                    completions.extend(task.result())
                except (OSError, ValueError, KeyError) as error:
                    errors[node] = str(error)
        return admissions, completions, errors
