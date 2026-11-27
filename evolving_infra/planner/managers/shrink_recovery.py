# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""An independent rolling check after a confirmed prefill shrink."""

from collections import deque

from evolving_infra.planner.policy.workload import population_mean


class ShrinkRecovery:
    def __init__(self, window_s, uncached_multiplier, max_gap_s):
        self.window_s = window_s
        self.multiplier = uncached_multiplier
        self.max_gap_s = max_gap_s
        self.rows = deque()
        self.source = self.target = self.baseline = None

    def observe(self, row):
        if not self.window_s:
            return
        if self.rows and row["snapshot"]["assignment"] != self.rows[-1]["snapshot"]["assignment"]:
            self.rows.clear()
        self.rows.append(row)
        cutoff = row["at"] - self.window_s
        while len(self.rows) >= 2 and self.rows[1]["at"] <= cutoff:
            self.rows.popleft()

    def summary(self):
        if len(self.rows) < 2:
            return None
        first, last = self.rows[0], self.rows[-1]
        duration = last["at"] - first["at"]
        if duration < self.window_s:
            return None
        try:
            population = population_mean(list(self.rows), max_gap_s=self.max_gap_s)
        except ValueError:
            return None
        before, after = (r["snapshot"]["completed_workload"] for r in (first, last))
        n = after["requests"] - before["requests"]
        uncached = after["uncached_tokens"] - before["uncached_tokens"]
        if n <= 0 or uncached < 0:
            return None
        return {
            "seconds": duration,
            "req_s": n / duration,
            "uncached_per_request": uncached / n,
            "prefill_pending": population["p_pending"],
            "prefill_finished": population["p_completed"],
        }

    def clear(self):
        self.source = self.target = self.baseline = None

    def confirmed(self, before, after, at):
        self.clear()
        if (
            self.window_s
            and sum(r == "prefill" for r in after["roles"].values())
            < sum(r == "prefill" for r in before["roles"].values())
            and self.rows
            and self.rows[-1]["snapshot"]["assignment"] == before
            and 0 <= at - self.rows[-1]["at"] <= self.max_gap_s
        ):
            self.baseline = self.summary()
            if self.baseline is not None:
                self.source, self.target = before, after
        self.rows.clear()

    def decision(self, assignment, node_urls):
        if not self.baseline or assignment != self.target or not self.rows:
            return None
        if self.rows[-1]["snapshot"]["assignment"] != self.target:
            return None
        recent, baseline = self.summary(), self.baseline
        if (
            not recent
            or recent["prefill_pending"] <= recent["prefill_finished"]
            or recent["req_s"] >= baseline["req_s"]
        ):
            return None
        if (
            recent["uncached_per_request"] <= 0
            or recent["uncached_per_request"] < self.multiplier * baseline["uncached_per_request"]
        ):
            return None
        roles = {n: self.source["roles"][url] for n, url in node_urls.items()}
        return {
            "action": "switch",
            "before": self.target,
            "selected": {"roles": roles},
            "rule": "prefill_shrink_recovery",
            "restore_revision": self.source["revision"],
            "baseline": baseline,
            "recent": recent,
            "uncached_multiplier": self.multiplier,
        }
