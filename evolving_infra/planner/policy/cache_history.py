# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Actual prefill reuse by physical pool, admission load and prompt length."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass
class Cohort:
    admitted: int = 0
    requests: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    population: float = 0.0
    sessions: dict = field(default_factory=lambda: defaultdict(set))


class CacheHistory:
    """A request belongs to the physical prefill pool and role revision that admitted it."""

    horizon = 3600.0
    min_requests = 16
    cohort_s = 60

    def __init__(self, node_urls, max_gap_s):
        self.nodes = {url: n for n, url in node_urls.items()}
        self.max_gap_s = max_gap_s
        self.epoch = None
        self.times, self.states = [], []
        self.waiting, self.pending, self.completed = {}, {}, {}
        self.cohorts = defaultdict(Cohort)
        self.session_owners = {}
        self.seen = {}
        self.data_through = 0.0

    def observe(self, row):
        s, wall = row["snapshot"], row["wall"]
        a, pop = s["assignment"], s["decode_population"]
        if a["epoch"] != self.epoch or (self.times and wall <= self.times[-1]):
            for buf in (
                self.times,
                self.states,
                self.waiting,
                self.pending,
                self.completed,
                self.cohorts,
                self.session_owners,
                self.seen,
            ):
                buf.clear()
            self.data_through = 0.0
        self.epoch = a["epoch"]
        fields_ok = pop["fields"] == ["p_completed", "p_pending", "unknown"]
        values = list(pop["workers"].values())
        load = (
            sum(x[0] + x[1] for x in values)
            if fields_ok and all(len(x) == 3 and x[2] == 0 for x in values)
            else None
        )
        pool = tuple(sorted(self.nodes[u] for u, role in a["roles"].items() if role == "prefill"))
        self.times.append(wall)
        self.states.append((a["revision"], pool, load))

    def ingest(self, admissions, completions, now):
        """Require a same-revision bracket around admission and a terminal record from the selected P.
        A late completion can update an older cohort. Incomplete admission minutes are excluded from scoring."""
        cutoff = now - self.horizon
        first = max(0, bisect_right(self.times, cutoff) - 1)
        if first:
            del self.times[:first], self.states[:first]
        for buf in (self.waiting, self.pending, self.completed):
            for key in [k for k, v in buf.items() if v[0] < cutoff]:
                del buf[key]
        self.seen = {k: t for k, t in self.seen.items() if t >= cutoff}
        for key in [k for k in self.cohorts if (k[1] + 1) * self.cohort_s < cutoff]:
            del self.cohorts[key]
        for rid, url, at, given, session in admissions:
            if at >= cutoff and url in self.nodes:
                key = rid, self.nodes[url]
                if key not in self.seen:
                    self.waiting[key] = at, given, session
                    self.seen[key] = at
        for key, (at, given, session) in list(self.waiting.items()):
            i = bisect_right(self.times, at)
            if i == len(self.times):
                continue
            del self.waiting[key]
            if i == 0 or self.times[i] - self.times[i - 1] > self.max_gap_s:
                continue
            rev, pool, load = self.states[i - 1]
            if (
                rev != self.states[i][0]
                or load is None
                or self.states[i][2] is None
                or key[1] not in pool
                or load <= 0
            ):
                continue
            group = pool, int(at // self.cohort_s), rev
            cohort = self.cohorts[group]
            cohort.admitted += 1
            cohort.population += load
            self.pending[key] = at, group, given
            self.data_through = max(self.data_through, at)
            if session:
                cohort.sessions[key[1]].add(session)
                if at >= self.session_owners.get(session, (0.0, None))[0]:
                    self.session_owners[session] = at, key[1]
        self.session_owners = {
            sid: v for sid, v in self.session_owners.items() if v[0] >= self.data_through - self.cohort_s
        }
        for rid, node, given, cached in completions:
            self.completed[rid, node] = now, given, cached
        joined = 0
        for key in self.pending.keys() & self.completed.keys():
            _, given, cached = self.completed.pop(key)
            _, group, prompt = self.pending.pop(key)
            if given != prompt:
                continue
            cohort = self.cohorts[group]
            cohort.requests += 1
            cohort.input_tokens += given
            cohort.cached_tokens += cached
            joined += 1
        return joined

    def estimate(self, pool, prompt, population):
        """Compare the same physical pool under comparable traffic. With router session traces, estimate session
        pressure by keeping each recent session on its last P when possible and spreading displaced sessions evenly."""
        if (
            population is None
            or population <= 0
            or not self.times
            or self.times[-1] - self.data_through > self.cohort_s
        ):
            return None
        active = Counter(node for _, node in self.session_owners.values())
        displaced = sum(n for w, n in active.items() if w not in pool)
        expected = {worker: active[worker] + displaced / len(pool) for worker in pool}
        matched = []
        for (workers, minute, _), c in self.cohorts.items():
            if workers != pool or (minute + 1) * self.cohort_s > self.data_through:
                continue
            if c.requests < self.min_requests or c.requests < 0.8 * c.admitted:
                continue
            if not (
                prompt * 0.5 <= c.input_tokens / c.requests <= prompt * 2
                and population / 1.5 <= c.population / c.admitted <= population * 1.5
            ):
                continue
            if (
                active
                and c.sessions
                and any(
                    abs(len(c.sessions.get(w, ())) - count) > max(4.0, 0.6 * count)
                    for w, count in expected.items()
                )
            ):
                continue
            matched.append(c)
        if not matched:
            return None
        n = sum(c.requests for c in matched)
        tokens = sum(c.input_tokens for c in matched)
        return {
            "requests": n,
            "cached_fraction": sum(c.cached_tokens for c in matched) / tokens,
            "mean_prompt": tokens / n,
            "mean_population": sum(c.population for c in matched) / sum(c.admitted for c in matched),
            "session_pressure": expected if active else None,
            "closed_admission_minutes": len(matched),
        }


def candidate_work(work, evidence):
    """Keep input/output lengths and vision work fixed. Shift the mean reusable prefix and its causal pairs."""
    prompt = work["cached"] + work["uncached"]
    cached = prompt * evidence["cached_fraction"]
    # Under proportional prefix change, replacing E[C^2] with E[C]^2 bounds the magnitude of
    # the pair change conservatively. Image attention and image matmuls do not depend on prefix reuse.
    delta_pairs = 0.5 * (work["cached"] - cached) * (work["cached"] + cached + 1)
    return dict(
        work,
        cached=cached,
        uncached=prompt - cached,
        pairs=max(work.get("image_pairs", 0.0), work["pairs"] + delta_pairs),
    )
