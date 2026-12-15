# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Per-request inputs of the closed-loop decision rule, joined by request id, for each slice of a decision interval.

- The router's placement trace (``--placement-trace``, read on the planner's host): each request's session, and
  whether it is the first turn of the session (no previous P worker), stays on the P worker of the session's
  previous turn, or moves to another P worker; its prompt tokens and the minute the router placed it, which give
  the prompt lengths of every minute of the run (``peak``).
- The P workers' request traces (copied from the trace servers): the prompt tokens found in cache and on the GPU,
  the image encoder work, the P receive time and the prefill end time.
- The D workers' request traces: the forward entry and completion times, the output tokens and the decode steps.

Worker times are moved to the planner's clock by the measured host offsets. A request belongs to the slice in which
its D worker completed it. Each call reads only what the files gained since the previous call.
"""
import json
import math
from pathlib import Path

from evolving_infra.planner.utils import complete_lines

KINDS = ('first', 'stay', 'moved')


class SessionInputs:
    """The joined request records of the run so far; see the module docstring."""

    def __init__(self, placement_trace, mirror, workers, clock_offsets):
        self.path = Path(placement_trace)
        self.mirror = mirror
        self.hosts = {w['node']: w['host'] for w in workers}
        self.offsets = clock_offsets  # host index -> worker clock minus planner clock (s)
        self.placement_bytes = 0
        self.trace_bytes = {}
        self.requests = {}  # rid -> (kind, rid of the session's previous request, prompt tokens)
        self.minutes = {}  # minute (planner clock // 60) -> [requests placed, prompt tokens, squared prompt tokens]
        self.latest = {}  # session key -> rid of its latest request
        # rid -> (cached tokens, GPU tokens, image work, P receive, prefill end); times on the planner clock
        self.prefill = {}
        # rid -> (completion, output tokens, decode steps, D forward entry, prompt tokens); times on the planner clock
        self.decode = {}

    def update(self):
        """Read what the placement trace and every worker's request trace gained."""
        self._read_placement()
        for node, paths in self.mirror.sync(sorted(self.hosts), fields=('requests',)).items():
            self._read_requests(node, paths['requests'])

    def _read_placement(self):
        with self.path.open('rb') as f:
            f.seek(self.placement_bytes)
            for line in complete_lines(f):
                self.placement_bytes += len(line)
                if b'"reserve"' not in line:
                    continue
                row = json.loads(line)
                if row.get('event') != 'reserve':
                    continue
                move = row.get('session_move')
                if move is None:
                    raise ValueError('The placement trace has no session moves (router '
                                     '--symmetric-pd-trace-session-moves)')
                rid, key, prompt = row['entry']['rid'], move['session_key'], row['entry']['input_tokens']
                kind = 'first' if move.get('prev_p') is None else 'moved' if move['p_changed'] else 'stay'
                previous = None if kind == 'first' else self.latest.get(key)
                self.requests[rid] = (kind, previous, prompt)
                self.latest[key] = rid
                minute = self.minutes.setdefault(int(row['ts_unix_s'] // 60), [0, 0., 0.])
                minute[0] += 1
                minute[1] += prompt
                minute[2] += prompt * prompt

    def _read_requests(self, node, path):
        shift = self.offsets[self.hosts[node]]
        position = self.trace_bytes.get(path, 0)
        with open(path, 'rb') as f:
            f.seek(position)
            for line in complete_lines(f):
                position += len(line)
                row = json.loads(line)
                to_planner = row['mono_to_unix'] - shift  # perf_counter stamps -> planner clock
                if row['decode_ct'] > 0:  # a D worker's record of a completed request
                    self.decode[row['rid']] = (row['completion_time'] + to_planner, row['output_len'],
                                               row['decode_ct'], row['forward_entry_time'] + to_planner,
                                               row['input_len'])
                elif row['prefill_iters']:  # a P worker's record of a prefilled request
                    self.prefill[row['rid']] = (row['cached_tokens'], row['cached_tokens_device'],
                                                row['vision_matmul_flops'], row['scheduler_recv_time'] + to_planner,
                                                row['prefill_finished_time'] + to_planner)
        self.trace_bytes[path] = position

    def interval(self, start, end):
        """Inputs of the requests D workers completed in [start, end) (planner clock, s).

        sessions: the share of each kind; a first turn's prompt and image work; a later turn's previous prompt,
        previous output and new tokens; the share of a staying request's previous prompt that its P worker's GPU
        held; the image work of a later turn that reused its previous prompt. rate_rps: completions per second.
        prefill_s: mean time from P receive to prefill end; decode_s: from D forward entry to completion.
        fixed_s: the rest of a robot's cycle, the mean time from the previous turn's completion to P receive (the
        robot's own time and the dispatch; later turns) plus the mean time from prefill end to D forward entry.
        steps: mean decode steps. context: mean tokens per request over the decode steps.
        """
        done = [rid for rid, d in self.decode.items() if start <= d[0] < end and rid in self.requests]
        if not done:
            raise ValueError('No request completed in the interval')
        sums = {kind: dict(n=0, prompt=0., previous_prompt=0., previous_output=0., new=0.) for kind in KINDS}
        gpu = first_vision = turn_vision = reused_turns = 0.
        prefill_s = decode_s = steps = context = between = transfer = 0.
        missing = 0
        for rid in done:
            kind, previous, prompt = self.requests[rid]
            p, d = self.prefill.get(rid), self.decode[rid]
            if p is None:
                missing += 1
                continue
            s = sums[kind]
            if kind == 'first':
                first_vision += p[2]
            else:
                if previous not in self.requests or previous not in self.decode:
                    missing += 1
                    continue
                previous_prompt, previous_output = self.requests[previous][2], self.decode[previous][1]
                s['previous_prompt'] += previous_prompt
                s['previous_output'] += previous_output
                s['new'] += prompt - previous_prompt - previous_output
                if kind == 'stay':
                    gpu += p[1]
                if p[0] >= previous_prompt:  # reused its previous prompt: only this turn's images were encoded
                    turn_vision += p[2]
                    reused_turns += 1
                between += p[3] - self.decode[previous][0]
            s['n'] += 1
            s['prompt'] += prompt
            prefill_s += p[4] - p[3]
            transfer += d[3] - p[4]
            decode_s += d[0] - d[3]
            steps += d[2]
            context += d[2] * (d[4] + d[1] / 2)
        joined = sum(s['n'] for s in sums.values())
        later = joined - sums['first']['n']
        if joined == 0 or steps <= 0:
            raise ValueError('No completed request with its P and D records')
        if reused_turns == 0:
            raise ValueError('No later turn reused its previous prompt')

        def means(kind, *fields):
            n = sums[kind]['n']
            return {f: sums[kind][f] / n if n else 0. for f in fields}

        sessions = dict(
            first=dict(share=sums['first']['n'] / joined, **means('first', 'prompt'),
                       vision=first_vision / sums['first']['n'] if sums['first']['n'] else 0.),
            stay=dict(share=sums['stay']['n'] / joined, **means('stay', 'previous_prompt', 'previous_output', 'new'),
                      gpu_share=gpu / sums['stay']['previous_prompt'] if sums['stay']['previous_prompt'] else 0.),
            moved=dict(share=sums['moved']['n'] / joined, **means('moved', 'previous_prompt', 'previous_output', 'new')),
            turn_vision=turn_vision / reused_turns)
        return dict(start=start, end=end, completed=len(done), joined=joined, missing=missing,
                    rate_rps=len(done) / (end - start), sessions=sessions, prefill_s=prefill_s / joined,
                    decode_s=decode_s / joined, fixed_s=between / later + transfer / joined,
                    steps=steps / joined, context=context / steps)

    def peak(self, before):
        """The minute ending by `before` (planner clock, s) whose requests had the longest mean prompt: its start,
        its request count, and the mean and standard deviation of their prompt tokens."""
        done = [(m, v) for m, v in self.minutes.items() if (m + 1) * 60 <= before]
        if not done:
            raise ValueError('No complete minute of placed requests')
        minute, (n, total, squares) = max(done, key=lambda item: item[1][1] / item[1][0])
        mean = total / n
        return dict(start=minute * 60., requests=n, mean=mean, sd=math.sqrt(max(0., squares / n - mean * mean)))
