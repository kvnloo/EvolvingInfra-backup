# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Requests per second of a split in a closed loop: a fixed number of robots, each sending its next request some
time after the answer to its previous one.

robots = X * (fixed + R_P(X) + R_D(X)), solved for the request rate X by bisection:

- fixed: the rest of a robot's cycle, measured per request (observability.session_inputs): from the previous turn's
  completion to P receive (the robot's own time and the dispatch), and from prefill end to D forward entry;
- R_P(X) = S / (1 - X / mu): mu = sum of 1 / S_i over the P workers (S_i: one request's P seconds on worker i),
  S = P count / mu;
- R_D(X) = steps * step(B): the decode steps of a request times the D step time at a batch of B requests per D
  worker, where B = X * R_D / D count (Little's law) and B is at most the D batch cap.
"""
from collections import Counter
import json
import math
from statistics import median

from evolving_infra.planner.policy.capacity import decode_batch_cap, decode_step_seconds, prefill_seconds
from evolving_infra.planner.policy.hit_model import candidate_prefill_work


def _batch(rate, steps, step_seconds, decode_count, cap):
    """The batch per D worker at `rate`, B = rate * steps * step(B) / D count; None when it exceeds `cap`."""
    def gap(b):
        return b - rate * steps * step_seconds(b) / decode_count
    if gap(cap) < 0:
        return None
    lo, hi = 0., float(cap)
    while hi - lo > 1e-6 * cap:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return hi


def closed_loop_rate(*, robots, fixed_s, prefill_s, decode_count, steps, step_seconds, batch_cap):
    """The closed-loop request rate of one split and its operating point.

    `prefill_s` lists one request's P seconds on each P worker; `step_seconds(B)` is the D step time at a batch
    of B requests; `batch_cap` is the largest batch per D worker. `limit` says what holds the rate: the robots,
    or the P or D capacity when even that rate leaves robots waiting.
    """
    if robots <= 0 or decode_count < 1 or not prefill_s or steps <= 0 or batch_cap < 1:
        raise ValueError('Invalid closed-loop inputs')
    if any(not math.isfinite(s) or s <= 0 for s in prefill_s):
        raise ValueError('Invalid P seconds')
    if not math.isfinite(fixed_s):
        raise ValueError('Invalid fixed time per request')
    mu = sum(1 / s for s in prefill_s)
    mean_prefill = len(prefill_s) / mu
    decode_capacity = decode_count * batch_cap / (steps * step_seconds(batch_cap))
    top = min(mu, decode_capacity) * (1 - 1e-9)

    def point(rate):
        batch = _batch(rate, steps, step_seconds, decode_count, batch_cap)
        if batch is None:
            return None
        return dict(decode_batch=batch, decode_s=steps * step_seconds(batch),
                    prefill_s=mean_prefill / (1 - rate / mu))

    def excess(rate):
        p = point(rate)
        if p is None:
            return math.inf
        return rate * (max(0., fixed_s) + p['prefill_s'] + p['decode_s']) - robots

    if excess(top) <= 0:
        rate, limit = top, 'prefill' if mu <= decode_capacity else 'decode'
    else:
        lo, hi = 0., top
        while hi - lo > 1e-7 * top:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if excess(mid) < 0 else (lo, mid)
        rate, limit = lo, 'robots'
    p = point(rate) or dict(decode_batch=float(batch_cap), decode_s=steps * step_seconds(batch_cap),
                            prefill_s=math.inf)
    return dict(rps=rate, limit=limit, prefill_utilization=rate / mu, prefill_capacity_rps=mu,
                decode_capacity_rps=decode_capacity, **p)


def host_kv_tokens(workers):
    """Host KV tokens of a P worker for the hit model: the smallest any worker reports (``/server_info``)."""
    tokens = [w.get('host_kv_tokens') for w in workers.values()]
    if not tokens or None in tokens:
        raise ValueError('A worker reports no host KV tier')
    return min(tokens)


def split_rate(workers, roles, inputs, *, peak, robots, current_prefill_count, experts, top_k, onboarding=None):
    """Closed-loop requests per second of one role map on one interval's inputs (observability.session_inputs).

    The P work per request comes from the hit model at this map's P count (policy.hit_model), with the prompt
    lengths of the longest minute so far (`peak`) for the host KV capacity; each P worker's
    seconds per request from its fitted model (the median over its models); the D step time is the mean over the
    D workers of each one's median over its models, at the measured context per request; the batch cap is the
    smallest D worker's.
    """
    if set(roles) != set(workers):
        raise ValueError('Complete split role map required')
    p_nodes = sorted(n for n, r in roles.items() if r == 'prefill')
    d_nodes = sorted(n for n, r in roles.items() if r == 'decode')
    if not p_nodes or not d_nodes:
        raise ValueError('Both roles are required')
    work = candidate_prefill_work(inputs['sessions'], prefill_count=len(p_nodes),
                                  current_prefill_count=current_prefill_count, robots=robots,
                                  host_kv_tokens=host_kv_tokens(workers), peak=peak)
    onboarding = onboarding or {}
    prefill_s = [median(prefill_seconds(model, work, onboarding.get(n)) for model in workers[n]['prefill']['models'])
                 for n in p_nodes]
    context = inputs['context']
    # D workers with the same models (the measured D workers' own, or the same-run donors) share one step time.
    groups = Counter(json.dumps(workers[n]['decode']['models'], sort_keys=True) for n in d_nodes)
    group_models = [(count, json.loads(key)) for key, count in groups.items()]

    def step_seconds(batch):
        return sum(count * median(decode_step_seconds(m, batch, context, experts, top_k) for m in models)
                   for count, models in group_models) / len(d_nodes)

    cap = min(decode_batch_cap(workers[n], context) for n in d_nodes)
    point = closed_loop_rate(robots=robots, fixed_s=inputs['fixed_s'], prefill_s=prefill_s,
                             decode_count=len(d_nodes), steps=inputs['steps'], step_seconds=step_seconds,
                             batch_cap=cap)
    return dict(point, prefill_count=len(p_nodes), work=work, prefill_seconds=dict(zip(p_nodes, prefill_s)),
                batch_cap=cap)
