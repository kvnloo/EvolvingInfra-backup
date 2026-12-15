# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The decision rule: move to the P count whose minute-by-minute gain is consistent and largest."""
import math
from statistics import fmean, stdev

from evolving_infra.planner.policy.capacity import capacities
from evolving_infra.planner.policy.closed_loop import split_rate


def _role_maps(roles, score):
    """One role map for every other P count, each with the fewest changes.

    Walking away from the current count in both directions, each step changes
    one more node: the one whose new map has the highest `score` (then node
    name). A node whose map cannot be scored (ValueError) is passed over; if
    none is left, that direction ends.
    """
    maps = []
    for source, target in (('decode', 'prefill'), ('prefill', 'decode')):
        candidate, changed = dict(roles), []
        while sum(r == source for r in candidate.values()) > 1:
            best = None
            for node in sorted(n for n, r in candidate.items() if r == source):
                trial = {**candidate, node: target}
                try:
                    key = score(trial)
                except ValueError:
                    continue
                if best is None or key > best[0]:
                    best = (key, node, trial)
            if best is None:
                maps.append(dict(changed=sorted(changed), from_roles=candidate,
                                 error='No estimable ' + source + ' node left to change'))
                break
            candidate, changed = best[2], [*changed, best[1]]
            maps.append(dict(changed=sorted(changed), roles=candidate))
    return maps


def decide(workers, roles, work, *, minutes, experts, top_k, decode_population=None, onboarding=None,
           required_standard_errors=2.):
    """Move to the P count whose minute-by-minute gain in saturated capacity is consistent and largest.

    Every other P count is a candidate, reached from the current roles with the
    fewest changes (`_role_maps`, the node whose map has the highest whole-interval
    system, then total, capacity), so one decision may change several nodes.

    `work` and `decode_population` describe the whole interval and are recorded.
    `minutes` holds the same inputs for consecutive slices of that interval.
    Within a slice a candidate and the current roles share one workload, so
    variation common to both cancels. A candidate is eligible when its mean gain
    exceeds `required_standard_errors` (--switch-standard-errors) standard errors of that mean (about 95%
    confidence): the margin is measured from each interval, not configured. A
    model bias common to every slice, or a later workload change, is not seen.
    Equal means prefer fewer changes.

    Current assignment is always a candidate; same-count permutations and
    data-dependent model selection are deliberately outside this controller.
    Each worker's capacity term is computed once for the whole interval and once
    per slice (`capacities` terms), whatever the number of candidates.
    """
    if len(workers) < 2:
        raise ValueError('P/D role control requires at least two model nodes')
    if len(minutes) < 2:
        raise ValueError('At least two workload slices are required')
    kwargs = dict(experts=experts, top_k=top_k, onboarding=onboarding)
    interval, by_minute = {}, [{} for _ in minutes]

    def score(trial):
        e = capacities(workers, trial, work, decode_population=decode_population, terms=interval, **kwargs)
        return e['system_rps'], e['prefill_rps'] + e['decode_rr_rps']

    options = [dict(changed=[], roles=dict(roles)), *_role_maps(roles, score)]
    for option in options:
        if 'error' in option:
            continue
        try:
            option['estimate']=capacities(workers,option['roles'],work,
                                          decode_population=decode_population,terms=interval,**kwargs)
            option['minute_rps']=[capacities(workers,option['roles'],m['work'],decode_population=m['decode_population'],
                                             terms=t,numbers_only=True,**kwargs)['system_rps']
                                  for m,t in zip(minutes,by_minute)]
        except ValueError as exc:
            if not option['changed']:
                raise
            option.pop('estimate',None)
            option['error']=str(exc)
    return _select(options, required_standard_errors, len(minutes), 'minute_standard_error')


def decide_closed_loop(workers, roles, inputs, *, robots, experts, top_k, onboarding=None,
                       required_standard_errors=2.):
    """Move to the P count whose slice-by-slice gain in closed-loop request rate is consistent and largest.

    `inputs` holds the session inputs (observability.session_inputs) of the whole decision interval
    ('interval'), of its consecutive slices ('slices') and of the minute with the longest mean prompt so far
    ('peak'). Each candidate's rate is `policy.closed_loop.split_rate` with `robots` robots: the hit model at its
    P count, the fitted P and D step models, the measured fixed time per request. Candidates are reached as in
    `decide` (the node whose map has the highest whole-interval rate), and the switch rule is the same.
    """
    if len(workers) < 2:
        raise ValueError('P/D role control requires at least two model nodes')
    if len(inputs['slices']) < 2:
        raise ValueError('At least two workload slices are required')
    current = sum(r == 'prefill' for r in roles.values())

    def rate(trial, part):
        return split_rate(workers, trial, part, peak=inputs['peak'], robots=robots, current_prefill_count=current,
                          experts=experts, top_k=top_k, onboarding=onboarding)

    options = [dict(changed=[], roles=dict(roles)),
               *_role_maps(roles, lambda trial: rate(trial, inputs['interval'])['rps'])]
    for option in options:
        if 'error' in option:
            continue
        try:
            option['estimate'] = rate(option['roles'], inputs['interval'])
            option['minute_rps'] = [rate(option['roles'], part)['rps'] for part in inputs['slices']]
        except ValueError as exc:
            if not option['changed']:
                raise
            option.pop('estimate', None)
            option['error'] = str(exc)
    return _select(options, required_standard_errors, len(inputs['slices']), 'closed_loop_standard_error')


def _select(options, required_standard_errors, slices, rule):
    """Gains of every candidate over the current roles (options[0]), slice by slice; the eligible one with the
    largest mean gain, or hold."""
    current=options[0]
    base=fmean(current['minute_rps'])
    eligible=[]
    for option in options[1:]:
        if 'error' in option:
            continue
        # Absolute rps: the mean is proportional to requests gained over the interval.
        gains=[new-old for new,old in zip(option['minute_rps'],current['minute_rps'])]
        mean=fmean(gains)
        error=stdev(gains)/math.sqrt(len(gains))
        option['minute_gain']=dict(rps=gains, mean_rps=mean, standard_error_rps=error,
            mean_relative=mean/base if base else None,
            eligible=mean>required_standard_errors*error)
        if option['minute_gain']['eligible']:
            eligible.append(option)
    best=max(eligible, key=_preference, default=None)
    return dict(action='switch' if best else 'hold', selected=best or current,
                candidates=options, rule=rule,
                required_standard_errors=required_standard_errors, slices=slices)


def _preference(option):
    """The order of `decide`: largest mean minute gain, then fewest changes."""
    return option['minute_gain']['mean_rps'], -len(option['changed'])
