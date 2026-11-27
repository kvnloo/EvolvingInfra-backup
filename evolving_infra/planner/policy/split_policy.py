# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Rank P/D splits by consistent throughput gain and an optional preference for more prefill workers."""
import math
from statistics import fmean, stdev

from evolving_infra.planner.policy.capacity import capacities


def _role_maps(workers, roles, work, *, decode_population, **kwargs):
    """One role map for every other P count, each with the fewest changes.

    Walking away from the current count in both directions, each step changes
    one more node: the one whose new map has the highest whole-interval
    estimate (system, then total capacity, then node name). A node whose map
    cannot be estimated is passed over; if none is left, that direction ends.
    """
    maps = []
    for source, target in (('decode', 'prefill'), ('prefill', 'decode')):
        candidate, changed = dict(roles), []
        while sum(r == source for r in candidate.values()) > 1:
            best = None
            for node in sorted(n for n, r in candidate.items() if r == source):
                trial = {**candidate, node: target}
                try:
                    e = capacities(workers, trial, work, decode_population=decode_population, **kwargs)
                except ValueError:
                    continue
                key = (e['system_rps'], e['prefill_rps'] + e['decode_rr_rps'])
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
           required_standard_errors=2., min_relative_gain=.02, cache_history=None, prefill_preference_tolerance=0.):
    """Select from the incumbent and changes with consistent minute-by-minute gains.

    Every other P count is a candidate, reached from the current roles with the
    fewest changes (`_role_maps`), so one decision may change several nodes.

    `work` and `decode_population` describe the whole interval and are recorded.
    `minutes` holds the same inputs for consecutive slices of that interval.
    Within a slice a candidate and the current roles share one workload, so
    variation common to both cancels. A previously observed alternative pool uses its own cache estimate. A candidate is eligible when its mean gain
    exceeds `required_standard_errors` (--switch-standard-errors) standard errors of that mean (about 95%
    confidence): the margin is measured from each interval, not configured. A
    model bias common to every slice, or a later workload change, is not seen.
    A second gate requires min_relative_gain times the current rate. With a positive prefill preference
    tolerance, choose the most P workers within that fraction of the highest eligible mean throughput.
    With the preference disabled, equal mean gains prefer fewer changes.

    Current assignment is always a candidate; same-count permutations and
    data-dependent model selection are deliberately outside this controller.
    Worker terms with the same inputs, including candidate prefix length, are reused within each interval
    or slice (`capacities` terms), whatever the number of candidates.
    """
    if len(workers) < 2:
        raise ValueError('P/D role control requires at least two model nodes')
    if len(minutes) < 2:
        raise ValueError('At least two workload slices are required')
    if not 0 <= prefill_preference_tolerance < 1:
        raise ValueError('Prefill preference tolerance must be in [0, 1)')
    kwargs = dict(experts=experts, top_k=top_k, onboarding=onboarding, cache_history=cache_history,
                  current_pool=tuple(sorted(n for n, role in roles.items() if role == 'prefill')))
    interval, by_minute = {}, [{} for _ in minutes]
    options=[dict(changed=[], roles=dict(roles)),
             *_role_maps(workers, roles, work, decode_population=decode_population, terms=interval, **kwargs)]
    for option in options:
        if 'error' in option:
            continue
        try:
            option['estimate']=capacities(workers,option['roles'],work,
                                          decode_population=decode_population,terms=interval,**kwargs)
            estimates = [capacities(workers, option['roles'], m['work'], decode_population=m['decode_population'],
                                    terms=t, numbers_only=True, **kwargs) for m, t in zip(minutes, by_minute)]
            option['minute_rps'] = [e['system_rps'] for e in estimates]
            option['mean_system_rps'] = fmean(option['minute_rps'])
            if cache_history is not None:
                option['minute_prefill_cache'] = [
                    dict(uncached=e['prefill_uncached'],
                         history_requests=(e['cache_evidence'] or {}).get('requests', 0))
                    for e in estimates]
        except ValueError as exc:
            if not option['changed']:
                raise
            option.pop('estimate',None)
            option['error']=str(exc)
    current=options[0]
    base=current['mean_system_rps']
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
            eligible=mean>required_standard_errors*error and mean>=min_relative_gain*base)
        if option['minute_gain']['eligible']:
            eligible.append(option)
    choices = [current, *eligible]
    best_rate = max(option['mean_system_rps'] for option in choices)
    min_rate = (1 - prefill_preference_tolerance) * best_rate
    if prefill_preference_tolerance:
        near_best = (option for option in choices if option['mean_system_rps'] >= min_rate)
        selected = max(near_best, key=lambda option: sum(role == 'prefill' for role in option['roles'].values()))
    else:
        selected = max(eligible, key=_preference, default=current)
    return dict(action='hold' if selected is current else 'switch', selected=selected,
                candidates=options, rule='minute_standard_error',
                prefill_preference_tolerance=prefill_preference_tolerance, best_mean_system_rps=best_rate,
                prefill_preference_min_rps=min_rate,
                required_standard_errors=required_standard_errors, min_relative_gain=min_relative_gain, slices=len(minutes))


def _preference(option):
    """The order of `decide`: largest mean minute gain, then fewest changes."""
    return option['minute_gain']['mean_rps'], -len(option['changed'])
