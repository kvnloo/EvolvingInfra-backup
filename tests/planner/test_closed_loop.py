# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The closed-loop decision rule: the hit model's host KV capacity, the closed-loop rate and the split choice."""
import pytest

from evolving_infra.planner.policy.closed_loop import closed_loop_rate, split_rate
from evolving_infra.planner.policy.hit_model import candidate_prefill_work, prefill_capacity_robots
from evolving_infra.planner.policy.split_policy import decide_closed_loop
from planner_support import measured_workers

PEAK = dict(mean=67.2e3, sd=44.3e3)  # the minute with the longest mean prompt of a 208-robot replay
HOST = 2.95e6  # host KV tokens of one P worker
SESSIONS = dict(first=dict(share=.1, prompt=1000., vision=0.),
                stay=dict(share=.85, previous_prompt=40000., previous_output=3000., new=600., gpu_share=.5),
                moved=dict(share=.05, previous_prompt=40000., previous_output=3000., new=600.),
                turn_vision=0.)
PART = dict(sessions=SESSIONS, fixed_s=1., steps=100., context=50000.)


def closed_loop_workers(host_kv_tokens):
    workers = measured_workers()
    for worker in workers.values():
        worker['host_kv_tokens'] = host_kv_tokens
    return workers


def test_capacity_is_host_over_prompt_for_one_worker_and_shrinks_with_the_spread_of_more_workers():
    assert prefill_capacity_robots(HOST, PEAK, 1) == pytest.approx(HOST / PEAK['mean'])
    assert [round(prefill_capacity_robots(HOST, PEAK, k), 1) for k in (5, 6, 12)] == [39.0, 38.6, 37.3]


def test_robots_beyond_the_capacity_compute_their_previous_prompt_again():
    fits = candidate_prefill_work(SESSIONS, prefill_count=8, current_prefill_count=8, robots=208,
                                  host_kv_tokens=HOST, peak=PEAK)
    assert fits['not_on_worker'] == 0 and fits['on_gpu'] == pytest.approx(.5)
    full = candidate_prefill_work(SESSIONS, prefill_count=4, current_prefill_count=8, robots=208,
                                  host_kv_tokens=HOST, peak=PEAK)
    gone = 1 - prefill_capacity_robots(HOST, PEAK, 4) / 52
    assert full['not_on_worker'] == pytest.approx(gone)
    # A lost previous prompt is computed again with its previous output and the new tokens.
    assert full['uncached'] == pytest.approx(.1 * 1000 + .9 * ((1 - gone) * 600 + gone * 43600))


def test_closed_loop_rate_meets_the_robots_and_stops_at_the_decode_capacity():
    def step(batch):
        return .02 + .001 * batch
    point = closed_loop_rate(robots=100, fixed_s=1., prefill_s=[.1, .1], decode_count=4, steps=100,
                             step_seconds=step, batch_cap=48)
    rate = point['rps']
    assert point['limit'] == 'robots'
    assert point['decode_batch'] == pytest.approx(rate * point['decode_s'] / 4, rel=1e-4)
    assert rate * (1. + point['prefill_s'] + point['decode_s']) == pytest.approx(100, rel=1e-4)
    full = closed_loop_rate(robots=1000, fixed_s=1., prefill_s=[.1, .1], decode_count=1, steps=100,
                            step_seconds=step, batch_cap=8)
    assert full['limit'] == 'decode' and full['rps'] == pytest.approx(8 / (100 * step(8)), rel=1e-6)


def test_a_split_whose_p_workers_lose_the_prompts_is_predicted_slower():
    roles = {'0': 'prefill', '1': 'decode', '2': 'decode', '3': 'decode'}
    kwargs = dict(peak=PEAK, robots=40, current_prefill_count=1, experts=256, top_k=8)
    ample = split_rate(closed_loop_workers(HOST), roles, PART, **kwargs)
    small = split_rate(closed_loop_workers(HOST / 4), roles, PART, **kwargs)
    assert ample['work']['not_on_worker'] == 0 < small['work']['not_on_worker']
    assert small['rps'] < ample['rps']


def test_decision_adds_a_p_worker_when_one_cannot_hold_the_prompts():
    roles = {'0': 'prefill', '1': 'decode', '2': 'decode', '3': 'decode'}
    slices = [dict(PART, fixed_s=fixed) for fixed in (.9, 1., 1.2)]
    decision = decide_closed_loop(closed_loop_workers(HOST), roles, dict(interval=PART, slices=slices, peak=PEAK),
                                  robots=60, experts=256, top_k=8)
    assert decision['rule'] == 'closed_loop_standard_error' and decision['slices'] == 3
    assert decision['action'] == 'switch'
    assert sum(r == 'prefill' for r in decision['selected']['roles'].values()) == 2
    current = decision['candidates'][0]['estimate']['work']
    assert current['not_on_worker'] > 0 and decision['selected']['estimate']['work']['not_on_worker'] == 0
