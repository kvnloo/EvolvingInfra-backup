# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Session inputs: the router's placement trace joined with the P and D request traces."""
import json
import math

import pytest

from evolving_infra.planner.observability.session_inputs import SessionInputs

D_CLOCK_AHEAD = .5  # the D host's clock runs this far ahead of the planner's


def reserve(rid, at, prompt, session, previous_p, changed=False):
    return dict(event='reserve', ts_unix_s=at, entry=dict(rid=rid, input_tokens=prompt),
                session_move=dict(session_key=session, prev_p=previous_p, p_changed=changed))


def prefill_record(rid, cached, gpu, vision, received, finished):
    return dict(rid=rid, decode_ct=0, prefill_iters=[1], cached_tokens=cached, cached_tokens_device=gpu,
                vision_matmul_flops=vision, scheduler_recv_time=received, prefill_finished_time=finished,
                mono_to_unix=0.)


def decode_record(rid, prompt, output, steps, entered, completed):
    return dict(rid=rid, decode_ct=steps, prefill_iters=[], input_len=prompt, output_len=output,
                forward_entry_time=entered + D_CLOCK_AHEAD, completion_time=completed + D_CLOCK_AHEAD,
                mono_to_unix=0.)


class LocalMirror:
    def __init__(self, paths):
        self.paths = paths

    def sync(self, nodes, fields=('steps', 'requests')):
        return {n: dict(requests=str(self.paths[n])) for n in nodes}


def append(path, rows):
    with path.open('a') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)


def test_requests_join_their_previous_turn_across_incremental_reads(tmp_path):
    placement, p_trace, d_trace = tmp_path / 'placement.jsonl', tmp_path / 'p.jsonl', tmp_path / 'd.jsonl'
    # Session s: a first turn on P0, a turn that stays on P0, a turn moved to another P; session t: one first turn.
    append(placement, [dict(event='snapshot', ts_unix_s=1000.), reserve('r1', 1000.5, 1000, 's', None)])
    append(p_trace, [prefill_record('r1', 0, 0, 10, 1000.6, 1000.9)])
    append(d_trace, [decode_record('r1', 1000, 200, 40, 1001., 1029.)])
    sessions = SessionInputs(placement, LocalMirror(dict(node0=p_trace, node1=d_trace)),
                             [dict(node='node0', host=0), dict(node='node1', host=1)], {0: 0., 1: D_CLOCK_AHEAD})
    sessions.update()
    append(placement, [reserve('r2', 1030., 1300, 's', 'P0'), reserve('r4', 1061., 5000, 't', None),
                       reserve('r3', 1062., 1700, 's', 'P0', changed=True)])
    append(p_trace, [prefill_record('r2', 1200, 1000, 5, 1030.1, 1030.3),
                     prefill_record('r3', 1600, 0, 5, 1062.2, 1062.5)])
    append(d_trace, [decode_record('r2', 1300, 300, 60, 1030.4, 1061.), decode_record('r3', 1700, 100, 20, 1062.6, 1090.)])
    sessions.update()
    got = sessions.interval(1029.5, 1091.)
    assert (got['completed'], got['joined'], got['missing']) == (2, 2, 0)
    assert got['rate_rps'] == pytest.approx(2 / 61.5)
    s = got['sessions']
    assert (s['first']['share'], s['stay']['share'], s['moved']['share']) == (0., .5, .5)
    assert (s['stay']['previous_prompt'], s['stay']['previous_output'], s['stay']['new']) == (1000, 200, 100)
    assert (s['moved']['previous_prompt'], s['moved']['previous_output'], s['moved']['new']) == (1300, 300, 100)
    assert s['stay']['gpu_share'] == 1. and s['turn_vision'] == 5.
    # Previous completion to P receive (1.1 s, 1.2 s) plus prefill end to D entry (0.1 s each), planner clock.
    assert got['fixed_s'] == pytest.approx(1.25)
    assert (got['prefill_s'], got['decode_s'], got['steps']) == pytest.approx((.25, 29., 40.))
    assert got['context'] == pytest.approx((60 * 1450 + 20 * 1750) / 80)
    peak = sessions.peak(1200.)
    squares = (1300 ** 2 + 5000 ** 2 + 1700 ** 2) / 3
    assert peak == pytest.approx(dict(start=1020., requests=3, mean=8000 / 3,
                                      sd=math.sqrt(squares - (8000 / 3) ** 2)))
    with pytest.raises(ValueError, match='No complete minute'):
        sessions.peak(1000.)
