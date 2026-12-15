# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""P-side cache hits of a candidate P count, from each request's previous turn; no prompt is read back from D.

The requests of an interval are of three kinds (``observability.session_inputs``): the first turn of a session, a
turn the router placed on the P worker of its previous turn (stay), and a turn it placed on another P worker
(moved).

A P worker keeps its robots' previous prompts in its host KV pool (``host_kv_tokens``, from the engines'
``/server_info``). With k P workers each serving R = robots / k robots, the fullest of them needs
R * mean + c_k * sqrt(R) * sd tokens, where mean and sd are the prompt lengths of the minute with the longest mean
prompt so far (``peak``) and c_k is the expected largest of k standard normal values (Blom's approximation). The
robots per P worker whose prompts fit are the R at which this equals the host KV tokens; a P worker with more
robots than that has lost the previous prompts of the excess share. The GPU holds the previous prompt of a share
min(1, fit_gpu / R) of the robots, fit_gpu being the measured GPU share of a staying request's previous prompt times
the robots per P worker of the current split.

A previous prompt that is on the worker is reused: a staying request takes it from the GPU or restores it from
host memory, a moved request restores it from its previous P worker. The previous output is restored from the D
worker that produced it. A previous prompt that is not on the worker is computed again together with the previous
output, and so are the images of every earlier turn. A first turn computes its whole prompt.
"""
import math
from statistics import NormalDist


def prefill_capacity_robots(host_kv_tokens, peak, prefill_count):
    """Robots per P worker whose prompts the fullest of `prefill_count` P workers keeps in `host_kv_tokens` at the
    minute `peak` (its prompt 'mean' and standard deviation 'sd')."""
    if host_kv_tokens <= 0 or peak['mean'] <= 0 or peak['sd'] < 0 or prefill_count < 1:
        raise ValueError('Invalid host KV tokens, peak prompt lengths or P count')
    spread = NormalDist().inv_cdf((prefill_count - .375) / (prefill_count + .25)) * peak['sd']
    root = (-spread + math.sqrt(spread * spread + 4 * peak['mean'] * host_kv_tokens)) / (2 * peak['mean'])
    return root * root


def _case(uncached, cached, restored, vision):
    """One way a request is served: its new and reused tokens, the reused tokens restored from host memory or
    another worker, its causal attention pairs (each new token attends to the reused ones and the new ones
    before it) and its image encoder work."""
    pairs = uncached * cached + uncached * (uncached + 1) / 2
    return dict(uncached=uncached, cached=cached, restored=restored, pairs=pairs, vision=vision)


def candidate_prefill_work(sessions, *, prefill_count, current_prefill_count, robots, host_kv_tokens, peak):
    """Mean P work per request of a split with `prefill_count` P workers.

    `sessions` is one interval of ``observability.session_inputs.SessionInputs.interval``: the share of each kind,
    a first turn's prompt and image work, a later turn's previous prompt, previous output and new tokens, the GPU
    share of a staying request's previous prompt, and the image work of one later turn. Returns the mean uncached,
    cached and restored tokens, attention pairs and image work per request, and the hit probabilities.
    """
    if prefill_count < 1 or current_prefill_count < 1 or robots <= 0:
        raise ValueError('Invalid P count or robots')
    first, stay, moved = sessions['first'], sessions['stay'], sessions['moved']
    if stay['share'] + moved['share'] <= 0:
        raise ValueError('No request with a previous turn')
    per_worker = robots / prefill_count
    capacity = prefill_capacity_robots(host_kv_tokens, peak, prefill_count)
    fit_gpu = stay['gpu_share'] * robots / current_prefill_count
    on_gpu = min(1., fit_gpu / per_worker)
    on_worker = max(on_gpu, min(1., capacity / per_worker))
    on_host, gone = on_worker - on_gpu, 1. - on_worker
    turn_vision = sessions['turn_vision']
    cases = [(first['share'], _case(first['prompt'], 0., 0., first['vision']))]
    for kind in (stay, moved):
        if kind['share'] <= 0:
            continue
        reused = kind['previous_prompt'] + kind['previous_output']
        turns = (reused + kind['new']) / max(1., kind['previous_output'] + kind['new'])
        if kind is stay:
            cases += [(kind['share'] * on_gpu, _case(kind['new'], reused, kind['previous_output'], turn_vision)),
                      (kind['share'] * on_host, _case(kind['new'], reused, reused, turn_vision))]
        else:
            cases.append((kind['share'] * on_worker, _case(kind['new'], reused, reused, turn_vision)))
        cases.append((kind['share'] * gone, _case(reused + kind['new'], 0., 0., turn_vision * turns)))
    total = sum(w for w, _ in cases)
    work = {key: sum(w * c[key] for w, c in cases) / total
            for key in ('uncached', 'cached', 'restored', 'pairs', 'vision')}
    return dict(uncached=work['uncached'], cached=work['cached'], restored=work['restored'],
                pairs=work['pairs'], vision_matmul_flops=work['vision'],
                on_gpu=on_gpu, on_host=on_host, not_on_worker=gone, fit_gpu=fit_gpu,
                capacity_robots_per_prefill=capacity, robots_per_prefill=per_worker)
