# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_PEAR_FA3_SCHED_ONCE: the tree-verify prefix call of the FA3 cascade with scheduler
metadata built once per forward (``FlashAttentionBackend._cascade_prefix_scheduler_metadata``)
returns bit-identical outputs and LSEs to the call that builds it inside FA3.

The call is the one the backend makes for the prefix of a tree verify: paged KV (page 256),
varlen queries (N rows per request, or the packed rows of a verify budget), non-causal, no new
keys, the LSE returned. PEAR per TP4 rank: 6 query heads, 1 KV head, head dim 256."""
from __future__ import annotations

import importlib.util
import types

import pytest

torch = pytest.importorskip("torch")
if importlib.util.find_spec("decoupled_engine") is None:
    pytest.skip("needs decoupled-engine", allow_module_level=True)
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
    pytest.skip("needs an sm_90 GPU (FA3)", allow_module_level=True)

from sgl_kernel.flash_attn import get_scheduler_metadata  # noqa: E402

from decoupled_engine.kernels.ops.attention.flash_attention import (  # noqa: E402
    flash_attn_with_kvcache,
)
from decoupled_engine.srt.layers.attention.flashattention_backend import (  # noqa: E402
    FlashAttentionBackend,
)

PAGE, HQ, HK, D, N = 256, 6, 1, 256, 16


def _case(bs, counts, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ctx = torch.randint(2000, 40000, (bs,), generator=g, device="cuda", dtype=torch.int32)
    pages_per = (ctx + PAGE - 1) // PAGE
    max_pages = int(pages_per.max())
    num_pages = int(pages_per.sum()) + 8
    k_cache = torch.randn(num_pages, PAGE, HK, D, generator=g, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn(num_pages, PAGE, HK, D, generator=g, device="cuda", dtype=torch.bfloat16)
    perm = torch.randperm(num_pages, generator=g, device="cuda").to(torch.int32)
    page_table = torch.zeros(bs, max_pages, dtype=torch.int32, device="cuda")
    off = 0
    for b in range(bs):
        n = int(pages_per[b])
        page_table[b, :n] = perm[off : off + n]
        off += n
    cu_q = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    cu_q[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int32, device="cuda"), 0)
    q = torch.randn(int(cu_q[-1]), HQ, D, generator=g, device="cuda", dtype=torch.bfloat16)
    cu_k = torch.nn.functional.pad(torch.cumsum(ctx, 0, dtype=torch.int32), (1, 0))
    return q, k_cache, v_cache, page_table, ctx, cu_q, cu_k


def _call(q, k_cache, v_cache, page_table, ctx, cu_q, cu_k, **kw):
    return flash_attn_with_kvcache(
        q=q, k_cache=k_cache, v_cache=v_cache, page_table=page_table, cache_seqlens=ctx,
        cu_seqlens_q=cu_q, cu_seqlens_k_new=cu_k, max_seqlen_q=N, softmax_scale=D**-0.5,
        causal=False, window_size=(-1, -1), softcap=0.0, return_softmax_lse=True, num_splits=0,
        ver=3, **kw,
    )


@pytest.mark.parametrize(
    "bs,counts",
    [
        (1, [16]),
        (15, [16] * 15),
        (24, [16] * 24),
        (36, [16] * 36),
        (36, [1 + (b * 7) % 16 for b in range(36)]),  # packed rows of a verify budget
    ],
)
def test_precomputed_scheduler_metadata_is_bit_identical(bs, counts):
    q, k_cache, v_cache, page_table, ctx, cu_q, cu_k = _case(bs, counts, seed=bs * 31 + sum(counts))
    out_ref, lse_ref, *_ = _call(q, k_cache, v_cache, page_table, ctx, cu_q, cu_k)

    # the backend's helper, on a stand-in carrying the attributes it reads
    backend = types.SimpleNamespace(
        _get_scheduler_metadata=get_scheduler_metadata, fa_impl_ver=3, num_splits=0
    )
    metadata = types.SimpleNamespace()
    helper = FlashAttentionBackend._cascade_prefix_scheduler_metadata
    outs = []
    for layer_id in (3, 7, 11):  # the first layer builds it, the later ones reuse it
        sched = helper(
            backend, metadata, layer_id, q=q, key_cache=k_cache, page_table=page_table,
            cache_seqlens=ctx, cu_seqlens_q=cu_q, max_seqlen_q=N, window_size=(-1, -1), softcap=0.0,
        )
        outs.append(_call(q, k_cache, v_cache, page_table, ctx, cu_q, cu_k, scheduler_metadata=sched))
    assert metadata._pear_sched_layer == 3
    for out, lse, *_ in outs:
        assert torch.equal(out, out_ref)
        assert torch.equal(lse, lse_ref)
