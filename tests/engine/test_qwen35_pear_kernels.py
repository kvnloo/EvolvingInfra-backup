# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Qwen3.5 target kernels behind the PEAR switches match the stock kernels per element.

- SGLANG_PEAR_QK_NORM_ROPE_GATE_VIEW: the gate-view q/k norm + RoPE kernel against the stock
  fused kernel, with 1-D and M-RoPE positions, for the head counts of one rank at TP 1, 2 and 4.

Needs the engine (``decoupled-engine``) and a CUDA GPU.
"""
import pytest

torch = pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")
pytest.importorskip("decoupled_engine", reason="needs the engine (decoupled-engine)")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from decoupled_engine.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (  # noqa: E402
    fused_qk_gemma_rmsnorm_rope_gate,
)
from decoupled_engine.kernels.ops.attention.fused_qk_rmsnorm_rope_gate_view import (  # noqa: E402
    fused_qk_gemma_rmsnorm_rope_gate_view,
    heads_per_program,
)
from decoupled_engine.kernels.ops.elementwise.elementwise import fused_sigmoid_mul  # noqa: E402

HEAD_DIM, ROTARY_DIM, EPS = 256, 64, 1e-6
# PEAR's M-RoPE sections (temporal, height, width) over the 32 rotary lanes, interleaved.
MROPE_SECTION = (11, 11, 10)
ROWS = [1, 7, 64, 120, 192, 256, 288, 1024]


def mrope_axis_map():
    lanes = ROTARY_DIM // 2
    axis = torch.zeros(lanes, dtype=torch.int32)
    for lane in range(lanes):
        axis[lane] = lane % 3 if lane < 3 * min(MROPE_SECTION) else 0
    return axis.cuda()


def cos_sin_cache(max_pos=8192):
    inv = 1.0 / (10_000_000 ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM))
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(torch.bfloat16).cuda()


def inputs(rows, nq, nkv, mrope, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = nq * 2 * HEAD_DIM + 2 * nkv * HEAD_DIM
    qkv = torch.randn(rows, width, device="cuda", generator=g).to(torch.bfloat16) * 3
    q_gate, k, _ = qkv.split([nq * 2 * HEAD_DIM, nkv * HEAD_DIM, nkv * HEAD_DIM], dim=-1)
    qw = (torch.randn(HEAD_DIM, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    kw = (torch.randn(HEAD_DIM, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    if mrope:
        pos = torch.randint(0, 8192, (3, rows), device="cuda", generator=g)
    else:
        pos = torch.randint(0, 8192, (rows,), device="cuda", generator=g)
    return q_gate, k, qw, kw, pos


@pytest.mark.parametrize("nq,nkv", [(6, 1), (12, 2), (24, 4)])
@pytest.mark.parametrize("mrope", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_gate_view_kernel_is_bit_identical(nq, nkv, mrope, rows):
    q_gate, k, qw, kw, pos = inputs(rows, nq, nkv, mrope, seed=rows * 7 + nq)
    cache = cos_sin_cache()
    axis = mrope_axis_map() if mrope else None
    args = (q_gate, k, qw, kw, cache, pos, EPS, nq, nkv, HEAD_DIM, ROTARY_DIM)
    q_ref, k_ref, gate_ref = fused_qk_gemma_rmsnorm_rope_gate(*args, has_gate=True, mrope_axis_map=axis)
    q, k_out, gate = fused_qk_gemma_rmsnorm_rope_gate_view(*args, has_gate=True, mrope_axis_map=axis)
    assert torch.equal(q, q_ref.view(rows, -1))
    assert torch.equal(k_out, k_ref.view(rows, -1))
    assert gate.shape == (rows, nq, HEAD_DIM) and gate.data_ptr() != gate_ref.data_ptr()
    assert torch.equal(gate, gate_ref.view(rows, nq, HEAD_DIM))
    # The attention output gate reads the strided view as the copy.
    attn = torch.randn(rows, nq * HEAD_DIM, device="cuda").to(torch.bfloat16)
    ref = fused_sigmoid_mul(attn.clone(), gate_ref.view(rows, -1), inplace=True)
    out = fused_sigmoid_mul(attn.clone(), gate, inplace=True)
    assert torch.equal(out, ref)


def test_heads_per_program_divides_the_rank_head_counts():
    assert heads_per_program(6, 1) == 1
    assert heads_per_program(12, 2) == 2
    assert heads_per_program(24, 4) == 4
    assert heads_per_program(8, 8) == 4


def max_relative_error(y, x, w):
    """Largest |y - x @ w.T| over sum |x_i w_i|, against the float64 product."""
    exact = x.double() @ w.double().T
    scale = x.double().abs() @ w.double().abs().T
    return float(((y.double() - exact).abs() / scale).max())


@pytest.mark.parametrize("tp", [1, 4])
def test_stacked_gdn_in_proj_is_as_accurate_as_two_gemms(tp):
    """SGLANG_PEAR_GDN_FUSED_IN_PROJ: cuBLAS sums the separate 2 * heads-wide ba GEMM in another order
    than the stacked one, so b and a can differ in their last bits; at every row count the stacked
    GEMM is as close to the float64 product as the two GEMMs are."""
    from decoupled_engine.srt.layers.quantization.unquant import bf16_gemm_dispatch

    hidden, k_dim, v_dim, nv = 5120, 16 * 128, 48 * 128, 48
    qkvz_rows = (2 * k_dim + 2 * v_dim) // tp
    g = torch.Generator(device="cuda").manual_seed(tp)
    w_qkvz = (torch.randn(qkvz_rows, hidden, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    w_ba = (torch.randn(2 * nv // tp, hidden, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    stacked = torch.cat([w_qkvz, w_ba], dim=0).contiguous()
    for rows in list(range(1, 65)) + list(range(72, 1025, 8)):
        x = torch.randn(rows, hidden, device="cuda", generator=g).to(torch.bfloat16)
        fused = bf16_gemm_dispatch(x, stacked, None)
        for w, sep, out in (
            (w_qkvz, torch.nn.functional.linear(x, w_qkvz), fused[:, :qkvz_rows]),
            (w_ba, torch.nn.functional.linear(x, w_ba), fused[:, qkvz_rows:]),
        ):
            err_sep, err_fused = max_relative_error(sep, x, w), max_relative_error(out, x, w)
            assert err_fused <= err_sep + 1e-6, (rows, w.shape[0], err_fused, err_sep)
