# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Block-FP8 copies of DFlash drafter linears (srt/models/dflash_draft_fp8.py).

Needs the engine (``decoupled-engine``); the GEMM tests need a CUDA GPU.
"""
import pytest

torch = pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")
pytest.importorskip("decoupled_engine", reason="needs the engine (decoupled-engine)")

from decoupled_engine.srt.layers.quantization.unquant import UnquantizedLinearMethod  # noqa: E402
from decoupled_engine.srt.models import dflash_draft_fp8 as dfp8  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


class Linear(torch.nn.Module):
    def __init__(self, n, k, device="cpu"):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(n, k, device=device) * 0.02).to(torch.bfloat16), requires_grad=False
        )
        self.quant_method = UnquantizedLinearMethod()


def test_block_scales_bound_every_block():
    torch.manual_seed(0)
    w = (torch.randn(256, 384) * 0.05).to(torch.bfloat16)
    q, s = dfp8.quantize_block_fp8(w)
    assert q.dtype == torch.float8_e4m3fn and q.shape == w.shape
    assert s.shape == (2, 3) and s.dtype == torch.float32
    deq = (q.float().view(2, 128, 3, 128) * s[:, None, :, None]).view(256, 384)
    err = (deq - w.float()).abs()
    # e4m3 keeps 3 mantissa bits: half an ulp is at most 1/16 of the value's magnitude,
    # and values below the smallest normal keep an absolute error under one subnormal step.
    bound = w.float().abs() / 16 + s.repeat_interleave(128, 0).repeat_interleave(128, 1) * 2.0**-9
    assert bool((err <= bound).all())


def test_shapes_off_the_block_grid_keep_bf16():
    layer = Linear(100, 256)
    assert not dfp8.use_block_fp8(layer)
    assert type(layer.quant_method) is UnquantizedLinearMethod


def test_copy_keeps_the_bf16_weight_and_the_unquantized_type():
    layer = Linear(256, 256)
    before = layer.weight.detach().clone()
    assert dfp8.use_block_fp8(layer)
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)
    assert isinstance(layer.quant_method, dfp8.DraftBlockFp8LinearMethod)
    assert torch.equal(layer.weight, before)


def test_batches_over_the_row_limit_keep_the_bf16_gemm():
    layer = Linear(256, 256)
    assert dfp8.use_block_fp8(layer, max_rows=4)
    x = torch.randn(8, 256).to(torch.bfloat16)
    assert torch.equal(layer.quant_method.apply(layer, x), torch.nn.functional.linear(x, layer.weight))


@cuda
@pytest.mark.parametrize("m", [1, 120, 192, 288])
def test_fp8_gemm_tracks_the_bf16_gemm(m):
    torch.manual_seed(m)
    layer = Linear(1536, 5120, device="cuda")
    x = torch.randn(m, 5120, device="cuda").to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, layer.weight).float()
    assert dfp8.use_block_fp8(layer)
    y = layer.quant_method.apply(layer, x).float()
    assert y.shape == ref.shape and y.dtype == torch.float32
    rel = (y - ref).norm() / ref.norm()
    assert rel < 0.05, rel
