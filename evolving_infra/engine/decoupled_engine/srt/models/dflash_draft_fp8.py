# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Block-scaled FP8 copies of DFlash drafter linears (draft only).

SGLANG_PEAR_DRAFT_FP8=1 runs the drafter's MLP projections (gate_up_proj, down_proj), and
SGLANG_PEAR_DRAFT_FP8_ATTN=1 its attention projections (qkv_proj, o_proj), on FP8 copies of their
BF16 weights: 128 x 128 weight blocks scaled by their largest magnitude / 448 (e4m3), activations
quantized per token in groups of 128, through the engine's block-FP8 GEMM (DeepGEMM on Hopper
when it is enabled).

Batches of more than SGLANG_PEAR_DRAFT_FP8_MAX_ROWS rows keep the BF16 GEMM (on H100 at TP4 the
block-FP8 projections are slower than BF16 at 768 rows, 48 requests with 16-token blocks).

Only the GEMM changes: the layer keeps its forward, so a row-parallel layer (o_proj, down_proj)
still reduces its partial sums over the tensor-parallel group, and the BF16 weights stay in place
for the paths that read them directly (the draft KV of context tokens slices qkv_proj.weight). The
target's verify never reads these copies, so the output keeps the target's distribution.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch

from decoupled_engine.srt.layers.quantization.unquant import UnquantizedLinearMethod

logger = logging.getLogger(__name__)

BLOCK = 128
FP8_MAX = 448.0
_linear = None


def quantize_block_fp8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, K] -> ([N, K] float8_e4m3fn, [N / 128, K / 128] float32 block scales)."""
    n, k = weight.shape
    if n % BLOCK or k % BLOCK:
        raise ValueError(f"block FP8 needs both dimensions divisible by {BLOCK}, got {n} x {k}")
    blocks = weight.detach().float().view(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale = (blocks.abs().amax(dim=(1, 3)) / FP8_MAX).clamp(min=1e-12)
    q = (blocks / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    return q.view(n, k).to(torch.float8_e4m3fn).contiguous(), scale.contiguous()


def block_fp8_linear(x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """x [..., K] (bf16) @ W^T with W a block-FP8 copy [N, K]; returns bf16 [..., N]."""
    global _linear
    if _linear is None:
        from decoupled_engine.srt.layers.quantization.fp8_utils import (
            dispatch_w8a8_block_fp8_linear,
        )

        _linear = dispatch_w8a8_block_fp8_linear([BLOCK, BLOCK])
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    y = _linear(input=x2, weight=wq, block_size=[BLOCK, BLOCK], weight_scale=ws)
    return y.view(*x.shape[:-1], wq.shape[0])


class DraftBlockFp8LinearMethod(UnquantizedLinearMethod):
    """The layer's GEMM on its block-FP8 copy for batches of at most max_rows rows, the BF16
    GEMM above. Weight creation and loading stay unquantized, and the layer keeps its BF16 weight."""

    def __init__(self, wq: torch.Tensor, ws: torch.Tensor, max_rows: int) -> None:
        super().__init__()
        self.wq = wq
        self.ws = ws
        self.max_rows = max_rows

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.numel() > self.max_rows * x.shape[-1]:
            return super().apply(layer, x, bias)
        y = block_fp8_linear(x, self.wq, self.ws)
        if bias is not None:
            y = y + bias
        return y


def use_block_fp8(layer: torch.nn.Module, max_rows: int = 1 << 30) -> bool:
    """Point one BF16 linear at a fresh block-FP8 copy of its weight, used for batches of at most
    max_rows rows. False when it does not fit."""
    method = getattr(layer, "quant_method", None)
    weight = getattr(layer, "weight", None)
    if not isinstance(method, UnquantizedLinearMethod) or weight is None:
        return False
    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        return False
    if weight.shape[0] % BLOCK or weight.shape[1] % BLOCK:
        return False
    with torch.no_grad():
        layer.quant_method = DraftBlockFp8LinearMethod(*quantize_block_fp8(weight.data), max_rows)
    return True


def apply_block_fp8_to_drafter(layers, *, mlp: bool, attn: bool, max_rows: int) -> List[str]:
    """Block-FP8 copies for the drafter layers' MLP and/or attention projections, used for batches of
    at most max_rows rows; returns their names."""
    names = []
    for i, layer in enumerate(layers):
        targets = []
        if mlp and getattr(layer, "mlp", None) is not None:
            targets += [("mlp.gate_up_proj", layer.mlp.gate_up_proj), ("mlp.down_proj", layer.mlp.down_proj)]
        if attn and getattr(layer, "self_attn", None) is not None:
            targets += [
                ("self_attn.qkv_proj", layer.self_attn.qkv_proj),
                ("self_attn.o_proj", layer.self_attn.o_proj),
            ]
        for name, module in targets:
            if use_block_fp8(module, max_rows):
                names.append(f"layers.{i}.{name}{tuple(module.weight.shape)}")
    return names
