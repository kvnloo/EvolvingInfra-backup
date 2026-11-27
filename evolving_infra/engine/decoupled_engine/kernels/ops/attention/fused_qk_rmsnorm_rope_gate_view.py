# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Fused Q/K GemmaRMSNorm + NeoX RoPE that leaves the output gate in place (Triton).

The same per-head arithmetic as fused_qk_rmsnorm_rope_gate.py, in the same order, so every
output element is bit-identical to it. Two things differ:

- each program normalizes and rotates `heads_per_program` heads of one token, a power of two
  that divides both the query and the key heads of this rank (1 for 6 query heads and 1 key
  head per rank);
- the gate is not copied: it is returned as a strided [T, heads, head_dim] view of the
  interleaved query+gate projection output, which fused_sigmoid_mul reads directly.

Positions are [T], or [3, T] M-RoPE rows with mrope_axis_map naming the row of each rotary lane.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from decoupled_engine.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import _ENABLE_PDL

MAX_HEADS_PER_PROGRAM = 4


@triton.jit
def _qk_rmsnorm_rope_gate_view_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    token = tl.program_id(0)
    first_head = tl.program_id(1) * HEADS_PER_PROGRAM
    # heads_per_program divides the query heads, so a program's heads are all Q or all K.
    is_k = first_head >= NUM_Q_HEADS
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < HEAD_DIM
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < HALF_ROTARY

    if MROPE:
        axis = tl.load(mrope_axis_map_ptr + rot_offs, mask=rot_mask, other=0)
        pos = tl.load(
            positions_ptr + axis * stride_pos_axis + token, mask=rot_mask, other=0
        )
    else:
        pos = tl.load(positions_ptr + token)
    cache_off = pos.to(tl.int64) * stride_cos_t
    cos = tl.load(
        cos_sin_cache_ptr + cache_off + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_off + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)

    for h in tl.static_range(HEADS_PER_PROGRAM):
        head = first_head + h
        local_head = tl.where(is_k, head - NUM_Q_HEADS, head)
        if is_k:
            in_base = k_ptr + token * stride_k_t + local_head * HEAD_DIM
            w_ptr = k_weight_ptr
            out_base = k_out_ptr + token * stride_ko_t + local_head * HEAD_DIM
        else:
            if HAS_GATE:
                in_base = q_gate_ptr + token * stride_qg_t + local_head * 2 * HEAD_DIM
            else:
                in_base = q_gate_ptr + token * stride_qg_t + local_head * HEAD_DIM
            w_ptr = q_weight_ptr
            out_base = q_out_ptr + token * stride_qo_t + local_head * HEAD_DIM

        x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / HEAD_DIM
        inv_rms = tl.rsqrt(var + EPS)
        x_norm = (x * inv_rms * (w + 1.0)).to(out_dtype).to(tl.float32)

        if HAS_PASS:
            pass_mask = head_mask & (head_offs >= ROTARY_DIM)
            tl.store(out_base + head_offs, x_norm, mask=pass_mask)

        xr1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        xr2 = tl.load(in_base + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
            tl.float32
        )
        wr1 = tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        wr2 = tl.load(w_ptr + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
            tl.float32
        )
        xr1 = (xr1 * inv_rms * (wr1 + 1.0)).to(out_dtype).to(tl.float32)
        xr2 = (xr2 * inv_rms * (wr2 + 1.0)).to(out_dtype).to(tl.float32)
        first = xr1 * cos - xr2 * sin
        second = xr2 * cos + xr1 * sin
        tl.store(out_base + rot_offs, first, mask=rot_mask)
        tl.store(out_base + HALF_ROTARY + rot_offs, second, mask=rot_mask)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def heads_per_program(num_q_heads: int, num_kv_heads: int) -> int:
    """The largest power of two up to MAX_HEADS_PER_PROGRAM dividing both head counts."""
    hb = MAX_HEADS_PER_PROGRAM
    while hb > 1 and (num_q_heads % hb or num_kv_heads % hb):
        hb //= 2
    return hb


def fused_qk_gemma_rmsnorm_rope_gate_view(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """q [T, num_q_heads * head_dim], k [T, num_kv_heads * head_dim], and the gate as a
    [T, num_q_heads, head_dim] view of q_gate (None without a gate).

    Arguments as fused_qk_gemma_rmsnorm_rope_gate: q_gate [T, num_q_heads * (1 + has_gate) *
    head_dim] with Q and gate interleaved per head, raw GemmaRMSNorm weights (the kernel adds 1),
    cos_sin_cache [max_position, rotary_dim] as [cos..., sin...].
    """
    assert positions.dim() in (1, 2), f"want [T] or [3, T], got {positions.shape}"
    mrope = positions.dim() == 2
    assert mrope == (mrope_axis_map is not None), "mrope_axis_map needs [3, T]"
    if mrope:
        assert positions.shape[0] == 3 and positions.stride(1) == 1, (
            f"want [3, T] contiguous over T, got {positions.shape} "
            f"stride {positions.stride()}"
        )
        assert mrope_axis_map.shape == (rotary_dim // 2,)
    assert q_gate.stride(-1) == 1 and k.stride(-1) == 1
    T = q_gate.shape[0]
    q_out = torch.empty(T, num_q_heads * head_dim, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(T, num_kv_heads * head_dim, dtype=k.dtype, device=k.device)
    hb = heads_per_program(num_q_heads, num_kv_heads)
    half_rotary = rotary_dim // 2
    grid = (T, (num_q_heads + num_kv_heads) // hb)
    _qk_rmsnorm_rope_gate_view_kernel[grid](
        q_gate,
        k,
        q_out,
        k_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        mrope_axis_map,
        q_gate.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        NUM_Q_HEADS=num_q_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=half_rotary,
        HEAD_BLOCK=triton.next_power_of_2(head_dim),
        ROT_HALF_BLOCK=triton.next_power_of_2(half_rotary),
        HEADS_PER_PROGRAM=hb,
        EPS=eps,
        FP16=q_gate.dtype == torch.float16,
        HAS_PASS=rotary_dim < head_dim,
        HAS_GATE=has_gate,
        MROPE=mrope,
        ENABLE_PDL=_ENABLE_PDL,
    )
    gate = (
        q_gate.view(T, num_q_heads, 2 * head_dim)[:, :, head_dim:] if has_gate else None
    )
    return q_out, k_out, gate
