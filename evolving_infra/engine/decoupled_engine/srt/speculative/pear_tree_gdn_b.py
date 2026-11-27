# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""GDN tree verify with deferred commits (kernel B): a persistent warp-specialised CUDA kernel for sm_90.

Adapted from SpecPilot (arXiv 2611.02501, Apache-2.0): ``specpilot_d3w_gdnf_cuda`` (the kernel) and the deferred
commit state of ``specpilot_tree_gdn`` (``wy_lazy_*``).

A verify of one GDN layer first applies each slot's pending commit, the accepted root path of the slot's previous
verify, in closed form
    h' = e^{gam_l} h + sum_{s on the path} e^{gam_l - gam_s} v'_s kn_s^T        (l = the accepted leaf)
writes h' back to the state, and verifies the new tree from h'. Per (request, value head): gates, L2 norms and the
nilpotent solve M' = (I + X)^-1 diag(beta), W = P M' (trees deeper than 7 take the X^8 factor); Kn h' and Qn h' on
tensor cores from a three-term bf16 split of h' (fp32-exact products); u = v - e^gam Kn h', v' = M' u and
o = e^gam Qn h' + W u. The verify stores this tree's commit inputs (normalised k, solved v', cumulative gate gam);
the commit after the accept only records the accepted path (``mark``), so the state is read and written once per
step. One CTA per SM loops over (request, value head) items: a producer warp copies the state tile, q / k rows and
the pending path's rows into a two-stage shared-memory ring with bulk copies, two prep warps build the 16 x 16 solve,
eight consumer warps apply the pending commit, write the state back and run the products and the epilogue.

Per-slot state (``PendingCommits``): leaf (-1 = nothing pending), on-path node mask and parity, int32 [slots + 1]
(entry ``slots`` absorbs padding), and per layer the commit inputs in two rows per slot plus a sink row for padding
requests, all fp32: kn [L, 2S+1, N, H, K], vp [L, 2S+1, N, HV, V], gam [L, 2S+1, N, HV]. Row parity * S + slot holds
the pending commit's inputs; the verify writes the new tree's inputs to row (1 - parity) * S + slot; ``mark`` sets
the leaf and mask and flips the parity, so after it the pending row holds this step's inputs.

Order per step, for every verified slot:
  1. ``gdn_tree_verify_b`` for every GDN layer. The flags do not change until step 3: between a verify and its
     ``mark`` they describe a commit the verify already applied, so ``flush``, ``copy_slots`` and ``get_cpu_slots``
     must not run on those slots in that window;
  2. a cache boundary inside the accepted path: ``prefix_commit`` into the track slot (before ``mark``; pass
     ``marked=True`` after it);
  3. ``mark`` every verified slot, or ``reset`` it.
A slot's state is its temporal plus its pending commit. Code that reads temporal outside a verify (inserting a live
slot into the prefix cache, a transfer, a prefill that continues from the slot) calls ``flush`` on the slot first.
``copy_slots`` (after the pool copied temporal) and ``load_cpu_slots`` (after the pool restored temporal) apply the
pending commit to every slot involved, so a slot the pool hands over never carries one.
"""
from __future__ import annotations

import hashlib
import os
from typing import Optional

import torch
import triton
import triton.language as tl

_CPP = (
    "void pear_gdnb_verify(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor b, "
    "torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor anc, torch::Tensor state, torch::Tensor cidx, "
    "torch::Tensor leaf, torch::Tensor mask, torch::Tensor parity, torch::Tensor kn_buf, torch::Tensor vp_buf, "
    "torch::Tensor gam_buf, torch::Tensor o, torch::Tensor out_rows, int64_t packed, torch::Tensor in_rows, "
    "int64_t packed_in, torch::Tensor packed_ends, int64_t N, int64_t grid, double scale, double sp_beta, double sp_thresh);\n"
    "int64_t pear_gdnb_init();"
)

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace pear_gdnb {

constexpr int KD = 128;
constexpr int VD = 128;
constexpr int CW = 8;      // consumer warps (16 state rows each)
constexpr int NT = (CW + 3) * 32;  // + producer + 2 prep warps (prep warp p serves stage p)
constexpr int HLD = 128;   // fp32 row stride of the staged state tile (contiguous: whole-tile bulk copies)
constexpr int QLD = 144;   // bf16 row stride of the q / k tiles (288 B)
constexpr int PLD = 20;    // fp32 row stride of the 16 x 16 prep matrices

struct Params {
  const __nv_bfloat16* q; const __nv_bfloat16* k; const __nv_bfloat16* v;
  long long sq, sk, sv;
  const __nv_bfloat16* a; const __nv_bfloat16* b; long long sa, sb;
  const void* A_log; const void* dt_bias; int alog_bf16, dtb_bf16;
  const int* anc;
  float* state; long long s_slot;
  const int* cidx;
  const int* leaf; const int* mask; const int* parity; int n_slots;
  float* kn_buf; float* vp_buf; float* gam_buf;
  __nv_bfloat16* o; const long long* out_rows; int packed;
  const long long* in_rows; int packed_in;
  const int* valid_rows; int output_rows;
  float scale, sp_beta, sp_thresh;
  int N, H, HV, n_items;
};

struct __align__(16) Meta {
  long long wrow, rrow;
  int idx, leaf, np, onb;
  float gl;
  float gsc[16];
};

struct __align__(16) Prep {
  float M[16 * PLD], W[16 * PLD];
  float cA[16], cQ[16];
};

struct __align__(128) Stage {
  float h[128 * HLD];
  __nv_bfloat16 qs[16 * QLD];
  __nv_bfloat16 ks[16 * QLD];
  float knc[16 * KD];
  float vpc[16 * VD];
  Prep pre;
  Meta meta;
};

struct PrepScratch {
  float X[16 * PLD], X2[16 * PLD], X4[16 * PLD], X8[16 * PLD], R[16 * PLD], T[16 * PLD], P[16 * PLD];
  float gam[16], beta[16], rk[16], rqs[16];
  int bits[16];
};

struct Smem {
  Stage st[2];
  PrepScratch ps[2];
  float uS[CW][16 * 16];
  unsigned long long full[2], empty[2], prepd[2], pfree[2];
};

__device__ __forceinline__ float ldf(const void* p, int i, int is_bf16) {
  return is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]) : reinterpret_cast<const float*>(p)[i];
}
__device__ __forceinline__ uint32_t sptr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(unsigned long long* b, int cnt) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(sptr(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(sptr(b)) : "memory");
}
__device__ __forceinline__ void mb_arrive_tx(unsigned long long* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(sptr(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(sptr(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, unsigned long long* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(sptr(dst)), "l"(src), "r"(bytes), "r"(sptr(b)) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void bulk_g2s_ef(void* dst, const void* src, uint32_t bytes, unsigned long long* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(sptr(dst)), "l"(src), "r"(bytes), "r"(sptr(b)), "l"(pol_evict_first()) : "memory");
}
__device__ __forceinline__ void bulk_s2g_ef(void* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;"
               ::"l"(dst), "r"(sptr(src)), "r"(bytes), "l"(pol_evict_first()) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ void st_f2_ef(float* dst, float x, float y, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(dst), "f"(x), "f"(y), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(sptr(src)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(cnt) : "memory"); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 t = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&t);
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// C = A @ B (+ Cin), 16 x 16 fp32 in smem, one warp; lane: row t = lane & 15, cols (lane >> 4) * 8 .. +8.
__device__ __forceinline__ void mm16(const float* A, const float* B, const float* Cin, float sgn, float* C, int lane) {
  const int t = lane & 15, j0 = (lane >> 4) * 8;
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float av = A[t * PLD + s];
    const float4 b0 = *reinterpret_cast<const float4*>(B + s * PLD + j0);
    const float4 b1 = *reinterpret_cast<const float4*>(B + s * PLD + j0 + 4);
    acc[0] = fmaf(av, b0.x, acc[0]); acc[1] = fmaf(av, b0.y, acc[1]);
    acc[2] = fmaf(av, b0.z, acc[2]); acc[3] = fmaf(av, b0.w, acc[3]);
    acc[4] = fmaf(av, b1.x, acc[4]); acc[5] = fmaf(av, b1.y, acc[5]);
    acc[6] = fmaf(av, b1.z, acc[6]); acc[7] = fmaf(av, b1.w, acc[7]);
  }
  if (Cin) {
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = Cin[t * PLD + j0 + j] + sgn * acc[j];
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 8; ++j) C[t * PLD + j0 + j] = acc[j];
  __syncwarp();
}
__device__ __forceinline__ int nth_bit(int bits, int j) {
  int cnt = 0, r = 0;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    if ((bits >> s) & 1) { if (cnt == j) r = s; ++cnt; }
  }
  return r;
}

__global__ void __launch_bounds__(NT, 1) gdnb_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int N = p.N, HV = p.HV, H = p.H, S = p.n_slots;
  if (threadIdx.x == 0) {
    for (int s = 0; s < 2; ++s) {
      mb_init(&sm.full[s], 2); mb_init(&sm.empty[s], CW + 1); mb_init(&sm.prepd[s], 1); mb_init(&sm.pfree[s], CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n_my = p.n_items > (int)blockIdx.x ? (p.n_items - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;

  if (warp == CW) {
    // ---------------------------------------------------------------- producer warp
    // prologue: lane j holds the slot record of this CTA's item j (all loads in flight together)
    int r_idx = -1, r_leaf = -1, r_pp = 0, r_onb = 0;
    if (lane < n_my) {
      const int it = blockIdx.x + lane * gridDim.x;
      r_idx = p.cidx[it / HV];
      if (r_idx >= 0) { r_leaf = p.leaf[r_idx]; r_pp = p.parity[r_idx]; r_onb = p.mask[r_idx] & ((1 << N) - 1); }
      if (r_leaf < 0) r_onb = 0;
    }
    for (int i = 0; i < n_my; ++i) {
      const int it = blockIdx.x + i * gridDim.x, s = i & 1;
      const int n = it / HV, hv = it % HV, ih = hv / (HV / H);
      const long long tok0 = (long long)n * N;
      const int idx = __shfl_sync(0xffffffffu, r_idx, i & 31), leaf = __shfl_sync(0xffffffffu, r_leaf, i & 31);
      const int pp = __shfl_sync(0xffffffffu, r_pp, i & 31), onb = __shfl_sync(0xffffffffu, r_onb, i & 31);
      const long long rrow = (long long)pp * S + (idx >= 0 ? idx : 0);
      const int np_ = __popc(onb);
      // the stage's slot-dependent smem payload (gsc) is written after the copies are issued: second arrival
      float gl = 0.f, gsv = 0.f;
      if (leaf >= 0) {
        gl = p.gam_buf[(rrow * N + leaf) * HV + hv];
        if (lane < np_) gsv = p.gam_buf[(rrow * N + nth_bit(onb, lane)) * HV + hv];
      }
      if (i >= 2) mb_wait(&sm.empty[s], ((i >> 1) - 1) & 1);
      Stage& st = sm.st[s];
      const uint32_t tx = (idx >= 0 ? 128u * KD * 4u : 0u) + 2u * N * KD * 2u + (uint32_t)np_ * (KD + VD) * 4u;
      if (lane == 0) mb_arrive_tx(&sm.full[s], tx);
      __syncwarp();
      if (idx >= 0) {
        const float* hsrc = p.state + (long long)idx * p.s_slot + (long long)hv * VD * KD;
        if (lane < 4) bulk_g2s_ef(st.h + lane * 32 * KD, hsrc + (long long)lane * 32 * KD, 32 * KD * 4, &sm.full[s]);
      }
      if (lane < N) {
        bulk_g2s(st.qs + lane * QLD, p.q + (tok0 + lane) * p.sq + (long long)ih * KD, KD * 2, &sm.full[s]);
        bulk_g2s(st.ks + lane * QLD, p.k + (tok0 + lane) * p.sk + (long long)ih * KD, KD * 2, &sm.full[s]);
      }
      if (lane < np_) {
        const int sn = nth_bit(onb, lane);
        bulk_g2s_ef(st.knc + lane * KD, p.kn_buf + ((rrow * N + sn) * H + ih) * KD, KD * 4, &sm.full[s]);
        bulk_g2s_ef(st.vpc + lane * VD, p.vp_buf + ((rrow * N + sn) * HV + hv) * VD, VD * 4, &sm.full[s]);
      }
      for (int i2 = lane; i2 < (16 - N) * (QLD / 8); i2 += 32) {  // rows >= N of q / k: zero (no copy)
        const int t = N + i2 / (QLD / 8), ch = i2 % (QLD / 8);
        *reinterpret_cast<uint4*>(st.qs + t * QLD + ch * 8) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(st.ks + t * QLD + ch * 8) = make_uint4(0, 0, 0, 0);
      }
      if (lane < np_) st.meta.gsc[lane] = expf(gl - gsv);
      if (lane == 0) {
        st.meta.idx = idx; st.meta.leaf = leaf; st.meta.np = np_; st.meta.onb = onb; st.meta.gl = gl;
        st.meta.rrow = rrow;
        st.meta.wrow = idx >= 0 ? (long long)(1 - pp) * S + idx : 2LL * S;
      }
      __syncwarp();
      if (lane == 0) mb_arrive(&sm.full[s]);
    }
    return;
  }

  if (warp >= CW + 1) {
    // ---------------------------------------------------------------- prep warps (prep warp pw: items i = pw mod 2)
    const int g = lane >> 2, c = lane & 3;
    const int pw = warp - CW - 1;
    PrepScratch& ps = sm.ps[pw];
    for (int i = pw; i < n_my; i += 2) {
      const int it = blockIdx.x + i * gridDim.x, s = i & 1;
      const int n = it / HV, hv = it % HV, ih = hv / (HV / H);
      const long long tok0 = (long long)n * N;
      Stage& st = sm.st[s];
      // gates (global loads, before the stage wait)
      float g_t = 0.f, beta_t = 0.f;
      int bits_t = 0;
      if (lane < N) {
        const float A_l = ldf(p.A_log, hv, p.alog_bf16), dtb = ldf(p.dt_bias, hv, p.dtb_bf16);
        // packed gate rows: a node without one (pruned) has zero gate inputs, as if scattered into a zero-filled
        // dense layout
        const long long arow = p.packed_in ? p.in_rows[tok0 + lane] : tok0 + lane;
        const float av = arow >= 0 ? __bfloat162float(p.a[arow * p.sa + hv]) : 0.f;
        const float bv = arow >= 0 ? __bfloat162float(p.b[arow * p.sb + hv]) : 0.f;
        const float x = av + dtb;
        const float bx = p.sp_beta * x;
        const float spx = bx <= p.sp_thresh ? (1.f / p.sp_beta) * logf(1.f + expf(bx)) : x;
        g_t = -expf(A_l) * spx;
        beta_t = 1.f / (1.f + expf(-bv));
        bits_t = p.anc[tok0 + lane];
      }
      float gam_t = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float gs = __shfl_sync(0xffffffffu, g_t, j);
        if ((bits_t >> j) & 1) gam_t += gs;
      }
      mb_wait(&sm.full[s], (i >> 1) & 1);
      const long long wrow = st.meta.wrow;
      float sq = 0.f, sk2 = 0.f;
      {
        const int t = lane >> 1, h0 = (lane & 1) * 64;
#pragma unroll 8
        for (int j = 0; j < 64; j += 2) {
          const float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(st.qs + t * QLD + h0 + j));
          const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(st.ks + t * QLD + h0 + j));
          sq = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, sq));
          sk2 = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, sk2));
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sk2 += __shfl_xor_sync(0xffffffffu, sk2, 1);
      }
      const float rq_r = 1.f / sqrtf(sq + 1e-6f), rk_r = 1.f / sqrtf(sk2 + 1e-6f);
      const float rq_l = __shfl_sync(0xffffffffu, rq_r, (2 * lane) & 31);
      const float rk_l = __shfl_sync(0xffffffffu, rk_r, (2 * lane) & 31);
      if (lane < 16) {
        ps.gam[lane] = gam_t; ps.beta[lane] = beta_t; ps.bits[lane] = bits_t;
        ps.rk[lane] = rk_l; ps.rqs[lane] = rq_l * p.scale;
      }
      const float cA_l = expf(gam_t) * rk_l, cQ_l = expf(gam_t) * rq_l * p.scale;
      __syncwarp();
      float kk[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}, qk[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint2 k0 = *reinterpret_cast<const uint2*>(st.ks + g * QLD + ks * 16 + 4 * c);
        const uint2 k1 = *reinterpret_cast<const uint2*>(st.ks + (g + 8) * QLD + ks * 16 + 4 * c);
        const uint2 q0 = *reinterpret_cast<const uint2*>(st.qs + g * QLD + ks * 16 + 4 * c);
        const uint2 q1 = *reinterpret_cast<const uint2*>(st.qs + (g + 8) * QLD + ks * 16 + 4 * c);
        mma16816(kk[0], k0.x, k1.x, k0.y, k1.y, k0.x, k0.y);
        mma16816(kk[1], k0.x, k1.x, k0.y, k1.y, k1.x, k1.y);
        mma16816(qk[0], q0.x, q1.x, q0.y, q1.y, k0.x, k0.y);
        mma16816(qk[1], q0.x, q1.x, q0.y, q1.y, k1.x, k1.y);
      }
      // commit inputs for the next step (kn of the key head from its first value head; gam), from the staged k rows
      if (hv % (HV / H) == 0) {
        for (int i2 = lane; i2 < N * (KD / 2); i2 += 32) {
          const int t = i2 / (KD / 2), j = (i2 % (KD / 2)) * 2;
          const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(st.ks + t * QLD + j));
          const float r = ps.rk[t];
          *reinterpret_cast<float2*>(p.kn_buf + ((wrow * N + t) * H + ih) * KD + j) = make_float2(kf.x * r, kf.y * r);
        }
      }
      if (lane < N) p.gam_buf[(wrow * N + lane) * HV + hv] = gam_t;
      __syncwarp();
      if (lane == 0) mb_arrive(&sm.empty[s]);  // done with the stage's q / k rows
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = g + (e >> 1) * 8, sn = nt * 8 + 2 * c + (e & 1);
          const int ae = (ps.bits[t] >> sn) & 1;
          const float dg = ae ? ps.gam[t] - ps.gam[sn] : 0.f;
          const float ex = expf(dg);
          const float kkv = kk[nt][e] * (ps.rk[t] * ps.rk[sn]);
          const float qkv = qk[nt][e] * (ps.rqs[t] * ps.rk[sn]);
          ps.X[t * PLD + sn] = (ae && sn != t) ? ps.beta[t] * ex * kkv : 0.f;
          ps.P[t * PLD + sn] = ae ? ex * qkv : 0.f;
          ps.R[t * PLD + sn] = (sn == t) ? ps.beta[sn] : 0.f;
        }
      }
      __syncwarp();
      // X^8 == 0 exactly when every node has depth <= 7 (<= 8 ancestor-or-self bits): r + X^8 r == r bitwise
      const bool deep = __any_sync(0xffffffffu, __popc(bits_t) > 8);
      mm16(ps.X, ps.X, nullptr, 1.f, ps.X2, lane);
      mm16(ps.X2, ps.X2, nullptr, 1.f, ps.X4, lane);
      float* rr = ps.R;
      if (deep) {
        mm16(ps.X4, ps.X4, nullptr, 1.f, ps.X8, lane);
        mm16(ps.X8, ps.R, ps.R, 1.f, ps.T, lane);     // r = r + X8 r
        mm16(ps.X4, ps.T, ps.T, 1.f, ps.R, lane);     // r = r + X4 r
      } else {
        mm16(ps.X4, ps.R, ps.R, 1.f, ps.T, lane);     // r = r + X4 r
        rr = ps.T;
      }
      float* rt = rr == ps.R ? ps.T : ps.R;
      mm16(ps.X2, rr, rr, 1.f, rt, lane);             // r = r + X2 r
      if (i >= 2) mb_wait(&sm.pfree[s], ((i >> 1) - 1) & 1);  // the consumers' epilogue of item i - 2 is done
      if (lane < 16) { st.pre.cA[lane] = cA_l; st.pre.cQ[lane] = cQ_l; }
      mm16(ps.X, rt, rt, -1.f, st.pre.M, lane);       // M' = r - X r
      mm16(ps.P, st.pre.M, nullptr, 1.f, st.pre.W, lane);  // W = P M'
      if (lane == 0) mb_arrive(&sm.prepd[s]);
    }
    return;
  }

  // ------------------------------------------------------------------ consumer warps
  const int g = lane >> 2, c = lane & 3;
  float* uS = sm.uS[warp];
  const int vcol0 = warp * 16;
  // item i - 1's epilogue inputs, carried across one iteration
  float vinP[2][2][2], accAP[2][4], accQP[2][4];
  long long wrowP = 0;
  auto epilogue = [&](const int ip) {
    const int it = blockIdx.x + ip * gridDim.x, s = ip & 1;
    const int n = it / HV, hv = it % HV;
    const long long tok0 = (long long)n * N;
    const Stage& st = sm.st[s];
    mb_wait(&sm.prepd[s], (ip >> 1) & 1);
    const Prep& pr = st.pre;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tr = e >> 1, t = g + 8 * tr, vl = nt * 8 + 2 * c + (e & 1);
        uS[t * 16 + vl] = vinP[tr][nt][e & 1] - pr.cA[t] * accAP[nt][e];
      }
    __syncwarp();
    float vp[2][2][2], oo[2][2][2];
#pragma unroll
    for (int tr = 0; tr < 2; ++tr) {
      const int t = g + 8 * tr;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        vp[tr][nt][0] = vp[tr][nt][1] = 0.f;
        oo[tr][nt][0] = pr.cQ[t] * accQP[nt][2 * tr];
        oo[tr][nt][1] = pr.cQ[t] * accQP[nt][2 * tr + 1];
      }
    }
#pragma unroll
    for (int sn = 0; sn < 16; ++sn) {
      const float2 u0 = *reinterpret_cast<const float2*>(uS + sn * 16 + 2 * c);
      const float2 u1 = *reinterpret_cast<const float2*>(uS + sn * 16 + 8 + 2 * c);
#pragma unroll
      for (int tr = 0; tr < 2; ++tr) {
        const int t = g + 8 * tr;
        const float m = pr.M[t * PLD + sn], w = pr.W[t * PLD + sn];
        vp[tr][0][0] = fmaf(m, u0.x, vp[tr][0][0]); vp[tr][0][1] = fmaf(m, u0.y, vp[tr][0][1]);
        vp[tr][1][0] = fmaf(m, u1.x, vp[tr][1][0]); vp[tr][1][1] = fmaf(m, u1.y, vp[tr][1][1]);
        oo[tr][0][0] = fmaf(w, u0.x, oo[tr][0][0]); oo[tr][0][1] = fmaf(w, u0.y, oo[tr][0][1]);
        oo[tr][1][0] = fmaf(w, u1.x, oo[tr][1][0]); oo[tr][1][1] = fmaf(w, u1.y, oo[tr][1][1]);
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.pfree[s]);  // prep slot of this stage consumed
#pragma unroll
    for (int tr = 0; tr < 2; ++tr) {
      const int t = g + 8 * tr;
      if (t >= N) continue;
      long long orow = tok0 + t;
      if (p.packed) orow = p.out_rows[tok0 + t];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int vg = vcol0 + nt * 8 + 2 * c;
        st_f2_ef(p.vp_buf + ((wrowP * N + t) * HV + hv) * VD + vg, vp[tr][nt][0], vp[tr][nt][1], pol_evict_first());
        if (orow >= 0) {
          const uint32_t value = pack_bf16(oo[tr][nt][0], oo[tr][nt][1]);
          *reinterpret_cast<uint32_t*>(p.o + (orow * HV + hv) * VD + vg) = value;
          // The dense reference gathers row zero for trailing p2d == -1.
          if (p.valid_rows != nullptr && tok0 + t == 0) {
            for (int row = *p.valid_rows; row < p.output_rows; ++row)
              *reinterpret_cast<uint32_t*>(p.o + ((long long)row * HV + hv) * VD + vg) = value;
          }
        }
      }
    }
  };
  for (int i = 0; i < n_my; ++i) {
    const int it = blockIdx.x + i * gridDim.x, s = i & 1;
    const int n = it / HV, hv = it % HV;
    const long long tok0 = (long long)n * N;
    Stage& st = sm.st[s];
    float vin[2][2][2];
#pragma unroll
    for (int tr = 0; tr < 2; ++tr)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int t = g + 8 * tr;
        float2 f = make_float2(0.f, 0.f);
        if (t < N)
          f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
              p.v + (tok0 + t) * p.sv + (long long)hv * VD + vcol0 + nt * 8 + 2 * c));
        vin[tr][nt][0] = f.x; vin[tr][nt][1] = f.y;
      }
    mb_wait(&sm.full[s], (i >> 1) & 1);
    const int idx = st.meta.idx, leaf = st.meta.leaf, np_ = st.meta.np;
    const long long wrow = st.meta.wrow;
    const int r0 = warp * 16 + g;
    float h[8][2][4];
    if (idx >= 0) {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float4 t4 = *reinterpret_cast<const float4*>(st.h + (r0 + 8 * r) * HLD + ks * 16 + 4 * c);
          h[ks][r][0] = t4.x; h[ks][r][1] = t4.y; h[ks][r][2] = t4.z; h[ks][r][3] = t4.w;
        }
    } else {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int e = 0; e < 4; ++e) h[ks][r][e] = 0.f;
    }
    if (leaf >= 0) {
      const float eg = expf(st.meta.gl);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int e = 0; e < 4; ++e) h[ks][r][e] *= eg;
#pragma unroll 2
      for (int j = 0; j < np_; ++j) {
        const float wj = st.meta.gsc[j];
        const float a0 = wj * st.vpc[j * VD + r0], a1 = wj * st.vpc[j * VD + r0 + 8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const float4 kv = *reinterpret_cast<const float4*>(st.knc + j * KD + ks * 16 + 4 * c);
          h[ks][0][0] = fmaf(a0, kv.x, h[ks][0][0]); h[ks][0][1] = fmaf(a0, kv.y, h[ks][0][1]);
          h[ks][0][2] = fmaf(a0, kv.z, h[ks][0][2]); h[ks][0][3] = fmaf(a0, kv.w, h[ks][0][3]);
          h[ks][1][0] = fmaf(a1, kv.x, h[ks][1][0]); h[ks][1][1] = fmaf(a1, kv.y, h[ks][1][1]);
          h[ks][1][2] = fmaf(a1, kv.z, h[ks][1][2]); h[ks][1][3] = fmaf(a1, kv.w, h[ks][1][3]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          *reinterpret_cast<float4*>(st.h + (r0 + 8 * r) * HLD + ks * 16 + 4 * c) =
              make_float4(h[ks][r][0], h[ks][r][1], h[ks][r][2], h[ks][r][3]);
      fence_async_smem();
      bar_sync(1, CW * 32);
      if (warp == 0 && lane == 0)
        bulk_s2g_ef(p.state + (long long)idx * p.s_slot + (long long)hv * VD * KD, st.h, 128 * KD * 4);
    }
    float accA[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}, accQ[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint2 k0 = *reinterpret_cast<const uint2*>(st.ks + g * QLD + ks * 16 + 4 * c);
      const uint2 k1 = *reinterpret_cast<const uint2*>(st.ks + (g + 8) * QLD + ks * 16 + 4 * c);
      const uint2 q0 = *reinterpret_cast<const uint2*>(st.qs + g * QLD + ks * 16 + 4 * c);
      const uint2 q1 = *reinterpret_cast<const uint2*>(st.qs + (g + 8) * QLD + ks * 16 + 4 * c);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float x0 = h[ks][nt][0], x1 = h[ks][nt][1], x2 = h[ks][nt][2], x3 = h[ks][nt][3];
        const __nv_bfloat162 H0 = __floats2bfloat162_rn(x0, x1), H1 = __floats2bfloat162_rn(x2, x3);
        const float2 h0f = __bfloat1622float2(H0), h1f = __bfloat1622float2(H1);
        const float r0 = x0 - h0f.x, r1 = x1 - h0f.y, r2 = x2 - h1f.x, r3 = x3 - h1f.y;
        const __nv_bfloat162 M0 = __floats2bfloat162_rn(r0, r1), M1 = __floats2bfloat162_rn(r2, r3);
        const float2 m0f = __bfloat1622float2(M0), m1f = __bfloat1622float2(M1);
        const __nv_bfloat162 L0 = __floats2bfloat162_rn(r0 - m0f.x, r1 - m0f.y), L1 = __floats2bfloat162_rn(r2 - m1f.x, r3 - m1f.y);
        const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&H0), bh1 = *reinterpret_cast<const uint32_t*>(&H1);
        const uint32_t bm0 = *reinterpret_cast<const uint32_t*>(&M0), bm1 = *reinterpret_cast<const uint32_t*>(&M1);
        const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&L0), bl1 = *reinterpret_cast<const uint32_t*>(&L1);
        mma16816(accA[nt], k0.x, k1.x, k0.y, k1.y, bh0, bh1);
        mma16816(accA[nt], k0.x, k1.x, k0.y, k1.y, bm0, bm1);
        mma16816(accA[nt], k0.x, k1.x, k0.y, k1.y, bl0, bl1);
        mma16816(accQ[nt], q0.x, q1.x, q0.y, q1.y, bh0, bh1);
        mma16816(accQ[nt], q0.x, q1.x, q0.y, q1.y, bm0, bm1);
        mma16816(accQ[nt], q0.x, q1.x, q0.y, q1.y, bl0, bl1);
      }
    }
    __syncwarp();
    if (warp == 0 && lane == 0 && leaf >= 0) bulk_wait_read();  // the bulk store has read the stage tile
    if (lane == 0) mb_arrive(&sm.empty[s]);  // stage rows consumed (state, q / k, commit inputs)
    if (i > 0) epilogue(i - 1);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) { accAP[nt][e] = accA[nt][e]; accQP[nt][e] = accQ[nt][e]; }
#pragma unroll
    for (int tr = 0; tr < 2; ++tr)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) { vinP[tr][nt][0] = vin[tr][nt][0]; vinP[tr][nt][1] = vin[tr][nt][1]; }
    wrowP = wrow;
  }
  if (n_my > 0) epilogue(n_my - 1);
  if (warp == 0 && lane == 0) bulk_wait_all();
}

}  // namespace pear_gdnb

void pear_gdnb_verify(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor b,
               torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor anc, torch::Tensor state, torch::Tensor cidx,
               torch::Tensor leaf, torch::Tensor mask, torch::Tensor parity, torch::Tensor kn_buf, torch::Tensor vp_buf,
               torch::Tensor gam_buf, torch::Tensor o, torch::Tensor out_rows, int64_t packed, torch::Tensor in_rows,
               int64_t packed_in, torch::Tensor packed_ends, int64_t N, int64_t grid, double scale, double sp_beta, double sp_thresh) {
  pear_gdnb::Params p;
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.k = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  p.v = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  p.sq = q.stride(0); p.sk = k.stride(0); p.sv = v.stride(0);
  p.a = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
  p.b = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  p.sa = a.stride(0); p.sb = b.stride(0);
  p.A_log = A_log.data_ptr(); p.dt_bias = dt_bias.data_ptr();
  p.alog_bf16 = A_log.scalar_type() == at::kBFloat16; p.dtb_bf16 = dt_bias.scalar_type() == at::kBFloat16;
  p.anc = anc.data_ptr<int>();
  p.state = state.data_ptr<float>(); p.s_slot = state.stride(0);
  p.cidx = cidx.data_ptr<int>();
  p.leaf = leaf.data_ptr<int>(); p.mask = mask.data_ptr<int>(); p.parity = parity.data_ptr<int>();
  p.n_slots = (int)state.size(0);
  p.kn_buf = kn_buf.data_ptr<float>(); p.vp_buf = vp_buf.data_ptr<float>(); p.gam_buf = gam_buf.data_ptr<float>();
  p.o = reinterpret_cast<__nv_bfloat16*>(o.data_ptr());
  p.out_rows = reinterpret_cast<const long long*>(out_rows.data_ptr()); p.packed = (int)packed;
  p.in_rows = reinterpret_cast<const long long*>(in_rows.data_ptr()); p.packed_in = (int)packed_in;
  p.scale = (float)scale; p.sp_beta = (float)sp_beta; p.sp_thresh = (float)sp_thresh;
  p.N = (int)N; p.H = (int)k.size(1); p.HV = (int)v.size(1);
  const int bs = (int)cidx.size(0);
  p.n_items = bs * p.HV;
  p.valid_rows = packed_in ? packed_ends.data_ptr<int>() + bs : nullptr;
  p.output_rows = (int)o.size(0);
  if (bs == 0) return;
  const size_t smem = sizeof(pear_gdnb::Smem);
  static bool attr[64] = {false};
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 64 || !attr[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pear_gdnb::gdnb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (dev < 64) attr[dev] = true;
  }
  const int g = (int)std::min<int64_t>(std::max<int64_t>(grid, (p.n_items + 31) / 32), p.n_items);  // <= 32 items per CTA
  pear_gdnb::gdnb_kernel<<<g, pear_gdnb::NT, smem, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t pear_gdnb_init() {
  const size_t smem = sizeof(pear_gdnb::Smem);
  C10_CUDA_CHECK(cudaFuncSetAttribute(pear_gdnb::gdnb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  return (int64_t)smem;
}
"""

CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
MAX_NODES = 16
_MOD = None
_NSM = {}
_DUMMY = {}


def supported(n_nodes: int, H: int, HV: int, K: int, V: int, device=None) -> bool:
    """Kernel B runs on sm_90 with K == V == 128, 1 <= N <= 16 nodes and HV a multiple of H."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return K == 128 and V == 128 and 1 <= int(n_nodes) <= MAX_NODES and H > 0 and HV % H == 0


def _ext():
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline

        base = os.environ.get("SGLANG_CACHE_DIR") or os.path.join("~", ".cache", "sglang")
        key = hashlib.sha1("\0".join([_CPP, _CUDA, *CFLAGS]).encode()).hexdigest()[:16]
        build_dir = os.path.join(os.path.expanduser(base), "pear_tree_gdn_b", key)
        os.makedirs(build_dir, exist_ok=True)
        _MOD = load_inline(
            name=f"pear_tree_gdn_b_{key}", cpp_sources=_CPP, cuda_sources=_CUDA,
            functions=["pear_gdnb_verify", "pear_gdnb_init"], extra_cuda_cflags=CFLAGS, build_directory=build_dir,
            verbose=bool(os.environ.get("PEAR_TREE_GDN_B_VERBOSE")),
        )
    return _MOD


def ensure_built() -> int:
    """Builds or loads the extension (cached under SGLANG_CACHE_DIR, default ~/.cache/sglang) and sets the kernel's
    shared-memory limit on the current device. Call before CUDA graph capture. Returns the shared memory per CTA."""
    return int(_ext().pear_gdnb_init())


def _num_sms(device) -> int:
    dev = torch.device(device)
    n = _NSM.get(dev)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _NSM[dev] = n
    return n


def _dummy64(device) -> torch.Tensor:
    dev = torch.device(device)
    t = _DUMMY.get(dev)
    if t is None:
        t = torch.zeros(1, dtype=torch.int64, device=dev)
        _DUMMY[dev] = t
    return t


def _np2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


# ----------------------------------------------------------------------------------------------------------------
# ancestor bits
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _anc_bits_kernel(
    nt_ptr,  # [bs, N] first child
    ns_ptr,  # [bs, N] next sibling
    par_ptr,  # [bs, N] parents (PARENTS_GIVEN; root entry ignored)
    out_ptr,  # [bs, N] int32 ancestor-or-self bits (out)
    snt,
    sns,
    spr,
    sout,
    N: tl.constexpr,
    NP: tl.constexpr,
    PARENTS_GIVEN: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    tt = tl.arange(0, NP)
    vt = tt < N
    if PARENTS_GIVEN:
        par = tl.load(par_ptr + b * spr + tt, mask=vt, other=0).to(tl.int32)
    else:  # the stock tree conv's walk: child nt[i] gets parent i, sibling ns[i] gets the parent of i
        nt = tl.load(nt_ptr + b * snt + tt, mask=vt, other=-1).to(tl.int32)
        ns = tl.load(ns_ptr + b * sns + tt, mask=vt, other=-1).to(tl.int32)
        par = tl.zeros([NP], dtype=tl.int32)
        for i in tl.static_range(N):
            nti = tl.sum(tl.where(tt == i, nt, 0), 0)
            par = tl.where((tt == nti) & (nti != -1), i, par)
            nsi = tl.sum(tl.where(tt == i, ns, 0), 0)
            pi = tl.sum(tl.where(tt == i, par, 0), 0)
            par = tl.where((tt == nsi) & (nsi != -1), pi, par)
    # bits[t] = (1 << t) | bits[parent(t)] in node order (parents precede children)
    bits = tl.where(tt == 0, 1, 0).to(tl.int32)
    for t in tl.static_range(1, N):
        pt = tl.sum(tl.where(tt == t, par, 0), 0)
        bpt = tl.sum(tl.where(tt == pt, bits, 0), 0)
        bits = tl.where(tt == t, bpt | (1 << t), bits)
    tl.store(out_ptr + b * sout + tt, bits, mask=vt)


def ancestor_bits(
    *,
    n_nodes: int,
    parents: Optional[torch.Tensor] = None,
    next_token: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ancestor-or-self bits [bs, N] int32 (bit s of node t: s is t or an ancestor of t) from the parents [bs, N]
    (any integer dtype, root entry ignored) or, without them, from the first-child / next-sibling links. ``out``
    (contiguous int32, >= bs * N elements) receives them; otherwise a new tensor is returned."""
    N = int(n_nodes)
    assert 1 <= N <= 31
    src = parents if parents is not None else next_token
    assert src is not None, "parents or next_token / next_sibling"
    bs = src.shape[0]
    if out is None:
        out = torch.empty((bs, N), dtype=torch.int32, device=src.device)
    else:
        assert out.dtype == torch.int32 and out.is_contiguous() and out.numel() >= bs * N
        out = out.view(-1)[: bs * N].view(bs, N)
    if bs == 0:
        return out
    if parents is not None:
        nt = ns = par = parents
    else:
        assert next_sibling is not None
        nt, ns, par = next_token, next_sibling, next_token
    _anc_bits_kernel[(bs,)](
        nt, ns, par, out, nt.stride(0), ns.stride(0), par.stride(0), out.stride(0),
        N=N, NP=_np2(N), PARENTS_GIVEN=parents is not None, num_warps=1,
    )
    return out


# ----------------------------------------------------------------------------------------------------------------
# pending-commit state
# ----------------------------------------------------------------------------------------------------------------
class PendingCommits:
    """Per-slot pending commits of kernel B, allocated once before CUDA graph capture.

    temporal [L, slots, HV, V, K] fp32 is the pool's state (any layer / slot strides): ``copy_slots`` and
    ``load_cpu_slots`` apply pending commits to it. Implements the pool's slot-state protocol (``SlotIndexedState``:
    register it with ``MambaPool.register_slot_state``):
      reset_slots     drops the pending commits (the pool zeroes these slots);
      copy_slots      runs after the pool copied temporal src -> dst: dst gets src's pending commit, then both slots
                      are flushed, so both hold the full state and nothing is pending;
      get_cpu_slots   the flags and the pending rows of every layer (the pool's host copy of temporal does not
                      include the pending commit);
      load_cpu_slots  runs after the pool restored temporal: restores the flags and rows and flushes the slots;
      iter_transfer_state_entries  yields nothing (flush a slot before transferring its state).
    """

    def __init__(
        self,
        *,
        num_slots: int,
        num_layers: int,
        n_nodes: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        device="cuda",
        temporal: torch.Tensor,
    ):
        S, L, N = int(num_slots), int(num_layers), int(n_nodes)
        H, HV, K, V = int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
        assert 1 <= N <= MAX_NODES and HV % H == 0
        assert tuple(temporal.shape) == (L, S, HV, V, K) and temporal.dtype == torch.float32, temporal.shape
        assert temporal.stride(4) == 1 and temporal.stride(3) == K and temporal.stride(2) == K * V
        self.num_slots, self.num_layers, self.n_nodes = S, L, N
        self.H, self.HV, self.K, self.V = H, HV, K, V
        self.temporal = temporal
        self.leaf = torch.full((S + 1,), -1, dtype=torch.int32, device=device)
        self.mask = torch.zeros((S + 1,), dtype=torch.int32, device=device)
        self.parity = torch.zeros((S + 1,), dtype=torch.int32, device=device)
        rows = 2 * S + 1
        self.kn = torch.zeros((L, rows, N, H, K), dtype=torch.float32, device=device)
        self.vp = torch.zeros((L, rows, N, HV, V), dtype=torch.float32, device=device)
        self.gam = torch.zeros((L, rows, N, HV), dtype=torch.float32, device=device)

    def layer_buffers(self, layer_idx: int):
        return self.kn[layer_idx], self.vp[layer_idx], self.gam[layer_idx]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.leaf, self.mask, self.parity, self.kn, self.vp,
                                                           self.gam))

    def _idx(self, indices: torch.Tensor) -> torch.Tensor:
        return indices.to(device=self.leaf.device, dtype=torch.int64, non_blocking=True).view(-1)

    def _pending_rows(self, idx: torch.Tensor) -> torch.Tensor:
        return self.parity[idx].to(torch.int64) * self.num_slots + idx

    def reset_slots(self, indices: torch.Tensor) -> None:
        if indices.numel() > 0:
            reset(self, slots=indices)

    def imported_materialized_state(self, physical_rows) -> None:
        # The remote prefill wrote complete states. The rows of the previous
        # local decode request have no contribution to these new states.
        self.reset_slots(torch.as_tensor(physical_rows, dtype=torch.int64, device=self.leaf.device))

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        src, dst = self._idx(src_index), self._idx(dst_index)
        if src.numel() == 0:
            return
        rs = self._pending_rows(src)
        rd = self.parity[src].to(torch.int64) * self.num_slots + dst
        self.leaf[dst] = self.leaf[src]
        self.mask[dst] = self.mask[src]
        self.parity[dst] = self.parity[src]
        self.kn[:, rd] = self.kn[:, rs]
        self.vp[:, rd] = self.vp[:, rs]
        self.gam[:, rd] = self.gam[:, rs]
        flush(self, slots=torch.cat([dst, src]))

    def get_cpu_slots(self, indices: torch.Tensor):
        idx = self._idx(indices)
        rows = self._pending_rows(idx)
        cpu = lambda t: t.to("cpu", non_blocking=True)  # noqa: E731
        return {
            "leaf": cpu(self.leaf[idx]),
            "mask": cpu(self.mask[idx]),
            "parity": cpu(self.parity[idx]),
            "kn": cpu(self.kn[:, rows]),
            "vp": cpu(self.vp[:, rows]),
            "gam": cpu(self.gam[:, rows]),
        }

    def load_cpu_slots(self, data, indices: torch.Tensor) -> None:
        if data is None:
            return
        idx = self._idx(indices)
        if idx.numel() == 0:
            return
        dev = self.leaf.device
        parity = data["parity"].to(dev, non_blocking=True)
        self.leaf[idx] = data["leaf"].to(dev, non_blocking=True)
        self.mask[idx] = data["mask"].to(dev, non_blocking=True)
        self.parity[idx] = parity
        rows = parity.to(torch.int64) * self.num_slots + idx
        self.kn[:, rows] = data["kn"].to(dev, non_blocking=True)
        self.vp[:, rows] = data["vp"].to(dev, non_blocking=True)
        self.gam[:, rows] = data["gam"].to(dev, non_blocking=True)
        flush(self, slots=idx)

    def iter_transfer_state_entries(self):
        return iter(())


# ----------------------------------------------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------------------------------------------
def gdn_tree_verify_b(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    anc: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    pending: PendingCommits,
    layer_idx: int,
    out_rows: Optional[torch.Tensor] = None,
    out_tokens: int = 0,
    in_rows: Optional[torch.Tensor] = None,
    packed_ends: Optional[torch.Tensor] = None,
    grid: int = 0,
    scale: Optional[float] = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> torch.Tensor:
    """Kernel B verify of one GDN layer; returns o [T, HV, V] bf16 (or [out_tokens, HV, V] with ``out_rows``).

    q, k [T, H, K] / v [T, HV, V] bf16: token-strided views of the post-conv q | k | v rows (last two dims dense,
    row stride a multiple of 8 elements for q / k, 16-byte aligned q / k); a, b [T, HV] bf16 (unit head stride);
    anc [>= bs * N] int32 contiguous ancestor-or-self bits (``ancestor_bits``); ssm_states [slots, HV, V, K] fp32 of
    this layer (``pending.temporal[layer_idx]``): each verified slot's pending commit is applied and written back;
    cache_indices [bs] (-1 = padding: computed from a zero state, its commit inputs go to the sink row);
    out_rows [T] int64 (-1 = not stored) packs the output rows; in_rows [T] int64 reads a / b from packed rows (row
    in_rows[t] for dense row t; -1 = zero gate inputs; q / k / v stay dense); grid = persistent CTAs (0 = one per
    SM)."""
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    N = pending.n_nodes
    S = ssm_states.shape[0]
    bs = cache_indices.shape[0]
    assert K == 128 and V == 128 and T == bs * N and HV % H == 0, (q.shape, v.shape, N, bs)
    assert (H, HV, S) == (pending.H, pending.HV, pending.num_slots), (H, HV, S)
    assert q.dtype == k.dtype == v.dtype == a.dtype == b.dtype == torch.bfloat16
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1 and q.stride(1) == K and k.stride(1) == K
    assert v.stride(1) == V and a.dim() == 2 and b.dim() == 2 and a.stride(1) == 1 and b.stride(1) == 1
    assert q.stride(0) % 8 == 0 and k.stride(0) % 8 == 0 and v.stride(0) % 2 == 0
    assert q.data_ptr() % 16 == 0 and k.data_ptr() % 16 == 0 and v.data_ptr() % 4 == 0
    assert ssm_states.dtype == torch.float32 and ssm_states.stride(3) == 1 and ssm_states.stride(2) == K
    assert ssm_states.stride(1) == K * V and ssm_states.stride(0) % 4 == 0 and ssm_states.data_ptr() % 16 == 0
    assert anc.dtype == torch.int32 and anc.is_contiguous() and anc.numel() >= bs * N
    if cache_indices.dtype != torch.int32 or not cache_indices.is_contiguous():
        cache_indices = cache_indices.to(torch.int32).contiguous()
    packed = out_rows is not None
    o = torch.empty((int(out_tokens) if packed else T, HV, V), dtype=torch.bfloat16, device=q.device)
    if packed:
        assert out_rows.dtype == torch.int64 and out_rows.is_contiguous() and out_rows.numel() >= T
    else:
        out_rows = _dummy64(q.device)
    packed_in = in_rows is not None
    if packed_in:
        assert in_rows.dtype == torch.int64 and in_rows.is_contiguous() and in_rows.numel() >= T
        assert packed and packed_ends is not None and packed_ends.dtype == torch.int32
        assert packed_ends.is_contiguous() and packed_ends.numel() == bs + 1
    else:
        in_rows = packed_ends = _dummy64(q.device)
    if bs == 0:
        return o
    kn, vp, gam = pending.layer_buffers(layer_idx)
    _ext().pear_gdnb_verify(
        q, k, v, a, b, A_log, dt_bias, anc, ssm_states, cache_indices, pending.leaf, pending.mask, pending.parity,
        kn, vp, gam, o, out_rows, int(packed), in_rows, int(packed_in), packed_ends, int(N), int(grid or _num_sms(q.device)),
        float(K ** -0.5 if scale is None else scale), float(softplus_beta), float(softplus_threshold),
    )
    return o


# ----------------------------------------------------------------------------------------------------------------
# commits
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _mark_kernel(slot_ptr, path_ptr, alen_ptr, leaf_ptr, mask_ptr, par_ptr, bs, spb,
                 N: tl.constexpr, NP: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < bs
    slot = tl.load(slot_ptr + offs, mask=m, other=-1).to(tl.int64)
    ok = m & (slot >= 0)
    alen = tl.load(alen_ptr + offs, mask=m, other=0).to(tl.int32)
    dd = tl.arange(0, NP)
    on = ok[:, None] & (dd[None, :] <= alen[:, None]) & (dd[None, :] < N)
    node = tl.load(path_ptr + offs[:, None] * spb + dd[None, :], mask=on, other=0).to(tl.int32)
    bits = tl.sum(tl.where(on, (tl.zeros_like(node) + 1) << node, 0), 1)
    leaf = tl.sum(tl.where(on & (dd[None, :] == alen[:, None]), node, 0), 1)
    par = tl.load(par_ptr + slot, mask=ok, other=0)
    tl.store(leaf_ptr + slot, leaf, mask=ok)
    tl.store(mask_ptr + slot, bits, mask=ok)
    tl.store(par_ptr + slot, 1 - par, mask=ok)


def mark(pending: PendingCommits, *, slots: torch.Tensor, path: torch.Tensor, accept_len: torch.Tensor) -> None:
    """After the accept: record path[b, 0..accept_len[b]] (node per depth) as the pending commit of slots[b] and flip
    its parity (slots[b] < 0 is skipped). Every slot verified in the step must be marked or reset."""
    bs = slots.shape[0]
    if bs == 0:
        return
    N = path.shape[1]
    assert N <= 31 and path.stride(1) == 1
    _mark_kernel[(1,)](slots, path, accept_len, pending.leaf, pending.mask, pending.parity, bs, path.stride(0),
                       N=N, NP=_np2(N), BLOCK=_np2(max(bs, 16)))


def reset(pending: PendingCommits, slots: torch.Tensor) -> None:
    """Drop the pending commits of ``slots`` (-1 = skip): their state is temporal as it stands."""
    idx = slots.to(device=pending.leaf.device, dtype=torch.int64, non_blocking=True).view(-1)
    if idx.numel() == 0:
        return
    pending.leaf.index_fill_(0, torch.where(idx >= 0, idx, pending.num_slots), -1)


@triton.jit
def _apply_kernel(
    temporal,  # [L, slots, HV, V, K] fp32
    stl,
    sts,
    src_ptr,  # [n] slot read
    dst_ptr,  # [n] slot written (FROM_PATH)
    depth_ptr,  # [n] depth (FROM_PATH)
    path_ptr,  # [n, N] node per depth (FROM_PATH)
    spb,
    leaf_ptr,
    mask_ptr,
    par_ptr,
    kn_buf,  # [L, 2S+1, N, H, K]
    vp_buf,  # [L, 2S+1, N, HV, V]
    gam_buf,  # [L, 2S+1, N, HV]
    skl,
    svl,
    sgl,
    S,
    N: tl.constexpr,
    NP: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    FROM_PATH: tl.constexpr,
    MARKED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # h_dst = e^{gam_l} h_src + Kn^T (w o vp), w_s = e^{gam_l - gam_s} on the path (the verify's closed form)
    i_v, i, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lay = (i_lh // HV).to(tl.int64)
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)
    src = tl.load(src_ptr + i).to(tl.int64)
    tt = tl.arange(0, NP)
    if FROM_PATH:  # prefix commit: this step's path[0..d] from this step's inputs
        dst = tl.load(dst_ptr + i).to(tl.int64)
        d = tl.load(depth_ptr + i).to(tl.int32)
        if (src < 0) | (dst < 0) | (d < 0):
            return
        par = tl.load(par_ptr + src).to(tl.int64)
        if MARKED:
            row = par * S + src
        else:
            row = (1 - par) * S + src
        on_d = (tt <= d) & (tt < N)
        nodes = tl.load(path_ptr + i * spb + tt, mask=on_d, other=0).to(tl.int32)
        onb = tl.sum(tl.where(on_d, (tl.zeros_like(nodes) + 1) << nodes, 0), 0)
        leaf = tl.sum(tl.where(tt == d, nodes, 0), 0)
    else:  # flush: the pending commit of src, in place; a slot listed twice is applied once
        if src < 0:
            return
        dd = tl.arange(0, BLOCK_D)
        prev = tl.load(src_ptr + dd, mask=dd < i, other=-1).to(tl.int64)
        if tl.sum((prev == src).to(tl.int32), 0) > 0:
            return
        leaf = tl.load(leaf_ptr + src).to(tl.int32)
        if leaf < 0:
            return
        dst = src
        onb = tl.load(mask_ptr + src).to(tl.int32)
        row = tl.load(par_ptr + src).to(tl.int64) * S + src
    onp = (((onb >> tt) & 1) != 0) & (tt < N)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    rb = row * N + tt
    c_kn = tl.load(kn_buf + lay * skl + (rb[:, None] * H + i_h) * K + o_k[None, :], mask=onp[:, None], other=0.0)
    c_vp = tl.load(vp_buf + lay * svl + (rb[:, None] * HV + i_hv) * V + o_v[None, :], mask=onp[:, None], other=0.0)
    c_gam = tl.load(gam_buf + lay * sgl + rb * HV + i_hv, mask=onp, other=0.0)
    g_l = tl.load(gam_buf + lay * sgl + (row * N + leaf) * HV + i_hv)
    w = tl.where(onp, tl.exp(g_l - c_gam), 0.0)
    tile = i_hv * K * V + o_v[None, :] * K + o_k[:, None]
    b_h = tl.load(temporal + lay * stl + src * sts + tile)
    b_h = b_h * tl.exp(g_l) + tl.dot(tl.trans(c_kn), w[:, None] * c_vp, input_precision="ieee")
    tl.store(temporal + lay * stl + dst * sts + tile, b_h)


def _apply(pending, temporal, src, *, dst=None, depth=None, path=None, marked=False, bv=32):
    L, S, HV, V, K = temporal.shape
    assert S == pending.num_slots and L == pending.num_layers
    assert temporal.stride(4) == 1 and temporal.stride(3) == K and temporal.stride(2) == K * V
    n = src.shape[0]
    from_path = dst is not None
    N = pending.n_nodes
    BV = min(_np2(V), bv)
    _apply_kernel[(triton.cdiv(V, BV), n, L * HV)](
        temporal, temporal.stride(0), temporal.stride(1), src, dst if from_path else src,
        depth if from_path else src, path if from_path else src, path.stride(0) if from_path else 0,
        pending.leaf, pending.mask, pending.parity, pending.kn, pending.vp, pending.gam,
        pending.kn.stride(0), pending.vp.stride(0), pending.gam.stride(0), S,
        N=N, NP=max(16, _np2(N)), H=pending.H, HV=HV, K=K, V=V, BV=BV, FROM_PATH=from_path, MARKED=marked,
        BLOCK_D=_np2(max(n, 1)), num_warps=4,
    )


def flush(pending: PendingCommits, *, slots: torch.Tensor, temporal: Optional[torch.Tensor] = None) -> None:
    """Apply the pending commits of ``slots`` (-1 = skip; repeats are applied once) to temporal in place, all layers,
    and clear them. temporal defaults to ``pending.temporal``."""
    temporal = pending.temporal if temporal is None else temporal
    idx = slots.to(device=pending.leaf.device, dtype=torch.int64, non_blocking=True).view(-1)
    if idx.numel() == 0:
        return
    _apply(pending, temporal, idx)
    pending.leaf.index_fill_(0, torch.where(idx >= 0, idx, pending.num_slots), -1)


def prefix_commit(
    pending: PendingCommits,
    *,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    path: torch.Tensor,
    depth: torch.Tensor,
    temporal: Optional[torch.Tensor] = None,
    marked: bool = False,
) -> None:
    """State at a cache boundary inside this step's accepted path: temporal[:, dst_slots[b]] = temporal[:,
    src_slots[b]] (which this step's verify brought up to the previous commit) followed by path[b, 0..depth[b]] of
    this step's tree, all layers; dst_slots[b] gets no pending commit. Call after the verify and before ``mark``
    (``marked=True``: after it). src, dst or depth < 0 skips the request; dst must differ from every src."""
    temporal = pending.temporal if temporal is None else temporal
    if path.shape[0] == 0:
        return
    assert path.stride(1) == 1
    _apply(pending, temporal, src_slots, dst=dst_slots, depth=depth, path=path, marked=marked)
    dst = dst_slots.to(torch.int64)
    ok = (src_slots >= 0) & (dst >= 0) & (depth >= 0)
    pending.leaf.index_fill_(0, torch.where(ok, dst, pending.num_slots), -1)
