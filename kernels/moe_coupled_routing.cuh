// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// moe_coupled_routing.cuh
// Model-agnostic, CUDA-Graph-safe sm_121a / sm_90a / sm_89 coupled MoE routing
// header supporting both DeepSeek-V4.1-Flash (<384, 6>) and GLM-5.3-Flash (<288, 8>):
//
//   1. Two-Pass Free-Ride Coalesced Top-K (template <int NUM_EXPERTS, int TOP_K>):
//      - Pass 1 constructs a NUM_EXPERTS-wide mandatory bitmap s_mand[NUM_EXPERTS]
//        across all alive rows R <= 32 using per-stream Anchor masks (d_anchor_mask).
//        Supports a margin guard (margin_guard): if a row's top-k weight spread is
//        tight or its retained weight mass inside s_mand would fall below margin_guard,
//        optional slots are preserved to prevent logit drift.
//      - Pass 2 keeps every weak tail slot whose expert collides with s_mand[eid] == 1
//        at ZERO extra DRAM cost ("Free-Ride") with unscaled weight (a = 1.0), and
//        drops unshared weak tails via native (pick = -1, wts = 0.0f) so grouped
//        EXL3 kernels skip both Hadamard rotation and GEMM compute.
//   2. Zero-Sync Mid-Stack Speculative Survival Probe (IG-DREM):
//      - Lightweight diagonal/linear survival probe over hidden-state norms,
//        router entropy, and draft-position features writing a device-side
//        alive bitmask (d_alive_mask) consumed directly by downstream MoE layers
//        with zero cudaStreamSynchronize and zero CUDA Graph breaks.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace spark_moe {

template <int NUM_EXPERTS, int TOP_K>
__device__ __forceinline__ void coupled_free_ride_body(
    int32_t* __restrict__ pick,                   // [R, slots] routed expert IDs (0..NUM_EXPERTS-1 -> -1)
    float* __restrict__ wts,                      // [R, slots] router weights (unscaled a = 1.0 on kept)
    const uint32_t* __restrict__ d_alive_mask,    // nullable; [1] mid-stack survival bitmask
    uint64_t anchor_mask,                         // bitmask of Step-0 Anchor rows across active streams
    int R, int slots,
    int do_igdrem,                                // 1 on layers >= cut_layer when survival mask active
    int coalesce_mode,                            // 0=off, 1=Free-Ride Coal (active on R > 1, R <= 32)
    float tau_r0,                                 // normalized weight floor for Anchor rows
    float tau_spec,                               // normalized weight floor for Speculative rows
    int anchor_min,                               // mandatory top-m for Anchor rows (e.g. 6 or 5 for K=8; 4 or 3 for K=6)
    int spec_min,                                 // mandatory top-m for Speculative rows
    float margin_guard,                           // min retained weight mass fraction per row (e.g. 0.85f; 0=off)
    unsigned long long* __restrict__ d_stats      // nullable; [3]: [0]=calls, [1]=orig_unique, [2]=kept_unique
) {
    static_assert(NUM_EXPERTS > 0 && NUM_EXPERTS <= 512, "NUM_EXPERTS must be in (0, 512]");
    static_assert(TOP_K > 0 && TOP_K <= 16, "TOP_K must be in (0, 16]");

    // Explicitly 16-byte aligned shared memory arrays (prevents sm_121a alignment faults).
    __shared__ __align__(16) uint32_t s_mand[NUM_EXPERTS];
    __shared__ __align__(16) uint32_t s_orig[NUM_EXPERTS];
    __shared__ __align__(16) float s_row_sum[64];
    __shared__ __align__(16) float s_row_w[64][TOP_K];
    __shared__ __align__(16) int32_t s_row_e[64][TOP_K];
    __shared__ __align__(16) int32_t s_row_rank[64][TOP_K];
    __shared__ __align__(16) int32_t s_red_o[8];
    __shared__ __align__(16) int32_t s_red_k[8];
    __shared__ __align__(16) uint32_t s_mask;

    const int tid = threadIdx.x;
    const bool do_coal = (coalesce_mode > 0 && R >= 2 && R <= 32);

    if (tid == 0) {
        uint32_t m = 0xFFFFFFFFu;
        if (do_igdrem && d_alive_mask != nullptr) {
            // Preserve all Anchor rows (at least bit 0) even if probe fires.
            m = (*d_alive_mask) | static_cast<uint32_t>(anchor_mask & 0xFFFFFFFFULL) | 1u;
        }
        s_mask = m;
    }

    if (do_coal) {
        for (int e = tid; e < NUM_EXPERTS; e += 256) {
            s_mand[e] = 0u;
            s_orig[e] = 0u;
        }
        for (int r = tid; r < R && r < 64; r += 256) {
            float rsum = 0.0f;
#pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                const int pos = r * slots + k;
                const float wk = wts[pos];
                const int eid = pick[pos];
                s_row_w[r][k] = wk;
                s_row_e[r][k] = eid;
                if (wk > 0.0f) rsum += wk;
            }
            s_row_sum[r] = (rsum > 1e-8f) ? rsum : 1.0f;
#pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                const float wk = s_row_w[r][k];
                int rk = 0;
#pragma unroll
                for (int j = 0; j < TOP_K; ++j) {
                    const float wj = s_row_w[r][j];
                    if (wj > wk || (wj == wk && j < k)) ++rk;
                }
                s_row_rank[r][k] = rk;
            }
        }
    }
    __syncthreads();

    const uint32_t alive_mask = s_mask;
    const uint64_t amask = anchor_mask | 1ULL;
    const int total = R * TOP_K;

    // Pass 1: Zero-Sync IG-DREM dead-row masking (pick = -1, wts = 0.0f)
    // and mandatory expert bitmap construction s_mand[NUM_EXPERTS].
    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / TOP_K;
        const int k = idx - r * TOP_K;
        const int pos = r * slots + k;
        const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
        if (!alive) {
            pick[pos] = -1;
            wts[pos] = 0.0f;
        } else if (do_coal) {
            const int eid = s_row_e[r][k];
            if (eid >= 0 && eid < NUM_EXPERTS) {
                s_orig[eid] = 1u;
                const float w_norm = s_row_w[r][k] / s_row_sum[r];
                const int rk = s_row_rank[r][k];
                const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : (r == 0);
                const bool mand = is_anchor
                    ? (rk < anchor_min || w_norm >= tau_r0)
                    : (rk < spec_min || w_norm >= tau_spec);
                if (mand) {
                    s_mand[eid] = 1u;
                }
            }
        }
    }
    __syncthreads();

    // Pass 1.5 (Margin Guard): For each alive row, verify retained routing mass
    // inside s_mand meets margin_guard (e.g. 0.85). If a flat/high-entropy row
    // would drop below margin_guard, promote its next highest-ranked slot(s) into s_mand.
    if (do_coal && margin_guard > 0.0f) {
        for (int r = tid; r < R && r < 64; r += 256) {
            const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
            if (!alive) continue;
            float kept_mass = 0.0f;
            const float inv_sum = 1.0f / s_row_sum[r];
#pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                const int eid = s_row_e[r][k];
                if (eid >= 0 && eid < NUM_EXPERTS && s_mand[eid] != 0u) {
                    kept_mass += s_row_w[r][k] * inv_sum;
                }
            }
            if (kept_mass < margin_guard) {
                for (int want_rk = 0; want_rk < TOP_K && kept_mass < margin_guard; ++want_rk) {
#pragma unroll
                    for (int k = 0; k < TOP_K; ++k) {
                        if (s_row_rank[r][k] == want_rk) {
                            const int eid = s_row_e[r][k];
                            if (eid >= 0 && eid < NUM_EXPERTS && s_mand[eid] == 0u) {
                                s_mand[eid] = 1u;
                                kept_mass += s_row_w[r][k] * inv_sum;
                            }
                            break;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Pass 2: Free-Ride Coalescing (any slot colliding with s_mand[eid] == 1
    // survives with exact unscaled weight a = 1.0; unshared weak tails drop to
    // pick = -1, wts = 0.0f).
    if (do_coal) {
        for (int idx = tid; idx < total; idx += 256) {
            const int r = idx / TOP_K;
            const int k = idx - r * TOP_K;
            const int pos = r * slots + k;
            const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
            if (!alive) continue;
            const int eid = s_row_e[r][k];
            if (eid >= 0 && eid < NUM_EXPERTS && s_mand[eid] == 0u) {
                pick[pos] = -1;
                wts[pos] = 0.0f;
            }
        }
    }

    // Optional zero-sync atomic telemetry counter.
    if (do_coal && d_stats != nullptr) {
        int lo = 0, lk = 0;
        for (int e = tid; e < NUM_EXPERTS; e += 256) {
            lo += static_cast<int>(s_orig[e]);
            lk += static_cast<int>(s_mand[e]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            lo += __shfl_down_sync(0xFFFFFFFFu, lo, off);
            lk += __shfl_down_sync(0xFFFFFFFFu, lk, off);
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            s_red_o[wid] = lo;
            s_red_k[wid] = lk;
        }
        __syncthreads();
        if (wid == 0) {
            int vo = (lane < 8) ? s_red_o[lane] : 0;
            int vk = (lane < 8) ? s_red_k[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                vo += __shfl_down_sync(0xFFFFFFFFu, vo, off);
                vk += __shfl_down_sync(0xFFFFFFFFu, vk, off);
            }
            if (lane == 0) {
                atomicAdd(&d_stats[0], 1ULL);
                atomicAdd(&d_stats[1], static_cast<unsigned long long>(vo));
                atomicAdd(&d_stats[2], static_cast<unsigned long long>(vk));
            }
        }
    }
}

// Lightweight zero-sync linear/entropy survival probe at mid-stack layer (e.g. L15-L18).
// Computes per-row router entropy + L2 residual norm features against calibrated linear
// weights and writes a prefix-monotonic device alive_mask (anchor rows always alive).
template <int NUM_EXPERTS>
__device__ __forceinline__ void igdrem_router_survival_body(
    const float* __restrict__ router_logits,      // [R, NUM_EXPERTS] fp32 router logits at cut layer
    const __nv_bfloat16* __restrict__ h_normed,   // [R, D] bf16 hidden state at cut layer
    const float* __restrict__ probe_w,            // [8] calibrated linear weights: [bias, ent, max_p, gap, h_rms, pos_idx, rel_ent, rel_rms]
    uint64_t anchor_mask,                         // bitmask of Step-0 Anchor rows
    float tau,                                    // survival probability cutoff
    int R, int D, int h_stride,
    float* __restrict__ out_probs,                // nullable; [R]
    uint32_t* __restrict__ out_alive_mask         // [1] device alive bitmask
) {
    __shared__ __align__(16) float s_ent[32];
    __shared__ __align__(16) float s_maxp[32];
    __shared__ __align__(16) float s_gap[32];
    __shared__ __align__(16) float s_rms[32];

    const int tid = threadIdx.x;
    const int lim_r = (R < 32) ? R : 32;

    for (int r = tid; r < lim_r; r += 256) {
        const float* lg = router_logits + (size_t)r * NUM_EXPERTS;
        float top1 = -1e30f, top2 = -1e30f;
        float psum = 0.0f;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            const float p = 1.0f / (1.0f + expf(-lg[e]));
            psum += p;
            if (p > top1) { top2 = top1; top1 = p; }
            else if (p > top2) { top2 = p; }
        }
        const float inv_p = 1.0f / (psum + 1e-8f);
        float ent = 0.0f;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            const float p = (1.0f / (1.0f + expf(-lg[e]))) * inv_p;
            if (p > 1e-7f) ent -= p * logf(p);
        }
        s_ent[r] = ent;
        s_maxp[r] = top1 * inv_p;
        s_gap[r] = (top1 - top2) * inv_p;

        const __nv_bfloat16* hr = h_normed + (size_t)r * h_stride;
        float sq = 0.0f;
        for (int d = 0; d < D; d += 8) {
            const float v = __bfloat162float(hr[d]);
            sq = fmaf(v, v, sq);
        }
        s_rms[r] = sqrtf(sq / static_cast<float>(D / 8) + 1e-6f);
    }
    __syncthreads();

    if (tid == 0) {
        const uint64_t amask = anchor_mask | 1ULL;
        uint32_t mask = static_cast<uint32_t>(amask & 0xFFFFFFFFULL);
        int cur_anchor = 0;
        bool chain_alive = true;
        for (int r = 0; r < lim_r; ++r) {
            const bool is_anchor = (((amask >> r) & 1ULL) != 0ULL);
            if (is_anchor) {
                cur_anchor = r;
                chain_alive = true;
                mask |= (1u << r);
                if (out_probs != nullptr) out_probs[r] = 1.0f;
                continue;
            }
            const float pos_rel = static_cast<float>(r - cur_anchor);
            const float z = probe_w[0]
                + probe_w[1] * s_ent[r]
                + probe_w[2] * s_maxp[r]
                + probe_w[3] * s_gap[r]
                + probe_w[4] * s_rms[r]
                + probe_w[5] * pos_rel
                + probe_w[6] * (s_ent[r] - s_ent[cur_anchor])
                + probe_w[7] * (s_rms[r] - s_rms[cur_anchor]);
            const float prob = 1.0f / (1.0f + expf(-z));
            if (out_probs != nullptr) out_probs[r] = prob;
            if (chain_alive && prob >= tau) {
                mask |= (1u << r);
            } else {
                chain_alive = false;
            }
        }
        *out_alive_mask = mask;
    }
}

}  // namespace spark_moe

// Explicit C-linkage instantiations for GLM-5.3-Flash (<288, 8>) and DeepSeek-V4.1-Flash (<384, 6>)
extern "C" __global__ void __launch_bounds__(256) glm53_coupled_free_ride_kernel(
    int32_t* __restrict__ pick, float* __restrict__ wts,
    const uint32_t* __restrict__ d_alive_mask, uint64_t anchor_mask,
    int R, int slots, int do_igdrem, int coalesce_mode,
    float tau_r0, float tau_spec, int anchor_min, int spec_min, float margin_guard,
    unsigned long long* __restrict__ d_stats
) {
    spark_moe::coupled_free_ride_body<288, 8>(
        pick, wts, d_alive_mask, anchor_mask, R, slots,
        do_igdrem, coalesce_mode, tau_r0, tau_spec, anchor_min, spec_min, margin_guard, d_stats);
}

extern "C" __global__ void __launch_bounds__(256) dsv41_coupled_free_ride_kernel(
    int32_t* __restrict__ pick, float* __restrict__ wts,
    const uint32_t* __restrict__ d_alive_mask, uint64_t anchor_mask,
    int R, int slots, int do_igdrem, int coalesce_mode,
    float tau_r0, float tau_spec, int anchor_min, int spec_min, float margin_guard,
    unsigned long long* __restrict__ d_stats
) {
    spark_moe::coupled_free_ride_body<384, 6>(
        pick, wts, d_alive_mask, anchor_mask, R, slots,
        do_igdrem, coalesce_mode, tau_r0, tau_spec, anchor_min, spec_min, margin_guard, d_stats);
}

extern "C" __global__ void __launch_bounds__(256) glm53_igdrem_survival_kernel(
    const float* __restrict__ router_logits, const __nv_bfloat16* __restrict__ h_normed,
    const float* __restrict__ probe_w, uint64_t anchor_mask, float tau,
    int R, int D, int h_stride, float* __restrict__ out_probs, uint32_t* __restrict__ out_alive_mask
) {
    spark_moe::igdrem_router_survival_body<288>(
        router_logits, h_normed, probe_w, anchor_mask, tau, R, D, h_stride, out_probs, out_alive_mask);
}
