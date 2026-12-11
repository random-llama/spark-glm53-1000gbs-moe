// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0.
//
// mcg_transcode_fast.cu
// Ultra-fast register-parallel Bitonic Beam-32 EXL3 MCG trellis transcoder for sm_121a.
// Launch: grid=((num_tiles + 3)/4), block=(128) -> 4 warps (4 tiles) per CTA.
// Each warp runs 1-pass circular-seeded Beam-32 Viterbi with register-only bitonic top-32
// selection (zero serial O(B^2) loop, zero spill).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace mcg_fast {

__device__ __forceinline__ float decode_mcg_scalar(uint32_t s) {
    uint32_t x = (s & 0xFFFFu) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = *reinterpret_cast<const half2*>(&x);
    return __half2float(__low2half(h)) + __half2float(__high2half(h));
}

template <int K>
__device__ __forceinline__ uint32_t read_state_circular(const uint32_t* w, int p) {
    constexpr int TOTAL_BITS = 256 * K;
    constexpr int NW = 8 * K;
    int start_bit = (p + 1) * K - 16;
    if (start_bit < 0) start_bit += TOTAL_BITS;
    int word = (start_bit >> 5) % NW;
    int off = start_bit & 31;
    uint32_t hi = __funnelshift_l(w[(word + 1) % NW], w[word], off);
    return (hi >> 16) & 0xFFFFu;
}

template <int K>
__device__ __forceinline__ void pack_codes_msb(const uint8_t* c, uint32_t* w) {
    constexpr int NW = 8 * K;
#pragma unroll
    for (int i = 0; i < NW; ++i) w[i] = 0u;
    for (int p = 0; p < 256; ++p) {
        uint32_t val = static_cast<uint32_t>(c[p]) & ((1u << K) - 1u);
        int bit0 = p * K;
        int word = bit0 >> 5;
        int off = bit0 & 31;
        if (off + K <= 32) {
            w[word] |= (val << (32 - off - K));
        } else {
            int lo_bits = K - (32 - off);
            w[word] |= (val >> lo_bits);
            w[(word + 1) % NW] |= (val << (32 - lo_bits));
        }
    }
}

// Register-only 32-lane bitonic sort on key `err`, carrying payload `meta` (state<<16 | parent<<8 | code).
__device__ __forceinline__ void warp_bitonic_sort(float& err, uint32_t& meta, int lane, bool ascending) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = (((lane & k) == 0) == ascending);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float oe = __shfl_xor_sync(0xFFFFFFFFu, err, j);
            uint32_t om = __shfl_xor_sync(0xFFFFFFFFu, meta, j);
            bool swap = ((lane & j) == 0) ? (dir ? (err > oe) : (err < oe)) : (dir ? (err < oe) : (err > oe));
            if (swap) {
                err = oe;
                meta = om;
            }
        }
    }
}

template <int K_OUT>
__global__ void __launch_bounds__(128, 2) transcode_mcg_fast_kernel(
    const uint32_t* __restrict__ src_tiles,
    uint32_t* __restrict__ dst_tiles,
    int num_tiles,
    double* __restrict__ stats_out
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = (blockIdx.x << 2) + warp_in_cta;
    if (tile_idx >= num_tiles) return;

    constexpr int BR = 1 << K_OUT;
    constexpr int MASK_K = BR - 1;
    constexpr int TAIL_STEPS = (16 + K_OUT - 1) / K_OUT;
    constexpr int WARMUP_STEPS = 24;

    __shared__ __align__(16) uint32_t sm_src[4][32];
    __shared__ __align__(16) float sm_tgt[4][256];
    __shared__ __align__(16) uint8_t sm_back[4][256][32]; // packs (parent<<3 | code) in 8 bits (5+3)
    __shared__ __align__(16) uint8_t sm_codes[4][256];
    __shared__ __align__(16) uint32_t sm_dst[4][8 * K_OUT];

    uint32_t* s_src = sm_src[warp_in_cta];
    float* s_tgt = sm_tgt[warp_in_cta];
    uint8_t (*s_back)[32] = sm_back[warp_in_cta];

    // Load 4-bit tile & decode 256 targets
    s_src[lane] = src_tiles[(size_t)tile_idx * 32 + lane];
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int p = lane + i * 32;
        s_tgt[p] = decode_mcg_scalar(read_state_circular<4>(s_src, p));
    }
    __syncwarp();

    // Register-resident Beam-32 state per lane!
    uint32_t cur_st = 0u;
    float cur_err = (lane == 0) ? 0.0f : 1e25f;

    // Phase 0: 24-step circular warmup over p = 232..255 to pick strong circular seed s_seed
    for (int step = 0; step < WARMUP_STEPS; ++step) {
        const float tgt = s_tgt[256 - WARMUP_STEPS + step];
        float b0_e = 1e30f, b1_e = 1e30f;
        uint32_t b0_m = 0u, b1_m = 0u;
        const bool active = (cur_err < 1e20f);
#pragma unroll
        for (int c = 0; c < BR; ++c) {
            uint32_t nxt = ((cur_st << K_OUT) | c) & 0xFFFFu;
            float e = active ? (cur_err + (decode_mcg_scalar(nxt) - tgt) * (decode_mcg_scalar(nxt) - tgt)) : 1e30f;
            uint32_t m = (nxt << 16) | (static_cast<uint32_t>(lane) << 8) | static_cast<uint32_t>(c);
            if (e < b0_e) {
                b1_e = b0_e; b1_m = b0_m;
                b0_e = e;    b0_m = m;
            } else if (e < b1_e) {
                b1_e = e;    b1_m = m;
            }
        }
        // Merge 64 candidates -> top 32 via two bitonic sorts (ascending + descending)
        warp_bitonic_sort(b0_e, b0_m, lane, true);
        warp_bitonic_sort(b1_e, b1_m, lane, false);
        if (b1_e < b0_e) { b0_e = b1_e; b0_m = b1_m; }
        // Deduplicate adjacent identical states after sorting by state?
        // Actually sort ascending by error and keep lane's survivor; tiny 1-step neighbor dedup on state:
        uint32_t st_self = b0_m >> 16;
        uint32_t st_prev = __shfl_up_sync(0xFFFFFFFFu, st_self, 1);
        if (lane > 0 && st_self == st_prev) b0_e = 1e28f;
        cur_err = b0_e;
        cur_st = st_self;
    }
    // Find best seed state (min cur_err across warp)
    float min_e = cur_err;
    uint32_t seed_st = cur_st;
    for (int off = 16; off > 0; off >>= 1) {
        float oe = __shfl_down_sync(0xFFFFFFFFu, min_e, off);
        uint32_t os = __shfl_down_sync(0xFFFFFFFFu, seed_st, off);
        if (oe < min_e) { min_e = oe; seed_st = os; }
    }
    const uint32_t s_seed = __shfl_sync(0xFFFFFFFFu, seed_st, 0);

    // Phase 1: Full 256-step Viterbi Beam-32 starting from s_seed with exact circular closure!
    cur_st = s_seed;
    cur_err = (lane == 0) ? 0.0f : 1e25f;

    for (int p = 0; p < 256; ++p) {
        const float tgt = s_tgt[p];
        int forced_mask = 0, forced_val = 0;
        if (p >= 256 - TAIL_STEPS) {
            int shift = (255 - p) * K_OUT;
            if (shift + K_OUT <= 16) {
                forced_mask = MASK_K;
                forced_val = (s_seed >> shift) & MASK_K;
            } else if (shift < 16) {
                forced_mask = (1 << (16 - shift)) - 1;
                forced_val = (s_seed >> shift) & forced_mask;
            }
        }

        float b0_e = 1e30f, b1_e = 1e30f;
        uint32_t b0_m = 0u, b1_m = 0u;
        const bool active = (cur_err < 1e20f);
#pragma unroll
        for (int c = 0; c < BR; ++c) {
            float e = 1e30f;
            uint32_t nxt = ((cur_st << K_OUT) | c) & 0xFFFFu;
            if (active && (forced_mask == 0 || ((c & forced_mask) == forced_val))) {
                float d = decode_mcg_scalar(nxt) - tgt;
                e = cur_err + d * d;
            }
            uint32_t m = (nxt << 16) | (static_cast<uint32_t>(lane) << 8) | static_cast<uint32_t>(c);
            if (e < b0_e) {
                b1_e = b0_e; b1_m = b0_m;
                b0_e = e;    b0_m = m;
            } else if (e < b1_e) {
                b1_e = e;    b1_m = m;
            }
        }
        warp_bitonic_sort(b0_e, b0_m, lane, true);
        warp_bitonic_sort(b1_e, b1_m, lane, false);
        if (b1_e < b0_e) { b0_e = b1_e; b0_m = b1_m; }
        // Re-sort ascending by error only when needed? Not needed! Just dedup against left neighbor
        uint32_t st_self = b0_m >> 16;
        uint32_t st_prev = __shfl_up_sync(0xFFFFFFFFu, st_self, 1);
        if (lane > 0 && st_self == st_prev) b0_e = 1e28f;

        cur_err = b0_e;
        cur_st = st_self;
        s_back[p][lane] = static_cast<uint8_t>((((b0_m >> 8) & 0x1Fu) << 3) | (b0_m & 0x7u));
    }

    // Pick minimum-error final lane (exact circular closure guaranteed!)
    float fin_e = cur_err;
    int fin_lane = lane;
    for (int off = 16; off > 0; off >>= 1) {
        float oe = __shfl_down_sync(0xFFFFFFFFu, fin_e, off);
        int ol = __shfl_down_sync(0xFFFFFFFFu, fin_lane, off);
        if (oe < fin_e) { fin_e = oe; fin_lane = ol; }
    }
    int slot = __shfl_sync(0xFFFFFFFFu, fin_lane, 0);

    if (lane == 0) {
        uint8_t* codes = sm_codes[warp_in_cta];
        for (int p = 255; p >= 0; --p) {
            uint8_t bc = s_back[p][slot];
            codes[p] = bc & 0x7u;
            slot = (bc >> 3) & 0x1Fu;
        }
        pack_codes_msb<K_OUT>(codes, sm_dst[warp_in_cta]);
    }
    __syncwarp();

    constexpr int NW_OUT = 8 * K_OUT;
    if (lane < NW_OUT) {
        dst_tiles[(size_t)tile_idx * NW_OUT + lane] = sm_dst[warp_in_cta][lane];
    }

    if (stats_out != nullptr) {
        float err_sq = 0.0f, ref_sq = 0.0f, dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int p = lane + i * 32;
            float v_out = decode_mcg_scalar(read_state_circular<K_OUT>(sm_dst[warp_in_cta], p));
            float v_ref = s_tgt[p];
            float d = v_out - v_ref;
            err_sq += d * d;
            ref_sq += v_ref * v_ref;
            dot += v_out * v_ref;
        }
        for (int off = 16; off > 0; off >>= 1) {
            err_sq += __shfl_down_sync(0xFFFFFFFFu, err_sq, off);
            ref_sq += __shfl_down_sync(0xFFFFFFFFu, ref_sq, off);
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            atomicAdd(&stats_out[0], static_cast<double>(err_sq));
            atomicAdd(&stats_out[1], static_cast<double>(ref_sq));
            atomicAdd(&stats_out[2], static_cast<double>(dot));
        }
    }
}

}  // namespace mcg_fast

// Persistent GPU buffers to avoid per-call cudaMalloc overhead across 28,000+ matrices!
static uint32_t* g_d_src = nullptr;
static uint32_t* g_d_dst = nullptr;
static double* g_d_stats = nullptr;
static size_t g_cap_tiles = 0;

extern "C" int transcode_mcg_fast_batch(
    const void* h_src_tiles, void* h_dst_tiles, int num_tiles, int k_out,
    double* h_stats_out
) {
    if (num_tiles <= 0 || (k_out != 2 && k_out != 3)) return -1;
    if ((size_t)num_tiles > g_cap_tiles) {
        if (g_d_src) cudaFree(g_d_src);
        if (g_d_dst) cudaFree(g_d_dst);
        if (!g_d_stats) cudaMalloc(&g_d_stats, 3 * sizeof(double));
        g_cap_tiles = (size_t)num_tiles;
        if (cudaMalloc(&g_d_src, g_cap_tiles * 32 * 4) != cudaSuccess) return -2;
        if (cudaMalloc(&g_d_dst, g_cap_tiles * 24 * 4) != cudaSuccess) return -3;
    }
    size_t src_bytes = (size_t)num_tiles * 32 * 4;
    size_t dst_bytes = (size_t)num_tiles * 8 * k_out * 4;
    cudaMemcpy(g_d_src, h_src_tiles, src_bytes, cudaMemcpyHostToDevice);
    if (h_stats_out) cudaMemset(g_d_stats, 0, 3 * sizeof(double));
    int blocks = (num_tiles + 3) / 4;
    if (k_out == 3) {
        mcg_fast::transcode_mcg_fast_kernel<3><<<blocks, 128>>>(g_d_src, g_d_dst, num_tiles, h_stats_out ? g_d_stats : nullptr);
    } else {
        mcg_fast::transcode_mcg_fast_kernel<2><<<blocks, 128>>>(g_d_src, g_d_dst, num_tiles, h_stats_out ? g_d_stats : nullptr);
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return -5;
    cudaMemcpy(h_dst_tiles, g_d_dst, dst_bytes, cudaMemcpyDeviceToHost);
    if (h_stats_out) cudaMemcpy(h_stats_out, g_d_stats, 3 * sizeof(double), cudaMemcpyDeviceToHost);
    return 0;
}
