// Standalone sm_121a unit & CUDA-Graph replay test for moe_coupled_routing.cuh
// Tests:
//   1. GLM-5.3-Flash <288, 8> Coal6 / Coal5 + Free-Ride + Margin Guard (0.85)
//   2. DeepSeek-V4.1-Flash <384, 6> Coal4 + Free-Ride
//   3. Zero-Sync IG-DREM survival probe + 100 CUDA Graph replays (0 prefix drift)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include "moe_coupled_routing.cuh"

#define CK(call) do {                                                                 \
    cudaError_t _e = (call);                                                          \
    if (_e != cudaSuccess) {                                                          \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1;                                                                     \
    }                                                                                 \
} while (0)

static int test_glm53_coal() {
    constexpr int R = 8;
    constexpr int K = 8;
    constexpr int SLOTS = 9;
    std::vector<int32_t> h_pick(R * SLOTS, 0);
    std::vector<float> h_wts(R * SLOTS, 0.0f);

    // Row 0 (Anchor): experts 0..7 with sharp decay
    const float w0[8] = {0.30f, 0.22f, 0.16f, 0.12f, 0.08f, 0.06f, 0.03f, 0.03f};
    for (int k = 0; k < K; ++k) {
        h_pick[0 * SLOTS + k] = k;
        h_wts[0 * SLOTS + k] = w0[k];
    }
    h_pick[0 * SLOTS + K] = 288;
    h_wts[0 * SLOTS + K] = 1.0f;

    // Rows 1..7 (Speculative): mix of colliding (Free-Ride) experts 0..5 and unique tail experts 100+
    for (int r = 1; r < R; ++r) {
        const float ws[8] = {0.28f, 0.20f, 0.15f, 0.12f, 0.10f, 0.07f, 0.04f, 0.04f};
        for (int k = 0; k < K; ++k) {
            // Slot 6 collides with anchor expert 1 (should FREE-RIDE!), slot 7 is unique unshared tail (should drop!)
            int eid = (k < 5) ? (r * 10 + k) : ((k == 5) ? 0 : ((k == 6) ? 1 : (200 + r)));
            h_pick[r * SLOTS + k] = eid;
            h_wts[r * SLOTS + k] = ws[k];
        }
        h_pick[r * SLOTS + K] = 288;
        h_wts[r * SLOTS + K] = 1.0f;
    }

    int32_t* d_pick = nullptr;
    float* d_wts = nullptr;
    unsigned long long* d_stats = nullptr;
    CK(cudaMalloc(&d_pick, h_pick.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CK(cudaMalloc(&d_stats, 3 * sizeof(unsigned long long)));
    CK(cudaMemcpy(d_pick, h_pick.data(), h_pick.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_stats, 0, 3 * sizeof(unsigned long long)));

    // Coal6: anchor_min=6, spec_min=4, margin_guard=0.85, tau_r0=0.10, tau_spec=0.13
    glm53_coupled_free_ride_kernel<<<1, 256>>>(
        d_pick, d_wts, nullptr, 1ULL, R, SLOTS, 0, 1,
        0.10f, 0.13f, 6, 4, 0.85f, d_stats);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> out_pick(R * SLOTS);
    std::vector<float> out_wts(R * SLOTS);
    unsigned long long stats[3] = {0, 0, 0};
    CK(cudaMemcpy(out_pick.data(), d_pick, out_pick.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_wts.data(), d_wts, out_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(stats, d_stats, sizeof(stats), cudaMemcpyDeviceToHost));

    // Verify:
    // 1. Anchor row top-6 kept untouched with unscaled weights (a=1.0), shared slot untouched
    for (int k = 0; k < 6; ++k) {
        if (out_pick[k] != k || fabsf(out_wts[k] - w0[k]) > 1e-6f) {
            fprintf(stderr, "FAIL: anchor slot %d modified (%d, %f)\n", k, out_pick[k], out_wts[k]);
            return 1;
        }
    }
    if (out_pick[K] != 288 || fabsf(out_wts[K] - 1.0f) > 1e-6f) {
        fprintf(stderr, "FAIL: shared expert slot modified\n");
        return 1;
    }
    // 2. Speculative row slot 6 (expert 1, colliding with anchor) MUST free-ride with unscaled weight 0.04!
    for (int r = 1; r < R; ++r) {
        if (out_pick[r * SLOTS + 6] != 1 || fabsf(out_wts[r * SLOTS + 6] - 0.04f) > 1e-6f) {
            fprintf(stderr, "FAIL: row %d free-ride slot 6 dropped (%d, %f)\n", r, out_pick[r * SLOTS + 6], out_wts[r * SLOTS + 6]);
            return 1;
        }
        // Slot 7 (unique unshared expert 200+r, weight 0.04, retained mass without it = 0.96 >= 0.85) MUST drop to (-1, 0.0f)
        if (out_pick[r * SLOTS + 7] != -1 || out_wts[r * SLOTS + 7] != 0.0f) {
            fprintf(stderr, "FAIL: row %d unshared tail slot 7 not dropped (%d, %f)\n", r, out_pick[r * SLOTS + 7], out_wts[r * SLOTS + 7]);
            return 1;
        }
    }
    printf("PASS test_glm53_coal<288,8>: calls=%llu orig_unique=%llu kept_unique=%llu (saved=%.1f%%)\n",
           stats[0], stats[1], stats[2], 100.0 * (1.0 - double(stats[2]) / double(stats[1])));
    cudaFree(d_pick);
    cudaFree(d_wts);
    cudaFree(d_stats);
    return 0;
}

static int test_dsv41_coal() {
    constexpr int R = 6, K = 6, SLOTS = 7;
    std::vector<int32_t> h_pick(R * SLOTS, 0);
    std::vector<float> h_wts(R * SLOTS, 0.0f);
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) {
            h_pick[r * SLOTS + k] = (k < 3) ? k : (50 + r * 6 + k);
            h_wts[r * SLOTS + k] = (k == 0) ? 0.35f : ((k == 1) ? 0.25f : ((k == 2) ? 0.20f : 0.066f));
        }
        h_pick[r * SLOTS + K] = 384;
        h_wts[r * SLOTS + K] = 1.0f;
    }
    int32_t* d_pick = nullptr; float* d_wts = nullptr; unsigned long long* d_stats = nullptr;
    CK(cudaMalloc(&d_pick, h_pick.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CK(cudaMalloc(&d_stats, 3 * sizeof(unsigned long long)));
    CK(cudaMemcpy(d_pick, h_pick.data(), h_pick.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_stats, 0, 3 * sizeof(unsigned long long)));

    dsv41_coupled_free_ride_kernel<<<1, 256>>>(
        d_pick, d_wts, nullptr, 1ULL, R, SLOTS, 0, 1,
        0.115f, 0.155f, 3, 1, 0.80f, d_stats);
    CK(cudaDeviceSynchronize());
    unsigned long long stats[3] = {0, 0, 0};
    CK(cudaMemcpy(stats, d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
    if (stats[2] >= stats[1]) {
        fprintf(stderr, "FAIL test_dsv41_coal: expected expert reduction\n");
        return 1;
    }
    printf("PASS test_dsv41_coal<384,6>: orig_unique=%llu kept_unique=%llu (saved=%.1f%%)\n",
           stats[1], stats[2], 100.0 * (1.0 - double(stats[2]) / double(stats[1])));
    cudaFree(d_pick); cudaFree(d_wts); cudaFree(d_stats);
    return 0;
}

static int test_igdrem_graph_100_replays() {
    constexpr int R = 8, E = 288, D = 4096, SLOTS = 9;
    std::vector<float> h_logits(R * E, -2.0f);
    std::vector<__nv_bfloat16> h_norm(R * D, __float2bfloat16(0.5f));
    std::vector<float> h_pw = {2.0f, 0.0f, 0.0f, 0.0f, 0.0f, -0.7f, 0.0f, 0.0f}; // decays with pos_rel
    std::vector<int32_t> h_pick(R * SLOTS, 0);
    std::vector<float> h_wts(R * SLOTS, 0.125f);
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < 8; ++k) h_pick[r * SLOTS + k] = (r * 8 + k) % E;
        h_pick[r * SLOTS + 8] = E;
        h_wts[r * SLOTS + 8] = 1.0f;
    }

    float *d_logits = nullptr, *d_pw = nullptr, *d_probs = nullptr, *d_wts = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    int32_t* d_pick = nullptr;
    uint32_t* d_mask = nullptr;
    CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_norm, h_norm.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_pw, h_pw.size() * sizeof(float)));
    CK(cudaMalloc(&d_probs, R * sizeof(float)));
    CK(cudaMalloc(&d_mask, sizeof(uint32_t)));
    CK(cudaMalloc(&d_pick, h_pick.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    glm53_igdrem_survival_kernel<<<1, 256, 0, s>>>(d_logits, d_norm, d_pw, 1ULL, 0.50f, R, D, D, d_probs, d_mask);
    glm53_coupled_free_ride_kernel<<<1, 256, 0, s>>>(d_pick, d_wts, d_mask, 1ULL, R, SLOTS, 1, 1, 0.10f, 0.13f, 6, 4, 0.85f, nullptr);
    CK(cudaStreamEndCapture(s, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    uint32_t ref_mask = 0;
    for (int rep = 0; rep < 100; ++rep) {
        CK(cudaMemcpyAsync(d_pick, h_pick.data(), h_pick.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(exec, s));
        CK(cudaStreamSynchronize(s));
        uint32_t m = 0;
        CK(cudaMemcpy(&m, d_mask, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (rep == 0) ref_mask = m;
        else if (m != ref_mask) {
            fprintf(stderr, "FAIL: graph replay %d mask drift 0x%x vs 0x%x\n", rep, m, ref_mask);
            return 1;
        }
    }
    // Check Anchor row 0 alive, pruned tail rows have pick=-1, wts=0
    std::vector<int32_t> out_pick(R * SLOTS);
    std::vector<float> out_wts(R * SLOTS);
    CK(cudaMemcpy(out_pick.data(), d_pick, out_pick.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_wts.data(), d_wts, out_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if ((ref_mask & 1u) == 0u || (ref_mask & (1u << 7)) != 0u) {
        fprintf(stderr, "FAIL: unexpected survival mask 0x%x\n", ref_mask);
        return 1;
    }
    for (int k = 0; k < 8; ++k) {
        if (out_pick[7 * SLOTS + k] != -1 || out_wts[7 * SLOTS + k] != 0.0f) {
            fprintf(stderr, "FAIL: dead row 7 slot %d not masked\n", k);
            return 1;
        }
    }
    printf("PASS test_igdrem_graph_100_replays: mask=0x%x (0 drift across 100 CUDA Graph replays)\n", ref_mask);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(s);
    cudaFree(d_logits); cudaFree(d_norm); cudaFree(d_pw); cudaFree(d_probs);
    cudaFree(d_mask); cudaFree(d_pick); cudaFree(d_wts);
    return 0;
}

int main() {
    if (test_glm53_coal() != 0) return 1;
    if (test_dsv41_coal() != 0) return 1;
    if (test_igdrem_graph_100_replays() != 0) return 1;
    printf("ALL SM_121A COUPLED ROUTING SMOKE TESTS PASSED!\n");
    return 0;
}
