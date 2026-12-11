# spark-glm53-1000gbs-moe

**Cross-Model Free-Ride Coalesced Top-K MoE Routing (`<NUM_EXPERTS, TOP_K>`) for GLM-5.3-Flash (`E=288, K=8`) on 2x NVIDIA DGX Spark (`sm_121a`)**

This repository extends our DGX Spark Blackwell (`sm_121a`) MoE bandwidth optimization primitives from DeepSeek-V4.1-Flash (`<384, 6>`) to **stock non-abliterated `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`** (`E=288, K=8`, 42 MoE layers `L3..44`, 1M context, native vision) running on TensorFold `81de26f6` + Mia's `1104` 16-patch stack over ConnectX-7 RoCE v2.

## Key Result (Zero Quality Regressions, `12/12` Parity, `0` Xids)

Our single-CTA, zero-spill (`0` stack / `0` spills on `sm_121a`) **Two-Pass Free-Ride Coalesced Top-K** kernel (`kernels/moe_coupled_routing.cuh`, TensorFold Patch `0017`) protects Anchor Row-0 routing (`anchor_min=6`), skips all 5 DFlash2 tap layers (`{5, 14, 24, 33, 42}`) and prefill (`!prompt`), lets speculative rows free-ride on any expert already loaded by the mandatory batch bitmap at unscaled weight `a = 1.0`, and skips unshared weak speculative tail experts via native `pick = -1, wts = 0.0f` + `if (w == 0.0f) continue` in `tf_glm_combine`.

### Dual-Drafter Locked Scorecard (`2x NVIDIA DGX Spark GB10`, TP=2, 1M Context, `0` Xids)

| Benchmark | Stock `1104` (`DFlash2`) | **Beast Patch `0017` (`DFlash2` Hybrid)** | Delta | Stock `1104` (`MTP`, MIT-Clean) | **Beast Patch `0017` (`MTP`, MIT-Clean)** | Delta |
|---|---:|---:|---:|---:|---:|---:|
| **`code200` (Python)** | 54.39 | **67.12** *(Coal4: 74.05)* | **+23.4%** | 45.93 | **57.16** | **+24.5%** |
| **`prose200` (Short Prose)** | 38.24 | **48.19** | **+26.0%** | 34.96 | **44.44** | **+27.1%** |
| **`prose512` (Long Prose)** | 33.47 | **35.07** *(Coal4: 36.49)* | **+4.8%** | 34.15 | **37.23** | **+9.0%** |
| **`raft` (Technical Prose)** | 39.08 | **53.88** | **+37.9%** | 38.09 | **46.52** | **+22.1%** |
| **`json384` (Structured JSON)** | 66.48 | **85.89** | **+29.2%** | 57.33 | **63.77** | **+11.2%** |
| **`vision_png` (Multimodal)** | 63.46 | **81.62** | **+28.6%** | 46.99 | **59.00** | **+25.6%** |
| **`C4` Aggregate (4 streams)** | 69.13 | **79.80** *(Coal4: 81.92)* | **+15.4%** | 54.94 | **65.34** | **+18.9%** |
| **`C8` Aggregate (8 streams)** | 83.96 | **94.05** *(Coal4: 104.28)* | **+12.0%** | 68.00 | **79.40** | **+16.8%** |
| **Cold Prefill (`22K` / `90K` / `181K`)** | 1310.7 / 1374.0 / 1368.5 | **1350.4 / 1375.4 / 1367.7** | **+3.0% / +0.1% / -0.1%** | - | Preserved (`!prompt`) | - |
| **12-Prompt Golden Parity (Suite D)** | 12/12 PASS | **12/12 PASS** | Exact | 12/12 PASS | **12/12 PASS** | Exact |
| **Kernel Xid Errors (`spark-1 / spark-2`)** | 0 / 0 | **0 / 0** | Clean | 0 / 0 | **0 / 0** | Clean |

> **License transparency:** `DFlash2` (`incoai/GLM-5.3-Flash-DFlash2`) is `CC BY-NC-ND 4.0` (non-commercial) and is NOT redistributed here. The built-in `MTP` profile (`DRAFTER=mtp`) uses only the base checkpoint and achieves `+11.2%` to `+27.1%` speedups with `12/12` parity.

## Repository Layout
- `kernels/moe_coupled_routing.cuh`: Model-agnostic `sm_121a` CUDA header (`template <int NUM_EXPERTS, int TOP_K>`) instantiated for both GLM-5.3 (`<288, 8>`) and DeepSeek-V4.1 (`<384, 6>`), `0` stack / `0` spills, `__align__(16)` shared memory.
- `tests/smoke_sm121a.cu`: Standalone `sm_121a` unit test + 100-replay CUDA Graph zero-drift check (`compute-sanitizer --tool memcheck` & `synccheck` verified `0` errors).
- `patches/0017-glm-cuda-coupled-free-ride-and-igdrem.patch`: Clean TensorFold patch chaining onto `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104` patches `0001..0016` (all `TF_BEAST_*` knobs default to OFF when unset).
- `benchmarks/`: Full JSON receipts for `L0`, `R1`, `R2a/b/c/d`, `R2_final_dflash2`, `R2_final_mtp`, `R3a/b` (falsified), and `R4_eaq_prefill` (42-layer router energy audit).
- `docs/NEGATIVE_RESULTS.md`: Full postmortems on falsified `IG-DREM` (`R3a/R3b`), static 3-bit `MCG` re-quantization (`R4`), and `KV_SHARD=1` (`R1`).

## Standalone Kernel Verification (`sm_121a`)
```bash
nvcc -O3 -arch=sm_121a -Xptxas -v -I kernels tests/smoke_sm121a.cu -o smoke_sm121a
compute-sanitizer --tool memcheck ./smoke_sm121a
compute-sanitizer --tool synccheck ./smoke_sm121a
```
