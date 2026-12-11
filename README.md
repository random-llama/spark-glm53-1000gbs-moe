# spark-glm53-1000gbs-moe

**Cross-Model Free-Ride Coalesced Top-K MoE Routing (`<NUM_EXPERTS, TOP_K>`) + `HEAD=q4 / DENSE=q4` Overdrive + `sm_121a` 3-Bit MCG Transcoder for GLM-5.3-Flash (`E=288, K=8`) on 2x NVIDIA DGX Spark**

This repository extends our DGX Spark Blackwell (`sm_121a`) MoE bandwidth optimization primitives from DeepSeek-V4.1-Flash (`<384, 6>`) to **stock non-abliterated `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`** (`E=288, K=8`, 42 MoE layers `L3..44`, 1M context, native vision) running on TensorFold `81de26f6` + Mia's `1104` 16-patch stack over ConnectX-7 RoCE v2.

## Key Result (+41% to +80% Speedup, `90/100` Tool-Eval Hard, `12/12` Parity, `0` Xids)

Combining our single-CTA, zero-spill (`0` stack / `0` spills on `sm_121a`) **Two-Pass Free-Ride Coalesced Top-K** kernel (`kernels/moe_coupled_routing.cuh`, TensorFold Patch `0017`) with TensorFold's native **`HEAD=q4` + `DENSE=q4`** quantization across all 290 attention, KDA, MLA, and shared-expert linears (`-4.86+ GiB/rank`, `0` weight transcoding required!) delivers massive speedups across every single decode regime while actually **improving** `Tool-Eval Hard` (`109` scenarios) from `89/100` to **`90/100`** with only `3` safety warnings and `0` kernel Xids.

## ReceiptBench Certified (`32/32` Checks PASS, `level: valid`, `0` Xids)

- **Live ReceiptBench Submission:** [PR #10](https://huggingface.co/datasets/receiptbench/results/discussions/10) | [Receipt Page](https://receiptbench.dev/run/9fe85262-59df-46a5-9b2b-5add31f5bcd7) (`run_id: 9fe85262-59df-46a5-9b2b-5add31f5bcd7`, linked to `dgx-spark-glm53-1000gbs-recipe`)
- **Official Headline Metrics:** `c1_draftable = 69.82 tok/s` (`decode med: 77.84`, **2.19x** vs Run 1 `31.83`), `c1_adversarial = 45.18 tok/s` (`decode med: 46.17`, **2.72x** vs `16.64`), `c4_agg = 98.72 tok/s` (`+51.8%`), `c8_agg = 120.36 tok/s` (`+39.0%`), `ttft_p50 = 310.0 ms`, **`Tool-Eval Hard = 91.0 (no_think) / 91.0 (think)`** (`+2.0` pts UP from `89.0 / 89.0`), `0` errors, `0` Xids, `32/32` checks PASS.

### Locked Scorecard (`2x NVIDIA DGX Spark GB10`, TP=2, 1M Context, Vision ON, `0` Xids)

| Benchmark | Stock `1104` (`L0`) | **`M1e` Overdrive Champion (`4-bit + q4/q4 + CoalMax`)** | `M1d` (`4-bit + q4/q4 + Coal3`) | `M2f` Optional (`EAQ-3.21 + q4/q4 + Coal3`, `4.20M` KV) | Best Gain vs `L0` |
|---|---:|---:|---:|---:|---:|
| **`code200` (Python)** | 54.39 | **87.85** | **97.73** | 93.73 | **+79.7%** |
| **`prose200` (Short Prose)** | 38.24 | **62.10** | 59.15 | **68.37** | **+78.8%** |
| **`prose512` (Long Prose)** | 33.47 | **48.85** | 45.53 | 47.30 | **+46.0%** |
| **`raft` (Technical Prose)** | 39.08 | **64.41** | 64.37 | 63.27 | **+64.8%** |
| **`json384` (Structured JSON)** | 66.48 | **97.84** | 94.84 | 90.74 | **+47.2%** |
| **`vision_png` (Multimodal)** | 63.46 | **87.99** | 66.31 | **101.12** | **+59.3%** |
| **`c1_prose_think`** *(Mia pair: `47.8`)* | 37.68 | **55.97** *(+17.1% vs Mia)* | 55.57 | **59.43** *(+24.3% vs Mia)* | **+57.7%** |
| **`c1_code_think`** | 44.81 | **54.86** | **59.75** | 54.71 | **+33.3%** |
| **`C4` Aggregate (4 streams)** | 69.13 | **102.87** | 93.99 | 95.97 | **+48.8%** |
| **`C8` Aggregate (8 streams)** | 83.96 | **118.18** | 117.82 | 115.54 | **+40.8%** |
| **Cold Prefill (`22K` / `90K` / `181K`)** | 1311 / 1374 / 1369 | **1386 / 1400 / 1391** | **1384 / 1403 / 1395** | 1382 / 1400 / 1396 | **+2.1%** |
| **12-Prompt Golden Parity (Suite D)** | 12/12 PASS | **12/12 PASS** | **12/12 PASS** | **12/12 PASS** | Exact |
| **`Tool-Eval Hard` (109 scenarios)** | 89 / 100 *(R2 baseline)* | **90 / 100** *(3 warnings)* | - | 89 / 100 *(M2g)* | **+1 pt** |
| **Kernel Xid Errors (`spark-1 / spark-2`)** | 0 / 0 | **0 / 0** | **0 / 0** | **0 / 0** | Clean |

> **Why `M1e` is the default flagship:** It requires **zero weight transcoding** (uses stock `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` directly), holds `12/12` Suite D + **`90/100` `Tool-Eval Hard`**, and hits **`102.87` C4 / `118.18` C8 / `97.84` JSON / `64.41` Raft / `48.85` prose512**. `M2f` (`EAQ-3.21`) is included as an optional offline transcode (`~11 min` across 2 Sparks via `kernels/mcg_transcode_fast.cu`) that frees **`+13.05 GiB/rank`** (`4.20M` KV tokens with `KV_SHARD=0`).
>
> **License transparency:** `DFlash2` (`incoai/GLM-5.3-Flash-DFlash2`) is `CC BY-NC-ND 4.0` (non-commercial) and is NOT redistributed here. The built-in `MTP` profile (`DRAFTER=mtp`) uses only the base checkpoint (`+11.2%` to `+27.1%` verified on `HEAD=bf16/DENSE=q8`, and compatible with `HEAD=q4/DENSE=q4 + CoalMax`).

## Repository Layout
- `kernels/moe_coupled_routing.cuh`: Model-agnostic `sm_121a` CUDA header (`template <int NUM_EXPERTS, int TOP_K>`) instantiated for both GLM-5.3 (`<288, 8>`) and DeepSeek-V4.1 (`<384, 6>`), `0` stack / `0` spills, `__align__(16)` shared memory.
- `kernels/mcg_transcode_fast.cu`: Register-parallel Bitonic Beam-32 EXL3 `MCG` 4-bit -> 3-bit transcoder for `sm_121a` (`0` spills, `38.8 KiB` smem via packed `uint8_t` backpointers -> **`725K tiles/s` per Spark**, `1.43M tiles/s` across 2 Sparks, `SQNR = 15.14 dB`, `cos = 0.98456`, verified bit-exact against TensorFold's `exl3_format.zig`).
- `scripts/transcode_glm53_eaq3.py`: Pure-stdlib parallel 2-Spark `EAQ-3.21` transcoder (protects `L0..5`, all 5 DFlash2 tap layers `{5, 14, 24, 33, 42}`, `L42..44`, and `L45` MTP at exact 4-bit; transcodes the 33 interior layers to uniform 3-bit `k2=6` in `11.1 min`, saving `29.89 GB`).
- `tests/smoke_sm121a.cu`: Standalone `sm_121a` unit test + 100-replay CUDA Graph zero-drift check (`compute-sanitizer --tool memcheck` & `synccheck` verified `0` errors).
- `patches/0017-glm-cuda-coupled-free-ride-and-igdrem.patch`: Clean TensorFold patch chaining onto `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104` patches `0001..0016` (all `TF_BEAST_*` knobs default to OFF when unset).
- `benchmarks/`: Full JSON receipts for `L0`, `R1..R4`, `M1a..M1e`, `M2_base..M2g`, and `Tool-Eval Hard` (`tool_eval_m1e_report.json`, `tool_eval_m2g_report.json`).
- `docs/NEGATIVE_RESULTS.md`: Full postmortems on falsified `IG-DREM` (`R3a/b`), `EAQ-3.21 + CoalMax` stacking (`M2g`), unpaced `L2PF`, `W8A8=1` with `DENSE=q4`, and `KV_SHARD=1` (`R1`).

## Standalone Kernel Verification (`sm_121a`)
```bash
nvcc -O3 -arch=sm_121a -Xptxas -v -I kernels tests/smoke_sm121a.cu -o smoke_sm121a
compute-sanitizer --tool memcheck ./smoke_sm121a
compute-sanitizer --tool synccheck ./smoke_sm121a
```
