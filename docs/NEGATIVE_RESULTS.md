# Negative Results & Falsified Hypotheses (GLM-5.3-Flash on 2x DGX Spark)

Every failed, regressed, or reverted experiment in this project is documented here with exact measured numbers and root causes so other researchers do not burn GPU hours rediscovering the same dead ends.

---

## 1. Unsupervised Mid-Stack Speculative Row Pruning (`IG-DREM` at `L16` and `L18`) — REVERTED

**Hypothesis:** On GLM-5.3-Flash (`42` MoE layers `L3..44`, `+7.06 ms/row` marginal decode cost at 4-bit), evaluating a zero-sync linear survival probe over router entropy, top-1 probability, top-1/top-2 gap, relative draft position, and RMS residual norm at Layer 16 or Layer 18 (`TF_BEAST_IGDREM_CUT=16|18`) and masking dead speculative rows via `pick = -1, wts = 0.0f` for downstream MoE layers would cut wasted draft-tail reads without breaking CUDA Graphs or causing host sync.

**Observed Results (on top of `R2d_hybrid` Free-Ride Coal, `0` Xids across all runs):**

| Config | `code200` | `prose200` | `prose512` | `raft` | `json384` | `C4` agg | `C8` agg | Geomean | Suite D (12-prompt) | Xids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R2d_hybrid` (`IGDREM=0`, baseline) | 66.88 | 47.89 | 35.06 | 48.61 | 86.96 | 78.51 | 99.86 | **62.49** | **12/12 PASS** | 0 |
| `R3a_igdrem_L18` (`cut=18, tau=0.45`) | 67.21 | 41.74 | 34.57 | 48.47 | 68.56 | 76.94 | 94.61 | 58.50 (-6.4%) | **8/12 FAIL** | 0 |
| `R3b_igdrem_L16` (`cut=16, tau=0.50`) | 61.68 | 45.97 | 34.35 | 46.83 | 80.65 | 78.66 | 97.85 | 60.10 (-3.8%) | **7/12 FAIL** | 0 |

**Root Cause:**
1. **Zero Xids / 100% Kernel Safety:** The zero-sync device mask, `pick = -1`, and `if (w == 0.0f) continue` guard in `tf_glm_combine` executed cleanly across 300+ requests with zero CUDA errors or Xids.
2. **Algorithmic Failure Mode:** Zeroing routed experts (`L17..44`) on a speculative row `r` does *not* remove row `r` from Attention, Shared Expert, or the Layer-44 LM Head. False negatives strip routed experts from valid speculative tokens, corrupting Layer-44 logits, lowering DFlash2 acceptance, and causing Python delimiter syntax errors (`7/12..8/12`).
3. **Verdict:** Permanently disabled by default (`TF_BEAST_IGDREM_CUT=0`).

---

## 2. Stacking 3-Bit Interior `MCG` Transcode (`EAQ-3.21`) With `CoalMax` (`M2g`) — QUALITY REGRESSION

**Hypothesis:** Transcoding the 33 non-tap interior MoE layers (`{6..13, 15..23, 25..32, 34..41}`) from 4-bit EXL3 `MCG` to 3-bit (`k2=6`, `SQNR = 15.14 dB`, `cos = 0.98456`, saving `29.89 GB` total / `-13.05 GiB/rank`, unlocking `4.20M` KV tokens with `KV_SHARD=0`) AND stacking aggressive `CoalMax` (`anchor=3, spec=1, tau=(0.15,0.24), margin=0.65`) would compound DRAM savings.

**Observed Results (`HEAD=q4, DENSE=q4`, `0` Xids):**

| Config | `code200` | `prose200` | `prose512` | `raft` | `json384` | `C4` agg | `C8` agg | Suite D | Tool-Eval Hard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M1e` (`4-bit + CoalMax`, Champion)** | **87.85** | 62.10 | 48.85 | 64.41 | **97.84** | **102.87** | **118.18** | **12/12 PASS** | **90 / 100** |
| `M2f` (`EAQ-3.21 + Coal3`, Optional 4.2M-KV) | 93.73 | **68.37** | 47.30 | 63.27 | 90.74 | 95.97 | 115.54 | **12/12 PASS** | - |
| `M2g` (`EAQ-3.21 + CoalMax`) | 86.09 | 61.40 | 49.16 | 65.92 | 90.42 | 97.74 | 117.27 | **10/12 FAIL** | 89 / 100 |

**Root Cause:**
1. **Compound Noise Threshold:** `M2f` (`EAQ-3.21 + Coal3`, `anchor=4`) passes `12/12` cleanly, and `M1e` (`stock 4-bit + CoalMax`, `anchor=3`) passes `12/12` + `90/100` Tool-Eval Hard. Stacking *both* `4b->3b` re-quantization noise (without BF16 Hessian calibration) AND `anchor=3` `CoalMax` crosses the code precision cliff (`py_2_lru_cache` `SyntaxError` and `py_4_longest_palindrome` `AssertionError`).
2. **DFlash2 Acceptance Offset:** Because DFlash2 was distilled on the 4-bit/BF16 target, 3-bit interior quantization slightly lowers speculative acceptance on multi-stream workloads, causing `M2_base` (`Coal=0`) to trail stock 4-bit on `C4`/`C8` (`65.26 / 81.04` vs `69.13 / 83.96`) despite reading 20% fewer routed bytes.
3. **Verdict:** Ship **`M1e` (untouched 4-bit + `HEAD=q4` + `DENSE=q4` + `CoalMax`)** as the flagship champion (`0` transcoding, `12/12`, `90/100` Tool-Eval Hard, `102.87` C4 / `118.18` C8). Keep `M2f` (`EAQ-3.21 + Coal3`) strictly as an optional 4.20M-KV capacity profile.

---

## 3. Unpaced `TF_GLM_L2PF_PACE_GBPS=0` + `CE_EXCHANGE=1` + `W8A8=1` With `DENSE=q4` — REGRESSION / NO-OP

**Observed Results (`M1e` vs `M1e_turbo_ce_w8a8`, both `12/12` PASS, `0` Xids):**
- `C4` aggregate dropped **`102.87 -> 97.76 tok/s` (`-5.0%`)**
- `C8` aggregate dropped **`118.18 -> 113.98 tok/s` (`-3.6%`)**
- Cold Prefill (`22K / 90K / 181K`) stayed flat (`1385.8 / 1399.5 / 1390.8` vs `1383.9 / 1403.4 / 1395.3 tok/s`)

**Root Cause:**
1. `TF_GLM_L2PF_PACE_GBPS=0` lets the L2 prefetch stream contend aggressively with LPDDR5x memory bandwidth during active RoCE gathers on `C4`/`C8`, whereas TensorFold's default `pace_gbps=150` avoids contention.
2. `W8A8=1` applies only to `DENSE=q8` prompt dense GEMMs, not `DENSE=q4` (`groups of 64` 4-bit linears).
3. **Verdict:** Keep `L2PF=1` (default `pace_gbps=150`), `CE_EXCHANGE=0`, `W8A8=0`, `ABSORB_MMA=1`.

---

## 4. `KV_SHARD=1` Decode Latency vs. KV Capacity Tradeoff (`R1_engine_knobs`)

**Observed Results (`L0_stock_1104` vs `R1_engine_knobs` with `KV_SHARD=1 CACHE_FIRST=1 PROMPT_CACHE_GIB=6`):**
- **Win:** Shared FP8 KV pool jumped from `5,021` pages (`2.57M` tokens) to **`8,409` pages (`4.31M` tokens)**, and 22K cold prefill rose `+3.0%` (`1,310.7 -> 1,350.0 tok/s`) with `12/12` Suite D parity and bit-exact greedy SHAs.
- **Cost:** Single-stream decode dipped `-2.0%` to `-2.6%` (`code200: 54.39 -> 53.05`, `prose512: 33.47 -> 32.61`, `json384: 66.48 -> 65.14`) due to extra RoCE attention query/output exchanges on remote-owned KV pages.
- **Verdict:** Default to `KV_SHARD=0 CACHE_FIRST=1 PROMPT_CACHE_GIB=6 L2PF=1`; keep `KV_SHARD=1` opt-in for heavy multi-1M-session workloads.
