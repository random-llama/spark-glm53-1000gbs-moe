# Negative Results & Falsified Hypotheses (GLM-5.3-Flash on 2x DGX Spark)

Every failed or reverted experiment in this project is documented here with exact measured numbers and root causes so other researchers do not burn GPU hours rediscovering the same dead ends.

---

## 1. Unsupervised Mid-Stack Speculative Row Pruning (`IG-DREM` at `L16` and `L18`) — REVERTED

**Hypothesis:** On GLM-5.3-Flash (`42` MoE layers `L3..44`, `+7.06 ms/row` marginal decode cost), evaluating a zero-sync linear survival probe over router entropy, top-1 probability, top-1/top-2 gap, relative draft position, and RMS residual norm at Layer 16 or Layer 18 (`TF_BEAST_IGDREM_CUT=16|18`) and masking dead speculative rows via `pick = -1, wts = 0.0f` for downstream MoE layers would cut wasted draft-tail reads without breaking CUDA Graphs or causing host sync.

**Observed Results (on top of `R2d_hybrid` Free-Ride Coal, `0` Xids across all runs):**

| Config | `code200` | `prose200` | `prose512` | `raft` | `json384` | `C4` agg | `C8` agg | Geomean | Suite D (12-prompt) | Xids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R2d_hybrid` (`IGDREM=0`, winner) | 66.88 | 47.89 | 35.06 | 48.61 | 86.96 | 78.51 | 99.86 | **62.49** | **12/12 PASS** | 0 |
| `R3a_igdrem_L18` (`cut=18, tau=0.45`) | 67.21 | 41.74 | 34.57 | 48.47 | 68.56 | 76.94 | 94.61 | 58.50 (-6.4%) | **8/12 FAIL** | 0 |
| `R3b_igdrem_L16` (`cut=16, tau=0.50`) | 61.68 | 45.97 | 34.35 | 46.83 | 80.65 | 78.66 | 97.85 | 60.10 (-3.8%) | **7/12 FAIL** | 0 |

**Root Cause:**
1. **Zero Xids / 100% Kernel Safety:** The zero-sync device mask, `pick = -1`, and `if (w == 0.0f) continue` guard in `tf_glm_combine` executed cleanly across 300+ requests with zero CUDA errors or Xids.
2. **Algorithmic Failure Mode:** Zeroing routed experts (`L17..44`) on a speculative row `r` does *not* remove row `r` from Attention, Shared Expert, or the Layer-44 LM Head. Whenever the unsupervised mid-stack entropy probe triggers a false negative on a speculative token that *would* have been accepted by the target model, stripping its routed experts corrupts its Layer-44 verification logits, causing both false rejections (shrinking DFlash2 accepted length and reducing net throughput by `-3.8%` to `-6.4%`) and Python delimiter syntax errors (`SyntaxError` on `py_1..py_4`, dropping Suite D to `7/12` and `8/12`).
3. **Verdict:** Permanently disabled by default (`TF_BEAST_IGDREM_CUT=0`). Mid-stack row exit requires a supervised acceptance head calibrated on exact `(h_L, L44_accept)` labels and high recall (`>= 99%`) before it can beat Free-Ride Coalescing.

---

## 2. Static Cold-Expert 3-Bit `MCG` Re-Quantization From 4-Bit EXL3 Without BF16 Hessian Calibration — SKIPPED

**Hypothesis:** Porting our DeepSeek-V4.1-Flash `EAQ-2.16` hot/cold mixed-bitwidth expert tiering to GLM-5.3-Flash (`E=288`) using TensorFold `1104` Patch `0001`'s native per-expert whole-bit `mcg` width tables (`k2 in {2,4,6,8,...}`).

**Empirical Audit (`benchmarks/R4_eaq_prefill.json`, all 42 MoE layers `L3..44`):**
- Checkpoint `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold@76c0b5173166` stores all 288 routed experts at uniform `4.0 bpw` (`k2 = 8`, `mcg` codebook).
- Across 42 MoE layers (`L3..44`), empirical router energy `sum(w^2)` shows:
  - **Top-48 / 288 experts (16.7%):** `49.6%` of total energy
  - **Top-64 / 288 experts (22.2%):** `60.2%` of total energy
  - **Top-96 / 288 experts (33.3%):** `76.5%` of total energy
  - **Mean Gini:** `0.570`
- **Why Skipped (Not Forced):**
  1. Re-quantizing already-4-bit `mcg` trellises down to 3-bit `mcg` without the original ~190+ GB unquantized BF16/FP8 master checkpoint and Hessian calibration compounds quantization noise (`sqrt(sigma_4^2 + sigma_3^2)`).
  2. GLM-5.3-Flash's `Top-64` energy concentration (`60.2%`) is flatter than DeepSeek-V4.1-Flash's steeper hot-expert tail, so dropping `224/288` experts to naive 3-bit without BF16 Hessian EAQ risks silent tool-calling and Python regressions.
  3. Proper mixed `3b/4b` `mcg` quantization for GLM-5.3-Flash should be run directly from the unquantized BF16/FP8 upstream weights (which TensorFold `1104` already reads natively via `k2` width tables).

---

## 3. `KV_SHARD=1` Decode Latency vs. KV Capacity Tradeoff (`R1_engine_knobs`)

**Observed Results (`L0_stock_1104` vs `R1_engine_knobs` with `KV_SHARD=1 CACHE_FIRST=1 PROMPT_CACHE_GIB=6`):**
- **Win:** Shared FP8 KV pool jumped from `5,021` pages (`2.57M` tokens) to **`8,409` pages (`4.31M` tokens — 4x full 1M requests simultaneously)**, and 22K cold prefill rose `+3.0%` (`1,310.7 -> 1,350.0 tok/s`) with `12/12` Suite D parity and bit-exact greedy SHAs.
- **Cost:** Single-stream decode dipped `-2.0%` to `-2.6%` (`code200: 54.39 -> 53.05`, `prose512: 33.47 -> 32.61`, `json384: 66.48 -> 65.14`) due to the extra RoCE attention query/output exchange on remote-owned KV pages (`owner_layers: 11`).
- **Decision:** Default our throughput-max profiles to `KV_SHARD=0 CACHE_FIRST=1 PROMPT_CACHE_GIB=6 L2PF=1` (`2.37M` KV tokens = 2x 1M contexts, zero decode tax), and keep `KV_SHARD=1` documented as an opt-in knob for heavy multi-1M-session workloads.
