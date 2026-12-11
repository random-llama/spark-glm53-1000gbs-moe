# Credits & Upstream Provenance

This repository delivers clean-room CUDA kernel extensions, TensorFold engine patches, negative-result postmortems, and reference deployment recipes for running **GLM-5.3-Flash (EXL3 4-bit, non-abliterated)** on **2x NVIDIA DGX Spark (GB10, `sm_121a`)** over RoCE v2 ConnectX-7.

## Upstream Standing-On-Shoulders
- **Mia's AI Lab (`MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104`):** Base 2x DGX Spark Docker/TensorFold stack (`6c55c20`, TensorFold `81de26f6` + 16 engine patches, RoCE v2 all-gather, `KV_SHARD`, `L2PF`, `ABSORB_MMA`, and `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold@76c0b5173166`).
- **ExLlamaV3 (Turboderp):** EXL3 `mcg` trellis encoding and grouped CUDA expert kernels.
- **Zhipu AI / Z.ai:** GLM-5.3-Flash (`E=288`, `K=8` + 1 shared expert, 42 MoE layers `L3..44`, MTP `L45`, 1M context, native vision).
- **incoai (`incoai/GLM-5.3-Flash-DFlash2`):** Optional speculative DFlash2 drafter (`CC BY-NC-ND 4.0`, non-commercial; never redistributed in this repository).
- **ReceiptBench (`receiptbench.dev`):** Standardized reproducible hardware & serving receipt verification.
