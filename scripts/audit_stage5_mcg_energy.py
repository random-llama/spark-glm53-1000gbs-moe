#!/usr/bin/env python3
"""Offline 42-layer MoE router energy (sum w^2) & EXL3 MCG width auditor for GLM-5.3-Flash."""
import argparse, json, re, struct, time
from pathlib import Path
import numpy as np

def read_safetensor(path: Path, name: str):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[name]
        dtype, shape = info["dtype"], info["shape"]
        s0, s1 = info["data_offsets"]
        f.seek(8 + hlen + s0)
        raw = f.read(s1 - s0)
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    gate_keys = {int(m.group(1)): k for k in wmap if (m := re.search(r"layers\.(\d+)\.mlp\.gate\.weight$", k))}
    emb_name = next(k for k in wmap if "embed_tokens.weight" in k)
    with open(model_dir / wmap[emb_name], "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        vocab, hidden = hdr[emb_name]["shape"]
        s0 = hdr[emb_name]["data_offsets"][0]
        tok_ids = np.sort(np.random.default_rng(42).choice(min(vocab, 100000), size=512, replace=False))
        X = np.zeros((512, hidden), dtype=np.float32)
        for i, tid in enumerate(tok_ids):
            f.seek(8 + hlen + s0 + int(tid) * hidden * 2)
            X[i] = (np.frombuffer(f.read(hidden * 2), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    X /= np.sqrt(np.mean(X * X, axis=1, keepdims=True) + 1e-6)
    stats = []
    t0 = time.time()
    for li in sorted(gate_keys):
        if li >= 45:
            continue
        gk = gate_keys[li]
        bk = gk.replace(".weight", ".e_score_correction_bias")
        W = read_safetensor(model_dir / wmap[gk], gk)
        B = read_safetensor(model_dir / wmap[bk], bk) if bk in wmap else np.zeros(W.shape[0], dtype=np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(X @ W.T, -30, 30)))
        topk = np.argpartition(-(probs + B[None, :]), 8, axis=1)[:, :8]
        ws = probs[np.arange(512)[:, None], topk]
        ws /= np.sum(ws, axis=1, keepdims=True) + 1e-8
        e = np.zeros(W.shape[0], dtype=np.float64)
        for r in range(512):
            for k in range(8):
                e[int(topk[r, k])] += float(ws[r, k] ** 2)
        es_desc = np.sort(e)[::-1]
        tot = float(np.sum(es_desc)) + 1e-12
        es_asc = np.sort(e)
        n = len(es_asc)
        gini = float((2.0 * np.sum(np.arange(1, n + 1) * es_asc) / (n * tot)) - (n + 1) / n)
        stats.append({"layer": li, "top48": round(float(np.sum(es_desc[:48]) / tot), 4), "top64": round(float(np.sum(es_desc[:64]) / tot), 4), "gini": round(gini, 4)})
    out = {"elapsed_s": round(time.time() - t0, 2), "layers": len(stats), "mean_top48": round(sum(s["top48"] for s in stats)/len(stats), 4), "mean_top64": round(sum(s["top64"] for s in stats)/len(stats), 4), "mean_gini": round(sum(s["gini"] for s in stats)/len(stats), 4), "per_layer": stats}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_layer"}))

if __name__ == "__main__":
    main()
