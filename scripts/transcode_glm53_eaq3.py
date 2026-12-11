#!/usr/bin/env python3
"""
Parallel 2-Spark EXL3 MCG 4-bit -> 3-bit Interior-Layer Transcoder for GLM-5.3-Flash (EAQ-3.21).

Protects:
  - Early dense & MoE layers (L0..L5)
  - All DFlash2 speculative tap layers ({5, 14, 24, 33, 42})
  - Final MoE layers (L42..L44) and MTP layer (L45)
  - All shared_experts, attention, norms, embeddings, lm_head, vision, suh/svh scales

Transcodes ONLY routed experts (.mlp.experts.{eid}.{gate,up,down}_proj.trellis)
in the 33 interior non-tap MoE layers {6..13, 15..23, 25..32, 34..41} from 4-bit (k2=8, dim2=64)
to 3-bit (k2=6, dim2=48) using libmcg_transcode_fast.so (sm_121a register-parallel Beam-32 Viterbi).
Preserves uniform layer width (3-bit) so TensorFold's fast fused exl3_prompt k2=6 kernel runs at 100%.
"""
import argparse
import ctypes
import json
import math
import os
import re
import shutil
import struct
import sys
import time

TARGET_LAYERS = set(
    list(range(6, 14)) + list(range(15, 24)) + list(range(25, 33)) + list(range(34, 42))
)
EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.trellis$")


def is_target_key(key: str) -> bool:
    m = EXPERT_RE.match(key)
    return bool(m and int(m.group(1)) in TARGET_LAYERS)


def transcode_shard(lib, src_path: str, dst_path: str, batch_tiles: int = 524288):
    with open(src_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        raw = f.read()

    meta = hdr.get("__metadata__")
    keys = [k for k in hdr.keys() if k != "__metadata__"]
    keys.sort(key=lambda k: hdr[k]["data_offsets"][0])

    tgt_keys = [k for k in keys if is_target_key(k)]
    if not tgt_keys:
        if os.path.exists(dst_path):
            os.remove(dst_path)
        os.link(src_path, dst_path)
        return {"linked": True, "mats": 0, "tiles": 0, "err_sq": 0.0, "ref_sq": 0.0, "dot": 0.0, "saved_bytes": 0}

    # Verify all target tensors are 4-bit I16 [*, *, 64]
    new_blobs = {}
    t_err_sq = 0.0
    t_ref_sq = 0.0
    t_dot = 0.0
    total_tiles = 0
    saved_bytes = 0

    # Group target tensors into GPU batches for max occupancy
    cur_keys = []
    cur_bufs = []
    cur_tile_counts = []
    cur_tiles = 0

    def flush_batch():
        nonlocal t_err_sq, t_ref_sq, t_dot, cur_keys, cur_bufs, cur_tile_counts, cur_tiles
        if not cur_keys:
            return
        src_buf = bytearray()
        for b in cur_bufs:
            src_buf.extend(b)
        nt = cur_tiles
        dst_buf = bytearray(nt * 96)
        src_c = (ctypes.c_char * len(src_buf)).from_buffer(src_buf)
        dst_c = (ctypes.c_char * len(dst_buf)).from_buffer(dst_buf)
        stats_c = (ctypes.c_double * 3)()
        rc = lib.transcode_mcg_fast_batch(
            ctypes.addressof(src_c), ctypes.addressof(dst_c), int(nt), 3, ctypes.addressof(stats_c)
        )
        if rc != 0:
            raise RuntimeError(f"transcode_mcg_fast_batch failed rc={rc} on {src_path}")
        t_err_sq += float(stats_c[0])
        t_ref_sq += float(stats_c[1])
        t_dot += float(stats_c[2])
        mv_dst = memoryview(dst_buf)
        off_t = 0
        for k, tc in zip(cur_keys, cur_tile_counts):
            new_blobs[k] = bytes(mv_dst[off_t * 96 : (off_t + tc) * 96])
            off_t += tc
        cur_keys, cur_bufs, cur_tile_counts, cur_tiles = [], [], [], 0

    mv_raw = memoryview(raw)
    for k in tgt_keys:
        info = hdr[k]
        shape = info["shape"]
        if info["dtype"] != "I16" or len(shape) != 3 or shape[2] != 64:
            raise ValueError(f"Unexpected tensor format for {k}: {info}")
        s0, s1 = info["data_offsets"]
        nbytes = s1 - s0
        tc = nbytes // 128  # 32 u32 = 128 bytes per 4-bit tile
        cur_keys.append(k)
        cur_bufs.append(mv_raw[s0:s1])
        cur_tile_counts.append(tc)
        cur_tiles += tc
        total_tiles += tc
        saved_bytes += tc * 32  # 128 -> 96 bytes/tile
        if cur_tiles >= batch_tiles:
            flush_batch()
    flush_batch()

    # Build new safetensors header & contiguous payload
    out_hdr = {}
    if meta is not None:
        out_hdr["__metadata__"] = meta
    offset = 0
    out_chunks = []
    for k in keys:
        info = dict(hdr[k])
        if k in new_blobs:
            blob = new_blobs[k]
            info["shape"] = [info["shape"][0], info["shape"][1], 48]
            info["data_offsets"] = [offset, offset + len(blob)]
            out_chunks.append(blob)
            offset += len(blob)
        else:
            s0, s1 = info["data_offsets"]
            blob = memoryview(raw)[s0:s1]
            info["data_offsets"] = [offset, offset + (s1 - s0)]
            out_chunks.append(blob)
            offset += (s1 - s0)
        out_hdr[k] = info

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = dst_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in out_chunks:
            f.write(ch)
    os.replace(tmp_path, dst_path)
    return {
        "linked": False,
        "mats": len(tgt_keys),
        "tiles": total_tiles,
        "err_sq": t_err_sq,
        "ref_sq": t_ref_sq,
        "dot": t_dot,
        "saved_bytes": saved_bytes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--lib", default="/path/to/glm53-lab/kernels/libmcg_transcode_fast.so")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--prepare-meta", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    lib = ctypes.CDLL(args.lib)
    lib.transcode_mcg_fast_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.transcode_mcg_fast_batch.restype = ctypes.c_int

    idx_path = os.path.join(args.src, "model.safetensors.index.json")
    idx_data = json.load(open(idx_path))
    all_shards = sorted(set(idx_data["weight_map"].values()))

    # Identify which shards contain target tensors so we balance load evenly across ranks!
    touched_shards = []
    untouched_shards = []
    for sh in all_shards:
        sh_keys = [k for k, v in idx_data["weight_map"].items() if v == sh]
        if any(is_target_key(k) for k in sh_keys):
            touched_shards.append(sh)
        else:
            untouched_shards.append(sh)

    # Link untouched shards on rank 0 (or both ranks locally)
    for sh in untouched_shards:
        sp = os.path.join(args.src, sh)
        dp = os.path.join(args.dst, sh)
        if not os.path.exists(dp):
            os.link(sp, dp)

    # Copy non-safetensors metadata files locally
    if args.prepare_meta:
        for fn in os.listdir(args.src):
            if fn.endswith(".safetensors") or fn.startswith("."):
                continue
            sp = os.path.join(args.src, fn)
            dp = os.path.join(args.dst, fn)
            if os.path.isfile(sp):
                shutil.copy2(sp, dp)
        # Update config.json avg_bits cleanly while preserving bits=4 for TensorFold admit()
        cfg_p = os.path.join(args.dst, "config.json")
        if os.path.exists(cfg_p):
            cfg = json.load(open(cfg_p))
            qc = cfg.get("quantization_config", {})
            qc["avg_bits"] = 3.21
            qc["bits"] = 4
            qc["eaq_protected_layers"] = [3, 4, 5, 14, 24, 33, 42, 43, 44, 45]
            cfg["quantization_config"] = qc
            json.dump(cfg, open(cfg_p, "w"), indent=2)

    my_shards = [sh for i, sh in enumerate(touched_shards) if i % args.world == args.rank]
    print(
        f"[rank {args.rank}/{args.world}] total_shards={len(all_shards)} "
        f"untouched={len(untouched_shards)} touched={len(touched_shards)} assigned={len(my_shards)}",
        flush=True,
    )

    t_start = time.perf_counter()
    tot_tiles = 0
    tot_err = 0.0
    tot_ref = 0.0
    tot_dot = 0.0
    tot_saved = 0

    for i, sh in enumerate(my_shards, 1):
        sp = os.path.join(args.src, sh)
        dp = os.path.join(args.dst, sh)
        if os.path.exists(dp) and os.path.getsize(dp) < os.path.getsize(sp):
            print(f"[rank {args.rank}] [{i}/{len(my_shards)}] SKIP already transcoded {sh}", flush=True)
            continue
        t0 = time.perf_counter()
        res = transcode_shard(lib, sp, dp)
        dt = time.perf_counter() - t0
        tot_tiles += res["tiles"]
        tot_err += res["err_sq"]
        tot_ref += res["ref_sq"]
        tot_dot += res["dot"]
        tot_saved += res["saved_bytes"]
        sqnr = 10.0 * math.log10(res["ref_sq"] / max(res["err_sq"], 1e-30)) if res["tiles"] else 0.0
        elapsed = time.perf_counter() - t_start
        eta_min = (elapsed / i) * (len(my_shards) - i) / 60.0
        print(
            f"[rank {args.rank}] [{i}/{len(my_shards)}] {sh}: mats={res['mats']} tiles={res['tiles']:,} "
            f"dt={dt:.1f}s ({res['tiles']/max(dt,1e-6)/1e3:.0f}K/s) SQNR={sqnr:.2f}dB "
            f"saved={res['saved_bytes']/1e6:.1f}MB ETA={eta_min:.1f}m",
            flush=True,
        )

    tot_dt = time.perf_counter() - t_start
    g_sqnr = 10.0 * math.log10(tot_ref / max(tot_err, 1e-30)) if tot_tiles else 0.0
    out_sq = max(2.0 * tot_dot - tot_ref + tot_err, 1e-30)
    g_cos = tot_dot / math.sqrt(max(tot_ref * out_sq, 1e-30)) if tot_tiles else 1.0
    print(
        f"[rank {args.rank}] DONE in {tot_dt/60:.2f} min: tiles={tot_tiles:,} "
        f"rate={tot_tiles/max(tot_dt,1e-6)/1e3:.1f}K/s SQNR={g_sqnr:.2f}dB cos={g_cos:.5f} "
        f"saved={tot_saved/1e9:.2f}GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
