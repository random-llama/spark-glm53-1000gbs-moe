#!/usr/bin/env python3
"""
Locked L0 -> R4 Benchmark & 12-Prompt Golden Parity Harness for GLM-5.3-Flash (:8898).
Suites:
  A: Greedy (temp=0, thinking off): code200, prose200, prose512 (Maritime), raft, json384, vision_png
  B: Sampled (temp=0.7, thinking on): C1 prose & code tok/s
  C: Concurrency (C4, C8 aggregate decode) & Cold Prefill (8K, 32K, 64K) + MemAvailable/Xids
  D: 12-Prompt Golden Parity (4 executable Python, 3 math, 3 nested tool-call JSON, 1 SQL window, 1 Vision PNG)
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from typing import Any


def make_red_blue_png_b64(w: int = 64, h: int = 64) -> str:
    """Create a minimal deterministic RGB PNG: left half pure red, right half pure blue."""
    raw = bytearray()
    for _ in range(h):
        raw.append(0)
        for x in range(w):
            if x < w // 2:
                raw.extend((255, 0, 0))
            else:
                raw.extend((0, 0, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


RED_BLUE_PNG_B64 = make_red_blue_png_b64()


def post_chat(base_url: str, payload: dict[str, Any], timeout: int = 240, api_key: str = "") -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return body, dt


def post_chat_stream_ttft(base_url: str, payload: dict[str, Any], timeout: int = 300, api_key: str = "") -> dict[str, Any]:
    """Stream SSE to measure accurate TTFT (prefill time) and decode tok/s separately."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    p = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, data=json.dumps(p).encode("utf-8"), headers=headers)
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content_parts.append(c)
                if r:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning_parts.append(r)
    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    decode_s = max(1e-6, total_s - ttft)
    decode_tps = (ct - 1) / decode_s if ct > 1 else (ct / max(1e-6, total_s))
    e2e_tps = ct / max(1e-6, total_s)
    prefill_tps = pt / max(1e-6, ttft) if pt > 0 else 0.0
    text = "".join(content_parts)
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "total_s": round(total_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "prefill_tps": round(prefill_tps, 2),
        "sha8": hashlib.sha256(text.encode("utf-8")).hexdigest()[:8],
        "text_preview": text[:160],
        "reasoning_len": len("".join(reasoning_parts)),
    }


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return m.group(1) if m else text


def run_suite_a(base_url: str, model: str, api_key: str) -> dict[str, Any]:
    cases = [
        ("code200", 200, "Write a clean, self-contained Python implementation of Dijkstra's shortest path algorithm using heapq, with type annotations and docstrings."),
        ("prose200", 200, "Explain how modern solid-state NVMe drives manage wear leveling, garbage collection, and write amplification in clear technical prose."),
        ("prose512", 512, "Write a vivid, historically grounded narrative of a nineteenth-century clipper ship navigating through fog and starlight around Cape Horn."),
        ("raft", 200, "Explain the Raft consensus algorithm clearly, covering leader election, log replication, and safety properties."),
        ("json384", 384, "Return a valid JSON array of 10 synthetic data-center server inventory objects with keys: host_id, rack, cpu_cores, ram_gib, nvme_tb, roce_gbps, status, tags (array of 3 strings). Output JSON only."),
    ]
    out: dict[str, Any] = {}
    # Short warmup first
    post_chat(base_url, {
        "model": model, "temperature": 0, "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    }, api_key=api_key)

    for name, max_tok, prompt in cases:
        res = post_chat_stream_ttft(base_url, {
            "model": model, "temperature": 0, "max_tokens": max_tok,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }, api_key=api_key)
        out[name] = res
        print(f"  [Suite A] {name:10s}: decode={res['decode_tps']:6.2f} tok/s | e2e={res['e2e_tps']:6.2f} tok/s | ct={res['completion_tokens']:3d} | ttft={res['ttft_s']*1000:5.1f}ms | sha={res['sha8']}", flush=True)

    # Vision PNG check
    vis = post_chat_stream_ttft(base_url, {
        "model": model, "temperature": 0, "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "In one short sentence, what color is the left side of this image and what color is the right side?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{RED_BLUE_PNG_B64}"}},
            ],
        }],
    }, api_key=api_key)
    low = vis["text_preview"].lower()
    vis["pass"] = ("red" in low and "blue" in low and "left" in low and "right" in low)
    out["vision_png"] = vis
    print(f"  [Suite A] vision_png: pass={vis['pass']} | decode={vis['decode_tps']:6.2f} tok/s | text={vis['text_preview']!r}", flush=True)
    return out


def run_suite_b(base_url: str, model: str, api_key: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cases = [
        ("c1_prose_think", 256, "Compare why RDMA over Converged Ethernet outperforms TCP for tensor-parallel LLM inference on two unified-memory nodes."),
        ("c1_code_think", 256, "Write a concise Python lock-free ring buffer simulator with producer and consumer methods and explain its memory ordering."),
    ]
    for name, max_tok, prompt in cases:
        res = post_chat_stream_ttft(base_url, {
            "model": model, "temperature": 0.7, "top_p": 0.95, "max_tokens": max_tok,
            "chat_template_kwargs": {"enable_thinking": True, "thinking": True},
            "messages": [{"role": "user", "content": prompt}],
        }, api_key=api_key)
        out[name] = res
        print(f"  [Suite B] {name:15s}: decode={res['decode_tps']:6.2f} tok/s | e2e={res['e2e_tps']:6.2f} tok/s | ct={res['completion_tokens']:3d} | think_chars={res['reasoning_len']}", flush=True)
    return out


def run_concurrency(base_url: str, model: str, n: int, api_key: str) -> dict[str, Any]:
    topics = [
        "the history of celestial navigation across the Pacific Ocean",
        "how high-speed optical fiber transceivers modulate light",
        "the architecture of modern distributed log-structured storage engines",
        "the physics of supersonic laminar boundary layers",
        "how error-correcting LDPC codes protect deep-space radio links",
        "the design of lock-free concurrent hash tables in systems programming",
        "the chemistry of solid-state lithium-metal battery electrolytes",
        "how adaptive optics telescopes cancel atmospheric turbulence",
    ]
    nonce = f"run-{int(time.time() * 1000)}"

    def one(i: int) -> dict[str, Any]:
        payload = {
            "model": model, "temperature": 0, "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
            "messages": [{"role": "user", "content": f"[{nonce}-s{i}] Write a clear technical overview of {topics[i % len(topics)]}."}],
        }
        return post_chat_stream_ttft(base_url, payload, api_key=api_key)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(one, range(n)))
    wall_s = time.perf_counter() - t0
    total_ct = sum(r["completion_tokens"] for r in results)
    agg_tps = total_ct / max(1e-6, wall_s)
    mean_stream_tps = sum(r["decode_tps"] for r in results) / len(results)
    res = {
        "streams": n,
        "total_completion_tokens": total_ct,
        "wall_s": round(wall_s, 3),
        "agg_tps": round(agg_tps, 2),
        "per_stream_agg_div_n": round(agg_tps / n, 2),
        "mean_stream_decode_tps": round(mean_stream_tps, 2),
    }
    print(f"  [Suite C] C{n}: agg={res['agg_tps']:6.2f} tok/s (agg/{n}={res['per_stream_agg_div_n']:.2f} | mean={res['mean_stream_decode_tps']:.2f}) | total_ct={total_ct} | wall={wall_s:.2f}s", flush=True)
    return res


def run_cold_prefill(base_url: str, model: str, target_k: int, api_key: str) -> dict[str, Any]:
    # ~4 chars per token; use unique nonce per chunk so prefix cache is strictly cold (0 cached)
    nonce = f"pf{target_k}k-{int(time.time() * 1000)}"
    target_words = int(target_k * 760)
    vocab = ["telemetry", "kernel", "bandwidth", "scheduler", "matrix", "pipeline", "latency", "throughput",
             "coherent", "dispatch", "vector", "routing", "memory", "cluster", "optical", "fabric"]
    words = [f"{nonce}"] + [f"{vocab[(i * 7 + target_k) % len(vocab)]}_{i % 997}" for i in range(target_words)]
    text = " ".join(words)
    prompt = f"Read the following unique telemetry stream ({nonce}) and answer with the single word ACKNOWLEDGE.\n\n{text}\n\nAnswer:"
    res = post_chat_stream_ttft(base_url, {
        "model": model, "temperature": 0, "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }, timeout=360, api_key=api_key)
    print(f"  [Suite C] Prefill {target_k:2d}K: pt={res['prompt_tokens']:6d} | cached={res['cached_tokens']:5d} | ttft={res['ttft_s']:6.2f}s | prefill={res['prefill_tps']:7.1f} tok/s", flush=True)
    return res


def run_suite_d(base_url: str, model: str, api_key: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    def ask_text(prompt: str, max_tokens: int = 512) -> str:
        body, _ = post_chat(base_url, {
            "model": model, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }, api_key=api_key)
        return ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    # 1-4: Executable Python
    py_tests = [
        (
            "py_1_merge_intervals",
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals and returns them sorted. Output only Python code in a ```python block.",
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n",
        ),
        (
            "py_2_lru_cache",
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returning -1 if absent), and `put(self, key: int, value: int) -> None` in O(1) time. Output only Python code in a ```python block.",
            "c = LRUCache(2)\nc.put(1, 10); c.put(2, 20); assert c.get(1) == 10\nc.put(3, 30); assert c.get(2) == -1\nc.put(4, 40); assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40\n",
        ),
        (
            "py_3_topo_sort",
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a valid topological order of nodes 0..n-1 for directed edges (u, v), or [] if a cycle exists. Output only Python code in a ```python block.",
            "ord1 = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\n"
            "assert len(ord1) == 4 and set(ord1) == {0,1,2,3} and ord1.index(0) < ord1.index(1) and ord1.index(0) < ord1.index(2) and ord1.index(1) < ord1.index(3) and ord1.index(2) < ord1.index(3)\n"
            "assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []\n",
        ),
        (
            "py_4_longest_palindrome",
            "Write a Python function `longest_palindrome(s: str) -> str` returning the longest palindromic substring of `s`. Output only Python code in a ```python block.",
            "assert longest_palindrome('babad') in ('bab', 'aba')\n"
            "assert longest_palindrome('cbbd') == 'bb'\n"
            "assert longest_palindrome('racecar') == 'racecar'\n"
            "assert longest_palindrome('a') == 'a'\n",
        ),
    ]
    for pid, prompt, test_code in py_tests:
        txt = ask_text(prompt, 512)
        code = extract_code_block(txt)
        ok, err = False, ""
        try:
            ns: dict[str, Any] = {}
            exec(compile(code, f"<{pid}>", "exec"), ns)
            exec(compile(test_code, f"<{pid}_test>", "exec"), ns)
            ok = True
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        results.append({"id": pid, "pass": ok, "error": err, "sha8": hashlib.sha256(txt.encode()).hexdigest()[:8]})
        print(f"  [Suite D] {pid:24s}: {'PASS' if ok else 'FAIL'} {err}", flush=True)

    # 5-7: Multi-step Math
    math_tests = [
        ("math_5_avg_speed", "A train travels from City A to City B at 60 km/h and returns along the same route at 90 km/h. What is the exact average speed for the entire round trip in km/h? End with `FINAL: <number>`.", r"\b72(?:\.0+)?\b"),
        ("math_6_linear_sys", "Solve the system of equations: 3x + 2y = 23 and 5x - y = 21. Give the exact values of x and y. End with `FINAL: x=<x>, y=<y>`.", r"x\s*=\s*5\b.*y\s*=\s*4\b"),
        ("math_7_probability", "An urn holds 8 red balls and 4 blue balls. Two balls are drawn without replacement. What is the exact probability both are red as a simplified fraction? End with `FINAL: <num>/<den>`.", r"\b14\s*/\s*33\b"),
    ]
    for pid, prompt, pat in math_tests:
        txt = ask_text(prompt, 384)
        ok = bool(re.search(pat, txt, re.I | re.S))
        results.append({"id": pid, "pass": ok, "sha8": hashlib.sha256(txt.encode()).hexdigest()[:8], "preview": txt[-120:]})
        print(f"  [Suite D] {pid:24s}: {'PASS' if ok else 'FAIL'}", flush=True)

    # 8-10: Nested Tool-Call JSON
    tool_tests = [
        (
            "tool_8_weather",
            "Check the weather in Austin, TX in Celsius.",
            [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "units"],
                    },
                },
            }],
            lambda name, args: name == "get_weather" and "austin" in str(args.get("city", "")).lower() and str(args.get("units", "")).lower() == "celsius",
        ),
        (
            "tool_9_nested_query",
            "Query the `orders` table for rows where status equals 'paid' and total is greater than 500, limit 25.",
            [{
                "type": "function",
                "function": {
                    "name": "query_database",
                    "description": "Run structured query with nested filter objects",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "table": {"type": "string"},
                            "filters": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"field": {"type": "string"}, "op": {"type": "string"}, "value": {}},
                                    "required": ["field", "op", "value"],
                                },
                            },
                            "limit": {"type": "integer"},
                        },
                        "required": ["table", "filters", "limit"],
                    },
                },
            }],
            lambda name, args: name == "query_database" and args.get("table") == "orders" and isinstance(args.get("filters"), list) and len(args["filters"]) >= 2 and int(args.get("limit", 0)) == 25,
        ),
        (
            "tool_10_nested_deploy",
            "Schedule a deployment of service `billing-api` to `staging` with rollback enabled and error threshold 2.5 percent.",
            [{
                "type": "function",
                "function": {
                    "name": "schedule_deployment",
                    "description": "Schedule a service deployment with nested rollback configuration",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "env": {"type": "string"},
                            "rollback": {
                                "type": "object",
                                "properties": {"enabled": {"type": "boolean"}, "threshold_pct": {"type": "number"}},
                                "required": ["enabled", "threshold_pct"],
                            },
                        },
                        "required": ["service", "env", "rollback"],
                    },
                },
            }],
            lambda name, args: name == "schedule_deployment" and args.get("service") == "billing-api" and args.get("env") == "staging" and isinstance(args.get("rollback"), dict) and args["rollback"].get("enabled") is True and abs(float(args["rollback"].get("threshold_pct", 0)) - 2.5) < 0.01,
        ),
    ]
    for pid, prompt, tools, validator in tool_tests:
        body, _ = post_chat(base_url, {
            "model": model, "temperature": 0, "max_tokens": 256,
            "tools": tools, "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }, api_key=api_key)
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls") or []
        ok, err, parsed_tc = False, "", None
        try:
            if not tcs:
                err = "no tool_calls returned"
            else:
                fn = tcs[0].get("function") or {}
                tname = fn.get("name")
                targs = json.loads(fn.get("arguments") or "{}")
                parsed_tc = {"name": tname, "arguments": targs}
                ok = bool(validator(tname, targs))
                if not ok:
                    err = f"validator failed on {parsed_tc}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        results.append({"id": pid, "pass": ok, "error": err, "tool_call": parsed_tc})
        print(f"  [Suite D] {pid:24s}: {'PASS' if ok else 'FAIL'} {err}", flush=True)

    # 11: SQL Window Query
    sql_txt = ask_text(
        "Write a PostgreSQL query on table `sales(dept_id, sale_date, revenue)` that computes, per department ordered by `sale_date`, "
        "both a 7-row moving average of `revenue` (current row and 6 preceding rows) and the department's `RANK()` by `revenue` descending. Output SQL only.",
        384,
    )
    sql_up = sql_txt.upper()
    sql_ok = ("OVER" in sql_up and "PARTITION BY" in sql_up and "ORDER BY" in sql_up
              and "6 PRECEDING" in sql_up and "RANK()" in sql_up and "AVG(" in sql_up)
    results.append({"id": "sql_11_window", "pass": sql_ok, "sha8": hashlib.sha256(sql_txt.encode()).hexdigest()[:8]})
    print(f"  [Suite D] {'sql_11_window':24s}: {'PASS' if sql_ok else 'FAIL'}", flush=True)

    # 12: Vision PNG
    body, _ = post_chat(base_url, {
        "model": model, "temperature": 0, "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What color is the left half and what color is the right half of this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{RED_BLUE_PNG_B64}"}},
            ],
        }],
    }, api_key=api_key)
    vtxt = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    vlow = vtxt.lower()
    vok = ("red" in vlow and "blue" in vlow and "left" in vlow and "right" in vlow)
    results.append({"id": "vision_12_png", "pass": vok, "text": vtxt[:120]})
    print(f"  [Suite D] {'vision_12_png':24s}: {'PASS' if vok else 'FAIL'} | {vtxt[:80]!r}", flush=True)

    passed = sum(1 for r in results if r["pass"])
    return {"passed": passed, "total": len(results), "items": results}


def collect_cluster_health(worker_ssh: str) -> dict[str, Any]:
    def mem_gib(cmd: list[str]) -> float | None:
        try:
            out = subprocess.check_output(cmd, text=True, timeout=10)
            for ln in out.splitlines():
                if ln.startswith("MemAvailable:"):
                    return round(int(ln.split()[1]) / (1024 * 1024), 2)
        except Exception:
            return None
        return None

    def xid_count(cmd: list[str]) -> int:
        try:
            out = subprocess.check_output(cmd, text=True, timeout=10, stderr=subprocess.DEVNULL)
            return sum(1 for ln in out.splitlines() if "xid" in ln.lower())
        except Exception:
            return 0

    return {
        "spark1_mem_avail_gib": mem_gib(["cat", "/proc/meminfo"]),
        "spark2_mem_avail_gib": mem_gib(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", worker_ssh, "cat /proc/meminfo"]),
        "spark1_xids_30m": xid_count(["journalctl", "-k", "--since", "30 minutes ago", "--no-pager"]),
        "spark2_xids_30m": xid_count(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", worker_ssh, "journalctl -k --since '30 minutes ago' --no-pager"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8898/v1")
    ap.add_argument("--model", default="GLM-5.3-Flash")
    ap.add_argument("--label", default="L0_stock_1104")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", default="randomllama@<ROCE_IP>")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-concurrency", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("TENSORFOLD_API_KEY", "")
    print(f"=== Running GLM-5.3-Flash Suite [{args.label}] against {args.base_url} ({args.model}) ===", flush=True)
    t_start = time.time()

    health_pre = collect_cluster_health(args.worker)
    suite_a = run_suite_a(args.base_url, args.model, api_key)
    suite_b = run_suite_b(args.base_url, args.model, api_key)

    suite_c: dict[str, Any] = {}
    if not args.skip_concurrency:
        suite_c["C4"] = run_concurrency(args.base_url, args.model, 4, api_key)
        suite_c["C8"] = run_concurrency(args.base_url, args.model, 8, api_key)
    if not args.skip_prefill:
        suite_c["prefill_8k"] = run_cold_prefill(args.base_url, args.model, 8, api_key)
        suite_c["prefill_32k"] = run_cold_prefill(args.base_url, args.model, 32, api_key)
        suite_c["prefill_64k"] = run_cold_prefill(args.base_url, args.model, 64, api_key)

    suite_d = run_suite_d(args.base_url, args.model, api_key)
    health_post = collect_cluster_health(args.worker)

    receipt = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": args.base_url,
        "model": args.model,
        "duration_s": round(time.time() - t_start, 1),
        "health_pre": health_pre,
        "health_post": health_post,
        "suite_a": suite_a,
        "suite_b": suite_b,
        "suite_c": suite_c,
        "suite_d": suite_d,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"=== DONE [{args.label}] in {receipt['duration_s']}s | Suite D: {suite_d['passed']}/{suite_d['total']} | Xids: s1={health_post['spark1_xids_30m']} s2={health_post['spark2_xids_30m']} | Saved: {args.out} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
