#!/usr/bin/env python3
"""Speculative-decoding benchmark client (same harness for spec on and off).

Why not the leaderboard profile: halo-arena-v1 repeats "The quick brown fox..." and decodes
greedily, so a drafter guesses almost every token and speculative decoding looks far better
than on real text. Here every request is a real task (code or prose), chat API, thinking off,
greedy, up to --max-tokens output tokens.

Per request: decode tok/s = (completion_tokens - 1) / (last token time - first token time).
Per concurrency point: aggregate tok/s = all completion tokens / wall time of the batch,
plus the median per-request decode rate.
Draft acceptance: llama.cpp from the final chunk's `timings` (draft_n / draft_n_accepted);
vLLM from the /metrics counters before and after each point.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import statistics
import time
import urllib.request

PROMPTS = {
    "code": "Write a complete Python implementation of an LRU cache class with get/put in O(1), "
            "using a dict and a doubly linked list, followed by pytest unit tests covering eviction "
            "order and capacity edge cases. Output only code.",
    "prose": "Write a 700-word essay about how the printing press changed Europe between 1450 and "
             "1600, covering religion, science, and literacy. Use plain paragraphs, no headings.",
    "explain": "Explain step by step how TCP congestion control works, covering slow start, "
               "congestion avoidance, fast retransmit and fast recovery. Use short paragraphs.",
    "sql": "Write a PostgreSQL schema for a small online bookstore (authors, books, customers, "
           "orders, order items, reviews) with primary and foreign keys, then five example "
           "queries with a one-line comment each. Output only SQL.",
}


def post_stream(url: str, model: str, prompt: str, max_tokens: int, extra: dict) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    usage = timings = None
    pieces = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.time()
                    first = first or now
                    last = now
                    pieces += 1
    n = (usage or {}).get("completion_tokens") or pieces
    dec = (n - 1) / (last - first) if first and last and last > first and n > 1 else None
    return {"t0": t0, "first": first, "last": last, "end": time.time(), "tokens": n,
            "ttft_ms": round((first - t0) * 1000, 1) if first else None,
            "decode_tps": round(dec, 2) if dec else None, "timings": timings}


def vllm_counters(url: str) -> dict:
    try:
        txt = urllib.request.urlopen(url + "/metrics", timeout=30).read().decode()
    except Exception:
        return {}
    out = {}
    for key in ("spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total",
                "spec_decode_num_drafts_total"):
        vals = [float(m.group(1)) for m in re.finditer(rf"^vllm:{key}(?:{{[^}}]*}})?\s+([0-9.eE+-]+)$",
                                                          txt, re.M)]
        if vals:
            out[key] = sum(vals)
    return out


def acceptance(results: list[dict], before: dict, after: dict) -> dict | None:
    dn = sum((r.get("timings") or {}).get("draft_n", 0) or 0 for r in results)
    da = sum((r.get("timings") or {}).get("draft_n_accepted", 0) or 0 for r in results)
    if dn:
        return {"source": "llama.cpp timings", "draft": dn, "accepted": da, "rate": round(da / dn, 3)}
    if before and after:
        d = after.get("spec_decode_num_draft_tokens_total", 0) - before.get("spec_decode_num_draft_tokens_total", 0)
        a = after.get("spec_decode_num_accepted_tokens_total", 0) - before.get("spec_decode_num_accepted_tokens_total", 0)
        steps = after.get("spec_decode_num_drafts_total", 0) - before.get("spec_decode_num_drafts_total", 0)
        if d:
            res = {"source": "vllm /metrics", "draft": d, "accepted": a, "rate": round(a / d, 3)}
            if steps:
                res["mean_accepted_per_step"] = round(a / steps, 3)
            return res
    return None


def point(url, model, conc, prompts, max_tokens, extra):
    jobs = []
    for i in range(conc):
        kind = prompts[i % len(prompts)]
        jobs.append((kind, f"Request {i + 1}. " + PROMPTS[kind]))
    before = vllm_counters(url)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        res = list(ex.map(lambda j: post_stream(url, model, j[1], max_tokens, extra), jobs))
    wall = time.time() - t0
    after = vllm_counters(url)
    for (kind, _), r in zip(jobs, res):
        r["kind"] = kind
    toks = sum(r["tokens"] for r in res)
    decs = [r["decode_tps"] for r in res if r["decode_tps"]]
    return {"concurrency": conc, "wall_s": round(wall, 2), "tokens": toks,
            "aggregate_tps": round(toks / wall, 2),
            "median_request_decode_tps": round(statistics.median(decs), 2) if decs else None,
            "acceptance": acceptance(res, before, after),
            "requests": [{k: r[k] for k in ("kind", "tokens", "ttft_ms", "decode_tps")} for r in res]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--conc", default="1,4,16,32")
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    model = a.model or json.load(urllib.request.urlopen(a.url + "/v1/models"))["data"][0]["id"]
    post_stream(a.url, model, "Say hello in one short sentence.", 32, extra)  # warm-up
    out = {"tag": a.tag, "model": model, "max_tokens": a.max_tokens, "single": {}, "points": []}
    # One request at a time, per prompt type, median of --runs.
    for kind in PROMPTS:
        runs = []
        for _ in range(a.runs):
            p = point(a.url, model, 1, [kind], a.max_tokens, extra)
            runs.append(p)
        decs = sorted(r["median_request_decode_tps"] for r in runs if r["median_request_decode_tps"])
        acc = [r["acceptance"]["rate"] for r in runs if r["acceptance"]]
        out["single"][kind] = {"decode_tps_median": decs[len(decs) // 2] if decs else None,
                               "decode_tps_runs": decs, "tokens": runs[0]["tokens"],
                               "acceptance_rate_median": statistics.median(acc) if acc else None}
        print(f"[{a.tag}] c=1 {kind}: {out['single'][kind]}", flush=True)
    for c in [int(x) for x in a.conc.split(",") if int(x) > 1]:
        runs = [point(a.url, model, c, list(PROMPTS), a.max_tokens, extra) for _ in range(max(1, a.runs - 1))]
        best = sorted(runs, key=lambda r: r["aggregate_tps"])[len(runs) // 2]
        best["aggregate_tps_runs"] = [r["aggregate_tps"] for r in runs]
        out["points"].append(best)
        print(f"[{a.tag}] c={c}: aggregate {best['aggregate_tps']} tok/s, median request "
              f"{best['median_request_decode_tps']}, acceptance {best['acceptance']}", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{a.tag}] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
