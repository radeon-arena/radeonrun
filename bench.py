#!/usr/bin/env python3
"""
bench.py — halo-arena benchmark harness.

Drives an already-serving OpenAI-compatible endpoint through a benchmark profile
(see benchmarking/*.yaml) and writes one result JSON. This is the measurement
half of reproducibility: a recipe fixes *how the server is launched*, a profile
fixes *what workload is measured*, and this harness produces the numbers.

For each (depth, pp, tg, concurrency) point it:
  - optionally primes `depth` tokens of context (prefix),
  - issues a warm-up request (discarded),
  - runs `runs` timed streaming requests at the given concurrency,
  - records decode tok/s, prefill tok/s, TTFT (ms) and TPOT (ms) from the
    Server-Sent-Events stream timestamps,
  - reports the median across `runs`.

Usage (standalone):
  python bench.py --base-url http://localhost:8000 --model my-model \
      --profile benchmarking/halo-arena-v1.yaml --out results/run.json

Normally invoked via `run-recipe.py <recipe> --benchmark <profile>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


_PROMPT_CACHE: dict[tuple[str, str, int, str], str] = {}
# Client settings: "completions" (POST /v1/completions with a raw prompt) for llama.cpp and vLLM;
# "chat" (POST /v1/chat/completions, one user message) for servers without the completions
# endpoint, such as Strata. An API key, when set, is sent as a Bearer token on every request.
_CLIENT: dict[str, Any] = {"api": "completions", "api_key": None}


def _headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if _CLIENT.get("api_key"):
        h["Authorization"] = f"Bearer {_CLIENT['api_key']}"
    return h
BENCHMARK_METHODOLOGY = {
    "version": 2,
    "prompt_policy": "server-tokenized-distinct-prefix",
    "timing_window": "completion-requests-only",
    "prompt_tokens_source": "server-usage-or-preflight-tokenize",
}


def _make_prompt(approx_tokens: int, salt: str = "") -> str:
    """Deterministic ~approx_tokens-token English prompt (~9 tokens/sentence).

    Matches the reproduce harness (bench_stream.py) so prefill/decode behavior —
    and therefore the numbers — are comparable to the published leaderboard. A
    degenerate prompt like "token token ..." instead skews tokenization and can
    trigger early EOS, so it is deliberately avoided.
    """
    sentence = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, approx_tokens // 9 + 1)
    marker = ""
    if salt:
        nonce = hashlib.sha256(salt.encode()).hexdigest()[:16]
        marker = f"Benchmark request {nonce}. "
    return f"{marker}{sentence * reps}".strip()


def _token_count(base_url: str, model: str, prompt: str) -> int | None:
    body = json.dumps({"model": model, "prompt": prompt}).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/tokenize",
        data=body,
        headers=_headers(),
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return None
    if "count" in data:
        return int(data["count"])
    tokens = data.get("tokens") or data.get("input_ids")
    return len(tokens) if isinstance(tokens, list) else None


def _make_prompt_bounded(base_url: str, model: str, approx_tokens: int, salt: str = "") -> str:
    key = (base_url.rstrip("/"), model, int(approx_tokens), salt)
    if key in _PROMPT_CACHE:
        return _PROMPT_CACHE[key]

    prompt = _make_prompt(approx_tokens, salt)
    count = _token_count(base_url, model, prompt)
    if count is None or count <= approx_tokens:
        _PROMPT_CACHE[key] = prompt
        return prompt

    # Trim by characters against the server tokenizer. The benchmark's context
    # check already reserves room for decode, so use the requested prompt size.
    target = max(1, approx_tokens)
    lo, hi = 1, len(prompt)
    best = prompt
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = prompt[:mid].rstrip()
        n = _token_count(base_url, model, candidate)
        if n is not None and n <= target:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    _PROMPT_CACHE[key] = best
    return best


def _trim_prompt_to_context(base_url: str, model: str, prompt: str, max_input_tokens: int | None) -> str:
    if max_input_tokens is None:
        return prompt
    count = _token_count(base_url, model, prompt)
    if count is None or count <= max_input_tokens:
        return prompt
    lo, hi = 1, len(prompt)
    best = prompt[:1]
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = prompt[:mid].rstrip()
        n = _token_count(base_url, model, candidate)
        if n is not None and n <= max_input_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _make_measured_prompt(base_url: str, model: str, depth: int, pp: int, tg: int, max_context: int | None = None, salt: str = "") -> str:
    """Build a prompt with a reusable prefix plus a measured suffix.

    When `depth > 0`, the prefix is stable across warm-up and timed requests so
    engines with prefix caching can reuse it. The suffix varies by request/run to
    avoid turning the measured `pp` segment itself into a full-prompt cache hit.
    """
    prefix = _make_prompt_bounded(base_url, model, depth, "shared prefix") if depth > 0 else ""
    suffix = _make_prompt_bounded(base_url, model, pp, salt)
    prompt = f"{prefix}\n{suffix}" if prefix else suffix
    max_input = max_context - tg - 1 if max_context is not None else None
    return _trim_prompt_to_context(base_url, model, prompt, max_input)


def _post_stream_text(base_url: str, model: str, prompt: str, max_tokens: int):
    """Issue one streaming completion; return timing and exact token counts.

    ttft_s    : time to first streamed token.
    decode_s  : first->last token wall time (pure decode window; excludes TTFT
                and the trailing [DONE]/socket-close latency).
    out_tokens: the server's reported completion_tokens when available, else the
                streamed-chunk count.
    prompt_tokens: the server's reported prompt_tokens when available.
    These definitions match reproduce/bench_stream.py so results are comparable.
    """
    chat = _CLIENT.get("api") == "chat"
    payload_in: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
        "ignore_eos": True,                          # force exactly max_tokens of decode
        "stream_options": {"include_usage": True},   # get exact completion_tokens
    }
    if chat:
        payload_in["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload_in["prompt"] = prompt
    body = json.dumps(payload_in).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + ("/v1/chat/completions" if chat else "/v1/completions"),
        data=body,
        headers=_headers(),
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = t0
    n_chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            choices = chunk.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            piece = (choices[0].get("text") if choices else None) or delta.get("content") \
                or delta.get("reasoning_content") or delta.get("reasoning")
            if piece:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                n_chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
    out_tokens = (usage or {}).get("completion_tokens") or n_chunks
    prompt_tokens = (usage or {}).get("prompt_tokens")
    if t_first is None:
        return None, 0.0, 0, prompt_tokens
    return t_first - t0, t_last - t_first, out_tokens, prompt_tokens


def _post_stream(base_url: str, model: str, depth: int, pp: int, tg: int, max_context: int | None = None, salt: str = ""):
    prompt = _make_measured_prompt(base_url, model, depth, pp, tg, max_context, salt)
    return _post_stream_text(base_url, model, prompt, tg)


def _prime_prefix(base_url: str, model: str, depth: int, max_context: int | None = None) -> None:
    if depth <= 0:
        return
    prompt = _make_prompt_bounded(base_url, model, depth, "shared prefix")
    max_input = max_context - 2 if max_context is not None else None
    _post_stream_text(base_url, model, _trim_prompt_to_context(base_url, model, prompt, max_input), 1)


def _run_concurrent(base_url: str, model: str, depth: int, pp: int, tg: int, concurrency: int, prefix_caching: bool, run_id: int, max_context: int | None = None):
    """Run `concurrency` streaming requests in parallel; aggregate metrics."""
    results: list[tuple[float, float, int, int | None]] = []
    lock = threading.Lock()

    if prefix_caching and depth > 0:
        try:
            _prime_prefix(base_url, model, depth, max_context)
        except Exception as exc:  # noqa: BLE001
            print(f"    prefix prime failed: {exc}", file=sys.stderr)

    prompts: list[tuple[str, int | None]] = []
    for worker_id in range(concurrency):
        prompt = _make_measured_prompt(
            base_url,
            model,
            depth,
            pp,
            tg,
            max_context,
            salt=f"d{depth} pp{pp} tg{tg} c{concurrency} run{run_id} worker{worker_id}",
        )
        prompts.append((prompt, _token_count(base_url, model, prompt)))

    def worker(worker_id: int):
        try:
            prompt, preflight_tokens = prompts[worker_id]
            ttft, decode_s, out_tokens, usage_prompt_tokens = _post_stream_text(
                base_url, model, prompt, tg,
            )
            r = (ttft, decode_s, out_tokens, usage_prompt_tokens or preflight_tokens)
            with lock:
                results.append(r)
        except Exception as exc:  # noqa: BLE001 — record failure, keep going
            with lock:
                results.append((float("nan"), float("nan"), 0, None))
            print(f"    request failed: {exc}", file=sys.stderr)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    wall_t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - wall_t0

    ok = [r for r in results if r[2] > 0]
    if not ok:
        return None
    ttfts = [r[0] for r in ok]
    total_out = sum(r[2] for r in ok)
    prompt_tokens = [int(r[3]) for r in ok if r[3] is not None]
    # Aggregate decode throughput = all generated tokens / wall time (= reproduce
    # agg_decode_tps). Per-request decode and TPOT use only the first->last decode
    # window (exclude prefill/TTFT), matching reproduce/bench_stream.py. Aggregate
    # across the concurrent requests with the mean, as reproduce does.
    decode_toks_s = total_out / wall if wall > 0 else 0.0
    per_dec, tpots, prefills = [], [], []
    for _ttft, decode_s, n, _prompt_n in ok:
        if n > 1 and decode_s > 0:
            step_s = decode_s / (n - 1)
            per_dec.append((n - 1) / decode_s)
            tpots.append(step_s * 1000.0)
            prefill_s = _ttft - step_s
            if prefill_s > 0:
                prefills.append(pp / prefill_s)
    return {
        "decode_toks_per_s": round(decode_toks_s, 2),
        "decode_toks_per_s_per_req": round(statistics.mean(per_dec), 2) if per_dec else None,
        "prefill_toks_per_s": round(statistics.mean(prefills), 2) if prefills else None,
        "prompt_tokens": round(statistics.mean(prompt_tokens), 2) if prompt_tokens else None,
        "prompt_tokens_min": min(prompt_tokens) if prompt_tokens else None,
        "prompt_tokens_max": max(prompt_tokens) if prompt_tokens else None,
        "ttft_ms": round(statistics.mean(ttfts) * 1000.0, 2),
        "tpot_ms": round(statistics.mean(tpots), 2) if tpots else None,
        "requests_ok": len(ok),
        "requests_total": len(results),
    }


def _point_required_ctx(depth: int, pp: int, tg: int) -> int:
    return int(depth) + int(pp) + int(tg)


def run_profile(base_url: str, model: str, profile: dict[str, Any], max_context: int | None = None) -> dict[str, Any]:
    args = profile.get("args", {})
    pps = args.get("pp", [512])
    tgs = args.get("tg", [128])
    concs = args.get("concurrency", [1])
    depths = args.get("depth", [0])
    runs = int(args.get("runs", 3))
    warmup = int(args.get("warmup", 1))
    prefix_caching = bool(args.get("prefix_caching", False))

    # Honor an explicit heat-aware schedule if present; otherwise sweep the grid.
    schedule = profile.get("schedule")
    if schedule:
        points = [(int(s["depth"]), int(s["concurrency"])) for s in schedule]
    else:
        points = [(d, c) for d in depths for c in concs]

    measurements = []
    failed_points = 0
    skipped_points = 0
    for depth, conc in points:
        for pp in pps:
            for tg in tgs:
                if max_context is not None and _point_required_ctx(depth, pp, tg) > max_context:
                    print(f"  depth={depth} c={conc} pp={pp} tg={tg}: skipped "
                          f"(requires context >= {_point_required_ctx(depth, pp, tg)}, max_context={max_context})",
                          flush=True)
                    skipped_points += 1
                    continue
                # Warm-up (discarded).
                for warmup_idx in range(warmup):
                    try:
                        if prefix_caching:
                            _prime_prefix(base_url, model, depth, max_context)
                        salt = f"d{depth} pp{pp} tg{tg} c{conc} warmup{warmup_idx}"
                        _post_stream(base_url, model, depth, pp, tg, max_context, salt=salt)
                    except Exception:  # noqa: BLE001
                        pass
                # Timed runs; keep the median point.
                run_results = []
                for run_idx in range(runs):
                    r = _run_concurrent(base_url, model, depth, pp, tg, conc, prefix_caching, run_idx, max_context)
                    if r:
                        run_results.append(r)
                if not run_results:
                    print(f"  depth={depth} c={conc} pp={pp} tg={tg}: all runs failed", file=sys.stderr, flush=True)
                    failed_points += 1
                    continue
                # Median by decode throughput.
                run_results.sort(key=lambda x: x["decode_toks_per_s"])
                med = run_results[len(run_results) // 2]
                med.update({"depth": depth, "concurrency": conc, "pp": pp, "tg": tg})
                measurements.append(med)
                print(f"  depth={depth:6d} c={conc:2d} pp={pp} tg={tg}: "
                      f"decode={med['decode_toks_per_s']:.1f} tok/s "
                        f"ttft={med['ttft_ms']:.0f}ms tpot={med['tpot_ms']}", flush=True)

    return {
        "profile": (profile.get("metadata") or {}).get("name", "unknown"),
        "framework": profile.get("framework", "halo-arena"),
        # Completions runs keep the historical methodology record unchanged; chat runs say so.
        "methodology": BENCHMARK_METHODOLOGY if _CLIENT.get("api") == "completions"
        else {**BENCHMARK_METHODOLOGY, "api": _CLIENT["api"]},
        "measurements": measurements,
        "failed_points": failed_points,
        "skipped_points": skipped_points,
        "max_context": max_context,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="halo-arena benchmark harness")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--profile", required=True, help="benchmark profile YAML")
    ap.add_argument("--out", help="output JSON path (default: stdout)")
    ap.add_argument("--meta", help="extra JSON merged into the result (recipe/gpu info)")
    ap.add_argument("--api", choices=("completions", "chat"), default="completions",
                    help="completions: POST /v1/completions; chat: POST /v1/chat/completions")
    ap.add_argument("--api-key-env", default=None,
                    help="name of an environment variable holding the server's API key (sent as Bearer)")
    ap.add_argument("--max-context", type=int,
                    help="Skip profile points whose depth+pp+tg+cushion exceeds this context limit")
    args = ap.parse_args()
    _CLIENT["api"] = args.api
    if args.api_key_env:
        import os
        _CLIENT["api_key"] = os.environ.get(args.api_key_env) or None

    import yaml
    profile = yaml.safe_load(Path(args.profile).read_text())
    print(f"Benchmarking {args.model} @ {args.base_url} "
          f"with profile {profile.get('metadata', {}).get('name', args.profile)}", flush=True)

    result = run_profile(args.base_url, args.model, profile, max_context=args.max_context)
    if not result.get("measurements") and result.get("skipped_points"):
        print("Benchmark failed: profile has zero points compatible with "
              f"max_context={args.max_context}", file=sys.stderr, flush=True)
        return 1
    if result.get("failed_points"):
        print(f"Benchmark failed: {result['failed_points']} profile points produced no valid runs", file=sys.stderr, flush=True)
        return 1
    if args.meta:
        try:
            result["meta"] = json.loads(args.meta)
        except ValueError:
            result["meta"] = {"raw": args.meta}
    result["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    out_json = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out_json)
        print(f"Wrote {args.out} ({len(result['measurements'])} points)", flush=True)
    else:
        print(out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
