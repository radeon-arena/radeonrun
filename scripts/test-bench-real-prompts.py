#!/usr/bin/env python3
"""The real-prompts framework against a fake llama.cpp-style chat server."""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bench", ROOT / "bench.py")
assert SPEC and SPEC.loader
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

SEEN: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):  # quiet
        pass

    def do_GET(self):  # /metrics: not a vLLM server
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        assert self.path == "/v1/chat/completions"
        # Short answers for "explain", so a task may end before max_tokens.
        n = 5 if "TCP" in body["messages"][0]["content"] else 8
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(n):
            chunk = {"choices": [{"delta": {"content": f"t{i} "}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        final = {"choices": [], "usage": {"completion_tokens": n, "prompt_tokens": 70},
                 "timings": {"draft_n": 10, "draft_n_accepted": 6}}
        self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    profile = yaml.safe_load((ROOT / "benchmarking" / "halo-arena-chat512-v1.yaml").read_text())
    profile["args"]["concurrency"] = [1, 4]
    profile["args"]["runs"] = 2
    result = bench.run_real_prompts(url, "m", profile)
    server.shutdown()

    assert result["framework"] == "real-prompts"
    assert result["profile"] == "halo-arena-chat512-v1"
    assert result["failed_points"] == 0
    c1, c4 = result["measurements"]
    assert (c1["concurrency"], c4["concurrency"]) == (1, 4)
    assert c1["tg"] == 512 and c1["depth"] == 0 and "pp" not in c1
    assert c1["requests_total"] == 4 and c4["requests_total"] == 4
    assert set(c1["tasks"]) == {"code", "prose", "explain", "sql"}
    assert c1["tasks"]["explain"]["tokens"] == 5 and c1["tasks"]["code"]["tokens"] == 8
    assert c1["output_tokens"] == 8 * 3 + 5
    assert c1["acceptance"] == {"source": "llama.cpp timings", "draft_tokens": 40,
                                "accepted_tokens": 24, "rate": 0.6}
    assert len(c1["decode_toks_per_s_runs"]) == 2
    assert c1["prompt_tokens"] == 70
    # Requests: chat API, thinking off, greedy, no ignore_eos, max 512 tokens, distinct prefixes.
    timed = SEEN[1:]
    assert len(timed) == 2 * 4 + 2 * 4
    for body in timed:
        assert body["max_tokens"] == 512 and body["temperature"] == 0.0
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "ignore_eos" not in body
    c4_prompts = [b["messages"][0]["content"] for b in timed[-4:]]
    assert sorted(p.split(". ", 1)[0] for p in c4_prompts) == [f"Request {i}" for i in range(1, 5)]
    print("real-prompts tests ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
