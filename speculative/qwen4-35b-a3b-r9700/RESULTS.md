# Qwen4-35B-A3B speculative decoding on two R9700s, real prompts (2026-12-07)

Run with `run-spec.sh` on two Radeon AI PRO R9700 (gfx1201). Client: `spec_bench.py`,
four real tasks (code, prose, explanation, SQL), chat API, thinking off, greedy, up to
512 output tokens. One request: each task three times, median per task, then the median
of the four tasks. Concurrency 4/16/32: total output tokens over wall time.

Weights are checked against the Hugging Face sha256 values in `models.sha256`.

| Case | Speculative | 1 request | 4 | 16 | 32 | Draft acceptance |
|---|---|---|---|---|---|---|
| Radiance 2.6.0, IQ8R, tp 2 | off | 184.6 | 415.4 | 872.9 | 1,198.6 | — |
| Radiance 2.6.0, IQ8R, tp 2 | DFlash2 (`auto`) | 346.5 | 486.6 | 934.7 | 1,408.8 | 0.41 |
| llama.cpp, UD-Q4_K_M, 2 GPUs | off | 59.8 | 176.1 | 339.7 | 469.0 | — |
| llama.cpp, UD-Q4_K_M, 2 GPUs | MTP draft | 88.9 | 169.3 | 323.2 | 377.7 | 0.50 |

One request by task (code / prose / explanation / SQL), tok/s:

- Radiance with DFlash2: 449.4 / 204.2 / 243.6 / 484.8 (off: 184–185 for all four).
- llama.cpp with MTP: 95.3 / 69.5 / 82.5 / 96.7 (off: about 60 for all four).

These numbers are not comparable with the leaderboard: different prompts, 512 instead of
128 output tokens, and the chat API. Radiance reports llama.cpp-style `timings`, so the
acceptance source in its JSON reads "llama.cpp timings".

The DFlash2 run measured with the leaderboard profile was removed from `results/r9700/`:
its repeated prompt let the drafter guess almost every token, so it overstated the speedup.
