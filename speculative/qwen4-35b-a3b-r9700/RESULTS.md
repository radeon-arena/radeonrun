# Qwen4-35B-A3B speculative decoding on R9700, real prompts (2026-12-07)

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
| Radiance 2.6.0, IQ4R-V4, 1 GPU | off | 115.2 | 301.1 | 684.4 | 944.7 | — |
| Radiance 2.6.0, IQ4R-V4, 1 GPU | DFlash2, 3 tokens (model card) | 239.3 | 437.5 | 941.0 | 1,349.2 | 0.63 |
| Radiance 2.6.0, IQ4R-V4, 1 GPU | DFlash2 (`auto`) | 267.0 | 390.6 | 845.7 | 1,172.5 | 0.42 |

One request by task (code / prose / explanation / SQL), tok/s:

- Radiance with DFlash2: 449.4 / 204.2 / 243.6 / 484.8 (off: 184–185 for all four).
- llama.cpp with MTP: 95.3 / 69.5 / 82.5 / 96.7 (off: about 60 for all four).
- Radiance IQ4R-V4 on one GPU, 3 draft tokens: 286.0 / 171.2 / 199.6 / 279.0; `auto`:
  348.8 / 138.3 / 185.3 / 376.3 (off: about 115 for all four).

The one-GPU rows (2026-12-07, `run-spec-1gpu.sh`, a reader's setup from r/ROCm) use the
author's `StillDeadcode/qwen4-35b-a3b-iqr-v4` container at d9d4be8 with tp 1, the n-gram
table on disk and int8 KV. `auto` drafts 7 tokens: it wins on code and SQL, where most
drafts are accepted, and loses on prose; 3 tokens (the model card's setting) is better
under load. The leaderboard row for the same card with drafting off is
`results/r9700/qwen4-35b-a3b-iq4r-v4-radiance-r9700.json`.

These numbers are not comparable with the leaderboard: different prompts, 512 instead of
128 output tokens, and the chat API. Radiance reports llama.cpp-style `timings`, so the
acceptance source in its JSON reads "llama.cpp timings".

The DFlash2 run measured with the leaderboard profile was removed from `results/r9700/`:
its repeated prompt let the drafter guess almost every token, so it overstated the speedup.

## Four R9700s, and llama.cpp on one R9700 (2026-12-08)

Measured with the `halo-arena-chat512-v1` profile, which packages the same four tasks; the
result files are in `results/r9700/` and on the leaderboard under tg512. "1 request" is the
median of the four tasks, as above (the leaderboard's figure at concurrency 1 is the total
output over the total time, which is lower).

Radiance 2.6.0, IQ8R, tp 4 (launch `r9700-radiance-4gpu`): int8 KV, the n-gram table pinned in
host RAM, 32 slots, 32K context. The setup follows a reader's four-card server (r/LocalLLaMA,
12-06), who compared the same four DFlash2 settings.

| DFlash2 | 1 request | 4 | 16 | 32 | Draft acceptance (1 request) |
|---|---|---|---|---|---|
| off | 219.4 | 631.8 | 1,397.2 | 1,881.3 | — |
| 7 tokens, fixed window (`auto`) | 504.3 | 687.8 | 1,266.0 | 1,803.6 | 0.33 |
| 3 tokens, fixed window | 447.8 | 835.9 | 1,491.2 | 2,165.9 | 0.56 |
| 3 tokens, adaptive window | 449.4 | 820.6 | 1,690.3 | 2,184.9 | 0.58 |
| 7 tokens, adaptive window | 514.8 | 771.4 | 1,534.9 | 2,211.4 | 0.48 |

One request by task (code / prose / explanation / SQL), tok/s:

- off: 219.3 / 211.9 / 219.6 / 219.5
- 7 tokens, fixed window: 650.7 / 255.3 / 357.9 / 673.9
- 3 tokens, fixed window: 522.6 / 299.7 / 373.0 / 524.9
- 3 tokens, adaptive window: 525.2 / 301.1 / 373.7 / 526.8
- 7 tokens, adaptive window: 643.8 / 296.1 / 385.8 / 664.2

With the default (7 tokens, fixed window) the totals at 16 and 32 requests are below drafting
off; the other three settings are above it at every load. The two-card pair of this profile
(`qwen4-35b-a3b-iq8r-*-chat512-r9700-2gpu.json`) was measured on a different host, so it is not
a two-card versus four-card comparison; there the default stays ahead of drafting off at every
load.

llama.cpp 59b7165, UD-Q4_K_M on one card (launches `r9700-llamacpp-59b7165-1gpu` and
`r9700-llamacpp-59b7165-1gpu-spec`), measured on a different host from the one-GPU Radiance
rows above:

| Speculative | 1 request | 4 | 16 | 32 | Draft acceptance (1 request) |
|---|---|---|---|---|---|
| off | 62.8 | 177.7 | 333.9 | 411.3 | — |
| MTP draft | 94.8 | 166.4 | 270.8 | 245.5 | 0.46 |
