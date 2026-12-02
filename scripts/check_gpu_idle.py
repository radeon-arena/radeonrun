#!/usr/bin/env python3
"""Check that Radeon GPUs are free before a benchmark, or pick free ones.

Default: fail when any of the first --expected-gpus GPUs is busy (use above --max-use %).

--pick N: shared hosts have other users on some cards; choose N GPUs that are idle (use at or
below --max-use % and VRAM allocated at or below --max-vram %), print them as the last line
(e.g. "4,5"), and fail when fewer than N are free.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys


def gpu_use_values(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"GPU use \(%\):\s*(\d+)", text)]


def indexed(text: str, label: str) -> dict[int, int]:
    pattern = r"GPU\[(\d+)\]\s*:\s*" + re.escape(label) + r":\s*(\d+)"
    return {int(i): int(v) for i, v in re.findall(pattern, text)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-use", type=int, default=10)
    parser.add_argument("--max-vram", type=int, default=5)
    parser.add_argument("--expected-gpus", type=int, default=1)
    parser.add_argument("--pick", type=int, default=0)
    args = parser.parse_args()

    probe = subprocess.run(
        ["rocm-smi", "--showuse", "--showmemuse"], capture_output=True, text=True, timeout=60,
        check=False,
    )
    if probe.returncode != 0:
        print(probe.stderr.strip() or "rocm-smi --showuse failed", file=sys.stderr)
        return 2

    if args.pick:
        use = indexed(probe.stdout, "GPU use (%)")
        vram = indexed(probe.stdout, "GPU Memory Allocated (VRAM%)")
        status = ", ".join(f"GPU{i}={use[i]}%/{vram.get(i, '?')}%vram" for i in sorted(use))
        print(f"GPU state: {status}", file=sys.stderr)
        free = [i for i in sorted(use) if use[i] <= args.max_use and vram.get(i, 0) <= args.max_vram]
        if len(free) < args.pick:
            print(f"need {args.pick} free GPU(s), only {len(free)} free: {free}", file=sys.stderr)
            return 1
        chosen = free[:args.pick]
        print(f"picked GPU(s) {chosen}", file=sys.stderr)
        print(",".join(map(str, chosen)))
        return 0

    values = gpu_use_values(probe.stdout)
    if len(values) < args.expected_gpus:
        print(
            f"expected at least {args.expected_gpus} GPUs, found {len(values)} in rocm-smi output",
            file=sys.stderr,
        )
        return 2
    busy = [(index, value) for index, value in enumerate(values[:args.expected_gpus]) if value > args.max_use]
    if busy:
        print(
            "GPU workload already active: "
            + ", ".join(f"GPU{index}={value}%" for index, value in busy),
            file=sys.stderr,
        )
        return 1
    print("GPU idle check ok: " + ", ".join(f"GPU{index}={value}%" for index, value in enumerate(values[:args.expected_gpus])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
