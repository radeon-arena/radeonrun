#!/usr/bin/env python3
"""Check that Radeon GPUs are free before a benchmark, or pick free ones.

Default: fail when any of the first --expected-gpus GPUs is busy (use above --max-use %).

--pick N: shared hosts have other users on some cards; choose N GPUs that are idle (use at or
below --max-use %, VRAM allocated at or below --max-vram %, no process holding memory on it, in
every one of --samples readings 2 s apart), print them as the last line (e.g. "6,7"), and fail
when fewer than N are free. Cards are taken from the highest index down. Indices are the ones
HIP / ROCr use (ROCR_VISIBLE_DEVICES), not rocm-smi's.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import time


def gpu_use_values(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"GPU use \(%\):\s*(\d+)", text)]


def indexed(text: str, label: str) -> dict[int, int]:
    pattern = r"GPU\[(\d+)\]\s*:\s*" + re.escape(label) + r":\s*(\d+)"
    return {int(i): int(v) for i, v in re.findall(pattern, text)}


def smi() -> subprocess.CompletedProcess:
    return subprocess.run(
        ["rocm-smi", "--showuse", "--showmemuse", "--showid"], capture_output=True, text=True,
        timeout=60, check=False,
    )


def kfd_order() -> dict[str, int]:
    """KFD gpu_id -> device index as HIP / ROCr number the cards (KFD topology node order)."""
    nodes = []
    for path in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/gpu_id"):
        try:
            gid = open(path).read().strip()
        except OSError:
            continue
        if gid and gid != "0":
            nodes.append((int(path.split("/")[-2]), gid))
    return {gid: i for i, (_n, gid) in enumerate(sorted(nodes))}


def hip_index(text: str, order: dict[str, int]) -> dict[int, int]:
    """rocm-smi index -> HIP / ROCr index, from the GUID lines of `rocm-smi --showid`.

    rocm-smi numbers the cards by PCI address, HIP and ROCr by KFD topology node, and the two
    differ on multi-GPU hosts: on r9700x4 rocm-smi 0,1,2,3 are HIP 1,2,3,0, so another user's
    card (rocm-smi 0) made the free HIP 0 look busy and two-card runs never found two cards.
    The GUID rocm-smi prints is the card's KFD gpu_id. Empty when a card cannot be matched.
    """
    guid = {int(i): g for i, g in re.findall(r"GPU\[(\d+)\]\s*:\s*GUID:\s*(\d+)", text)}
    hip = {i: order[g] for i, g in guid.items() if g in order}
    return hip if guid and len(set(hip.values())) == len(guid) else {}


def kfd_held(min_mib: int = 256) -> dict[int, int]:
    """HIP / ROCr index -> MiB held by processes, from /sys/class/kfd (sees every user's processes)."""
    index = kfd_order()
    held: dict[int, int] = {}
    for path in glob.glob("/sys/class/kfd/kfd/proc/*/vram_*"):
        gid = os.path.basename(path)[5:]
        try:
            mib = int(open(path).read().strip() or 0) >> 20
        except (OSError, ValueError):
            continue
        if gid in index and mib >= min_mib:
            held[index[gid]] = held.get(index[gid], 0) + mib
    return held


def reserved_gpus() -> set[int]:
    """GPUs another team reserves on this host and that must never be picked.

    RADEONRUN_EXCLUDE_GPUS (comma-separated HIP indices) plus the card a host-level
    ci-gpu-guard protects: on R9700-Workstation-SH (runner r9700x4) /etc/ci-gpu-guard.conf
    reserves HIP 3 for FlyDSL CI and its daemon SIGKILLs any other process on that card,
    while the card itself looks idle to rocm-smi.
    """
    out = {int(x) for x in re.findall(r"\d+", os.environ.get("RADEONRUN_EXCLUDE_GPUS", ""))}
    try:
        text = open("/etc/ci-gpu-guard.conf", encoding="utf-8").read()
    except OSError:
        text = ""
    for key in ("allowed_hip", "fallback_hip"):
        m = re.search(rf"^\s*{key}\s*=\s*([\d,\s]+)$", text, re.M)
        if m:
            out |= {int(x) for x in re.findall(r"\d+", m.group(1))}
    return out


def held_by_manual_run() -> str | None:
    """A manual benchmark on this host (outside CI) can hold the whole host: it writes its PID
    as the first word of /tmp/radeonrun-hold (RADEONRUN_HOLD_FILE). While that PID lives, CI
    picks no card and waits, so the two never measure at the same time."""
    path = os.environ.get("RADEONRUN_HOLD_FILE", "/tmp/radeonrun-hold")
    try:
        text = open(path, encoding="utf-8").read().strip()
    except OSError:
        return None
    pid = text.split()[0] if text else ""
    if pid.isdigit() and os.path.exists(f"/proc/{pid}"):
        return text
    return None


def pick(args: argparse.Namespace) -> int:
    """Choose idle GPUs: low use and VRAM in every one of several samples, no process holding
    memory on them, taken from the highest index down (other users tend to start at GPU0)."""
    hold = held_by_manual_run()
    if hold:
        print(f"host held by a manual benchmark ({hold}); not picking any card", file=sys.stderr)
        return 1
    busy: set[int] = set()
    seen: set[int] = set()
    for attempt in range(args.samples):
        probe = smi()
        if probe.returncode != 0:
            print(probe.stderr.strip() or "rocm-smi failed", file=sys.stderr)
            return 2
        use = indexed(probe.stdout, "GPU use (%)")
        vram = indexed(probe.stdout, "GPU Memory Allocated (VRAM%)")
        to_hip = hip_index(probe.stdout, kfd_order())
        if set(to_hip) == set(use):
            use = {to_hip[i]: v for i, v in use.items()}
            vram = {to_hip[i]: v for i, v in vram.items() if i in to_hip}
        held = kfd_held()
        seen |= set(use)
        status = ", ".join(f"GPU{i}={use[i]}%/{vram.get(i, '?')}%vram/{held.get(i, 0)}MiB" for i in sorted(use))
        print(f"GPU state (use/vram/held by processes): {status}", file=sys.stderr)
        busy |= {i for i in use if use[i] > args.max_use or vram.get(i, 0) > args.max_vram or i in held}
        if attempt + 1 < args.samples:
            time.sleep(2)
    reserved = reserved_gpus()
    if reserved & seen:
        print(f"reserved by another team on this host, never picked: GPU{sorted(reserved & seen)}",
              file=sys.stderr)
    free = sorted(seen - busy - reserved, reverse=True)
    if len(free) < args.pick:
        print(f"need {args.pick} free GPU(s), only {len(free)} free: {sorted(free)}", file=sys.stderr)
        return 1
    chosen = sorted(free[:args.pick])
    print(f"picked GPU(s) {chosen}", file=sys.stderr)
    print(",".join(map(str, chosen)))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-use", type=int, default=10)
    parser.add_argument("--max-vram", type=int, default=5)
    parser.add_argument("--expected-gpus", type=int, default=1)
    parser.add_argument("--pick", type=int, default=0)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    if args.pick:
        return pick(args)

    probe = smi()
    if probe.returncode != 0:
        print(probe.stderr.strip() or "rocm-smi --showuse failed", file=sys.stderr)
        return 2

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
