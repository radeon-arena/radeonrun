#!/usr/bin/env python3
"""Watch for other GPU users while a benchmark runs.

`run` samples the processes that hold the GPU (from /sys/class/kfd/kfd/proc, no rocm-smi needed)
and the GPU busy percentage until it is killed. A process counts as ours when it lives in a
container this job created; anything else (another user's llama-server, a host process, an older
container) that holds memory on a card our run uses is foreign. `report` prints what was seen and exits 4 when the host CPU load was high while our server held
the GPU (other jobs on a shared host), and 3 when a foreign process held the
GPU, so the workflow does not publish a result measured on a shared card.

    python3 scripts/gpu_watch.py check          # before: fail if anyone holds the GPU
    python3 scripts/gpu_watch.py run --out /tmp/w.jsonl --since 1764640000 &
    python3 scripts/gpu_watch.py report --out /tmp/w.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pwd
import re
import shlex
import subprocess
import time
from datetime import datetime

KFD = "/sys/class/kfd/kfd/proc"
_created: dict[str, tuple[float | None, str]] = {}


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _container_id(pid: str) -> str | None:
    m = re.search(r"(?:docker[-/]|containerd[-/]|libpod-)([0-9a-f]{64})", _read(f"/proc/{pid}/cgroup"))
    return m.group(1) if m else None


def _container_created(cid: str) -> tuple[float | None, str]:
    """(creation time, name) of a container."""
    if cid in _created:
        return _created[cid]
    docker = shlex.split(os.environ.get("RADEONRUN_DOCKER") or "docker")
    value, name = None, ""
    try:
        out = subprocess.run(docker + ["inspect", "-f", "{{.Created}}|{{.Name}}", cid],
                             capture_output=True, text=True, timeout=20, check=False).stdout.strip()
        stamp, _, name = out.partition("|")
        if stamp:
            stamp = re.sub(r"\.(\d{6})\d*", r".\1", stamp).replace("Z", "+00:00")
            value = datetime.fromisoformat(stamp).timestamp()
    except (OSError, ValueError, subprocess.SubprocessError):
        value = None
    _created[cid] = (value, name.lstrip("/"))
    return _created[cid]


def _user(pid: str) -> str:
    m = re.search(r"^Uid:\s+(\d+)", _read(f"/proc/{pid}/status"), re.M)
    if not m:
        return "?"
    try:
        return pwd.getpwuid(int(m.group(1))).pw_name
    except KeyError:
        return m.group(1)


def sample(since: float) -> dict:
    procs = []
    for path in sorted(glob.glob(f"{KFD}/*")):
        pid = os.path.basename(path)
        if not pid.isdigit():
            continue
        cid = _container_id(pid)
        created, name = _container_created(cid) if cid else (None, "")
        # Our server container is named radeonrun_<recipe> (run-recipe.py). Another user's
        # container started during the run is not ours: counting it once made its cards "our
        # cards" and flagged everyone on them (12-03, R9700).
        ours = bool(cid) and created is not None and created >= since - 5 and name.startswith("radeonrun_")
        gpus = {}
        for f in glob.glob(f"{path}/vram_*"):
            try:
                gpus[os.path.basename(f)[5:]] = int(_read(f).strip() or 0) // (1 << 20)
            except ValueError:
                pass
        procs.append({
            "pid": int(pid), "comm": _read(f"/proc/{pid}/comm").strip() or "?", "user": _user(pid),
            "container": cid[:12] if cid else None, "ours": ours, "vram_mib": sum(gpus.values()),
            "gpus": gpus,
        })
    busy = []
    for f in sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")):
        try:
            busy.append(int(_read(f).strip()))
        except ValueError:
            pass
    return {"t": time.time(), "busy": busy, "procs": procs, "load1": os.getloadavg()[0],
            "ncpu": os.cpu_count() or 1}


def check(args: argparse.Namespace) -> int:
    """Before the run: every process already on the GPU belongs to someone else."""
    if not os.path.isdir(KFD):
        print(f"::warning::{KFD} not found; cannot see which processes hold the GPU")
        return 0
    now = sample(time.time() + 3600)
    if not now["procs"]:
        print(f"gpu check ok: no process holds the GPU; busy % {now['busy']}")
        return 0
    for p in now["procs"]:
        where = f"container {p['container']}" if p["container"] else "host"
        print(f"::error::GPU already in use: pid {p['pid']} {p['comm']} (user {p['user']}, {where}), "
              f"{p['vram_mib']} MiB VRAM")
    return 1


def run(args: argparse.Namespace) -> int:
    while True:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(sample(args.since)) + "\n")
        time.sleep(args.interval)


def report(args: argparse.Namespace) -> int:
    rows = []
    try:
        with open(args.out, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except OSError:
        pass
    if not rows:
        print("gpu watch: no samples recorded")
        return 0
    # On a shared multi-GPU host other users may work on other cards; only a process that holds
    # memory on a card our run uses counts. With no record of our cards, every process counts.
    our_gpus = {g for r in rows for p in r["procs"] if p["ours"] for g, mib in p.get("gpus", {}).items() if mib}
    if not our_gpus and any(len(p.get("gpus", {})) > 1 for r in rows for p in r["procs"]):
        # Multi-GPU host and our server never put memory on a card (it failed before
        # loading): nothing was measured, so other users' cards are not our business.
        print("gpu watch: our server never held GPU memory; other cards not checked")
        return 0
    foreign: dict[tuple, dict] = {}
    for row in rows:
        for p in row["procs"]:
            if p["ours"] or p["vram_mib"] < args.min_mib:
                continue
            # Only memory on our cards counts: a process on another card may keep a small
            # context on every card it can see.
            if our_gpus and sum(mib for g, mib in p.get("gpus", {}).items() if g in our_gpus) < args.min_mib:
                continue
            key = (p["pid"], p["comm"], p["user"], p["container"])
            seen = foreign.setdefault(key, {"first": row["t"], "last": row["t"], "samples": 0, "vram_mib": 0})
            seen["last"] = row["t"]
            seen["samples"] += 1
            seen["vram_mib"] = max(seen["vram_mib"], p["vram_mib"])
    peak = [max((r["busy"][i] for r in rows if len(r["busy"]) > i), default=0)
            for i in range(max(len(r["busy"]) for r in rows))]
    span = rows[-1]["t"] - rows[0]["t"]
    print(f"gpu watch: {len(rows)} samples over {span / 60:.1f} min; peak busy % per GPU: {peak}")
    # Host CPU load while our server holds the GPU (serve + bench, not the download). On the
    # shared eight-card R9700 host another team's jobs push the 1-min load from ~16 to 130-250
    # for a few minutes at a time; llama.cpp concurrency results measured then dropped by up
    # to half (12-04: Qwen4-35B-A3B two-GPU 32 requests 145-150 vs 311 on an idle host).
    loaded = [r for r in rows if "load1" in r and any(p["ours"] and p["vram_mib"] for p in r["procs"])]
    overload = []
    if loaded and args.max_load > 0:
        top = max(loaded, key=lambda r: r["load1"] / r["ncpu"])
        ratio = top["load1"] / top["ncpu"]
        print(f"gpu watch: host 1-min load while serving peaked at {top['load1']:.0f} "
              f"on {top['ncpu']} CPUs ({ratio:.2f} per CPU; limit {args.max_load})")
        if ratio > args.max_load:
            overload = [r for r in loaded if r["load1"] / r["ncpu"] > args.max_load]
    if not foreign and not overload:
        print("gpu watch: no other process used the GPU during the run")
        return 0
    if not foreign:
        print(f"::warning::host CPU load above {args.max_load} per CPU in {len(overload)}/{len(loaded)} "
              "samples while serving; other jobs on this host may have slowed the benchmark")
        return 4
    for (pid, comm, user, cid), s in foreign.items():
        where = f"container {cid}" if cid else "host"
        msg = (f"other GPU process during the run: pid {pid} {comm} (user {user}, {where}), "
               f"{s['samples']}/{len(rows)} samples, up to {s['vram_mib']} MiB VRAM")
        print(f"::warning::{msg}")
    return 3


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--since", type=float, default=time.time())
    r.add_argument("--interval", type=float, default=15)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--min-mib", type=int, default=256,
                   help="ignore other processes holding less memory than this (small helpers)")
    p.add_argument("--max-load", type=float, default=0.5,
                   help="exit 4 when the 1-min load per CPU exceeds this while our server holds the "
                        "GPU (0 disables)")
    sub.add_parser("check")
    args = parser.parse_args()
    return {"run": run, "report": report, "check": check}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
