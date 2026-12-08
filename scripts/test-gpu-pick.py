#!/usr/bin/env python3
"""Regression test: check_gpu_idle.py --pick answers in HIP / ROCr indices, not rocm-smi's."""
from __future__ import annotations

import argparse
import contextlib
import io
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import check_gpu_idle as gpu  # noqa: E402

# r9700x4 on 2026-12-08: rocm-smi lists the cards by PCI address (03, 23, c3, f3), KFD and so
# HIP / ROCr as f3, 03, 23, c3. Another user's process holds the card at PCI 03.
SMI = "".join(
    f"GPU[{i}]\t\t: GUID:\t\t{guid}\n"
    f"GPU[{i}]\t\t: GPU use (%): {use}\n"
    f"GPU[{i}]\t\t: GPU Memory Allocated (VRAM%): {vram}\n"
    for i, (guid, use, vram) in enumerate([("40263", 3, 54), ("17758", 0, 0), ("52503", 0, 0), ("55555", 0, 0)]))
ORDER = {"55555": 0, "40263": 1, "17758": 2, "52503": 3}


def picked(smi_text: str, held: dict[int, int], reserved: set[int], count: int) -> tuple[int, str]:
    gpu.smi = lambda: subprocess.CompletedProcess([], 0, smi_text, "")
    gpu.kfd_order = lambda: ORDER
    gpu.kfd_held = lambda min_mib=256: held
    gpu.reserved_gpus = lambda: reserved
    gpu.held_by_manual_run = lambda: None
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = gpu.pick(argparse.Namespace(pick=count, samples=1, max_use=10, max_vram=5))
    return rc, out.getvalue().strip()


def main() -> int:
    assert gpu.hip_index(SMI, ORDER) == {0: 1, 1: 2, 2: 3, 3: 0}
    # The other user's card is HIP 1 and HIP 3 is reserved: HIP 0 and 2 are free.
    assert picked(SMI, {1: 16473}, {3}, 2) == (0, "0,2")
    assert picked(SMI, {1: 16473}, {3}, 3) == (1, "")
    # A card busy without a KFD process (Vulkan) is excluded under its HIP index as well.
    vulkan = SMI.replace("GPU[1]\t\t: GPU use (%): 0", "GPU[1]\t\t: GPU use (%): 99")
    assert picked(vulkan, {}, set(), 2) == (0, "0,3")
    # No GUID lines: indices are taken as rocm-smi gives them, as before.
    plain = "".join(line + "\n" for line in SMI.splitlines() if "GUID" not in line)
    assert gpu.hip_index(plain, ORDER) == {}
    assert picked(plain, {1: 16473}, {3}, 1) == (0, "2")
    # A GUID that KFD does not list: no partial renumbering.
    assert gpu.hip_index(SMI.replace("52503", "1"), ORDER) == {}
    print("gpu pick tests ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
