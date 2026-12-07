#!/usr/bin/env python3
"""A model spec's `draft` is staged with the model and rendered into the serve command."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from radeonrun_config import load_run_config  # noqa: E402

SPEC = importlib.util.spec_from_file_location("run_recipe", ROOT / "run-recipe.py")
assert SPEC and SPEC.loader
rr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rr)


def main() -> int:
    # Draft in the model's own repo: follows the model's pinned revision, lands in its directory.
    same = load_run_config("qwen4-35b-a3b-ud-q4-k-m-mtp-llamacpp-chat512-halo")
    draft = rr._draft_recipe(same)
    assert draft and draft["source"] == same["source"]
    assert draft["model_revision"] == same["model_revision"]
    repo, include, dest, _rev = rr._fetch_plan(draft)
    assert include == "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" and dest.name == "Qwen4-35B-A3B"
    assert "-md /models/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp" in same["command"]
    assert same["metadata"]["quantization"] == "UD-Q4_K_M + MTP"

    # Draft in its own repo: no revision inherited.
    other = load_run_config("minicpm5-2b-q8-0-dspark-llamacpp-chat512-w7900")
    draft = rr._draft_recipe(other)
    assert draft["source"] == "openbmb/MiniCPM5-2B-DSpark-GGUF" and draft["model_revision"] is None
    assert other["command"].rstrip().endswith("-md /models/MiniCPM5-2B-DSpark/MiniCPM5-2.6B-DSpark.gguf")

    # Drafting off and MTP layers inside the model file: nothing extra to stage.
    off = load_run_config("minicpm5-2b-q8-0-llamacpp-chat512-w7900")
    assert rr._draft_recipe(off) is None and "-md" not in off["command"] and "spec" not in off["command"]
    inside = load_run_config("ling-3.0-flash-q4-k-m-mtp-llamacpp-chat512-halo")
    assert rr._draft_recipe(inside) is None and inside["command"].rstrip().endswith("--spec-type draft-mtp")
    print("draft model staging ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
