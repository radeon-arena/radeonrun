#!/usr/bin/env python3
"""Focused regression tests for --visible-devices GPU pinning."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("run_recipe", ROOT / "run-recipe.py")
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def recipe(gpu_count: int, tp: int) -> dict:
    """A resolved recipe shaped like the ones run-recipe.py builds."""
    return {
        "env": {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"},
        "_launch": {
            "topology": {"node_count": 1, "gpu_count": gpu_count, "tensor_parallel_size": tp},
            "env": {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"},
        },
    }


def rejects(spec: str, gpu_count: int) -> str:
    try:
        runner._apply_visible_devices(recipe(gpu_count, gpu_count), spec)
    except ValueError as exc:
        return str(exc)
    raise AssertionError(f"expected {spec!r} to be rejected for gpu_count={gpu_count}")


def main() -> int:
    # A vLLM TP2 run pinned away from a busy GPU rewrites both env scopes. ROCR
    # selects the physical agents; HIP indexes into that filtered set.
    tp2 = recipe(2, 2)
    runner._apply_visible_devices(tp2, "2,3")
    for scope in (tp2, tp2["_launch"]):
        assert scope["env"]["ROCR_VISIBLE_DEVICES"] == "2,3", scope
        assert scope["env"]["HIP_VISIBLE_DEVICES"] == "0,1", scope

    # llama.cpp splits layers instead of sharding, so gpu_count may exceed tp.
    # A non-contiguous pin must still leave every device visible to HIP.
    multi = recipe(3, 1)
    runner._apply_visible_devices(multi, " 0 , 2 , 3 ")
    assert multi["env"]["ROCR_VISIBLE_DEVICES"] == "0,2,3", multi
    assert multi["env"]["HIP_VISIBLE_DEVICES"] == "0,1,2", multi

    # A Vulkan launch is pinned by handing the container only the render nodes of the picked
    # cards: Vulkan orders cards by PCI address, HIP by KFD node (first node is the CPU).
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for node, (simd, minor) in enumerate([(0, 0), (128, 128), (128, 129), (128, 131)]):
            folder = Path(tmp) / str(node)
            folder.mkdir()
            (folder / "properties").write_text(f"cpu_cores_count 0\nsimd_count {simd}\ndrm_render_minor {minor}\n")
        assert runner._render_nodes(["0", "2"], tmp) == ["/dev/dri/renderD128", "/dev/dri/renderD131"]
        try:
            runner._render_nodes(["3"], tmp)
        except ValueError as exc:
            assert "not one of the 3 GPU(s)" in str(exc)
        else:
            raise AssertionError("an index past the last GPU must be rejected")
        vulkan = recipe(1, 1)
        vulkan["_launch"]["backend"] = "Vulkan"
        for scope in (vulkan, vulkan["_launch"]):
            scope["env"] = {"GGML_VK_VISIBLE_DEVICES": "0"}
        real = runner._render_nodes
        runner._render_nodes = lambda devices: real(devices, tmp)
        try:
            runner._apply_visible_devices(vulkan, "2")
        finally:
            runner._render_nodes = real
        assert vulkan["_dri_devices"] == ["/dev/dri/renderD131"], vulkan
        for scope in (vulkan, vulkan["_launch"]):
            assert scope["env"] == {"GGML_VK_VISIBLE_DEVICES": "0"}, scope

    # The device count must match what the launch topology declares.
    assert "declares 1" in rejects("0,2", 1)
    assert "declares 2" in rejects("3", 2)
    assert "no GPU indices given" in rejects(" , ", 1)

    print("visible device pinning ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
