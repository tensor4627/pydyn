"""Verify a wheel installation without importing a sibling pyGAS checkout."""
import argparse
import importlib.abc
import json
from pathlib import Path
import sys


class RejectLegacyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"base", "entrypoints", "tools"}:
            raise ImportError(f"Legacy top-level pyGAS import is forbidden: {fullname}")
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("installation", type=Path)
    p.add_argument("artifact", type=Path, help="Existing two-carbon static fixture .pt2")
    args = p.parse_args()
    target = args.installation.resolve()
    sys.path.insert(0, str(target))
    sys.meta_path.insert(0, RejectLegacyImports())
    import pydyn.sampling
    assert Path(pydyn.sampling.__file__).is_relative_to(target)
    assert "torch" not in sys.modules
    import torch
    from pydyn.sampling import BiasRuntime, SamplingConfig, PyGASForceModel
    from pydyn.sampling.entrypoints.cli import build_parser
    from pydyn.sampling.tools.cv_bias_gui_server import ROOT, UI_PATH, GRAPH_UI_PATH, build_catalog
    from pydyn.neighbors.cuda_neighbor import CudaNeighborList
    assert UI_PATH.is_file() and GRAPH_UI_PATH.is_file()
    assert build_catalog(ROOT)["cv"]
    assert (ROOT / "agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py").is_file()
    assert build_parser().parse_args(["gui"]).command == "gui"
    neighbors = CudaNeighborList(2, 8, 3.0)
    cfg = SamplingConfig("static", (6, 6), 1, 3.0, 8, history_capacity=32, kernel_capacity=8)
    runtime = BiasRuntime(args.artifact, cfg)
    pos = torch.tensor([[5., 6., 6.], [6.1, 6., 6.]], dtype=torch.double, device="cuda")
    cell = 12 * torch.eye(3, dtype=torch.double, device="cuda")
    edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device="cuda")
    runtime.commit(runtime.evaluate(pos, cell, edges))
    assert runtime.runner.backend == "aoti"
    assert torch.isfinite(runtime.current["forces"]).all()
    print(json.dumps({"installation": str(target), "package": pydyn.sampling.__file__,
                      "backend": runtime.runner.backend, "cv": runtime.current["cv_now"].tolist(),
                      "bias": runtime.current["bias"].item(), "legacy_imports": "blocked",
                      "gui_resources": "present", "neighbor_extension": "loaded", "status": "passed"}))


if __name__ == "__main__":
    main()
