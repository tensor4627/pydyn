"""ABI boundary audit using the existing validator and independent C++ loader."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

import torch

from pydyn.sampling.base.artifact import ArtifactRunner, BIAS_OUTPUTS, OPES_OUTPUTS, initial_opes_state_from_manifest
from pygas.resources import SKILLS_ROOT
from .models import MODES, STRUCTURE, fixture_config, PairCV, PairUmbrella, PairMetaD, PairOPES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("task", type=Path)
    parser.add_argument("--cpp-loader", type=Path,
        default=Path("/home/tensor/GPUMD/build-py213-cu129/gas-aoti-smoke"))
    args = parser.parse_args()
    validator = SKILLS_ROOT / "pygas-check-gpumd-contract/scripts/validate_model.py"
    report = {"command": sys.argv, "scope": "ABI boundaries and empty-edge C++ loader, not GPUMD MD", "cases": []}
    stamp = datetime.now(timezone.utc).strftime("abi-%Y%m%dT%H%M%SZ")
    report_path = args.task / "analysis" / (stamp + ".json")
    try:
        for mode in MODES:
            cfg = fixture_config(mode)
            pt, pt2 = args.models / (mode + ".pt"), args.models / (mode + ".pt2")
            for artifact in (pt, pt2):
                command = [sys.executable, str(validator), str(artifact), str(STRUCTURE),
                    "--mode", cfg.route, "--cutoff", "3", "--cv-size", "1", "--kernel-capacity", "8", "--device", "cuda"]
                result = subprocess.run(command, check=True, capture_output=True, text=True)
                report["cases"].append({"validator_command": command, "result": json.loads(result.stdout)})
            left, right = ArtifactRunner(pt, device="cuda"), ArtifactRunner(pt2, device="cuda")
            model = {"cvonly": PairCV, "static": PairUmbrella, "opes": PairOPES}.get(mode)
            eager = (model() if model else PairMetaD(mode == "wtmetad")).double().cuda().eval()
            for count in (0, 1, 2, 16):
                for saved in ((0,) if mode == "opes" else (0, 1, 32)):
                    inputs = {"positions": torch.tensor([[5., 6., 6.], [6., 6.3, 6.2]], dtype=torch.double, device="cuda"),
                              "cell": torch.tensor([[12., 0., 0.], [1.2, 12., 0.], [.5, .4, 12.]], dtype=torch.double, device="cuda"),
                              "side_array": torch.tensor([[0, 1], [1, 0]] * 8, dtype=torch.int64, device="cuda")[:count]}
                    if mode == "opes":
                        inputs.update(initial_opes_state_from_manifest(right.manifest, 8, device="cuda", dtype=torch.double))
                        inputs["opes_step"] = torch.zeros((), dtype=torch.int64, device="cuda")
                    else:
                        inputs.update(cv_traj=torch.ones((32, 1), dtype=torch.double, device="cuda"),
                                      bias_traj=torch.zeros(32, dtype=torch.double, device="cuda"),
                                      saved_cv_nums=torch.tensor(saved, dtype=torch.int32, device="cuda"))
                    outputs = [runner(dict(inputs)) for runner in (eager, left, right)]
                    names = OPES_OUTPUTS if mode == "opes" else BIAS_OUTPUTS
                    for name in names:
                        for value in outputs[1:]:
                            torch.testing.assert_close(outputs[0][name], value[name], rtol=1e-10, atol=1e-10)
                    report["cases"].append({"mode": mode, "edges": count, "history": saved, "three_way": "passed"})
            # ABI overflow rejection (duplicate synthetic edges are intentional).
            inputs["side_array"] = torch.tensor([[0, 1]] * 17, dtype=torch.int64, device="cuda")
            try:
                right(inputs)
            except (ValueError, RuntimeError, OverflowError):
                report["cases"].append({"mode": mode, "edge_overflow": "rejected"})
            else:
                raise AssertionError("AOTI edge overflow was not rejected")
            command = [str(args.cpp_loader), str(pt2), cfg.route, "2", "1", "16", "32", "8"]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            # The stock C++ smoke uses zero positions, identity cell, and empty edges.
            inputs.update(positions=torch.zeros((2, 3), dtype=torch.double, device="cuda"),
                          cell=torch.eye(3, dtype=torch.double, device="cuda"),
                          side_array=torch.empty((0, 2), dtype=torch.int64, device="cuda"))
            if mode != "opes":
                inputs["saved_cv_nums"].zero_()
            expected_bias = float(left(inputs)["bias"])
            observed_bias = float(re.search(r" bias=([^ ]+)", result.stdout).group(1))
            assert abs(expected_bias - observed_bias) < 1e-6  # C++ prints default six digits.
            report["cases"].append({"cpp_command": command, "output": result.stdout.strip(),
                                    "torchscript_bias": expected_bias, "cpp_bias": observed_bias})
            print(f"ABI and C++ loader: {mode} passed", flush=True)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
