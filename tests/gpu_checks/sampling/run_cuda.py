"""Reproducible local GPU acceptance run; artifacts stay in a managed workspace.

Usage: python -m tests.gpu_checks.sampling.run_cuda workspace/TASK [--dual]
No material defaults: this runner only exercises the documented two-carbon fixture.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import traceback

import cupy as cp
import torch
import pygas

from pydyn.sampling.integrations.pydyn_checkpoint import save_checkpoint, load_checkpoint
from pydyn.sampling.base.artifact import ArtifactBundle
from .engine import make_sim, PHYSICAL_ID, ENSEMBLES
from .models import MODES, make_bundle, fixture_config


def compare(left, right, *, exact):
    sim, bias = left
    other, other_bias = right
    assert sim.step_count == other.step_count == bias.runtime.last_step == other_bias.runtime.last_step
    assert sim.time == other.time
    errors = {}
    for key in ("r", "p", "box"):
        a, b = getattr(sim.state, key), getattr(other.state, key)
        errors[key] = float(cp.max(cp.abs(a - b)))
        if exact:
            cp.testing.assert_array_equal(a, b)
        else:
            cp.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
    for collection in ("state", "current"):
        for key, a in getattr(bias.runtime, collection).items():
            b = getattr(other_bias.runtime, collection)[key]
            errors[collection + "." + key] = float((a - b).abs().max()) if a.numel() else 0.0
            torch.testing.assert_close(a, b, rtol=0 if exact else 1e-9, atol=0 if exact else 1e-9)
    for name, ext in sim.state.iter_extensions():
        other_ext = other.state.get_extension(name, required=True)
        for key, a in vars(ext).items():
            if isinstance(a, cp.ndarray):
                b = getattr(other_ext, key)
                errors[name + "." + key] = float(cp.max(cp.abs(a - b)))
                if exact:
                    cp.testing.assert_array_equal(a, b)
                else:
                    cp.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
    return errors


def run_case(root, artifact, alternate, config, ensemble):
    root.mkdir(parents=True)
    sim, bias, _ = make_sim(artifact, config, ensemble, root / "full")
    sim.run(8)
    checkpoint = save_checkpoint(sim, bias, root / "checkpoint.json", physical_id=PHYSICAL_ID)
    sim.run(12)
    resumed, resumed_bias, _ = make_sim(artifact, config, ensemble, root / "resumed")
    load_checkpoint(resumed, resumed_bias, checkpoint, physical_id=PHYSICAL_ID)
    resumed.run(12)
    errors = compare((sim, bias), (resumed, resumed_bias), exact=True)
    assert bias.runtime.model_calls == 21 and resumed_bias.runtime.model_calls == 12
    result = {"ensemble": ensemble, "mode": config.mode, "artifact": str(artifact),
              "continuous_steps": 20, "split": [8, 12], "same_backend_max_abs": max(errors.values()),
              "model_calls": bias.runtime.model_calls, "resume_model_calls": resumed_bias.runtime.model_calls}
    if alternate is not None:
        switched, switched_bias, _ = make_sim(alternate, config, ensemble, root / "cross_backend")
        load_checkpoint(switched, switched_bias, checkpoint, physical_id=PHYSICAL_ID)
        switched.run(12)
        errors = compare((sim, bias), (switched, switched_bias), exact=False)
        result["cross_backend_max_abs"] = max(errors.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--reuse-artifacts", type=Path,
                        help="Reuse already exported fixture bundles; loaders still validate hashes/contracts")
    args = parser.parse_args()
    task = args.task.resolve()
    if not (task / "task.yaml").is_file():
        raise ValueError("Initialize the task with manage_workspace.py first")
    stamp = datetime.now(timezone.utc).strftime("cuda-%Y%m%dT%H%M%SZ")
    report_path = task / "analysis" / (stamp + ".json")
    report = {"started_utc": stamp, "fixture": "tests/gpu_checks/sampling/models.py",
        "scope": "engineering integration acceptance, not PLUMED scientific equivalence or performance",
        "python": platform.python_version(), "torch": torch.__version__, "cupy": cp.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(), "cases": [], "bundles": []}
    report["artifacts_reused_from"] = str(args.reuse_artifacts) if args.reuse_artifacts else None
    path = Path(__file__).resolve().parents[3]
    report["pydyn_head"] = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    report["pydyn_status"] = subprocess.check_output(["git", "-C", str(path), "status", "--short"], text=True)
    distribution = metadata.distribution("pygas")
    origin = distribution.read_text("direct_url.json")
    report["pygas_source"] = {"version": distribution.version, "module": str(Path(pygas.__file__).resolve()),
                              "install_origin": json.loads(origin) if origin else None}
    try:
        for mode in args.modes:
            if args.reuse_artifacts:
                stem = args.reuse_artifacts.resolve() / mode
                bundle = ArtifactBundle(stem.with_suffix(".pt"), stem.with_suffix(".pt2") if args.dual else None,
                                        stem.with_suffix(".manifest.json"))
                config = fixture_config(mode)
            else:
                print(f"Exporting {mode} dual={args.dual}", flush=True)
                bundle, config, _ = make_bundle(task / "simulation" / stamp, mode, device="cuda", dual=args.dual)
            report["bundles"].append({"manifest": str(bundle.manifest), "config": asdict(config)})
            for backend, artifact, alternate in (("torchscript", bundle.torchscript, bundle.aoti),
                                                   ("aoti", bundle.aoti, bundle.torchscript)):
                if artifact is None:
                    continue
                for ensemble in ENSEMBLES:
                    result = run_case(task / "results" / stamp / mode / backend / ensemble,
                                      artifact, alternate, config, ensemble)
                    result["backend"] = backend
                    report["cases"].append(result)
                    print(json.dumps(result), flush=True)
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
