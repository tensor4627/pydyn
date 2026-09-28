#!/usr/bin/env python3
"""pygas command-line entrypoint."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _open_browser(url: str) -> None:
    # Prefer Windows default browser from WSL when available.
    if os.environ.get("WSL_DISTRO_NAME") and shutil.which("explorer.exe"):
        try:
            subprocess.Popen(["explorer.exe", url])
            return
        except Exception:
            pass
    webbrowser.open(url)


def _run_gui(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root.parents[1] if repo_root.name == "sampling" and repo_root.parent.name == "pydyn" else repo_root))

    # The GUI defaults task data to <repo>/workspace; global configuration can override it.
    os.chdir(Path.cwd())

    from pydyn.sampling.tools.cv_bias_gui_server import main as gui_main  # lazy import

    if args.open:
        url = f"http://{args.host}:{args.port}"

        def _delayed_open() -> None:
            time.sleep(1.0)
            _open_browser(url)

        threading.Thread(target=_delayed_open, daemon=True).start()

    argv = ["cv_bias_gui_server.py", "--host", args.host, "--port", str(args.port)]
    old_argv = sys.argv
    try:
        sys.argv = argv
        gui_main()
    finally:
        sys.argv = old_argv
    return 0


def _run_reweight(args: argparse.Namespace) -> int:
    if len(args.paths) == 1:
        gaussian_path = Path("GASGaussian.txt")
        fes_yaml_path = Path(args.paths[0])
    elif len(args.paths) == 2:
        gaussian_path = Path(args.paths[0])
        fes_yaml_path = Path(args.paths[1])
    else:
        raise SystemExit(
            "Usage: pygas reweight MODEL.pt|MODEL.pt2|MODEL.manifest.json "
            "[GASGaussian.txt] fes.yaml"
        )

    from pydyn.sampling.base.analysis import run_wtmetad_reweight_from_files

    rbias, fes = run_wtmetad_reweight_from_files(
        pt_path=args.pt_path,
        gaussian_path=gaussian_path,
        fes_yaml_path=fes_yaml_path,
        rbias_path=args.rbias_out,
        fes_path=args.fes_out,
        png_path=args.png_out,
        device=args.device,
        bias_name=args.bias_name,
        rct_stride=args.rct_stride,
    )
    finite = int((fes.free_energy < float("inf")).sum())
    print(f"Wrote {args.rbias_out} ({rbias.rbias.shape[0]} nodes)")
    print(f"Wrote {args.fes_out} ({finite}/{fes.free_energy.size} finite grid points)")
    print(f"Wrote {args.png_out}")
    return 0


def _load_yaml(path: str | Path) -> dict:
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _run_opes_reweight(args: argparse.Namespace) -> int:
    from pydyn.sampling.base.opes_analysis import read_opes_log, reweight_opes_fes, save_opes_fes, write_json

    cfg = _load_yaml(args.config)
    log = read_opes_log(args.log)
    result = reweight_opes_fes(
        log,
        cv_columns=cfg["cv_columns"],
        temperature=float(cfg["temperature"]),
        bins=cfg["bins"],
        lower=cfg["lower"],
        upper=cfg["upper"],
        periodic=cfg.get("periodic", None),
        bias_column=cfg.get("bias_column", "bias"),
        extra_bias_columns=cfg.get("extra_bias_columns", []),
        blocks=int(cfg.get("blocks", 4)),
    )
    save_opes_fes(
        result,
        text_path=args.fes_out,
        npz_path=args.npz_out,
        png_path=args.png_out,
        cv_labels=cfg["cv_columns"],
    )
    summary = {
        "effective_sample_size": result.effective_sample_size,
        "samples": int(result.log_weights.size),
        "finite_bins": result.finite_bins,
        "total_bins": result.total_bins,
        "block_rmse_eV": result.block_rmse.tolist(),
        "weighting": "exp(beta * total_instantaneous_bias)",
        "rct_used": False,
    }
    write_json(args.summary_out, summary)
    print(f"Wrote {args.fes_out}, {args.npz_out}, {args.png_out}, {args.summary_out}")
    print(f"ESS {result.effective_sample_size:.3f} / {result.log_weights.size}")
    return 0


def _run_opes_flooding(args: argparse.Namespace) -> int:
    from pydyn.sampling.base.opes_analysis import (
        analyze_opes_flooding,
        flooding_summary,
        read_opes_log,
        write_json,
    )

    cfg = _load_yaml(args.config)
    results = [
        analyze_opes_flooding(
            read_opes_log(path),
            temperature=float(cfg["temperature"]),
            time_step=float(cfg["time_step"]),
            target_status=int(cfg.get("target_status", 1)),
            bias_column=cfg.get("bias_column", "bias"),
            extra_bias_columns=cfg.get("extra_bias_columns", []),
            status_column=cfg.get("status_column", "status"),
            step_column=cfg.get("step_column", "step"),
            source=str(path),
        )
        for path in args.logs
    ]
    payload = flooding_summary(results)
    write_json(args.summary_out, payload)
    if args.png_out:
        import matplotlib.pyplot as plt

        reached = [row for row in results if row.reached_target]
        figure, axis = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
        axis.scatter(
            np.arange(1, len(reached) + 1),
            [row.unbiased_time for row in reached],
            color="#1f77b4",
        )
        axis.set_xlabel("Successful trajectory")
        axis.set_ylabel(cfg.get("time_label", "Unbiased first-passage time"))
        axis.set_title("OPES flooding first-passage estimates")
        figure.savefig(args.png_out, dpi=200)
        plt.close(figure)
    print(f"Wrote {args.summary_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pygas", description="pyGAS command line tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gui = sub.add_parser("gui", help="Start the CV workflow graph editor (legacy builder: /builder)")
    p_gui.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_gui.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    p_gui.add_argument("--open", action="store_true", help="Open GUI URL in browser after startup")
    p_gui.set_defaults(func=_run_gui)

    p_reweight = sub.add_parser("reweight", help="Build WTMetaD rbias and reweighted FES")
    p_reweight.add_argument(
        "pt_path",
        help="TorchScript .pt, AOTI .pt2, or bundle manifest containing WTMetaD metadata",
    )
    p_reweight.add_argument(
        "paths",
        nargs="*",
        help="Either fes.yaml, or GASGaussian.txt fes.yaml. If GASGaussian.txt is omitted, ./GASGaussian.txt is used.",
    )
    p_reweight.add_argument("--rbias-out", default="GASrGaussian.txt", help="Output rbias node file")
    p_reweight.add_argument("--fes-out", default="GASFES.txt", help="Output flattened FES point file")
    p_reweight.add_argument("--png-out", default="FES.png", help="Output FES image")
    p_reweight.add_argument("--device", default="cpu", help="Torch device for reconstruction")
    p_reweight.add_argument("--bias-name", default=None, help="Bias submodule name if the pt file has multiple biases")
    p_reweight.add_argument("--rct-stride", type=int, default=None, help="Override rct_stride in fes.yaml")
    p_reweight.set_defaults(func=_run_reweight)

    p_opes = sub.add_parser(
        "opes-reweight", help="Build an OPES FES using exp(beta * instantaneous total bias)"
    )
    p_opes.add_argument("log", help="Headered OPES_COLVAR file")
    p_opes.add_argument("config", help="OPES FES YAML configuration")
    p_opes.add_argument("--fes-out", default="OPES_FES.txt")
    p_opes.add_argument("--npz-out", default="OPES_FES.npz")
    p_opes.add_argument("--png-out", default="OPES_FES.png")
    p_opes.add_argument("--summary-out", default="OPES_FES_summary.json")
    p_opes.set_defaults(func=_run_opes_reweight)

    p_flood = sub.add_parser(
        "opes-flooding", help="Analyze OPES flooding acceleration and first-passage times"
    )
    p_flood.add_argument("logs", nargs="+", help="One or more headered OPES_COLVAR files")
    p_flood.add_argument("--config", required=True, help="Flooding analysis YAML")
    p_flood.add_argument("--summary-out", default="OPES_flooding_summary.json")
    p_flood.add_argument("--png-out", default="OPES_flooding_times.png")
    p_flood.set_defaults(func=_run_opes_flooding)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
