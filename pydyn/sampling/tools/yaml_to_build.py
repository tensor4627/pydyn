#!/usr/bin/env python3
"""
YAML → build_pt.py code generator.

The generator reads a YAML config and produces a standalone Python script
that defines a MultiCVMetaD class and calls build_and_save(). The generated
script is fully JIT-compatible because it contains only static Python code —
there is no runtime dynamic assembly.

Usage:
    python tools/yaml_to_build.py config.yaml               # print to stdout
    python tools/yaml_to_build.py config.yaml -o build.py   # write to file
    python tools/yaml_to_build.py config.yaml -o build.py --run   # write + run
"""

import sys
import yaml
import argparse
import subprocess
from pathlib import Path


# ── Model type mappings ───────────────────────────────────────────────────────

MODEL_BASE_CLASS = {
    "WTMetaD":   "TorchWTMetaD",
    "MetaD":     "TorchMetaD",
    "MetaDObs":  "TorchMetaDObs",
    "MetaCell":  "TorchMetaCell",
    "AddForce":  "AddForce",
}

NEEDS_BIAS_TRAJ = {"WTMetaD"}

CAL_BIAS_SIGNATURE = {
    "WTMetaD":   "def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):",
    "MetaD":     "def _cal_bias(self, pos, cell, side_array, cv_traj):",
    "MetaDObs":  "def _cal_bias(self, pos, cell, side_array, cv_traj):",
}

DTYPE_MAP = {
    "double":  "torch.double",
    "float64": "torch.double",
    "float":   "torch.float",
    "float32": "torch.float",
}


# ── Value rendering ───────────────────────────────────────────────────────────

def render_value(v) -> str:
    """
    Render a YAML value as a Python expression string.

    - str  → emitted as-is (caller writes raw Python: "torch.tensor([10])")
    - bool → "True" / "False"
    - int/float → str(v)
    - list → "[item, ...]" (each element also rendered)
    - dict → not expected here; handled by render_config_section
    """
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(render_value(x) for x in v) + "]"
    return repr(v)


def render_device(s: str) -> str:
    if s in ("cuda", "cpu") or s.startswith("cuda:"):
        return f'torch.device("{s}")'
    return f'torch.device("{s}")'


def render_dtype(s) -> str:
    if s is None:
        return "None"
    if isinstance(s, str):
        lower = s.strip().lower()
        if lower in ("", "none", "null", "false", "off"):
            return "None"
        return DTYPE_MAP.get(lower, s)
    return render_value(s)


# ── Config dict generation ────────────────────────────────────────────────────

def render_config_section(cfg: dict) -> list:
    """
    Render the user-defined `config:` block as Python source lines
    inside the multiConfig dict (indented by 4 spaces).
    """
    lines = []
    for section_key, section_val in cfg.items():
        if isinstance(section_val, dict):
            lines.append(f'    "{section_key}": {{')
            for k, v in section_val.items():
                lines.append(f'        "{k}": {render_value(v)},')
            lines.append("    },")
        else:
            lines.append(f'    "{section_key}": {render_value(section_val)},')
    return lines


# ── Pipeline step rendering ───────────────────────────────────────────────────

def render_step(step: dict) -> str:
    """
    Render one pipeline step as a Python statement (8-space indent).

    Supported forms:
      assign + call  → lhs = self.module.forward(args) [extra]
      assign + expr  → lhs = <expr>
      return         → return var1, var2
    """
    if "return" in step:
        ret = step["return"]
        if isinstance(ret, list):
            return "        return " + ", ".join(ret)
        return f"        return {ret}"

    assign = step.get("assign")
    if isinstance(assign, list):
        lhs = ", ".join(assign)
    elif assign is not None:
        lhs = str(assign)
    else:
        lhs = None

    if "call" in step:
        module = step["call"]
        args = step.get("args", [])
        args_str = ", ".join(str(a) for a in args)
        rhs = f"self.{module}.forward({args_str})"
        if "extra" in step:
            rhs += f" {step['extra']}"
    elif "expr" in step:
        rhs = step["expr"]
    else:
        raise ValueError(f"Pipeline step must have 'call' or 'expr': {step}")

    if lhs:
        return f"        {lhs} = {rhs}"
    return f"        {rhs}"


# ── Main generator ────────────────────────────────────────────────────────────

def generate(cfg: dict) -> str:
    meta     = cfg["meta"]
    settings = cfg["settings"]
    info     = cfg.get("info", {})
    config   = cfg.get("config", {})
    modules  = cfg["modules"]
    pipeline = cfg["pipeline"]

    atoms_file  = meta["atoms_file"]
    output_path = meta["output"]
    cutoff      = meta["cutoff"]
    model_type  = meta.get("model_type", "WTMetaD")

    base_class      = MODEL_BASE_CLASS.get(model_type, "TorchWTMetaD")
    needs_bias_traj = model_type in NEEDS_BIAS_TRAJ
    cal_bias_sig    = CAL_BIAS_SIGNATURE.get(
        model_type,
        "def _cal_bias(self, pos, cell, side_array, cv_traj):"
    )
    device_expr = render_device(settings["device"])
    dtype_expr  = DTYPE_MAP.get(settings["dtype"], f"torch.{settings['dtype']}")
    cv_internal_dtype_expr = render_dtype(settings.get("cv_internal_dtype", None))
    cv_size     = settings["cv_size"]

    out = []

    # ── header ────────────────────────────────────────────────────────────────
    out += [
        "import sys",
        'sys.path.append("../")',
        "import torch",
        "from pydyn.sampling.base import *",
        "from ase.io import read",
        "",
        f'atoms = read("{atoms_file}")',
        "n_atoms = len(atoms.numbers)",
        f'script_path = "{output_path}"',
        "",
    ]

    # ── multiConfig dict ──────────────────────────────────────────────────────
    out.append("multiConfig = {")
    out.append('    "Settings": {')
    out.append('        "n_atoms": n_atoms,')
    out.append(f'        "device": {device_expr},')
    out.append(f'        "dtype": {dtype_expr},')
    if cv_internal_dtype_expr != "None":
        out.append(f'        "cv_internal_dtype": {cv_internal_dtype_expr},')
    out.append(f'        "cv_size": {cv_size},')
    out.append("    },")

    out.append('    "Info": {')
    out.append('        "atomic_numbers": torch.from_numpy(atoms.get_atomic_numbers()),')
    if "bonds" in info:
        out.append(f'        "valuable_bonds_numbers": torch.tensor({info["bonds"]}),')
    for k, v in info.items():
        if k == "bonds":
            continue
        out.append(f'        "{k}": {render_value(v)},')
    out.append("    },")

    out += render_config_section(config)
    out.append("}")
    out.append("")
    out.append("")

    # ── class definition ──────────────────────────────────────────────────────
    out.append(f"class MultiCVMetaD({base_class}):")
    out.append("    def __init__(self, dicts):")
    out.append("        super().__init__(dicts)")
    for name, spec in modules.items():
        out.append(f'        self.{name} = {spec["type"]}.from_dict(dicts)')
    out.append("")
    out.append(f"    {cal_bias_sig}")
    for step in pipeline:
        out.append(render_step(step))
    out.append("")
    out.append("")

    # ── build call ────────────────────────────────────────────────────────────
    bias_kwarg = ", needs_bias_traj=True" if needs_bias_traj else ""
    out.append(
        f"build_and_save(MultiCVMetaD, multiConfig, script_path, "
        f"atoms, cutoff={cutoff}{bias_kwarg})"
    )
    out.append("")

    return "\n".join(out)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate a build_pt.py script from a YAML config."
    )
    parser.add_argument("yaml_file", help="Input YAML config file")
    parser.add_argument(
        "-o", "--output", default="-",
        help="Output Python file (default: stdout)"
    )
    parser.add_argument(
        "--run", action="store_true",
        help="Run the generated script after writing (requires -o)"
    )
    args = parser.parse_args()

    with open(args.yaml_file) as f:
        cfg = yaml.safe_load(f)

    code = generate(cfg)

    if args.output == "-":
        print(code)
    else:
        Path(args.output).write_text(code)
        print(f"[yaml_to_build] written → {args.output}", file=sys.stderr)
        if args.run:
            subprocess.run([sys.executable, args.output], check=True)


if __name__ == "__main__":
    main()
