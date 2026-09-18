"""Build the optional GPUMD CUDA bridge (Linux/WSL, nvcc required).

The external GPUMD checkout is never modified. The linked backend is GPL-3.0+.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from nep_device_patch import patch_device_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpumd-source", type=Path, required=True, help="GPUMD root or src")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--arch", default="89")
    parser.add_argument("--output", type=Path, default=Path("build/nep/libpydyn_nep.so"))
    args = parser.parse_args()
    source = args.gpumd_source.resolve()
    if (source / "src").is_dir():
        source /= "src"
    output = args.output.resolve()
    snapshot = output.parent / "source"
    snapshot.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for path in source.rglob("*"):
        if path.suffix not in (".cu", ".cuh", ".h"):
            continue
        rel = path.relative_to(source)
        hashes[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
        dest = snapshot / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text()
        # Library errors must unwind to Python, not terminate its process.
        text = text.replace("exit(1);", 'throw std::runtime_error("GPUMD error; see diagnostic above");')
        if rel.as_posix() == "utilities/gpu_vector.cuh":
            # Destructors must not throw during stack unwinding.
            start = text.index("  ~GPU_Vector()")
            end = text.index("  // only allocate memory", start)
            destructor = text[start:end].replace("CHECK(gpuFree(data_));", "gpuFree(data_);")
            text = text[:start] + destructor + text[end:]
        if rel.as_posix() == "force/nep.cu":
            # Standalone GPUMD reads run.in here; this API intentionally exposes
            # ordinary NEP only, with no implicit working-directory DFT-D3 input.
            if text.count("  initialize_dftd3();") != 1:
                raise RuntimeError("Unsupported GPUMD DFT-D3 initialization layout")
            text = text.replace("  initialize_dftd3();", "  // No implicit run.in in the PyDyn backend.")
        text = patch_device_box(rel.as_posix(), text)
        dest.write_text(text)
    units = ["force/nep.cu", "force/neighbor.cu", "force/potential.cu",
             "force/dftd3.cu", "model/box.cu", "utilities/error.cu"]
    bridge = Path(__file__).resolve().parents[1] / "pydyn/forces/native/nep_bridge.cu"
    command = [args.nvcc, "-std=c++17", "-O3", "-shared", "-Xcompiler", "-fPIC",
               "-include", "stdexcept", f"-arch=sm_{args.arch}", "-I", str(snapshot),
               str(bridge), *[str(snapshot / unit) for unit in units], "-o", str(output)]
    subprocess.run(command, check=True)
    manifest = {"source": str(source), "sha256": hashes, "command": command,
                "bridge_sha256": hashlib.sha256(bridge.read_bytes()).hexdigest(),
                "device_box_sha256": hashlib.sha256(bridge.with_name("nep_device_box.cuh").read_bytes()).hexdigest(),
                "external_neighbors_sha256": hashlib.sha256(bridge.with_name("nep_external_neighbors.cuh").read_bytes()).hexdigest(),
                "patcher_sha256": hashlib.sha256(Path(__file__).with_name("nep_device_patch.py").read_bytes()).hexdigest(),
                "library_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "patches": ["exit(1) to exception", "nonthrowing GPU_Vector destructor",
                            "disable implicit run.in/DFT-D3", "device-resident Box and expanded box",
                            "rebuild neighbors after cell update", "disable neighbor.out diagnostics",
                            "external explicit-image neighbor evaluation"]}
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
