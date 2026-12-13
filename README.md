# PyDyn - GPU-Accelerated Molecular Dynamics

PyDyn is a GPU-accelerated molecular dynamics simulation framework leveraging CUDA and CuPy for high-performance neighbor search and force calculations.

## Prerequisites

- Python 3.10 or higher
- CUDA Toolkit 11.0 or later
- NVIDIA GPU with compute capability 8.0 or higher (Ampere architecture and newer)
- CMake 3.20 or later for the CUDA neighbor extension
- One CuPy package matching your CUDA runtime, for example `cupy-cuda12x`

## Dependencies

The project requires the following Python packages:

- `ase>=3.20` - Atomic simulation environment
- `torch>=1.9` - PyTorch deep learning framework
- `scipy>=1.5` - Scientific computing utilities

CuPy is intentionally not part of the base dependency list because CUDA wheel
names differ by runtime version (`cupy-cuda11x`, `cupy-cuda12x`, etc.). Install
exactly one CuPy package for your environment before running PyDyn.

## Installation

### HotPP Flash and Native CUDA resident

From this branch's root on a Linux x86-64 GPU node, with CPython 3.10–3.12
(venv, ensurepip and headers), CUDA Toolkit 12.8, a compatible NVIDIA driver and GPU,
g++, make and curl, run

```bash
bash install.sh
source .venv/activate-pydyn
```

Native Linux requires no Windows tools. The installer searches PATH for a
compatible Python. Use `PYTHON=python3.10 bash install.sh` to select one.
For compute nodes without internet, run `bash install.sh --prepare` on a
connected login node, then `bash install.sh --offline` on the GPU node with
the same shared checkout, Python installation, environment and caches.

The installer creates a dedicated environment, fetches pinned HotPP source,
builds PyDyn for the visible GPU architectures and checks both backends on
the first visible GPU. Wait for two `PASS` lines and `Ready`. Use
`--resident --backend flash` or `--resident --backend native_cuda` with
[`examples/hotpp_dynamics.py`](examples/hotpp_dynamics.py).
[Installation options](docs/user_manual.md#accelerated-hotpp-quick-start) ·
[中文说明](docs/user_manual_zh.md#加速-hotpp-简明教程)

### General development installation

Clone the repository with its submodules:

```bash
git clone --recursive git@gitlab.com:bigd4/pydyn.git
cd pydyn
```

Install in development mode:

```bash
# CUDA 12.x example
pip install cupy-cuda12x
pip install -e .
```

Alternatively, use the matching optional extra:

```bash
pip install -e ".[cuda12]"
```

Check that the environment contains a single CuPy package:

```bash
pip freeze | grep -i cupy
python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.runtimeGetVersion())"
```

### Optional sampling with standalone pyGAS

For biased MD, install a standalone pyGAS wheel or source checkout in the
same CUDA Python environment as PyDyn. Compose `pygas.pydyn.PyGASForceModel`
with your physical force model and pass that same bias instance in `hooks`.
Use `pygas gui` for the CV graph editor. [Sampling user manual](docs/user_manual.md#native-pygas-sampling) · [NEP example](examples/nep_sampling.py) · [PyDyn sampling skill](agents/skills/pydyn-sampling/SKILL.md)

The experimental resident path uses static TorchScript with shared-neighbor
NEP. Build a PyDyn wheel in the active Linux CUDA environment with
`PYDYN_WITH_TORCH=ON`, the target `CUDA_ARCHES` and `--no-build-isolation`.
Install a pyGAS build with the resident adapter, then request
`sim.prepare(backend="device")` and inspect the native fragments and reported
`resident`, `hybrid` or `fallback` path. [Resident eligibility and reports](docs/user_manual.md#experimental-static-torchscript-resident-execution)

## Dynamics API

Import drivers, initializers, and ensembles from `pydyn.dynamics`:
`from pydyn.dynamics import Simulation, VelocityVerlet`.
The old `pydyn.simulation`, `pydyn.initializer`, `pydyn.ensembles.*`, and
root-level dynamics exports have been removed. See the
[import migration table](docs/user_manual.md#dynamics-imports) for updating scripts.

## Quick Start

Create a simulation with the NVT Nose-Hoover ensemble:

```python
from pydyn.state import State
from pydyn.context import SimulationContext
from pydyn.dynamics import NVTNoseHoover, Simulation, MaxwellBoltzmannDistribution
from pydyn.constraints import RemoveCOMMomentum
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from ase.io import read

# Load atomic structure
atoms = read("structure.xyz")
state = State().from_atoms(atoms)

# Setup simulation context
context = SimulationContext(
    target_temp=300,
    constraints=[RemoveCOMMomentum()],
)

# Create neighbor list and force model
nb = CudaNeighborList(len(atoms), 30, 3.0)
force_model = MiaoForceModel(nb, "model.pt")
force_evaluator = ForceEvaluator.from_model(force_model)

# Create ensemble and run simulation
ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    ensemble=ensemble,
    context=context,
    initializer=[MaxwellBoltzmannDistribution(target_temp=300)],
    dt=0.001,
)

sim.run(10000)
```

See `examples/dynamics/nvt-nhc-hotpp-carbon/run.py` for a complete working
example.

## Documentation

- User manual: [English](docs/user_manual.md) |
  [中文](docs/user_manual_zh.md) — installation, concepts, common workflows,
  outputs, units, and troubleshooting.
- Developer manual: [English](docs/developer_manual.md) |
  [中文](docs/developer_manual_zh.md) — architecture, extension points,
  force/ensemble/minimization protocols, examples policy, and testing checklist.
- [Examples index](examples/README.md): runnable minimization, dynamics, NPT,
  and spin examples.
- [Testing guide](TESTING.md): test-suite organization and verification commands.

### Directional NPT

Cell stress control follows LAMMPS-style component names. Components that are
not listed remain fixed. For a slab, control the average in-plane pressure
while keeping the vacuum direction fixed:

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(
        {"x": 0.0, "y": 0.0},
        unit="GPa",
    ),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig(
        components=("x", "y"),
        couple="xy",
        p_tau=1.0,
    ),
    force_evaluator=force_evaluator,
)
```

Here `z`, `xz`, and `yz` are fixed, so the vacuum layer cannot collapse.
