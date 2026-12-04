# PyDyn Test Suite

A comprehensive test suite for the PyDyn molecular dynamics project using pytest.

## Overview

The test suite contains **179 tests** organized across 10 test modules, covering all major components of the PyDyn library. The tests require CuPy/CUDA and do not fall back to NumPy.

## Test Structure

```
tests/
├── __init__.py                  # Test package initialization
├── conftest.py                  # Shared pytest fixtures and configuration
├── test_constants.py            # Physical constants verification (21 tests)
├── test_state.py                # State class and extensions (31 tests)
├── test_constraints.py          # Constraint behavior (7 tests)
├── test_context.py              # SimulationContext units (4 tests)
├── test_initializer.py          # Velocity initialization (8 tests)
├── test_simulation.py           # Simulation runner (17 tests)
├── test_ensembles.py            # Ensemble integration (22 tests)
├── test_forces.py               # Force models and routing (39 tests)
├── test_minimize.py             # Minimization architecture (4 tests)
└── test_plugins.py              # Plugin system (26 tests)
```

## Running Tests

### Run all tests
```bash
python -m pytest tests/ -v
```

### Run specific test file
```bash
python -m pytest tests/test_constants.py -v
```

### Run specific test class
```bash
python -m pytest tests/test_state.py::TestStateInitialization -v
```

### Run specific test
```bash
python -m pytest tests/test_constants.py::TestBoltzmannConstant::test_kb_value -v
```

### Run with coverage
```bash
python -m pytest tests/ --cov=pydyn --cov-report=html
```

### PyDyn and standalone pyGAS on real CUDA

Install both packages with the matching CUDA PyTorch and CuPy builds, using the
[sampling installation instructions](docs/user_manual.md#native-pygas-sampling).
Run the joint tests in a process without the shared Torch mocks.

```bash
python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q
```

`tests/gpu_checks/sampling/test_external_pygas.py` exercises ordinary PyDyn MD,
observer order and checkpoint continuation across eager, in-memory TorchScript
and a saved `.pt`. It uses a two-atom CUDA fixture. The sampling directory also
contains NEP and notebook tests that use external model or library inputs.

The static resident MTTK NPT regression needs a Ga/N NEP potential, an NEP
library with candidate ABI v1, the optional PyDyn native extensions and a
pyGAS build with the resident adapter. Use the supported CuPy 13.6.0 FP64/LU
configuration for NPT. Set the two paths to run it directly.

```bash
PYDYN_PAIRS_MODEL=/path/to/nep.txt PYDYN_PAIRS_LIBRARY=/path/to/libpydyn_nep.so \
  python -m pytest tests/gpu_checks/sampling/test_resident_pygas.py \
    --confcutdir=tests/gpu_checks/sampling -q
```

The test compares ordinary and resident trajectories through full-step force
and virial, log cadence, observer refresh and checkpoint continuation. The
hybrid cases exercise checked fallback for ineligible sampling configurations.

## Test Modules

### test_constants.py (21 tests)
Verifies physical constants against CODATA 2018 values and checks unit conversion factors:
- Boltzmann constant (k_B = 8.617333262145e-5 eV/K)
- Planck constants (h, ℏ)
- Energy conversion factors (mv2_to_e, e_to_mv2)
- Pressure-volume conversion (e_to_pV, pV_to_e)
- Magnetic constants (Bohr magneton, gyromagnetic ratio)
- Atomic mass unit
- Mathematical constant (π)
- Roundtrip conversion consistency

### test_state.py (31 tests)
Tests State class functionality:
- State creation and initialization
- Kinetic energy calculations (correct formula, mass-dependence)
- Volume computation (determinant of box matrix)
- Extension registry (register, get, has, remove)
- State copying (independence of arrays)
- Configuration comparison
- Kinetic virial tensor

### test_constraints.py (7 tests)
Verifies constraint behavior:
- RemoveCOMMomentum removes 3 degrees of freedom
- Total momentum is zeroed correctly
- Works with non-uniform masses
- Multiple applications are idempotent
- Center-of-mass velocity calculation

### test_context.py (4 tests)
Verifies simulation context unit handling:
- Target pressure is stored internally in eV/Angstrom^3
- Boundary pressure inputs can be supplied in GPa
- Internal pressure unit aliases are accepted
- Unknown pressure units are rejected

### test_initializer.py (8 tests)
Tests velocity initialization with Maxwell-Boltzmann distribution:
- Distribution statistics (mean ≈ 0, correct variance)
- Temperature dependence (higher T → larger momenta)
- Mass dependence (σ_p ∝ √m)
- Context temperature fallback
- Kinetic energy matches equipartition theorem

### test_simulation.py (17 tests)
Verifies Simulation runner behavior:
- Initialization (calls initializers, observers)
- Ensemble state extension validation during initialization
- Force property validation during initialization
- Stepping (increments counters, calls observers)
- Running for multiple steps
- Finalization (calls observer finalizers)
- Complete simulation workflow
- Idempotent initialization

### test_ensembles.py (22 tests)
Tests ensemble integration:
- Operator metadata (`required_properties`, `required_extensions`, `modifies`)
- Velocity Verlet operator structure and ordering
- Ensemble stepping (position + momentum updates)
- NVT/NPT extension registration and conserved quantities
- Constraint application during stepping
- PositionOp (r' = r + dt*v)
- MomentumOp (p' = p + dt*F)
- Conserved energy and pressure methods

### test_forces.py (39 tests)
Tests force model interface, property routing, and caching:
- Canonical force property names
- Property/result protocol consistency
- Force model initialization
- ForceModel property resolution and compute setup helpers
- Compute execution and result filling
- Result caching (avoid redundant computations)
- Result retrieval with error handling
- Implemented properties tracking
- ForceRegistry property routing
- ForceEvaluator provider validation
- ForceEvaluator result completeness validation
- Abstract method enforcement

### test_minimize.py (4 tests)
Tests minimization architecture:
- Composite DOF state consistency
- Driver convergence uses updated-position forces
- Force property validation for minimization adapters
- FIRE optimizer is independent of force models

### test_plugins.py (26 tests)
Tests plugin registration and retrieval:
- Force and ensemble plugin registration
- Duplicate detection
- Plugin listing and metadata
- Plugin retrieval by name
- Plugin validation
- Registry management

## Force Property And Result Protocol

Force properties are defined in `pydyn.forces.properties`. Every requested
property must use the canonical constant, and every `ForceModel.compute()` call
must write a result with the same key for each explicitly requested property.

| Constant | Request key | Required result key | Meaning | Typical providers |
| --- | --- | --- | --- | --- |
| `FORCES` | `"forces"` | `"forces"` | Cartesian atomic forces in eV/Angstrom | EMT, HOTPP |
| `VIRIAL` | `"virial"` | `"virial"` | Virial tensor in eV | EMT, HOTPP |
| `POTENTIAL_ENERGY` | `"potential_energy"` | `"potential_energy"` | Atomic potential energy in eV | EMT, HOTPP |
| `SPIN_TORQUES` | `"spin_torques"` | `"spin_torques"` | Effective spin field/torque term | HOTPP spin, Heisenberg |
| `MAGNETIC_ENERGY` | `"magnetic_energy"` | `"magnetic_energy"` | Magnetic model energy in eV | Heisenberg |

Protocol rules enforced by tests:
- Force model implementations should use `ForceModel.begin_compute()` to resolve
  `properties=None` and apply cache checks consistently.
- `ForceRegistry.validate_properties()` checks that requested properties can be routed.
- `ForceEvaluator.compute(..., properties=[...])` validates provider capability before compute.
- After each provider compute, `ForceEvaluator` checks that all requested result keys exist.
- `Simulation.initialize()` validates force properties from `Ensemble.required_properties`.
- `Minimization` validates force properties from `DOFAdapter.required_properties`.
- `POTENTIAL_ENERGY` replaces the old ambiguous `"energy"` property name.
- Heisenberg is a magnetic test provider and declares `MAGNETIC_ENERGY`, not `POTENTIAL_ENERGY`.

The protocol is covered in:
- `tests/test_forces.py::TestForceProperties`
- `tests/test_forces.py::TestForceEvaluator`
- `tests/test_simulation.py::TestSimulationInitialize::test_initialize_reports_missing_force_property`
- `tests/test_minimize.py::test_minimization_rejects_missing_force_property`

## Fixtures (conftest.py)

The following pytest fixtures are provided:

- **`mock_state`**: Simple state with 3 atoms, 10×10×10 Å box
- **`mock_context`**: SimulationContext with target_temp=300K
- **`mock_state_with_momentum`**: State with non-zero momentum for KE tests

## Bilingual Documentation

All test functions include bilingual docstrings (English/Chinese) explaining:
- What is being tested
- Why it matters (correctness verification)
- Expected behavior

## GPU Backend

The test suite requires CuPy and exercises the same GPU array backend as the
runtime code:
- Uses CuPy arrays in fixtures and tests
- Does not fall back to NumPy arrays
- Mocks missing optional dependencies (torch)

## Directional NPT Matrix

`tests/test_npt_emt.py` runs short deterministic ASE EMT trajectories against
the CuPy NPT implementation:

| Mode | Active components | Pressure DOF | Expected trend |
| --- | --- | ---: | --- |
| `iso` | `x,y,z`, `couple=xyz` | 1 | Positive pressure reduces volume isotropically |
| x-only | `x` | 1 | x changes while y and z remain bitwise fixed |
| slab | `x,y`, `couple=xy` | 2 | x/y scale together and the z vacuum remains fixed |
| planar anisotropic | `x,y`, no coupling | 2 | Different targets produce different x/y strains |
| shear | `xy` | 1 | Cell shape changes without changing volume or z vacuum |
| ramp | scheduled `x,y`, `couple=xy` | 2 | Split and uninterrupted `run()` calls produce the same trajectory |

Run only this physical trend matrix with:

```bash
python -m pytest tests/test_npt_emt.py -q
```

The EMT reference run uses four Cu atoms and 200 steps per case. Representative
results were:

- 20 GPa hydrostatic: volume `50.653 -> 41.720 A^3`.
- 20 GPa x-only: `Lx 3.700 -> 3.033 A`; y and z unchanged.
- 5 GPa coupled slab: `Lx=Ly 3.700 -> 3.296 A`; `Lz=11.100 A` unchanged.
- x=20 GPa, y=-5 GPa: `Lx 3.700 -> 2.606 A`,
  `Ly 3.700 -> 4.550 A`.
- xy=5 GPa shear: `xy 0.000 -> -0.429 A`; volume unchanged to numerical
  precision.

Slab pressure is still a three-dimensional stress normalized by the full cell
volume, including its fixed vacuum layer. Convert a physical two-dimensional
surface stress using the chosen fixed vacuum thickness.

## Test Coverage

Key areas covered:

✅ **Constants**: CODATA values, conversion factors, mathematical constants
✅ **State Management**: Array operations, extensions, energy calculations
✅ **Physics**: Constraints (COM removal), kinetic energy, volume
✅ **Integration**: Velocity Verlet, ensemble operators, stepping
✅ **Forces**: Model interface, canonical properties, routing, caching, result handling
✅ **Initialization**: Maxwell-Boltzmann distribution, temperature coupling
✅ **Simulation**: Full workflow from initialization to finalization
✅ **Plugins**: Registration, retrieval, validation
✅ **Error Handling**: Missing properties, invalid inputs, abstract methods

## Test Results

Run the complete project suite on a working CuPy/CUDA environment:

```bash
python -m pytest -q
```

The suite includes unit conversion, schedule resolution, pressure and particle
DOF accounting, operator-level tensor projection, runtime examples, and the
EMT physical trend matrix above.

Current verification: `269 passed` on the CuPy/CUDA test environment.

## Development Notes

- Tests use standard pytest conventions
- Each test file focuses on a single module
- Test classes group related tests
- Clear, descriptive test names
- Comprehensive docstrings with rationale
- Mock objects for isolation (MockForceModel, MockObserver)
- No external dependencies beyond pytest and ASE
