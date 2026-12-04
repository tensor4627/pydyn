# Interfacial DMI / eager SOC into the same SIB

From the repository root in a CUDA CuPy environment:

```bash
python examples/spin/dmi-soc-sib/run.py
```

The default needs no model or Torch. It uses two magnetic sites and two zero
moment Al markers. The explicit half bond points from site 0 to 1; its normal
is +z. J = 0.001 eV, D0 = 0.00055 eV. `normals` may be updated per bond in
place between calls, or supply `d_vectors` in eV instead. Images are integer
cell shifts from i to j. Do not include both orientations of one image bond.

For a real model, provide a Python factory returning an eager model **after**
`model.load_state_dict(...)`, with its original architecture/configuration:

```bash
python examples/spin/dmi-soc-sib/run.py --factory my_models:loaded_soc --cutoff 3.0
```

The adapter privately copies the model to CUDA FP32, freezes parameters and
keeps gradients on fresh raw magnetic moment inputs. It requests HOTPP's
`magnetic_forces`, not its direction-gradient `spin_torques` output. It exposes
full F_m = -dE/dm (eV/mu_B) and SPIN_TORQUES = nominal_mu * F_m (eV).
Only SIB applies its cross products and inverse nominal moment. These providers
supply magnetic fields; coupled atomic MD needs a separate atomic force route.

Both routes use the existing SIB with dt = 0.001 ps (1 fs), alpha = 0.1,
T = 0 K and seed 20261020 for exactly four steps. Geometry/spin integration and
outputs use FP64; the eager model uses FP32 without autocast. At the midpoint,
m = fixed_nominal_mu * vector; the vector is not renormalized. Markers remain
in the model's geometry with exactly zero magnetic moment.

For full static labels with nearest-marker normals (Fe26/Al13, nonperiodic,
nominal moment 1 mu_B, magnetic bond cutoff 2.500001 Angstrom):

```bash
python -m tools.validate_spin_fields --factory my_models:loaded_soc \
  --frames /path/to/full/validation.traj --indices 256,257,258,259 \
  --output /path/to/untracked/validation.json
```

Frames require ASE `info['spin']`, `info['energy']`, `info['magnetic_forces']`.
The report compares the reference to full labels, the adapter to the original
FP32 model with independent ASE neighbors, and the same weights in FP64. It
reports model fitting error separately, and checks off-sphere inputs and four
SIB steps per provider on the first frame. B is converted as F_m / mu_B in
Tesla using the label convention 5.7883817555e-5 eV/T; the report records PyDyn's
historical constant separately. Marker F_m values are excluded from label
supervision comparisons, but original-model adapter parity covers all sites.
There is no training or long trajectory in either entry. The timestep is a
fixed validation setting; convergence for a new model needs its own study.
