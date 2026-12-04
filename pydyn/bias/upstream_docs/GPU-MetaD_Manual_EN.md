# GPU-MetaD Manual
## Introduction
**GPU-MetaD** is an enhanced sampling dynamics plugin developed based on **GPUMD**. It supports multiple enhanced sampling schemes, such as **umbrella sampling**, **Forward Flux Sampling** and **metadynamics**.

The controller program **pygas** is written in Python using **PyTorch**, and it communicates with GPUMD via **libtorch-c++** linkage.

## Installation and Usage
The installation consists of two parts:  
1. Compiling the **GPUMD-Sampling** program (GPUMD with the GPU-MetaD interface).  
2. Installing the **pygas** Python control package.

### Installing GPUMD-Sampling
#### Build from Source
Using the provided `CMakeLists.txt`, you can conveniently compile from source.  
Download a **libtorch-c++** version compatible with your local **PyTorch** version, and modify the CMake file accordingly:
```cmake
# Set the libtorch path
list(APPEND CMAKE_PREFIX_PATH "path/to/your_libtorch")
```
We recommend using **CMake ≥ 3.18** and **gcc/nvcc** supporting the **C++17** standard.

After cloning our branch:
```bash
cd src
mkdir build && cd build
cmake .. && make -j8
```
For GPUMD version ≥ 4.0, older GPUs (compute capability 3.x) may lose support for some CUDA functions.  
Use a higher compute capability setting during compilation when possible.

### Installing pygas
Clone and install directly from the GitLab repository:
```bash
git clone https://gitlab.com/tensor4627/pygas.git
pip install -e .
```

### Writing Control Scripts for Enhanced Sampling
**pygas** (Python GPU-sampling Assembling Script) is the main interface for constructing enhanced sampling workflows.  
Its structure is as follows:
```
base/
|___bias.py
|___colvar.py
|___combine.py
|___modify.py
|___neighbor.py
|___switch.py
|___utils.py
example/
|___template.py
|___utils.py
```
The `base/` folder contains computation modules used in sampling, such as **CV (colvar.py)**, **Bias (bias.py)**, and **SwitchFunction (switch.py)**.  
`example/` includes a demonstration of implementing an enhanced sampling method by inheriting the `combine` base class.

```python
atoms = read("example/model-source/C-cd.xyz")
multiConfig = {
    "Settings":{
        "n_atoms":len(atoms.numbers),
        "device":torch.device("cuda"),
        "dtype":torch.double,
        "cv_size": 2
    },
    "Info":{
        "atomic_numbers":torch.from_numpy(atoms.get_atomic_numbers()),
        "valuable_bonds_numbers":torch.tensor([[6,6]])
    },
    "CN":{"SwitchFunc":LessThanRational(d0 = 0,r0 = 2.2)},
    "Volume":{"div_factor":1000/(7.8125)}, # convert to nm^3
    "MetaDGaussianBias":{
        "sigma":torch.tensor([0.2,0.15]), # adjust units as needed
        "weight":torch.tensor(0.05),
        "scale":torch.tensor([1,1]),
    },
    "FlexibleWallBias":{
        "lb":torch.tensor([7.25,0]),
        "ub":torch.tensor([100,7.75]),
        "lk":torch.tensor([1000,0]),
        "uk":torch.tensor([0,1000]),
        "lstep":torch.tensor([0,0]),
        "ustep":torch.tensor([0,0]),
    },
}
```
We use **ASE** to read and process atomic structures.  
Ensure the atomic structure used here matches that in the actual simulation to avoid inconsistencies, unless your CV design is highly robust.

The configuration is dictionary-based, which we recommend.  
Each module implements a `from_dict` method to extract parameters from the configuration.  
Typically, you only need to adjust the `cv_size` and `valuable_bonds_number` fields.

+ **cv_size**: dimensionality of your CVs (e.g., 2 for coordination number + volume).  
+ **valuable_bonds_number**: specifies which atomic pairs to consider, e.g., `[[6,6]]` for C–C bonds, or `[[6,8],[8,6]]` for C–O interactions.

+ **CN**: coordination number CV, parsed by `CoordNum.from_dict`. Requires a `SwitchFunc` (e.g., rational) to define bond connectivity.  
+ **Volume**: CV can include scaling to control physical units.  
+ **MetaDGaussianBias**: defines Gaussian hill parameters (σ, weight, scale). Setting `scale=[1,0]` disables bias on the volume.  
+ **FlexibleWallBias**: defines harmonic walls for CV bounds. `lb/ub` are lower/upper limits, `lk/uk` their strengths, and `lstep/ustep` optional wall shifts.

```python
class MultiCVMetaD(TorchMetaD):
    def __init__(self, dicts):
        super().__init__(dicts)
        self.neighbor = PCVectorTypesFilter.from_dict(dicts)
        self.cn = CoordNum.from_dict(dicts)
        self.vol = Volume.from_dict(dicts)
        self.swcn = Mean()
        self.metad = MetaDGaussianBias.from_dict(dicts)
        self.cnwall = FlexibleWallBias.from_dict(dicts)

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        pcvector, side_array = self.neighbor.forward(pos, cell, side_array)
        cn = self.cn.forward(pcvector, side_array)
        cn_mean = self.swcn.forward(cn)
        vol = self.vol.forward(cell)
        now_cv = torch.stack((cn_mean, vol), dim=0).reshape(-1)
        cv_save = now_cv.detach().clone()
        bias = self.metad.forward(now_cv, cv_traj)
        return bias, cv_save

model = MultiCVMetaD(multiConfig)
model.eval()

path = "example/GASCVModel-CarbonCD.pt"
scripted_model = torch.jit.script(model)
scripted_model.save(path)
```

In `MultiCVMetaD.__init__`, all required CVs and biases are initialized using `multiConfig`.  
In `_cal_bias`, CVs are calculated, combined, and passed to the bias module.  
Finally, the scripted model is saved as a `.pt` file.

### Integrating with GPUMD-Sampling
**GPUMD-Sampling** requires standard GPUMD input files:  
`model.xyz` (structure), `run.in` (parameters), and `nep.txt` (potential).  
Refer to the official GPUMD manual for details.

For MetaD, add the following line in `run.in`:
```
MetaD model.pt GAScfg.yaml
```
Here, the second argument is the PyTorch model file, and the third is the configuration YAML.

Example `GAScfg.yaml`:
```yaml
# cv config
cv_log_interval: 10
cv_storage_interval: 500
cv_size: 2
n_atoms: 22
max_cv_nums: 400000
cv_change_interval: 1

# neighbor_list config
neighbor_rc: 4
max_neighbors: 22
neighbor_1: 0
neighbor_2: -1

# program config
debug_interval: 0
```
Notes:
- **cv_storage_interval**: frequency of Gaussian deposition (equivalent to PLUMED’s `PACE`).
- **cv_size**, **n_atoms**: must match `pygas` settings and `model.xyz`.
- **max_cv_nums**: maximum number of stored Gaussians; ensure it covers the total simulation length.
- **cv_change_interval**: CV update frequency (usually 1).

Neighbor list settings:
- **neighbor_rc**: cutoff radius.
- **neighbor_1~neighbor_2**: atom index range for neighbor search (right end exclusive; -1 for all).

Program settings:
- **debug_interval**: set to 0 for normal runs; 1 enables debug mode with intermediate CV outputs.

### Output and Postprocessing
Unless otherwise specified, CV trajectories are stored in `GASCVlog.txt`.  
- First column: bias  
- Following columns: CV values  
- Last column: average bias force

Gaussian depositions are stored in `GASGaussian.txt` (same format, excluding the last force column).  
To restart from a previous run:
```
MetaD model.pt GAScfg.yaml GASGaussian.txt
```
A restart requires the corresponding `restart.xyz` file from GPUMD.

We also provide a unified template for:
- NEP potential error analysis  
- CV fluctuation plotting  
- Free energy surface reconstruction  

For details, refer to the associated publication.
