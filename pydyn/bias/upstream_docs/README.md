# pyGAS

This project is the python extension of Gpu Accelerated Sampling(GAS) package.

One can define flexible computation of CV-based Sampling in this package.

## TorchScript and AOTInductor artifacts

The legacy `GASCVModel.pt` workflow and `forward(Dict[str, Tensor])` ABI remain supported and unchanged. Workflow v2 can additionally call `export_model_bundle` to generate `GASCVModel.pt2` and `GASCVModel.manifest.json` beside the same `.pt`. GPU-Sampling selects the runner from the `.pt` or `.pt2` suffix; old workflow YAML, build scripts and `run.in` lines continue to use TorchScript.

`.pt2` packages are Linux/CUDA deployment binaries, not portable model interchange files. Generate one package per exact PyTorch/LibTorch base version, CUDA major/minor, C++ ABI and GPU compute capability. The main supported AOTI lane is PyTorch/LibTorch 2.13.0; official cu129 builds cover CUDA 12.9, while CUDA 11.8 continues to use the portable `.pt` lane because PyTorch 2.13 has no cu118 build. A mismatched `.pt2` is a hard error and never triggers silent fallback.

## Manual

For a beginner-oriented reference to CVs, MetaD, CV-only/Path/FFS workflows, NEP-descriptor CVs, and the graph editor, see [the Chinese guide](manual/pyGAS_User_Guide_CN.md) or [the English guide](manual/pyGAS_User_Guide_EN.md).

For repository architecture, module ownership, tensor/state interfaces, workflow compilation, GPU-Sampling integration, extension recipes, test coverage, and dated validation results, see the [repository developer guide (Chinese)](https://gitlab.com/tensor4627/pygas/-/blob/123e43258f89f71d5b3eedc332b4f8be30ca5c2d/manual/DEVELOPER_GUIDE_CN.md). It covers the whole repository, including legacy components and known limitations, not only the export/AOTI backend.

### computation Layers
files in /base/ are different defined CVs or Switch Functions or Bias, following pytorch, we call each of them a computation layer.

Many layers provide a `.from_dict(dict)` factory for grouped parameters; check the individual class signature. Direct construction through `__init__` is also supported.

Key `Settings` must be set in the universial dict to save some universial info, such as the atoms_numbers and the device and dtype used in your computation.

Each computation layer has a name in dict, the corresponding layer will find its own name to fetch parameters. So if you want to use more different objects from the same computation layers, you may create another dict which has the same `Settings`, or simply define param with default __init__.

### MetaDynamics
A MetaDynamics computation process uses `MetaDProcedure` or `WTMetaDProcedure`. Subclasses construct layers in `__init__` and implement `_cal_bias(pos, cell, side_array, cv_traj[, bias_traj])`. The developer guide documents the separate CVOnly, Monitor, and OPES extension points.

### Usage and Test
Once one successfully define the model, he/she/they can keep the model by save `torch.jit.script(model)` and load it in any MD engine if it support pyGAS-Libtorch plugins. The model is named "GASCVModel.pt" in the computation input files will be loaded into the computation process and add enhanced sampling in the simulations.

simulations with MD engine need a `GAScfg.yaml` which should also be added to the input files to offer libtorch-plugins some parameters such as neighbor_list searching param in the MD engine, number of atoms and so on.

Validate the saved model on a representative structure with `agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py`; inspect its `--help` for route, cutoff, history, and device options. A Python contract check does not replace a smoke test in the target GPU-Sampling environment.

### Command-line workflow editor

After installing pyGAS (or activating the project virtual environment), launch the visual CV workflow editor with:

```powershell
pygas gui --open
```

The editor writes each task under `workspace/<task>/`, where `workflow.yaml` is the editable canonical graph and `workflow.md` is its readable rendering. The default **work root** is `<selected repo>/workspace`, and the default **workspace** is that same directory; leave work root blank after changing repo root to use the new repository default. A workspace may instead be a subdirectory of the selected work root. Use the **Global configuration** button to choose these roots and the task-relative build-script, `.pt`, `GAScfg.yaml`, and `run.in` output paths. The header keeps the selector label as **Language** in both locales and provides a persistent light/dark appearance switch. The `.pt` path is also propagated to the generated GPUMD handoff.

### examples
Current source-backed examples are in the `assets` directories of the bias, CVOnly, Monitor, and OPES skills under `agents/skills/`. See the developer guide for links and extension instructions; replace the examples' scientific choices before production use.


## technical

This project is based on pytorch and its C++ extension Libtorch.

Now this package can plug in GPUMD for Fast and all lifetime on GPU computation.
