# PyDyn 用户手册

## 单卡独立 NEP 副本

构造 `NEPBatch(model_file, states, library=..., skin=0.3)`，从 `batch.models`
中为每条轨迹取出对应的力提供者。用 `ForceEvaluator.from_model(provider)` 构造
普通 `Simulation`，再通过 `ParallelSimulation(simulations, batch).run(nsteps)`
同步推进。

支持固定晶胞的 Velocity-Verlet NVE、Nose–Hoover 和 Berendsen NVT。副本须使用相同的
算子结构和时间步长，且从相同的完成步数和模拟时间开始。邻居服务、温控状态和输出
各自独立。副本之间的晶胞和原子数可以不同。部分执行失败后，从独立的新状态恢复整个组。

[示例 `nep_parallel.py`](../examples/nep_parallel.py) 显式接收势文件、结构、温度和输出路径。
`python -m tools.benchmark_parallel --help` 可在同一 GPU 上对比合批与逐副本执行的完整步耗时。

## 显式加速动力学

构造 `Simulation` 后调用 `sim.prepare()`，可启用实例专属的算子调度和受支持的 NPT、恒温器 CUDA 片段。`sim.prepare(backend="device")` 请求实验性的 resident 算子循环；返回报告区分完整 `resident` 执行、带受检 Python 边界的 `hybrid` 执行和 `fallback`。默认 `auto` 后端保留 prepared Python/CuPy 路径。`sim.prepare(optimize=False)` 清除计划。预热使用独立数组，不会推进已初始化轨迹。

device 路径需要可选原生扩展、匹配的 CUDA/Torch 构建、受支持的内置算子和力提供者，以及 FP64 设备数组。普通 NEP 运行不会加载 sampling 包；自定义或不受支持的操作保留受检 Python 路径。解释速度结果前，应检查报告并与普通路径比较完整 MD 步。原生 graph 提交次数不是 kernel 次数；计划和 graph 指针不写入 checkpoint，恢复后应重新 prepare。

`sim.attach(callback, interval=100)` 在总完成步数 100、200 等调用 `callback(sim)`，不会在第 0 步自动调用。普通、prepared 和 resident 路径使用相同的注册顺序。应在 prepare 前注册回调，修改注册后重新 prepare。受支持的显式间隔允许 resident 路径运行到下一次回调边界。

不可变的 `pydyn.dynamics.compiler` pointwise API 可组合受支持的 FP64 状态表达式。[不依赖私有模型的示例](../examples/dynamics/operator-compiler/run.py)展示生成区域并与独立 kernel 比较。力请求、几何发布、归约与未知回调仍是边界；生成区域覆盖率本身不是完整步加速证据。

## 加速 HotPP 简明教程

### 1. 准备环境和模型

需要同一个 Python 环境能导入 CUDA 版 PyTorch、CuPy、ASE、PyDyn 和带
`hotpp.inference.PreparedInference` 的 HotPP。第一次运行会编译并捕获 CUDA Graph，
启动可能需要几分钟；这不是每步 MD 的耗时。

加速接口读取 **eager 模型对象**，例如从已正确恢复训练权重的 `model` 导出：

```python
torch.save(model.cpu().eval(), "model.eager.pt")
```

仅改文件扩展名不能把 `.ckpt` 或 TorchScript 变成 eager 模型。
如果手头只有 `.ckpt`，先用对应训练配置恢复模型并严格加载权重，再导出；不要猜网络参数。
旧 TorchScript 文件继续使用 `MiaoForceModel(neighbor, model_file="model.pt")`。
两种接口对照时必须使用同一权重，不能仅因文件同名就认为模型相同。

### 2. 先运行小体系

在仓库根目录运行；`--structure` 使用 ASE 可读取的结构文件：

```bash
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble nve --steps 20 --dt-fs 0.25 --outdir outputs/hotpp-nve
```

默认初温 300 K、随机种子 1234，每运行 5 步暂停 1 秒，以避免持续占用 GPU。
输出 `thermo.csv` 和 `final.xyz`。温度初始化会重新生成动量，不沿用输入速度。
请在已安装兼容 CUDA、PyTorch、CuPy 和 HotPP 的 Python 环境中执行上述命令。
正式运行可设 `--pause 0`，但须先验证模型、
结构和时间步；示例默认值不是所有材料的推荐生产参数。

切换到 NVT 或 NPT：

```bash
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble nvt --steps 20 --temperature 300 --t-tau-ps 0.1 --outdir outputs/hotpp-nvt
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble npt --steps 20 --temperature 300 --pressure-gpa 0 \
  --t-tau-ps 0.1 --p-tau-ps 1 --outdir outputs/hotpp-npt
```

| 模式 | 积分器 | 加速模型固定输出 |
|---|---|---|
| NVE | `OptimizedVelocityVerlet` | 能量、力 |
| NVT | `NVTNoseHoover` | 能量、力 |
| NPT | `MTTKNPT`，三轴耦合 `xyz` | 能量、力、virial |

### 3. 嵌入自己的脚本

```python
import torch
from pydyn import ForceEvaluator, OptimizedMiaoForceModel, VerletCudaNeighborList
from pydyn.dynamics import OptimizedVelocityVerlet

torch.set_float32_matmul_precision("highest")
model = torch.load("model.eager.pt", map_location="cuda", weights_only=False)
neighbor = VerletCudaNeighborList(state.N, 64, float(model.cutoff), skin=0.5)
provider = OptimizedMiaoForceModel(
    neighbor, model, runtime_properties=("potential_energy", "forces", "virial")
)
evaluator = ForceEvaluator.from_model(provider)
ensemble = OptimizedVelocityVerlet(evaluator)  # 仅固定盒子 NVE 快速积分器
```

这里的 `64` 是邻居初始容量提示，不是截断邻居数。`skin` 只影响候选邻居复用，
物理 cutoff 必须与模型一致。必须使用完整有向邻居表；PyDyn 几何保留 FP64。
Graph 的输出属性在构造时固定，NPT 必须提前包含 `virial`。
外部修改位置、盒子或元素后调用 `simulation.invalidate_caches({"r", "box", "atomic_number"})`，
只列出实际改动字段；不确定时用 `simulation.invalidate_caches()`。
如果要留存历史输出，使用 `.copy()`；不要依赖 Graph 缓冲区在后续调用中保持不变。

### 4. 对自己的模型复核

```bash
python tests/gpu_checks/hotpp_consistency.py --model model.eager.pt \
  --structure small.xyz --output outputs/hotpp-check.json --steps 20 --pause 2
```

该检查限定不超过 256 原子，比较普通接口、编译加速接口和独立 ASE 邻居表＋FP64
原始模型，并逐步比较 NVE/NVT/NPT。若有**同权重、未冻结**的 TorchScript 导出，
加 `--torchscript model.script.pt`，脚本会先逐张量核对权重，再走实际普通部署接口。
不传该选项时，普通接口使用同一 eager 权重，避免混用不同 checkpoint。

这里的使用范围是普通、冻结权重的短程 MiaoNet。电荷条件、长程、自旋等扩展不在此
教程和验证范围内。短轨迹一致性说明加速接入没有引入超出容差的偏差，不能代替
长时间能量漂移、温压分布、结构稳定性或模型本身准确性的检验。

## 原生 GPUMD NEP 接口

`NEPForceModel` 直接调用 GPUMD CUDA 内核，支持普通 NEP3/4/5 及 ZBL 模型。
Linux/WSL 下从外部 GPUMD 源码构建可选库，需要 `nvcc`；`--arch` 应匹配 GPU：

```bash
python tools/build_nep_backend.py --gpumd-source /path/to/GPUMD --arch 89
python examples/nep_nve.py --structure model.xyz --model nep.txt \
  --library build/nep/libpydyn_nep.so --steps 1000
```

```python
from pydyn import NEPForceModel, ForceEvaluator
from pydyn.dynamics import OptimizedVelocityVerlet
model = NEPForceModel("nep.txt", library="build/nep/libpydyn_nep.so", fixed_cell=True)
ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
```

也可用 `PYDYN_NEP_LIBRARY` 指定动态库。输出为 GPU 上的总能量（eV）、
`(N,3)` 力（eV/Å）和完整 `(3,3)` virial（eV，等于 `-体积×应力`）。
坐标须为当前设备上的连续 FP64 CuPy 数组，调用须使用 CUDA legacy default stream。
力数组借用原生缓冲区，下次计算会覆盖；保存历史结果时须 `.copy()`。

普通调用现在对完全相同的几何复用完整能量/力/virial，不会因分开请求而重算。
NPT 仅更新变化的元数据，元素不变时不下载、不重新映射。重新运行
`tools/build_nep_backend.py` 构建动态库，可进一步避免变盒时重新上传类型；旧库仍
可使用缓存的主机类型映射。现有采样和 NPT 脚本无需修改。
`publish_fresh_cache=True` 允许普通调用复用 `compute_fresh` 的结果，代价是额外快照。

重建库后，默认 `neighbor_backend="auto"` 选择 PyDyn 的 `VerletCudaNeighborList`；
旧库则回退到 GPUMD 内部搜索。显式 `neighbor_backend="pydyn"` 要求新接口，
`"gpumd"` 保留原生对照。PyDyn 提供有向邻居和周期像位移，GPUMD 保留径向／角向
筛选及描述符、能量和力内核。更新接口后须重新构建动态库。

仅对 `"gpumd"` 路径，`device_box=True` 使当前设备上的连续 FP64 CuPy 盒子、逆矩阵
和小盒子扩展矩阵驻留 GPU。用 `model.uses_device_box` 确认；旧库自动使用主机路径，
也可用 `device_box=False` 显式对照。GPU 验证盒子后仍返回 5 个控制整数（20 字节），
用于错误处理、大小盒分支和邻居网格分配，因此并非无同步后端。仅在改变时传输
PBC 和元素；盒子更新会保守地重建邻居表。

`fixed_cell=True` 表示两次普通 `compute` 调用之间，`compute_fresh` 可假定
元素、盒子和 PBC 不变，以省去元数据同步。NPT 或可变元数据应保持默认 `False`。
外部修改几何后须通知驱动器/积分器。单个模型实例不支持并发调用或多 GPU 分摊。
不支持电荷、自旋、温度依赖 NEP，也不隐式读取 `run.in` 或启用 DFT-D3。
链接的 GPUMD 后端遵循 GPL-3.0-or-later。

旧库可能在工作目录写入 `neighbor.out`；重建后的库禁用该诊断及其邻居计数下载，
仍在引擎创建时打印模型信息。仓库忽略旧诊断文件及整个 `benchmarks/` 验证输出目录。
建议在独立运行目录保存输出。
PyDyn 近邻路径检查坐标和盒子的有限性；原生 GPUMD 路径不扫描坐标。
两条路径均不扫描全部输出的 NaN/Inf，调用方仍须按需检查返回结果。

### 多力场与 sampling 共享近邻

先创建所有组件，再在任何计算或模拟初始化之前收集需求并绑定：

```python
from pydyn.neighbors import SharedNeighborList

# nep = NEPForceModel(..., neighbor_backend="pydyn")
# hotpp 为普通或加速 HotPP 实例
neighbors = SharedNeighborList.bind({"nep": nep, "hotpp": hotpp}, skin=0.3)
# 原有物理力合成和 ForceEvaluator 配置继续使用。
```

其他 NEP、普通／加速 HotPP 实例可作为额外条目加入字典。各组件通过
`neighbor_request()` 声明需求；隐藏内部近邻、没有此约定的后端会明确拒绝。
这个服务只共享近邻，不改变多个物理势的合成规则。其他组件实现相同的需求声明
和近邻接口即可参与；sampling 适配器及示例在独立的 `sampling` 分支开发。

服务按最大 cutoff 加 skin 建立完整候选表，同一构型只刷新一次几何，再在 GPU
按各 cutoff 和 full／half 要求筛选；相同需求复用视图及 CSR 转换。
筛选复用主表距离，只压缩一次掩码；NEP 直接读取 CSR，避免重复查询及逐步容量下载。
“一次”指同一构型共享，整个轨迹仍按 Verlet 安全条件重建。变盒、坐标包裹、PBC、
原子数／顺序和元素变化均须校验。返回数组按只读约定使用，每个轨迹独占服务；
sampling 自身的几何和容量限制仍保留，不能静默截断或合并不同周期像。

当前 PyDyn Verlet 仍会在每次几何刷新时读取小型盒子／PBC 到主机，用于验证和
形变安全界；NEP 外部求值入口本身不再需要主机盒子。筛选、快照及原生格式转换
仍有开销，共享不保证比 GPUMD 更快。cutoff 相差很大时最大候选表会占更多内存，
应以实际任务短跑决定统一共享还是分组共享。

[English](user_manual.md) | 中文

geometry-only、无约束和无 hook 的运行可使用
[HotPP 快速 NVE 示例](../examples/hotpp_optimized_nve.py)。NVT/NPT 应使用标准系综；
需要压力时应在 HotPP runtime 属性中包括 virial。

PyDyn 是一个基于 CuPy/CUDA 的动力学、Monte Carlo 与最小化框架，支持原子、
晶胞和自旋自由度。它目前仍属于研究代码风格的项目：示例是最佳起点，
公共 API 也仍在逐步完善。

### 邻居列表默认重建策略

`SharedNeighborList` 和 `VerletCudaNeighborList` 的默认 `cell_policy` 已从
`"deformation"` 改为 `"lammps"`。足够大的全周期晶胞使用晶胞角点运动的 skin
判据；非周期晶胞使用笛卡尔位移。小晶胞、多镜像和混合周期条件保留仿射安全
回退。需要原有策略时，请显式传入 `cell_policy="deformation"`。重建时固定原子
winding，整晶胞运动仍会触发安全检查。

### 原生执行的回退和失败

普通 NVE/NVT 的 resident 路径不要求设置压力目标。压力图仅支持经过验证的
CuPy 13.6.0 FP64 LU 接口；其他版本、未知接口或开启 linalg 错误检查时保留
经检查的 Python/CuPy 路径。该限制不影响普通 MD 的使用。

执行前的配置检查失败，或完整步之后的无 hook 观察器异常，可以修正后重新
`prepare()`。原生/混合步中途失败需要从独立检查点新建模拟；重新 prepare
不能修复半步状态。原生计数器只记录成功完成提交校验的步，失败不会回滚数组。

## 动力学导入入口

动力学驱动器、初始化器和系综统一从 `pydyn.dynamics` 导入，与
`pydyn.mc`、`pydyn.minimize` 并列：

```python
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet, MaxwellBoltzmannDistribution
```

这是一次破坏性的导入路径变更。已有脚本应按下表更新：

| 原导入 | 新导入 |
| --- | --- |
| `from pydyn.simulation import Simulation` | `from pydyn.dynamics import Simulation` |
| `from pydyn.initializer import MaxwellBoltzmannDistribution` | `from pydyn.dynamics import MaxwellBoltzmannDistribution` |
| `from pydyn.ensembles.verlet import VelocityVerlet` | `from pydyn.dynamics import VelocityVerlet` |
| `from pydyn import Simulation, BarostatConfig` | `from pydyn.dynamics import Simulation, BarostatConfig` |

旧模块和顶层动力学类导出已删除，不提供兼容转发。原来的全部
`pydyn.ensembles.*` 实现模块迁入 `pydyn.dynamics.ensembles.*`；
类名和参数保持不变。`State`、`SimulationContext`、`ForceEvaluator`
等共享对象沿用原有导入方式。

## 缓存与外部状态修改

标准系综会自动合并同一结构、同一 provider 的后续属性请求；结构或实际依赖
变化后重新计算，动量变化不使纯几何势失效。自定义 updater 应从 `update()` 返回
本次持久修改的字段，如 `{"r"}` 或 `{"spin.spins"}`；没有修改时返回空集合，
未声明则保守刷新。内置 MC updater 自动报告接受 move 的修改。

如果在 Simulation 之外直接写数组，下一步前通知所有相关缓存：

```python
sim.state.r[0, 0] += 0.01
sim.invalidate_caches({"r"})
# 不确定修改范围或改变未纳入缓存键的模型参数时：
sim.invalidate_caches()
```

频繁在快速 MD 步后读取势能时，可在构造 `OptimizedMiaoForceModel` 或
`DPA4CForceModel` 时设置 `publish_fresh_cache=True`，让普通读取复用已验证输出。
默认关闭，以免纯 MD 每步支付快照复制和校验成本。HotPP 可复用 runtime 已包含的
能量；DPA4C 的 fresh 请求必须包含 `POTENTIAL_ENERGY` 才能复用该能量。
仅请求力后再读未缓存的能量仍会补算。自定义 op 的声明契约见开发者手册。

## 快速开始

先安装与本地 CUDA 运行时匹配的 CuPy 包，然后在仓库根目录以可编辑模式
安装 PyDyn。以 CUDA 12.x 为例：

```bash
pip install cupy-cuda12x
pip install -e .
```

也可以使用对应的可选 extra：

```bash
pip install -e ".[cuda12]"
```

检查环境中只安装了一个 CuPy 包：

```bash
pip freeze | grep -i cupy
python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.runtimeGetVersion())"
```

需要时构建 CUDA 邻居表扩展：

```bash
python setup.py build_ext --inplace
```

在 CuPy/CUDA 环境正常工作的机器上运行测试套件：

```bash
python -m pytest -q
```

PyDyn 的运行时数组不使用 NumPy 回退方案。模拟状态数组是 CuPy 数组；
仅在 ASE I/O 等边界 API 中才转换为 NumPy。

## 示例导航

示例按功能分组。每个目录都有一个 `run.py` 入口点和一份简短的本地 README。

| 目标 | 示例 | 涉及的功能 |
| --- | --- | --- |
| 原子与晶胞最小化 | [atomic-fire](../examples/minimize/atomic-fire/README.md) | 使用 FIRE 松弛原子位置和晶胞矢量 |
| 仅自旋最小化 | [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md) | 使用 FIRE 松弛 VSe2 自旋方向 |
| NVT 动力学 | [nvt-nhc-hotpp-carbon](../examples/dynamics/nvt-nhc-hotpp-carbon/README.md) | 使用 HOTPP 碳模型的 Nose-Hoover 链恒温器 |
| 3D NPT 检查 | [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md) | EMT 分方向 NPT，包括静水压和各向异性模式 |
| 2D 非静水压 NPT | [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md) | 真空方向固定时石墨面内压力的模拟 |
| 自旋动力学 | [llg-vse2](../examples/spin/llg-vse2/README.md) | 使用随附的 VSe2 磁性模型进行 LLG 自旋动力学模拟 |
| 磁性冒烟测试 | [heisenberg-smoke](../examples/spin/heisenberg-smoke/README.md) | 小型 Heisenberg/LLG 接口检查 |
| 定长自旋 MC 论文基准 | [mc-heisenberg-spirit-paper](../examples/spin/mc-heisenberg-spirit-paper/README.md) | 与 Spirit 论文公布的多尺寸 Heisenberg MC 结果比较 |

简短的冒烟测试命令：

```bash
python examples/minimize/atomic-fire/run.py --steps 20
python examples/minimize/spin-fire-vse2/run.py --steps 20
python examples/dynamics/nvt-nhc-hotpp-carbon/run.py --steps 20
python examples/dynamics/npt-emt-3d-hydro/run.py --mode iso --steps 20
python examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py --steps 20
python examples/spin/heisenberg-smoke/run.py --L 4 --steps 20
python examples/spin/llg-vse2/run.py 300 --steps 20
```

## 核心概念

### 状态

`State` 在 GPU 上存储原子数据：

- `r`：以 Angstrom 为单位的位置
- `p`：以 `amu * Angstrom / ps` 为单位的动量
- `m`：以 `amu` 为单位的质量
- `box`：以 Angstrom 为单位的晶胞矢量
- `atomic_number`：元素序数
- `pbc`：周期性边界条件标志
- `spin`、`nh_thermostat` 和 `mttk_barostat` 等扩展

通常使用 ASE 构造模拟状态：

```python
from ase.io import read
from pydyn import State

atoms = read("structure.xyz")
state = State().from_atoms(atoms)
```

`state.volume` 为 `abs(det(state.box))`，单位为 Angstrom³，返回零维 CuPy
数组（未设置盒时为 `0.0`）。具体邻居表后端仍可能要求右手、非奇异晶胞。

`SpinExtension.magnetic_moment` 保留历史名称，返回**无量纲归一化磁化矢量**
`sum(spins) / sum(magnitude)`，不是以 Bohr 磁子为单位的总磁矩，也不是单位方向。
总磁矩大小为零时返回零矢量，未填充自旋时返回 `None`。若需要总磁矩，使用
`cp.sum(state.spin.spins, axis=0)`。定长自旋表示对不超过 `0.01` Bohr 磁子的
输入磁矩将方向和大小倒数置零，但在归一化分母中保留其输入大小。ASE 输入须在
`atoms.info["spin"]` 中提供磁矩矢量。

`SpinMTTKNPT.get_spin_temperature` 与 `SpinExtension.get_spin_temperature`
使用同一方向矢量估计式，分母接近零时返回零。对于只依赖方向的 Heisenberg 模型，
仅改变磁矩大小不会缩放这一诊断温度。

### 上下文

`SimulationContext` 存储热力学目标和约束。压力和应力输入可使用 `bar`、
`GPa` 或 `eV/A^3`；PyDyn 内部使用 `eV/A^3`。

```python
from pydyn import SimulationContext, TargetStress
from pydyn.constraints import RemoveCOMMomentum

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 1.0, "y": -1.0}, unit="GPa"),
    constraints=[RemoveCOMMomentum()],
)
```

解析后的模拟上下文会在应用约束后计算粒子热自由度。这会影响温度和
Nose-Hoover 恒温器质量的计算。

### 力计算

PyDyn 通过 `ForceEvaluator` 路由力属性。单个力模型可以提供所有属性：

```python
from pydyn import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel

force_evaluator = ForceEvaluator.from_model(EMTForceModel())
```

更高级的设置可以通过 `ForceRegistry` 将不同属性路由至不同的力提供器，
例如由机器学习势提供原子力，由磁性模型提供自旋力矩。规范属性名称位于
[`pydyn/forces/properties.py`](../pydyn/forces/properties.py)。

HotPP 模型文件必须来自可信来源：优化加载器通过
`torch.load(weights_only=False)` 反序列化 Python 对象。校验和只能确认文件身份，
不能使不可信模型变得安全。

`HeisenbergForceModel` 默认使用 Python 原子对循环搜索邻居，工作量为 O(N²)，
并伴随 GPU 标量同步，适合小型冒烟测试。更大体系可传入 `VerletCudaNeighborList`；
需要显式枚举周期镜像的小晶胞可使用 `SmallCellNeighborList`，并遵守各后端的几何限制。

### 系综

系综将 `State` 推进一个时间步。常用选项包括：

- `VelocityVerlet`：类似 NVE 的原子动力学。
- `NVTNoseHoover`：使用 Nose-Hoover 链恒温器的原子 NVT。
- `MTTKNPT`：对选定晶胞分量进行 LAMMPS 风格的分方向 NPT。
- `SpinLLG`：通过 LLG 进行自旋动力学模拟。

`Simulation` 驱动器负责初始化、步进、时间、步数和观察器通知：

```python
from pydyn import SimulationContext
from pydyn.dynamics import Simulation, NVTNoseHoover, MaxwellBoltzmannDistribution

ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    context=SimulationContext(target_temp=300.0),
    dt=0.001,
    initializer=[MaxwellBoltzmannDistribution(300.0)],
    ensemble=ensemble,
)
sim.run(10000)
sim.finalize()
```

`MaxwellBoltzmannDistribution` 要求有限且严格为正的温度；只有
`target_temp=None` 才回退到上下文温度。零、负值、非有限值、布尔值和字符串会在
修改动量前被拒绝。初始化器将全部 `3N` 个动量分量重标定到动能 `1.5 N kB T`，
随后由 `Simulation` 应用约束。对 `RemoveCOMMomentum`，单次投影后的温度
不保证恰好等于目标值，但系综平均符合目标。在投影前直接改用减少后的自由度会降低
平均温度。

`NVTBerendsen` 要求有限且为正的 `t_tau` 和目标温度。每步动量缩放限制在
`[0.9, 1.1]` 内；在开平方前限制缩放因子的平方，使强降温步也不会因负根号产生 NaN。

原子动量初始化和 LLG 热噪声使用 CuPy 全局随机流。在模拟设备上于初始化前调用
`cp.random.seed(seed)`，可在相同软件、设备及随机抽样顺序下重放轨迹。穿插其他
随机抽样会改变轨迹；目前不提供逐模拟独立随机流。

### 最小化

最小化使用自由度适配器而不是系综。请明确选择活跃变量：

- `AtomDOF`：原子位置。
- `CellDOF`：晶胞矢量。
- `SpinDOF`：自旋方向。
- `CompositeDOF`：在一次优化中组合多个适配器。

```python
from pydyn import AtomDOF, CellDOF, CompositeDOF, FIRE, Minimization

dof = CompositeDOF(state, [AtomDOF(state), CellDOF(state)])
optimizer = FIRE(dt_start=0.005, dt_max=0.05)
driver = Minimization(dof, optimizer, force_evaluator, context)
driver.run(max_steps=2000, fmax=0.01)
```

参见 [atomic-fire](../examples/minimize/atomic-fire/README.md) 和
[spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md)。

## 分方向 NPT

NPT 使用 LAMMPS 风格的分量名称：

- 法向分量：`x`、`y`、`z`
- 剪切分量：`xy`、`xz`、`yz`
- 耦合模式：`none`、`xy`、`xz`、`yz`、`xyz`

未列出的分量保持固定。这对 2D 薄层很重要：让真空方向保持非活跃，
以免真空发生塌缩。

静水压 3D NPT：

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(
        {"x": 1.0, "y": 1.0, "z": 1.0},
        unit="GPa",
    ),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig.iso(p_tau=1.0),
    force_evaluator=force_evaluator,
)
```

固定真空方向的 2D 面内 NPT：

```python
context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 2.0, "y": -2.0}, unit="GPa"),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig(("x", "y"), "none", p_tau=0.5),
    force_evaluator=force_evaluator,
)
```

示例：

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)

对于薄层体系，报告的压力仍按完整的 3D 晶胞体积归一化，其中包括固定的
真空厚度。

## 磁性 Monte Carlo

PyDyn 提供独立的 Metropolis Monte Carlo driver，以及可嵌入 `Simulation` 的
updater。0.1 版只改变磁性自由度；原子位置、动量、元素种类、晶胞和原子数均
保持固定。

使用 move、能量适配器、目标分布和 seed 构建 sampler：

```python
from pydyn import MonteCarlo, SimulationContext
from pydyn.forces import ForceEvaluator, MAGNETIC_ENERGY
from pydyn.mc import (
    CanonicalTarget,
    CartesianSpinMove,
    ForceEvaluatorEnergy,
    MetropolisSampler,
)

evaluator = ForceEvaluator.from_model(model)
sampler = MetropolisSampler(
    moves=[CartesianSpinMove(width=0.25)],
    energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
    target=CanonicalTarget(),
    seed=20260904,
)
mc = MonteCarlo(
    state=state,
    context=SimulationContext(target_temp=500.0),
    sampler=sampler,
)
mc.run(1000)
print(mc.step_count, mc.attempt_count, mc.acceptance_rate)
```

`CartesianSpinMove` 添加对称三维高斯位移，可同时改变磁矩方向和长度。
`SpinRotationMove(theta_max=...)` 在球冠上均匀取样，保持被选位点的长度。
两者都要求 `CanonicalSpinExtension` 中存在 active 位点，不改变自旋动量，且
只使用 sampler 注入的随机生成器。

一次 attempt 是一次 proposal 和接受判决。一次 sweep 包含配置的
`attempts_per_sweep`；默认情况下，磁性 move 请求每个 active 位点一次尝试。
attempt 和 sweep 都不表示物理时间。canonical target 要求有限、严格为正的
静态温度。

按 attempt 索引派生的随机流，使链可由初态、seed、move schedule 和 move
参数复现。保存物理 `State` 的同时保存 `sampler.state_dict()`，并通过以下方式
恢复到匹配的 sampler：

```python
sampler.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

加载时会核对版本、move 名称、归一化权重、move 配置、计数器，以及恢复状态的
当前能量，然后才允许继续运行。这是内存序列化 API；PyDyn 尚未定义统一的
磁盘 MC checkpoint 格式。

当 sampler 嵌入 `Simulation` 时，两次 MC 更新之间的 MD 步会让 sampler 的
能量缓存过期，直接 `sampler.state_dict()` 得到的快照可能无法通过恢复时的
能量核对。嵌入式 checkpoint 应通过 updater 保存，它会在序列化前用当前状态
刷新能量缓存：

```python
saved_sampler = updater.state_dict(simulation.state, simulation.conditions)
updater.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

updater 快照是版本化的，在嵌套的 sampler 状态旁记录 cadence
（`interval`、`attempts`）；恢复到 cadence 不同的 updater 会被拒绝。
嵌套的 sampler 快照可通过 `saved_sampler["sampler"]` 取出，直接交给
`MetropolisSampler.load_state_dict`。也可以等价地把状态和条件传给
`sampler.state_dict(simulation.state, simulation.conditions)`。物理时钟
（`step_count`、`time`）和热浴状态属于 MD checkpoint，不包含在 sampler
快照中。

混合动力学使用 step 边界 updater：

```python
from pydyn import MonteCarloUpdater
from pydyn.dynamics import Simulation

simulation = Simulation(
    state=state,
    context=context,
    dt=0.001,
    initializer=initializers,
    ensemble=ensemble,
    updaters=[
        MonteCarloUpdater(sampler=sampler, interval=100, attempts=64)
    ],
    observers=observers,
)
```

updater 在一个完整 MD step 结束后、observer 之前运行，并先将 sampler 能量
与 MD 修改后的状态同步。MC attempts 不推进 `Simulation.time` 或
`Simulation.step_count`；下一次力计算和 observer 都能看到接受后的自旋变化。

正确性回退路径对每个 trial 重算总能量。力 provider 可以提供精确的局部
`delta_energy`；`LandauHeisenbergForceModel` 已对单个 canonical spin 提供该
路径，但局部差分不是必需条件。因此通用 ML 势可以正确运行，但可能较慢。
本版本不提供自动步长调节、cluster sampling、原子 move、元素交换、体积 move、
半巨正则、GCMC 或 NPT MC。

参考 [mc-landau-heisenberg](../examples/spin/mc-landau-heisenberg/README.md)
和 [tspin-mc-hybrid](../examples/spin/tspin-mc-hybrid/README.md)。前者报告分块
标准误和多 seed MC/TSPIN 构型比较；后者明确区分 MD 物理时间与 MC attempts。

## 观察器与输出

观察器的 `interval` 必须是正整数，布尔值和浮点数会在构造时被拒绝。

观察器接收 `Simulation` 或 `Minimization` 驱动器。

常用观察器：

- `TableLogger`：以制表符分隔的标量日志文件。
- `ConsoleLogger`：将标量日志输出到 stdout。
- `HistoryRecorder`：在内存中记录标量历史，用于诊断和测试。
- `StateValidator`：所选模拟状态字段中出现 NaN 或 Inf 时抛出异常。
- `TrajectoryWriter`：将原子构型追加到 ASE 支持的文件中。
- `CheckpointWriter`：覆盖写入单帧检查点。

示例：

```python
from pydyn import TableLogger, TrajectoryWriter, StateValidator

observers = [
    StateValidator(fields=("r", "p", "box"), interval=1),
    TableLogger(
        "outputs/log.txt",
        {
            "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
            "conserveE": lambda sim: sim.ensemble.get_conserved_energy(
                sim.state, sim.conditions
            ),
        },
        interval=100,
    ),
    TrajectoryWriter("outputs/trajectory.xyz", interval=1000),
]
```

## 单位

PyDyn 内部保持一套统一的单位约定，并在边界处进行转换。

| 物理量 | 内部单位 |
| --- | --- |
| 长度 | Angstrom |
| 时间 | ps |
| 能量 | eV |
| 质量 | amu |
| 动量 | `amu * Angstrom / ps` |
| 力 | `eV / Angstrom` |
| 位力 | eV |
| 压力/应力 | `eV / Angstrom^3` |
| 温度 | K |

方便时，可在输入边界使用 `TargetStress(..., unit="GPa")` 或
`TargetStress(..., unit="bar")`。

## 故障排查

- CUDA 邻居表扩展出现 `ImportError`：运行
  `python setup.py build_ext --inplace`。
- CuPy 找不到 CUDA：只安装一个与本地 CUDA 运行时匹配的 CuPy 软件包，
  例如 CUDA 12.x 使用 `cupy-cuda12x`。PyDyn 在运行时要求使用 CuPy
  数组，不会回退到 NumPy。
- NPT 拒绝某个分量：对应轴必须采用周期性边界条件。对于 `z` 方向非周期的
  2D 薄层，只能使用 `x`、`y` 等面内分量，并可选择使用 `xy`。
- 以不同的恒温器或恒压器配置复用 `State` 可能引发 `ValueError`。
  在开始物理设置不同的模拟之前，请移除或重新创建相应的模拟状态扩展。


## Uhlenbeck--Ford 参考势

`UFMForceModel` 计算截断内的 `U(r)=-epsilon*log(1-exp(-(r/sigma)**2))`，
提供能量、原子力和 virial，单位为 eV 和 Å。每个无序原子序数对必须显式给出
`UFMParameter(epsilon=..., sigma=..., cutoff=..., shifted=...)`，不使用隐式混合规则。
参数不可变且要求正值。可传入覆盖全部截断的半邻居表，或通过
`SharedNeighborList.bind({"reference": ufm}, skin=...)` 显式绑定。

`UFMParameter.scaled(p=..., temperature=..., sigma=...)` 在构造时一次性设置
`epsilon=p*kB*temperature`，默认 `cutoff=4*sigma`；参数温度不跟随恒温器变化。
默认不平移能量。`shifted=True` 减去截断处能量，使能量连续到零，但不改变截断内
的力与 virial，也不平滑截断处的力。零距离处对数发散，重叠原子会报错。


## 物理力模型的线性组合

`LinearCombinationForceModel` 支持任意非空数量的具名分量。省略权重时全部为 1；
同一组有限实数权重用于能量、力和 virial，可为负值且不要求和为 1。
可用属性取已声明分量能力的交集，未知声明保留运行时检查。Delta 模型必须预测
相对于基线的残差。TI 耦合路径使用 `reference:1-lambda, target:lambda`。

分量名称和模型固定，`weights` 为只读映射；在完整步之间调用
`mixed.set_weights({"base":1.0,"delta":0.5})` 原子地替换完整权重映射。
更新清除组合结果、分量快照及子模型结果，邻居资源仍由提供者独立维护；已有优化 Verlet 参数键检查
自动刷新保存的旧力。连续改变哈密顿量会做功，本身不等于平衡 TI。

默认仅计算请求的属性。若观察器需要力计算时同步的未加权分量能量，构造时设置
`retain_component_energy=True`。零权重分量仍计算请求属性。通过
`component_result(name, property)` 读取分量结果，历史数据须显式复制；组合结果
和分量结果拥有独立存储，公开结果应视为只读。共享邻居表显式绑定到子模型。
权重为不依赖坐标的外部系数；依赖坐标的权重需要额外梯度项，不属于此接口。
