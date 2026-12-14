# PyDyn 用户手册

PyDyn 支持 Python 3.10 及更高版本，并需要匹配的 CuPy/CUDA 环境。

## Python 前端与 Jupyter 示例

入口见 [Python 前端参考](python_frontend_zh.md) 和 [可执行 notebook](../examples/notebooks/md_frontend.ipynb)。默认 Cu＋EMT 小算例需要 CUDA 和 CuPy。可选 NEP＋sampling 路径使用独立安装的 pyGAS 和原始模型产物。

通过 `sim.attach(callback, interval=100)` 注册普通函数；函数接收 `callback(sim)`，在完成步 100、200 等执行，位于 updater 和采样提交之后，按注册顺序调用。不自动调用第 0 步，间隔跨多次 `run()` 累计。请在 `prepare()` 前注册；修改注册表、间隔或回调身份后重新准备。显式间隔让常驻后端运行到下一回调再交给 Python；旧未知 observer 仍保留逐步调用。保存历史使用 `.copy()`／`State.copy()`，外部数值修改后通知缓存。

## 显式加速动力学

构造 `Simulation` 后调用 `sim.prepare()`，可启用实例专属的算子调度和受支持的 NPT、恒温器 CUDA 片段。`sim.prepare(backend="device")` 请求实验性的 resident 算子循环；返回报告区分完整 `resident` 执行、带受检 Python 边界的 `hybrid` 执行和 `fallback`。默认 `auto` 后端保留 prepared Python/CuPy 路径。`sim.prepare(optimize=False)` 清除计划。预热使用独立数组，不会推进已初始化轨迹。

device 路径需要可选原生扩展、匹配的 CUDA/Torch 构建、受支持的内置算子和力提供者，以及 FP64 设备数组。普通 NEP 运行不会加载 sampling 包；自定义或不受支持的操作保留受检 Python 路径。解释速度结果前，应检查报告并与普通路径比较完整 MD 步。原生 graph 提交次数不是 kernel 次数；计划和 graph 指针不写入 checkpoint，恢复后应重新 prepare。

算子可各自持有不同的力 evaluator，系综不必统一持有 evaluator。hybrid device 执行保留各算子的路由。完整 resident 执行目前要求恰好一个不同的算子 evaluator；没有或存在多个 evaluator 时，准备报告会明确说明 resident 的回退原因，并继续尝试受支持的 hybrid/Python 路径。

`sim.attach(callback, interval=100)` 在总完成步数 100、200 等调用 `callback(sim)`，不会在第 0 步自动调用。普通、prepared 和 resident 路径使用相同的注册顺序。应在 prepare 前注册回调，修改注册后重新 prepare。受支持的显式间隔允许 resident 路径运行到下一次回调边界。

## 显式运行前准备（实验功能）

Python 组装方式不变。创建 `Simulation` 后，在 `sim.run(nsteps)` 前调用 `report = sim.prepare()`，即可准备实例内算子执行计划及支持的法向 MTTK NPT 动量/位置融合。未调用准备接口时保持通用路径；`sim.prepare(optimize=False)` 清除计划。

可选的原生 NPT 原型将法向配置下的动量/位置、晶胞、第二段动量演化及内置温压控链的子步循环交给 C++/CUDA 执行器。使用 `PYDYN_BUILD_NATIVE_NPT=1 CUDA_ARCHES=80 python -m pip install .` 构建（按 GPU 和工具链选择 `CUDA_ARCHES`），再照常调用 `sim.prepare()`。准备报告标明是否选中原生片段；未构建扩展时保留 CuPy 融合，普通 `run()` 默认路径不变。原生链分派在配对短测中已显示小幅完整步收益；收益依赖算例和设备，继续作为实验功能。这还不是完整的原生 NPT 循环：力计算、邻居、sampling 和回调继续走现有流程。原子动能仍在每个子步使用原有 CuPy 求和；自定义链实现保留 Python 分派。已安装但无法加载的扩展会报告构建/导入错误，不会静默回退。

未初始化的模拟会先执行原有初始化器和初始化回调。除此之外，准备过程不推进时间、不修改物理状态、不提交偏置历史；内核预热使用独立临时数组。返回字典包含 `prepare_seconds`、`optimized` 和 `fallbacks`；回退说明表示该片段不支持优化，不代表跳过物理检查。短轨迹的收益可能不足以抵消准备成本。支持的计划会报告 `Generated fixed operator call sequence`：消除逐节点解释及空请求作用域，保留带检查的 Python 回调边界；超长计划继续解释执行。

准备模式冻结算子顺序、时间系数、时间步长、提供者路由、回调身份、特化配置及状态数组布局。修改这些结构后必须重新 `prepare()`，否则旧计划会报错。坐标、动量、晶胞、力和支持的温压目标值仍为运行时输入，原位几何修改仍接受精确检查。公开 `run()` 在入口检查结构，单独 `step()` 每次检查，不透明回调边界再次检查；测速应优先使用 `run(nsteps)`。

自定义算子、ensemble 覆盖、剪切控压和不支持的数组保留必要的通用执行。首个融合片段需要内置 NEP/EMT 提供者。Python 交接边界保留求力检查与采样提交顺序。恢复到新模拟后，再次调用 `prepare()`。

PyDyn 支持 Python 3.10 及更高版本，并需要匹配的 CuPy/CUDA 环境。

不可变的 `pydyn.dynamics.compiler` pointwise API 可组合受支持的 FP64 状态表达式。[不依赖私有模型的示例](../examples/dynamics/operator-compiler/run.py)展示生成区域并与独立 kernel 比较。力请求、几何发布、归约与未知回调仍是边界；生成区域覆盖率本身不是完整步加速证据。

## 保存与续跑完整任务

MD、蒙特卡洛和 FIRE 可在成功完成一步、一次扫描或一次迭代后将状态保存为单个 NPZ。
定期存档按全局已完成步数触发，也可以单独保存。续跑时用相同的时间步长、原子顺序、
势模型内容、力路由、权重和科学配置新建驱动器。

```python
sim.checkpoint_every(1000, "latest.npz")
sim.run(2500)
sim.save_checkpoint("latest.npz")
# 新进程中先构建同配置的 fresh，在初始化或准备执行计划前恢复。
fresh.restore_checkpoint("latest.npz")
fresh.run(5000 - fresh.step_count)
```

恢复会跳过启动初始化器。定期存档需重新设置，GPU 执行计划需重新准备。
内置输出文件会分段。独立 pyGAS 需指定新日志目录，并提供
`PyGASForceModel.checkpoint_identity` 和 `checkpoint_config`，才能保存已提交的力和偏置历史。
`pygas.pydyn` 专用格式继续用原接口读取。固定晶胞 NEP 多轨迹在同一步为每条轨迹分别存档，
全部恢复后再推进。部分加载失败时请新建驱动器。只读原子帧可用
`pydyn.checkpoint.read_checkpoint_frame(path)`，只依赖 NumPy。位置、动量和速度的单位
分别为 Å、amu·Å/ps 和 Å/ps。

## 加速 HotPP 简明教程

在 Linux x86-64 上准备兼容的 NVIDIA 驱动、CUDA Toolkit、GCC（含 g++）、curl 和 flock。
脚本先检查 PATH 中的 nvcc，再检查 CUDA_HOME。使用带 venv、ensurepip 和开发头文件的
CPython 3.10–3.12，可通过 `PYTHON` 指定。若系统没有 Python，请用 `--gpu` 指定型号，
联网准备时脚本可下载 Python 3.10。在联网 GPU 节点直接运行 `bash install.sh`，
成功后执行 `Ready` 行给出的激活命令。

| 目标卡 | CUDA Toolkit | 常驻验收 |
|---|---|---|
| P100、V100 | 推荐 12.6 | 实验性 Native CUDA，使用 cu126 |
| 2080 Ti、T4 | 12.6、12.8、12.9 | 实验性 Native CUDA |
| A100、A800、3090、4090、H100、H200 | 12.6、12.8、12.9 | Flash 和 Native CUDA |
| B100、B200、5090 | 12.8、12.9 | Flash 和 Native CUDA |

P100 和 V100 加载 nvcc 12.8 或 12.9 时仍使用 cu126 的 PyTorch，跨小版本组合需要上卡验证。
早于 Ampere 的卡运行示例时请指定 `--resident --backend native_cuda --no-compile`，
关闭 compensated。安装验收不会修改生产脚本参数。

```bash
# 登录节点，有网络即可
bash install.sh --plan --gpu H100 --cuda 12.9
bash install.sh --prepare --gpu H100 --cuda 12.9
# 已分配的计算节点，加载 CUDA 12.9 和 GCC
bash install.sh --offline
source workspace/hotpp-envs/cuda129-cu129-sm90/activate-pydyn
```

把 H100 换成目标型号或架构编号（如 sm_90）。两个节点需通过相同绝对路径共享仓库、
Python 和虚拟环境。准备阶段会将 HotPP 源码存入环境，默认校验下载文件。可在联网安装
或准备时用 `HOTPP_SOURCE` 指定可信本地源码。用 `PYDYN_ENV_ROOT` 指定共享环境根目录，
或用 `PYDYN_ENV` 指定新的独立环境。旧的 .venv 不受影响。每次申请同一架构的 GPU，
遵守调度器的 CUDA_VISIBLE_DEVICES 设置，后续作业加载相同模块并激活环境。

脚本在第一张可见 GPU 上用临时 GaN 测试权重跑常驻 NPT，核对图重放和能量、力、维里的
FP64 参考结果。每个选中的后端应输出一行 PASS，最后输出 Ready。生产前请验证实际模型。
源码修改后需重新安装。

[H–He NPT 样例](../examples/dynamics/npt-hotpp-hhe/README.md) 要求 Flash 常驻执行。
用 `--temperature-K` 和 `--pressure-GPa` 指定温压，`--stop-after-equil` 在平衡终点存档，
检查后用同一任务目录和 `--resume` 进入生产段。

在下方示例命令中增加 `--resident --backend flash` 可要求原生常驻执行，也可选择 `fused` 或 `fast`。
示例在常驻 NVE 下使用标准 Velocity Verlet。Flash 的 `--inline-radial` 和 `--compensated`
分别启用径向插值和补偿式矩阵乘法。两个选项相互独立，默认关闭。启用前请用自己的权重核对数值误差。
同时启用的 Python 写法如下。

```python
provider = OptimizedMiaoForceModel(
    None, model_file="model.eager.pt", backend="flash",
    radial_table="inline", compensated=True,
)
```

HotPP Native CUDA 是可选后端。默认仍为 `fast`，PyDyn 使用固定输入缓冲区时，
`backend="auto"` 直接选择 Flash。仅显式指定 `native_cuda` 时才加载该后端。
使用 Flash resident 仍需编译 PyDyn 自身的设备扩展。

安装支持原生 CUDA 后端的 HotPP 和含 nvcc 的 CUDA 工具包后，短程 MiaoNet 的冻结模型
可选择 `backend="native_cuda"`。默认 `radial_table=False, compensated=False`，
直接在 CUDA 上计算 Bessel 基函数和径向网络。通用示例中用 `--backend native_cuda`
选择该后端。需要插值时另加 `--inline-radial` 或设置 `radial_table="inline"`。
该后端不接受 `radial_table=True` 和 `fuse_radial=True`。
另加 `--resident` 要求使用原生常驻积分循环。
不带偏置的 native_cuda 常驻执行默认启用 `native_bridge=True`。扩展支持时会合并
输入输出复制和校验，准备报告的 `hotpp_native_bridge` 与 `hotpp_native_bridge_reason`
会注明实际选择和原因。设置 `native_bridge=False` 可使用原有的图重放接口。
当扩展支持且九个晶胞分量均未改变时，默认复用已验证的晶胞信息。准备报告的
`hotpp_cell_cache` 和 `hotpp_cell_cache_reason` 记录选择和原因。可用
`native_cell_cache=False` 单独关闭此优化。每次更新几何仍检查坐标和物理边。
续跑时保持后端名称、插值和精度选项与存档时一致。
用 `--checkpoint-every 1000` 定期存档，续跑加 `--resume previous/latest.npz --outdir new-run`，
保持模型选项相同，步数表示新增步数。请使用新的输出目录。

常驻路径需要冻结的短程 FP32 eager 模型、支持分散补边和固定输入缓冲区的 HotPP、
全周期 FP64 状态及通过 `PYDYN_WITH_TORCH=ON` 构建的匹配扩展。
用 `model_file=` 可按文件内容识别模型。内存模型要支持完整重启，需提供 `checkpoint_identity()`。
在构建力计算器前调用 `SharedNeighborList.bind({"physical": provider}, skin=0.5)`。
执行 `sim.prepare(backend="device")` 后检查 `execution_type == "resident"` 和 HotPP 片段。
有向边容量默认按准备时的邻居数、HotPP 扩容系数和对齐要求确定，运行时固定。
可通过 `resident_edge_capacity=` 或 `--edge-capacity` 增大容量。超限后从完整存档用更大容量恢复。
联用静态 pyGAS 时选支持 HotPP replay ABI 1 的独立包，两个分量权重均为 1，共享近邻，
请求能量、力和维里，唯一 hook 为同一个静态 pairs_v1 TorchScript 偏置。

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
其他组件（包括独立 pyGAS 提供者）实现相同的需求声明和近邻接口即可参与。
共享服务管理近邻，各提供者独立计算自己的力。

服务按最大 cutoff 加 skin 建立完整候选表，同一构型只刷新一次几何，再在 GPU
按各 cutoff 和 full／half 要求筛选；相同需求复用视图及 CSR 转换。
筛选复用主表距离，只压缩一次掩码。重新编译 NEP 动态库后，会直接消费候选 CSR，
整数周期像和行起点保持到下次重建，由 NEP 按原生物理 cutoff 筛选。
只有 NEP 的查询不再逐步生成筛选 CSR 和笛卡尔偏移，其他消费者的视图按需生成；旧库仍兼容。
Verlet 默认变盒策略现为 `"lammps"`：用盒子角点移动量扣减可用 skin，再检查原子位移。
NEP 自动创建的邻居表和 `SharedNeighborList` 均采用这个默认值。需要旧仿射策略时，
使用 `VerletCudaNeighborList(..., cell_policy="deformation")`，或在
`SharedNeighborList.bind(components, cell_policy="deformation")` 中显式指定。
小盒子多周期像或混合 PBC 在变盒时仍采用仿射安全界。这里采用的是 LAMMPS 重建规则，
CUDA cell-list 搜索及显式周期像接口仍为 PyDyn 实现，并非移植整个 LAMMPS 邻居模块。
“一次”指同一构型共享，整个轨迹仍按 Verlet 安全条件重建。变盒、坐标包裹、PBC、
原子数／顺序和元素变化均须校验。返回数组按只读约定使用，每个轨迹独占服务；
sampling 自身的几何和容量限制仍保留，不能静默截断或合并不同周期像。

PyDyn Verlet 仅在盒子改变时读取到主机，用于验证和形变安全界；GPU 上的 PBC
仍须下载。精确 GPU 缓存比较与合并的邻居安全检查仍检测原位修改。
NEP 外部求值入口本身不再需要主机盒子。筛选、快照及原生格式转换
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

## 单 GPU 固定晶胞 NEP 多轨迹

`NEPBatch` 让独立轨迹共享一个原生 NEP 引擎。`ParallelSimulation` 按相同的
算子布局和时间步推进 Velocity-Verlet NVE、Nose–Hoover NVT 或 Berendsen NVT。
每条轨迹拥有自己的状态与热力学上下文，原子数、固定晶胞和目标温度可以不同。

```python
from pydyn.dynamics import ParallelSimulation, Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, NEPBatch

# 提供当前 GPU 上彼此独立的 states 和 contexts。
batch = NEPBatch("nep.txt", states, library="libpydyn_nep.so", skin=0.3)
simulations = [
    Simulation(state, context, 0.001, [],
               VelocityVerlet(ForceEvaluator.from_model(provider)))
    for state, context, provider in zip(states, contexts, batch.models)
]
group = ParallelSimulation(simulations, batch)
group.run(1000)
group.finalize()
```

使用未调用 `prepare()`、未嵌入 updater 的模拟。当前支持固定晶胞、固定周期边界
条件和固定原子数。若积分或观察者在步内出错，将新建的各副本恢复到同一完成步和
模拟时间，再创建轨迹组。若恢复替换了状态，在新批次第一次计算力之前调用
`fresh_batch.rebind([sim.state for sim in simulations])`。

[并行 NEP 示例](../examples/nep_parallel.py) 接收显式的结构、模型、原生库、时间步
和温度。用 `tools/build_nep_backend.py` 重新构建 NEP 库可启用批量候选邻居接口，
旧库可走带检查的笛卡尔位移路径。`python -m tools.benchmark_parallel --help` 提供
与同一 GPU 上独立 NVE 模拟配对对比的完整步计时入口。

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

`State.from_atoms()` 默认按 ASE 单位读取原子动量并转换为 amu·Å/ps
（`momentum_units="ase"`）。ASE 结构没有动量时，导入后的原子动量为零。
原先在导入后手动将 ASE 动量换算为 PyDyn 单位的脚本，请移除这一步。
若旧脚本已将 PyDyn 单位的动量数值写入 ASE 对象，可用
`State().from_atoms(atoms, momentum_units="pydyn")` 原样读入。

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

### 界面 DMI 与冻结 eager SOC 场

`InterfacialDMIForceModel` 接收有向半键 `bonds` 和可选整数镜像 `images`，
r_ij = r_j-r_i + image @ box。二选一提供极矢量 `normals`（3 或 M×3），
或轴矢量 `d_vectors`（M×3，eV）。默认 J=0.001 eV、D0=0.00055 eV，
D_ij=D0*(单位法向 × rhat_ij)。每条镜像键只出现一次；反向时镜像和 D 都取反。
不同周期镜像不会合并。连接关系显式给出，不做截断搜索。由法向计算的 D 随当前
坐标/晶胞更新；结构法向变化时，调用方同步更新 `normals`，原位修改会使缓存失效。
O(3) 变换中坐标/法向为极矢量，自旋/D/磁场为轴矢量。

`EagerSOCMiaoForceModel(neighbors, loaded_model, cutoff=3.0)` 接收已加载
state_dict 的 eager HOTPP SOC 模型并独立复制。对于使用 `torch.save(model, path)`
保存的可信 eager 模型，可用
`EagerSOCMiaoForceModel(neighbors, model_file=path, cutoff=3.0)`。
两个入口均冻结自有的 CUDA FP32 模型，保留输入磁矩梯度。模块缺少 cutoff
元数据时显式传原始输入 cutoff，近邻须为覆盖它的完整有向列表。适配器仅保留严格位于模型截断内的边，并保留范围内的不同周期镜像。
每次请求使用新的输入字典和计算图，保持原模型的特征定义。
它请求 `magnetic_forces`，即完整 F_m=-∂E/∂m；不使用 HOTPP 的方向导数输出。

两个接口均给出 MAGNETIC_ENERGY（eV）、MAGNETIC_FORCES（eV/μB）和
SPIN_TORQUES=固定名义磁矩*F_m（eV）；eager 接口另提供总 POTENTIAL_ENERGY。
这些接口用于自旋求场，耦合原子 MD 需要另行路由原子力。SIB 内部已有磁矩倒数和
交叉积。可选布尔 `magnetic_mask` 必须匹配名义磁矩 >0.01 μB 的位点；非磁性 marker
要求名义磁矩和方向严格为零，保留全部几何信息。

SIB 中间态允许方向数组非单位化，m=固定名义磁矩*vector；两个接口和
`SpinExtension.copy()` 都不重新单位化。DMI 在球外按双线性公式延拓，eager 路径
按原 HOTPP 在该原始 m 处的能量求导，两者的球外行为可能不同。

在 TorchScript 的 `MiaoForceModel(..., spin=True)` 接口中，`SPIN_TORQUES` 请求
方向导数。显式请求 `MAGNETIC_FORCES` 得到原始磁矩的完整负梯度，先请求方向或几何
导数也适用。启用自旋的 TorchScript 调用关闭 JIT 优化，以保证梯度完整。

[使用示例](../examples/spin/dmi-soc-sib/README.md) 对两条路径采用同一 SIB，
dt=0.001 ps、alpha=0.1、T=0 K，仅运行 4 步。状态/积分和输出 FP64，模型 FP32，
关闭 autocast。Tesla 单位 B=F_m/μB_eV_per_T；SPIN_TORQUES 的单位是 eV。
`python -m tools.validate_spin_fields --help` 给出外部模型工厂和 ASE full 标签入口，
分别检查解析标签、原始 FP32 模型、独立 ASE/FP64 对照、拟合误差及少量 SIB 步。
入口不训练、不运行生产轨迹。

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

若要重放一条新轨迹，请在模拟设备上于初始化前调用 `cp.random.seed(seed)`，
并使用相同软件及启动抽样顺序。原子动量初始化使用 CuPy 全局随机流。每个 SIB
算子从全局流抽取第一份噪声和一个种子，随后用自己的生成器抽取 LLG 热噪声。
完整检查点会恢复该生成器。在所有噪声均取自全局流的旧版本中，同一种子可能产生不同轨迹。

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
当前能量，然后才允许继续运行。这两个方法在内存中导出和载入采样器状态。
要将受支持的 MC 任务完整保存到磁盘，请使用驱动器的[完整检查点](#保存与续跑完整任务)。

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


## 原生 pyGAS 采样

PyDyn 负责积分轨迹。独立 pyGAS 提供偏置模型、力提供者、完整步采样状态和续算接口。

### 安装 PyDyn 和 pyGAS

两包使用同一个 Python 3.10+ 环境，并选用 CUDA 版本匹配的 CuPy 和 PyTorch。
普通采样以 CUDA 12 为例，在 PyDyn 源码目录执行 `python -m pip install -e ".[cuda12]"`。
再用 `python -m pip install /path/to/pygas` 安装独立 pyGAS 的 wheel 或源码检出。

驻留路径的 PyDyn wheel 在 Linux 或 WSL 中构建，使用当前环境的 CUDA PyTorch、
CUDA 工具链、CMake、pybind11、setuptools 和 wheel。按实际 GPU 设置 `CUDA_ARCHES`，
下例对应计算能力 8.9。

```bash
PYDYN_WITH_TORCH=ON CUDA_ARCHES=89 python -m pip wheel --no-build-isolation --no-deps . -w dist
```

在匹配的环境中安装生成的 wheel 和 PyDyn 的常规依赖。该 wheel 包含 `_native_npt`
和 `_native_device`。NEP 库须支持候选 ABI v1，独立 pyGAS 须提供驻留适配器。适配器
要求 `pydyn.dynamics.resident_api` 提供 `RESIDENT_API_VERSION == 1`。驻留 NPT 还要求
受支持的 CuPy 13.6.0 FP64/LU 配置。通过下文的准备报告核对已安装的适配器和选用模型。

### 组装采样模拟

通过 `pygas.base` 定义 CV 和偏置，也可以调用 `pygas.build_model` 从图构建模型。
`pygas.pydyn.PyGASForceModel` 接收 Python `torch.nn.Module`、`.pt`、`.pt2`
或产物清单。Python 模型会独立复制并转换为 FP64，默认在内存中编译为 TorchScript。
如需直接运行 Python 模型，传入 `backend="eager"`。通过 `pygas.export_model_bundle`
导出部署产物。AOTI 要求配套清单以及精确匹配的 Torch/CUDA/C++ ABI、设备和尺寸
范围，选定的 `.pt2` 未通过检查时会报错。

```python
from pygas.pydyn import PyGASForceModel
from pygas.runtime import SamplingConfig
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.neighbors import SharedNeighborList
from pydyn.neighbors.cuda_neighbor import CudaNeighborList

config = SamplingConfig(mode="static", atomic_numbers=tuple(map(int, atoms.numbers)),
                        cv_size=1, neighbor_rc=cutoff, max_neighbors=capacity)
bias = PyGASForceModel(cv_bias_model, config,
                      CudaNeighborList(len(atoms), capacity, cutoff), log_dir=log_dir)
models = {"physical": physical_model, "bias": bias}
SharedNeighborList.bind(models, skin=skin)
evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(models))
sim = Simulation(state, context, dt_ps, initializers,
                 VelocityVerlet(evaluator), hooks=[bias])
```

同一个 `bias` 实例提供力属性并接收轨迹生命周期通知。换用其他受支持的系综时，
将 evaluator 交给对应的力算子。每个消费力的算子都须能访问全部已配置的偏置。
按实际模型和轨迹选择 cutoff、skin、CV 和输出间隔。完整命令行例子使用带硬近邻
截断的平均距离 umbrella。[NEP 采样示例](../examples/nep_sampling.py)

示例默认 `--neighbor-mode shared`，各组件校验自身的几何和容量。用 `--neighbor-mode pydyn`
或 `gpumd` 比较独立近邻搜索，或设置 `debug_neighbor_checks=True` 启用 pyGAS 严格输入检查。

标准 NVE、Nose-Hoover/Berendsen NVT 和 MTTK NPT 可使用匹配产物运行 `cvonly`、
`static`、`metad`、`wtmetad` 和 `opes`。MetaD/WTMetaD 须提供 `deposit_interval`，
OPES 的 pace 等参数由模型定义。要求全三维 PBC、CUDA FP64 几何和右手晶胞，各晶胞
高度严格大于两倍偏置截断。约束仅支持移除质心动量。旧 `CudaNeighborList` 使用 FP32，
PyDyn 共享 Verlet 近邻使用 FP64，原生 NEP 使用自身的混合精度。

### 静态 TorchScript 的实验性驻留执行

将一个内置 `NEPForceModel` 和一个 `PyGASForceModel` 绑定到同一个受检近邻服务，
NEP 使用 `neighbor_backend="pydyn"`，两者权重均为 `1.0`，偏置为唯一 hook。
选择 `mode="static"`、动态 `pairs_v1` ABI 和 TorchScript。模型可以在内存中编译，
也可以读取 `.pt` 或选择 TorchScript 的产物清单。保留默认的
`retain_component_energy=False` 和 `debug_neighbor_checks=False`。

```python
report = sim.prepare(backend="device")
print(report["execution_type"], report["native_fragments"])
print(report["python_boundaries"], report["fallbacks"])
sim.run(steps)
```

| 请求与配置 | 报告 | 执行路径 |
| --- | --- | --- |
| `device`，满足静态 TorchScript 与 NEP 驻留条件 | `resident` | 原生循环执行原始脚本模型及其导数，按间隔在完整步边界返回 Python 写日志和调用回调。 |
| `device`，模型和 NEP 符合条件，观察器间隔未知 | `hybrid` | 求力仍在原生循环中，每步返回 Python 调用观察器。 |
| `device`，不满足驻留条件，但有受支持的原生积分节点 | `hybrid` | 力和生命周期仍走受检 Python 边界。eager、兼容的 AOTI、依赖历史的偏置、masked pairs 或非单位权重在适用时走这条路径。 |
| `device`，没有兼容的原生计划 | `fallback` | 使用可用的 Python/CuPy 路径，并给出原生执行不可用的原因。 |
| `auto` | `fallback`，`backend="auto"` | 使用普通受检力提供者和 hook，准备可用的局部算子分派。 |

直接调用 `sim.run(steps)` 可在没有准备计划时运行。设备计划用 `native_fragments`
核对 TorchScript 路径，用 `python_boundaries` 核对交接。通过 `sim.attach(callback, interval=...)`
登记间隔，可让循环运行到下一个到期事件。性能以实际模型和配置的完整步实测为准。

驻留状态数组是实时视图。用 `.copy()` 或 `State.copy()` 保留历史。同布局替换数组在公开边界
导入。布局、种类、PBC、算子结构或冻结的模型配置变化后重新准备。数值修改在模拟当前流执行。

### 日志、回调与完整步续算

先提交偏置力包，再执行观察。同一步到达日志和回调间隔时，pyGAS 先写日志，回调按注册
顺序执行。修改几何的驻留回调一旦返回，PyDyn 即刷新力包供下一个观察器或后续 checkpoint
读取，采样步号、revision 和已写日志行保持原值。在两次 `run()` 之间修改几何后，可用
`sim.prepare(optimize=False)` 发布刷新后的力包并分离驻留存储。

从 `pygas.pydyn` 导入 `save_checkpoint` 和 `load_checkpoint`。在完整步结束后调用
`save_checkpoint(sim, "checkpoint.pt", physical_id=...)`，在一个文件中保存 MD 状态、
恒温恒压扩展、已提交的历史和续算所需力包。`physical_id` 应稳定标识物理势和参数，例如
使用势文件的 SHA256。以匹配的模型身份、组合力配置、`initializer=[]` 和新日志目录构造
模拟，再在初始化前调用 `load_checkpoint(fresh_sim, "checkpoint.pt", physical_id=...)`。
可继续走普通路径，也可调用 `fresh_sim.prepare(backend="device")` 重建驻留计划。
运行段失败后锁定轨迹，须从完整步 checkpoint 恢复。

`GASCVlog.txt` 保存偏置、CV 和平均偏置力，`GASCVsteps.txt` 记录对应的完整步号。
启用日志的静态新运行写出第 0 步，续算从下一次到期步开始写。

使用 `pygas gui` 启动图编辑器构建及导出模型。pyGAS 命令行也提供
`reweight`、`opes-reweight` 和 `opes-flooding`。
显式指定 workspace/output，将运行产物放在忽略的 `workspace/<task>/`。
MD 执行使用本仓库的 `pydyn-sampling` 技能，模型构建、导出和分析使用独立
pyGAS 项目的技能。

### 迁移已有采样脚本

| 原导入或调用 | 当前入口 |
| --- | --- |
| `pydyn.bias.base.*` 或 `pydyn.sampling.base.*` | `pygas.base.*` |
| `pydyn.bias.PyGASForceModel` | `pygas.pydyn.PyGASForceModel` |
| `pydyn.bias.masked.MaskedMeanDistanceUmbrella` | `pygas.base.bias.MaskedMeanDistanceUmbrella` |
| `pydyn.bias.SamplingConfig` 或 `BiasRuntime` | `pygas.runtime.SamplingConfig` 或 `BiasRuntime` |
| `BiasedForceEvaluator(base, bias)` | `ForceEvaluator.from_model(LinearCombinationForceModel({...}))` |
| `save_checkpoint(sim, bias, path, physical_id=...)` | `pygas.pydyn.save_checkpoint(sim, path, physical_id=...)` |
| `PairedCheckpointWriter` | 通过 `sim.attach(...)` 注册定期调用 `pygas.pydyn.save_checkpoint` 的回调 |
| `pydyn-sampling gui` | `pygas gui` |

旧命令行入口会转发给独立 pyGAS 命令行。已有配对 JSON 检查点请使用写入它的
PyDyn/pyGAS 版本恢复。

### 采样邻居配对短测

在已安装独立 pyGAS 且可用 CUDA GPU 的环境中，从 PyDyn 源码目录运行 `python -m tools.benchmark_sampling_pairs --help`。工具在独立进程中比较当前候选图直出 pairs 与冻结的旧过滤路径。显式提供结构、NEP 势和动态库、CV 产物以及包含 `SamplingConfig` 字段的 JSON 文件。元素顺序由结构确定，若配置包含 `atomic_numbers` 则必须一致。工程测例可用 `--gan-repeat 3 --umbrella 2.0 0.2` 代替 `--structure` 和 `--cv-model`，要求支持 Ga/N 的势、static 模式和单个 CV。

使用 `--comparison geometry` 可比较融合采样生命周期检查与冻结的 `512adb8` 实现，两条路径都使用候选 pairs。默认 `--comparison pairs` 仍比较旧过滤路径与候选 pairs。报告标明比较类型，几何诊断分别记录精确坐标/晶胞检查和快照复制的耗时。

```bash
python -m tools.benchmark_sampling_pairs --structure structure.xyz --model nep.txt --library build/nep/libpydyn_nep.so --cv-model bias.pt --sampling-config sampling.json --temperature 300 --dt 0.001 --ensemble npt --t-tau 0.1 --p-tau 1.0 --pressure 0 --skin 0.3 --output benchmarks/pairs-comparison
```

时间及阻尼常数单位为 ps，压力为 GPa，温度为 K，skin/cutoff 为 Å。单 CV 静态模型的 `sampling.json` 示例为 `{"mode":"static","cv_size":1,"neighbor_rc":3.0,"max_neighbors":64,"log_interval":100}`，科学参数必须匹配实际模型。MetaD/WTMetaD 须提供 `deposit_interval` 和足以容纳预热及计时步沉积的 `history_capacity`；OPES 容量及模型参数也须匹配。初始动量按 `--seed` 和指定温度确定性生成并去除质心动量，不使用结构文件中的速度。

默认预热 20 步、计时 200 步、五组配对重复，输出目录须不存在。默认不写采样日志；提供 `--write-logs` 后按配置的日志间隔输出。完整步验收使用无分项探针的区间墙钟时间；另起诊断运行记录包含/扣除子调用的阶段时间、候选 CSR 实际调用数、逐步 p95 和探针开销。诊断 p95 包含同步开销。显存字段区分采样到的设备用量、CuPy 池和 Torch 分配量，并非精确的单进程总峰值。原始报告、身份信息和 GPU 背景负载保存在忽略目录。该工具比较 PyDyn 的新旧路径，不测独立 GPUMD 的完整步性能。

报告中的 `buffer_bytes` 仅统计常驻 CuPy 存储及 CuPy 捕获池，不含 Torch 图池、候选图、NEP 或驱动分配；峰值显存须独立测量。

原生循环短测工具 `tools.benchmark_native_execution` 支持 `--stepwise` 和 `--observer-interval N`，分别测量逐步公开入口与内置标量历史 observer 的交接成本。固定容量屏蔽可能增加模型计算及显存，即使减少提交也不保证提高吞吐。

现有 masked 产物可通过受检提供者路径使用。跨引擎对照须使用相同模型文件和匹配的
LibTorch 构建，分开报告模型执行与 MD 交接成本。

### 可组合的逐原子 CUDA 编译

`Simulation.prepare()` 会根据 `ensemble.op_list` 将受支持的算子转换为 FP64 CUDA 片段。算子顺序和时间系数仍由 `op_list` 决定，不要求指定系综名称或固定积分序列。基础类的原始 `PositionOp` 和受支持的 `MomentumOp` 可参与融合。自定义逐分量计算通过同一份描述生成独立或融合内核：

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

damping = PointwiseOp(PointwiseProgram((
    Store("p", field("p") * exp(-0.2 * timestep())),
)), label="Example damping")
# 按需要的时间系数把 damping 加入 ensemble.op_list。
report = sim.prepare()
for region in report["operator_compilation"]:
    print(region["operator_indices"], region["kind"], region["reason"])
```

该阻尼表达式仅演示组合，不代表平衡系综恒温器。`field("r")`、`field("p")` 表示当前笛卡尔分量，`field("m")` 表示其所属原子的质量。Store 按顺序执行，可修改 `r` 或 `p`；表达式支持四则运算、`exp`、`expm1`、`sqrt` 和显式 `fma`，不支持跨原子访问或任意 Python 自动追踪。程序描述不可变；替换程序或修改算子结构后须重新准备。独立执行 `PointwiseOp` 要求当前设备上连续、无存储重叠的 FP64 CuPy 数组。

准备报告给出生成的 CUDA 源码、哈希和分段原因。求力、几何通知、不支持的算子及代码规模上限会形成边界。归约、NEP、原始 pyGAS 模型和 Python 回调保留现有执行路径。这些逐原子片段使用准备后分派器；显式选择设备后端时，受支持的 NPT 组合可转换为下述原生算子程序。覆盖率或内核数量本身不代表完整步加速。`prepare(False)` 清除准备计划。可运行的独立／融合对照见 [operator-compiler/run.py](../examples/dynamics/operator-compiler/run.py)。

### 从算子列表编译原生 NPT 程序

`prepare(backend="device")` 现在可将受支持的法向 MTTK NPT 算子从 `ensemble.op_list` 转为有序原生指令表。标准十个算子全部覆盖：压力链、恒温链、压力驱动、动量、位置和晶胞更新。编译器保留每项时间系数，插入明确的求力及几何通知边界，动量与位置使用独立原生指令，额外合并未确认完整步收益，已清理。链和压力驱动使用捕获的归约及已有数值内核，整步并未合成一个大核。

原生循环按指令表执行，不再依赖固定算子下标。因此，将动量、位置或压力驱动拆成多个子步、修改系数、改变恒温算子的数量，在每项都满足支持条件时仍可原生执行。重排定义的是用户自己的积分方案，编译器不保证其物理适用性。准备后再修改结构须重新准备。`report["operator_compilation"]` 给出原始下标、指令类型和子步长。仅跨越明确保持已知提供者几何输入的算子合并求力请求；实际力结果复用仍检查精确几何。

该执行 IR 支持已识别的内置法向 NPT 原语、连续 FP64 存储和受检的共享近邻 NEP 接口，并可执行[符合条件的静态 pyGAS TorchScript 模型](#静态-torchscript-的实验性驻留执行)。未知算子、覆盖方法或配置、剪切和自定义 hook 在适用时使用受检路径。checkpoint 保存物理及模型状态，恢复后重新准备执行计划。

转换器本身读取算子元数据，但原始 pyGAS 适配器仍检查内置系综类型：组合列表时应使用受支持的内置 NPT 容器。普通 `Ensemble` 仍在采样初始化阶段被拒绝。

### 将自定义逐原子算子接入原生 NPT

显式 `PointwiseOp` 现在可以直接插入内置 NPT 的 `op_list`，并由 `prepare(backend="device")` 编译为原生指令节点。例如，在组装好的 `sim` 上：

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

op = PointwiseOp(PointwiseProgram((
    Store("p", field("p") * exp(-0.1 * timestep())),
)), label="Example damping")
sim.ensemble.op_list.insert(4, (op, 0.3))
report = sim.prepare(backend="device")
print(report["execution_type"], report["fallbacks"])
sim.run(100)
```

阻尼仅演示自定义组合，不是平衡系综恒温器。只有显式、不可变、纯状态逐分量表达式进入原生路径；不能读取任意 Python 状态、调用提供者或跨原子归约。每个节点保留自己的子步长及顺序写入语义，不重新引入跨动量／位置的额外融合。报告中的 `pointwise` 节点给出源码、哈希与读写字段。

写 `r` 会在原时点使几何结果失效；仅写 `p` 不增加无关求力。最后一次几何变化之后仍须存在原列表中的求力节点，否则整段明确回退，不为优化额外插入物理求值。结构、程序、元数据和布局修改均需重新准备；同布局数组替换与原位修改遵守常驻状态边界契约。可选设备扩展需重编译到指令 ABI 4。

### 普通原子 MD 的原生执行

`prepare(backend="device")` 也支持内置 `VelocityVerlet`、`NVTNoseHoover` 和 `NVTBerendsen` 的算子列表及受支持的拆分、重排组合。它们与 NPT 共用原生指令循环，使用共享邻居 NEP，并可使用适配器提供的静态 `pairs_v1` 模型。NVE/NVT 无需压力链扩展，常量及线性温度调度仍是运行时输入。默认 `auto` 使用本地准备路径。可选设备扩展需重编译至指令 ABI 4。

准备报告区分连续常驻执行与含 Python 交接的路径。普通 MD 保留精确几何检查、独立物理力／偏置力、回调顺序及 sampling 跨模式 checkpoint。公开边界上的同布局数组替换会导入后端存储；替换 State 扩展对象需要重新准备。

### 注册可选常驻力提供者

可选力提供者包可以通过 `pydyn.dynamics.resident_api.register_resident_provider` 注册自己的适配器。在调用 `prepare(backend="device")` 前加载该包的适配器，并按包的说明构造 evaluator 和 hook。PyDyn 要求提供者类型与注册类型完全一致，且实例配置通过匹配。`RESIDENT_API_VERSION = 1` 支持一条使用共享邻居的 NEP 路由，可附加一个静态 `pairs_v1` TorchScript 模型。实现细节见[适配器契约](developer_manual_zh.md#可选执行适配器)。

准备报告中的 `execution_type` 与 `fallbacks` 给出实际执行路径和回退原因。公开适配器无法进入常驻循环时，力计算和生命周期 hook 走原有的 Python 检查路径，受支持的数值操作仍可走 `hybrid`。内置适配器拒绝的配置走其原有的准备路径。

### 自旋算子计划

`TSPINNVE`、`TSPINNVT`、`SpinLLG`、`SpinNVTNoseHoover` 及法向 `SpinMTTKNPT` 可使用 `prepare(backend="device")`，通过原生数值节点执行，并在提供者／RNG 处明确交回 Python。报告标记为 `hybrid`，逐算子列出节点和交接原因；整步完成后的回调仍由原驱动按原顺序执行。本模式不扩展 pyGAS 的自旋采样支持域。

计划有效期间活动自旋掩码／自由度须固定。自旋数值、动量和有效惯量可在公开边界修改；布局、算子／配置或扩展对象变化须重新准备。SIB 保留两次磁力请求、一次共享噪声及独立预测态。从[完整检查点](#保存与续跑完整任务)恢复后重新准备执行计划。该模式仍显式、实验性启用；原生节点覆盖不等于完整步加速。

自旋测速明确区分夹具：`benchmark_layered_spin --fixture bulk32` 使用 32 位点验证体系，`--fixture pair` 使用双位点体系，限制 Heisenberg 参考提供者昂贵的逐轴去重比较开销。每组两条路径的夹具和参数完全相同，小夹具结果不能外推大体系吞吐。Canonical spin 的跨模式执行计划对照使用独立持有的 `State.copy()` 快照。

### 注册自定义算子与局部 Python 交接

`pydyn.dynamics.compiler.register_pointwise(MyOperator, program)` 将一个精确算子类注册为静态、仅访问状态的 `PointwiseProgram`。类须声明 `planning_mode="read_then_write"`，`modifies` 与程序写集合一致，属性请求与扩展请求为空。注册者保证原 `apply()` 对所有实例与 IR 等价；当前不支持从可变实例参数生成代码，含参数算子可直接构造独立的 `PointwiseOp`。子类不继承注册，覆盖方法或元数据回退，重新注册使已有准备计划失效。注册不接受 CUDA/Python 源码字符串。

设备混合计划中的未知算子保留为局部 Python 节点，其前后受支持节点继续原生执行。未知节点阻断属性预取，调用前后清除提供者缓存，保留原时间系数、几何通知及数组替换导入。校验成功后继续下一条指令。中途异常锁定轨迹。自定义整步方法或全列表均不可编译时沿用原路径。性能取决于完整步实测。

用 `format_execution_plan(sim.prepare(backend="device"))` 查看原生／Python 节点、回退原因、提供者路由、指令区间与图提交数。指令区间右端不包含在内；图提交数不是 CUDA 核数量，也不是测速。连续 NEP 路径与混合路径使用同一个逐原子注册定义，原生复杂归约与自旋适配仍由内置实现维护。本轮不恢复此前没有收益的跨节点融合。

```python
from pydyn.dynamics.ensembles.base import Operator
from pydyn.dynamics.compiler import (
    PointwiseProgram, Store, field, register_pointwise, format_execution_plan,
)

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    modifies = ("p",)

    def apply(self, state, context, dt):
        state.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
# Insert explicitly at the desired position in your simulation's op_list.
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
print(format_execution_plan(sim.prepare(backend="device")))
```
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


### 偏置作为普通力模型组件

安装独立 pyGAS 包后，使用 `pygas.pydyn.PyGASForceModel` 作为普通力组件
和 PyDyn 生命周期 hook。

使用 `LinearCombinationForceModel({"physical": physical, "delta": delta,
"bias": bias}, {"physical": 1., "delta": 1., "bias": 1.})` 组合任意非零数量
的不同力提供者，再交给 `ForceEvaluator.from_model()`。权重默认全为一，
允许有限的负值或零值，无需归一化。每个偏置实例须在 `hooks` 中注册一次；
可组合多个独立偏置，各自维护历史，并在每个完整 MD 步结束后提交一次。
所有用力算子都须经过已注册的偏置，但可以保留自己的 evaluator。
重复查询或失效 E/F/virial 不重复求值或沉积。权重缩放输出包，偏置算法
仍使用自己的未缩放参数和历史。在完整步之间调用 `set_weights()`；
已准备执行的模拟改变权重后须重新 prepare。
这些通用采样组合使用受检 Python 力请求和生命周期提交。
单位权重的 NEP 与 TorchScript 组合另见[静态驻留条件](#静态-torchscript-的实验性驻留执行)。

### 可选组件 checkpoint

算子、扩展、hook 和 updater 可声明共同的
`state_dict(state, conditions)` / `load_state_dict(payload, state, conditions)`。
统一收集器按实际注册组件收集，共享对象只保存一次。NHC/MTTK 保存全部
链变量、dummy endpoint 和参考目标；偏置保存历史及沉积前的力包。

`CheckpointWriter("latest.xyz", components=True)` 发布不可变的原子帧和组件
状态代次，以及 `latest.xyz.components.json` 校验清单。数据使用 NumPy 数组
和保留容器类型的 JSON，不使用 pickle。单独的原子帧仍不是精确 MD 重启。
`read_component_checkpoint()` 读取伴随状态；恢复相匹配的核心 State 和
时钟并配置好组件后，调用 `restore_component_state()`。加载前检查组件类、
注册位置/共享关系和时钟；部分组件加载失败后锁定轨迹，不继续传播。
checkpoint 不实例化任意类，也不保存 prepared plan。

受支持的偏置 MD 使用 `pygas.pydyn.save_checkpoint` 和 `load_checkpoint`，
用新的配置对象、`initializer=[]` 和同一物理势标识恢复完整 MD 状态。
完整步检查点包含组件状态，核对组合力的路由、权重和各偏置提供者的身份。

## 用热力学积分求绝对自由能

热力学积分（TI）把目标体系连到一个自由能已知的体系，再沿两者之间的人工路径积分
Hamiltonian 的导数：

```
dF = integral_0^1 <dH/dlambda>_lambda dlambda
```

平均是**在固定 λ 下**取的，所以每个 λ 都是一次独立模拟、一条独立的平衡轨迹。
PyDyn 只提供两个构件，刻意不多给：

* `UFMForceModel`——Uhlenbeck--Ford 参考势，在零距离呈对数发散，可从理想气体
  出发构造参考路径；
* `LinearCombinationForceModel`——按配置权重相加物理势，并暴露每个分量
  **未加权**的能量。

### 两条路径

| 路径 | Hamiltonian | 被积函数 | 从 → 到 |
|---|---|---|---|
| `reference` | `K + lambda U_ref` | `U_ref` | 理想气体 → 参考流体 |
| `coupling` | `K + (1-lambda) U_ref + lambda U_target` | `U_target - U_ref` | 参考流体 → 目标体系 |

两条路径都从自由能**已知**的体系（λ=0）走到下一个（λ=1），所以贡献相加：

```
F_target = F_ideal + dF_reference + dF_coupling
```

每个 λ 单独构造模型、独立跑一条轨迹：

```python
from pydyn import UFMParameter, UFMForceModel, LinearCombinationForceModel
from pydyn.neighbors import SharedNeighborList

ufm = UFMForceModel(None, {(1, 1): UFMParameter.scaled(
    p=100, temperature=2000, sigma=1.4, cutoff=5.6, shifted=True)})
SharedNeighborList.bind({"target": target, "reference": ufm}, skin=1.0)
mixed = LinearCombinationForceModel(
    {"target": target, "reference": ufm},
    {"target": lam, "reference": 1.0 - lam},
    retain_component_energy=True,     # coupling 路径
)
```

### API 给了什么、没给什么

`mixed.results` 是驱动动力学的缩放后总量。**被积函数不是它**，而是未缩放分量之差：

```python
u_target = mixed.component_result("target", "potential_energy")
u_ref = mixed.component_result("reference", "potential_energy")
dH_dlambda = u_target - u_ref
```

把加权总量除回去会在端点附近完全损失有效位数（那里有个权重趋于零），所以即使权重为
零也会计算该分量。请求的分量结果均为与 mixed packet 同步发布和失效的自有快照；
若需跨后续求值留存，仍须自行复制。

pair 参数单位为 eV 和 Å，按每个无序原子序数对显式给出，不使用隐式混合规则。
UFM 默认在 cutoff 处不平移，与未设置 `pair_modify shift yes` 的 LAMMPS
`pair_style ufm` 一致。设置 `shifted=True` 会减去 cutoff 处的能量，与
LAMMPS 的 `pair_modify shift yes` 对应；TI 示例采用这个能量连续的选项。

每个窗口都应记录它实际跑的方向，这样积分器可以从元数据（`known_end`）推导每条路径的
符号，而不是把它硬编码。落在两个积分之外的符号，任何求积检查、端点检查或跨实现对照
都看不见；逐窗口记录它，才让它变成可检查的而不是靠记忆的。同理也要记录原子质量与规定
温度——理想气体项同时依赖这两者，而它们都无法从轨迹里事后恢复。

结果是**目标模型在经典、固定 (N, V, T) 系综下的 Helmholtz 自由能，每原子，采用
Stirling 约定，相对于该模型自身的能量零点**。它在有限 `N` 下并不精确（精确正则配分
函数的精确修正项为 `ln(N!)/N - ln(N) + 1`），不是 Gibbs 自由能，也不是量子核自由能；单一质量的
理想气体项只描述单组分体系。

平衡 TI **在每个窗口内保持 λ 固定**，可把各窗口并行到不同进程。
λ 网格、采样长度、参考势参数都是科学决策，本 API 不代你决定。特别是——**统计误差小
并不代表求积收敛**：把 λ 上的梯形求积与 `s = sqrt(lambda)` 变换网格上的求积对比，
只能作诊断，差值不是误差界或收敛证明。还须加密 λ 网格并检查分块长度。

完整工作流（窗口运行器 + 积分器，含一致性检查与两种求积诊断）见
`examples/dynamics/ti-hotpp-ufm-window`。它们是**示例脚本而非库 API**，因为上面那些
统计与求积约定并不普适。示例积分器要求每个窗口至少有两个生产样本、两个非空统计块，
并拒绝非有限的均值或标准误。这只是统计量有定义的最低要求；仍须用更长轨迹检查
样本独立性与分块长度敏感性。


窗口运行时启用 `retain_component_energy=True`，让力请求同时保留未加权分量能量。
