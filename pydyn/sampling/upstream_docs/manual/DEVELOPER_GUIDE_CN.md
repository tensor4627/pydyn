# pyGAS 仓库开发指南

本文是整个 pyGAS 仓库的开发入口，不是一次功能更新的迁移说明。面向需要修改 CV、偏置、模型封装、工作流、部署接口或分析工具的开发者。

源码核对日期：2026-09-18；pyGAS `dev` 与 `main` 已同步发布双栈迁移及本节所述 OPES AOTI 修正，本次修正的起始基线为 `14d6c3f7d49385f04b3e99ec81909813f969d226`。GPU-Sampling 指定分支为 `GPU-Sampling-dev`，提交态 HEAD 为 `3332787be85bb9d57af00c7518967f372a28bc27`；相邻工作树存在包括 sampling 源码在内的大量未提交改动，因此本次 pyGAS 紧急发布不使用该工作树重编译，也不将其状态当作提交态接口证据。历史迁移报告的提交号不等于对以后工作树的重新验证。

正文区分三件事：**当前源码实现、已有测试证据、仍待验证或改进的部分**。测试数量与性能是有日期的快照，不是永久承诺。本文中的仓库文件链接使用相对路径，便于随 Git 分发；本机环境路径仅出现在部署附录。

## 目录

- [1. 项目边界与整体流程](#overview)
- [2. 目录和模块职责](#modules)
- [3. 开发环境和入口](#environment)
- [4. 几何、单位与梯度约定](#geometry)
- [5. CV、switch、bias 计算层](#layers)
- [6. 模型过程与数据接口](#procedures)
- [7. OPES 状态机与重启](#opes)
- [8. 模型产物、导出和 manifest](#artifacts)
- [9. 图编辑器、配置与工作区](#workflow)
- [10. GPU-Sampling 对接](#deployment)
- [11. 轨迹分析、重加权与动力学](#analysis)
- [12. 如何扩展和修改代码](#extension)
- [13. 测试体系与复现方法](#testing)
- [14. 已有验证报告汇总](#evidence)
- [15. 已知限制与后续改进](#limitations)
- [16. Skills、文档维护与提交规范](#maintenance)
- [附录：本机 CUDA 12.9.1 工具链](#local-cu129)

<a id="overview"></a>
## 1. 项目边界与整体流程

pyGAS 是用 PyTorch 定义集体变量（CV）、偏置势和停止判据的 Python 工具包。它不负责完整的分子动力学积分，也不是独立势函数引擎。GPU-Sampling 是相邻 GPUMD 仓库里的 C++/CUDA 消费端，负责每步结构输入、邻居表、力/virial 叠加、历史或状态保存以及日志输出。

```text
结构 + 科学定义 + 参数
  ├─ 手写 nn.Module / portable skill 模板
  └─ 图编辑器 → workflow.yaml → 静态 build script
                    ↓
            geometry → CV → reducer
                    ↓
       ┌────────────┼─────────────┬──────────────┐
       CVOnly       MetaD/WTMetaD Monitor        OPES
       只记录 CV     历史驱动偏置  状态/停止判据   显式状态转移
       └────────────┴─────────────┴──────────────┘
                    ↓
        TorchScript .pt / AOTI .pt2 + manifest
                    ↓
         保存后重新加载 → contract validation
                    ↓
         GAScfg.yaml + run.in → GPU-Sampling
                    ↓
        CV/hills/state/trajectory → 离线分析
```

主要使用路线：

| 路线 | Python 模型过程 | MD 侧入口 | 核心输出 |
|---|---|---|---|
| MetaD / WTMetaD / umbrella | `MetaDProcedure` 或 `WTMetaDProcedure` | `GASMD` / `MetaD` | bias、force、virial、CV、hills |
| CVOnly | `CVOnlyProcedure` | GASMD 的观察配置，或离线运行 | CV；偏置、力、virial 为零 |
| Path / FFS monitor | `TorchPathSampling` | `PathSampling` / `FFSampling` | `status`、`commitor` |
| OPES / flooding | `OPESProcedure` | 独立 `OPES` | 显式 kernel state、偏置和诊断 |

HotPP 属于消费端的另一条模型用途，不是这里 pyGAS artifact 双后端的迁移对象。也不要把 NEP 描述符 CV 与 GPUMD 的 NEP 势能计算混为一谈。

<a id="modules"></a>
## 2. 目录和模块职责

| 位置 | 职责与主要入口 |
|---|---|
| [pyproject.toml](../pyproject.toml) | 包名 `pygas`、Python 版本下限、依赖、`pygas` CLI、打包范围 |
| [base/__init__.py](../base/__init__.py) | 计算层与过程的聚合导出；目前使用 wildcard import |
| [base/neighbor.py](../base/neighbor.py) | `PCVectorLB`、`PCVectorTypesFilter`；消费边索引并构造周期位移，不在这里执行 GPU cell-list 搜索 |
| [base/linalg.py](../base/linalg.py) | `inverse_3x3`，几何计算共用的显式矩阵求逆 |
| [base/colvar.py](../base/colvar.py) | 配位数、序参量、晶胞量、扭转、环境相似性、NEP 描述符等 CV |
| [base/switch.py](../base/switch.py) | cubic/rational 开关、均值和 soft-min 等转换 |
| [base/bias.py](../base/bias.py) | Gaussian MetaD/WTMetaD、周期版本、墙势及保留的旧 KDE 类 |
| [base/combine.py](../base/combine.py) | MetaD、WTMetaD、CVOnly、Monitor、AddForce 的模型封装与旧字典 ABI |
| [base/opes.py](../base/opes.py) | 独立 OPES 算法、状态初始化、压缩/归一化、export 状态转移及 flooding hooks |
| [base/artifact.py](../base/artifact.py) | 有序 ABI、函数式适配、joint graph、双产物构建、manifest、Python loader |
| [base/analysis.py](../base/analysis.py) | 当前 WTMetaD rbias、sum-hills、FES、重构比较及文件 API |
| [base/opes_analysis.py](../base/opes_analysis.py) | headered OPES 日志、瞬时偏置重加权、分块误差、flooding 首达分析 |
| [base/modify.py](../base/modify.py) | PCA 变换、周期距离、排斥项及旧重加权工具；不等于当前分析主入口 |
| [base/utils.py](../base/utils.py) | ASE 邻居辅助、`WindowArray`、单调插值、PCA/k-means 工具 |
| [entrypoints/cli.py](../entrypoints/cli.py) | `gui`、`reweight`、`opes-reweight`、`opes-flooding` 四个子命令 |
| [tools/cv_bias_gui_server.py](../tools/cv_bias_gui_server.py) | 本机 HTTP 服务、AST 目录扫描、路径约束、生成/构建/保存工作流 |
| [tools/graph_workflow.py](../tools/graph_workflow.py) | 图校验、端口类型、拓扑排序、静态脚本与 Markdown 渲染 |
| [tools/cv_bias_gui/graph.html](../tools/cv_bias_gui/graph.html) | 新图编辑器前端；旧 builder 页面为同目录 `index.html` |
| [tools/yaml_to_build.py](../tools/yaml_to_build.py) | 历史 YAML 代码生成器；不是新版 workflow.yaml 编译器 |
| [tools/generated_build_pt.py](../tools/generated_build_pt.py) | 保留的生成脚本实例，不是通用 API 或权威模板 |
| [tests/](../tests/) | 计算、图编译、分析、artifact 与 portable 工作流回归 |
| [agents/skills/](../agents/skills/) | 随仓库分发的 9 个技能、规范、模板和脚本 |
| [manual/](./) | 新手手册与本开发指南 |
| `workspace/<task>/` | 被 Git 忽略的真实任务、模型、轨迹与报告 |

`source/gpumd` 是仓库中的历史文件，不能据此认定对应当前可复现的 GPU-Sampling 构建。生产可执行文件应记录独立来源、commit 和编译环境。根目录旧 `GPU-MetaD_Manual_*.md`、`readme.txt` 保留为历史资料，接口查阅优先级为：源码/测试 → 本指南 → 对齐后的新手手册 → 旧资料。

<a id="environment"></a>
## 3. 开发环境和入口

安装包名是 `pygas`，当前 Python 源码导入路径主要是 `base.*`，不是 `pygas.base.*`。`pyproject.toml` 要求 Python >= 3.10，常规依赖包括 torch、numpy、ASE、PyYAML、matplotlib；pytest 在 `test` extra 中。

```bash
# 在仓库根目录；先在隔离环境安装适合目标的 PyTorch
python -m pip install -e '.[test]'
python -m entrypoints.cli --help
pygas gui --open
python -m pytest tests -q
```

主包的 `torch` 依赖未固定版本，不能把一次普通 pip 安装视作 AOTI 工具链锁定。export/joint graph 测试也依赖 PyTorch 内部 API；完整套件应在记录过的 2.13 环境执行，旧运行环境则单独验证兼容路径。`uv.lock` 与任务里的环境锁定文件用途不同；生产复现还必须记录 CUDA、LibTorch、编译器、驱动和 GPU 架构。

当前 setuptools 主要打包 `base*`、`entrypoints*`、`tools*` 以及 GUI HTML。`agents/skills` 和工作区不在显式包列表中，因此 portable skill 的脚本命令应从完整源码 checkout 使用，不能假设 wheel 自动包含它们。

GUI 默认监听 `127.0.0.1:8765`。它能生成并执行 Python，配置还包含 Python 表达式；按可信本机开发工具管理，不要把它当成安全执行不可信模型的沙箱或直接暴露到公网。

<a id="geometry"></a>
## 4. 几何、单位与梯度约定

统一符号：`N` 为原子数，`E` 为有向边数，`D` 为固定 CV 维数，`H` 为 MetaD 历史容量，`K` 为 OPES kernel 容量。

| 张量/量 | 约定 |
|---|---|
| `positions` | `[N,3]`，Cartesian，通常 Å |
| `cell` | `[3,3]`，晶格向量按行排列；与 ASE `atoms.cell.array` 一致 |
| `side_array` | `[E,2]`，零基 int64；第 0 列中心、第 1 列邻居；必须与位移逐边对应 |
| `pcvector` | `[E,3]`，从中心指向邻居的最小镜像位移 |
| CV | 单位由定义决定；全局量、逐原子量、reducer、周期区间必须显式声明 |
| `bias / forces / virial` | 常规单位为 eV、eV/Å、eV；virial 不是已经除体积的应力 |
| 浮点精度 | GPUMD 接口使用 CUDA float64；`cv_internal_dtype` 是可选内部计算精度，不改变外部 ABI |

### 4.1 周期位移与 detach

`PCVectorLB` 与 types filter 的实现可概括为：

```text
delta = positions[j] - positions[i]
fractional = delta @ inverse(cell.detach())
fractional = fractional - round(fractional).detach()
pcvector = fractional @ cell
```

最终乘法中的 cell 保留梯度。这里 detach 的位置关系到盒形变/virial 约定，不是可以任意替换的性能优化。不要把末尾 cell 也 detach，也不要仅因两段代码数值位移一致，就认定盒导数一致。

这条 ABI 不携带每条边的 image shift 或逐轴 PBC 标志。ASE 建边时会考虑结构 PBC，但 `PCVectorLB` 自身会按三维晶胞做 wrapping；因此部分 PBC、非周期结构、小晶胞多镜像邻居和高度倾斜晶胞必须单独验证。空邻居必须保持 `[0,2]`，不能变成 `[0]`。

### 4.2 force 与 virial

MetaD/WTMetaD 对封装后的标量偏置求导：`force = -dV/dpositions`；盒梯度按 `cell.T @ (-dV/dcell)` 组装，并将行优先展平结果按 `[0,4,8,1,2,5,3,6,7]` 重排，即 `xx, yy, zz, xy, xz, yz, yx, zx, zy`。

旧 MetaD/WTMetaD 路径依赖 `.backward()` 和输入 clone 的 `.grad`。子类偏置若完全不依赖 position 或 cell，需要保持已采用的零值图连接，否则可能出现 `None` 梯度；`0 * cell.sum()` 的值和导数仍为零，作用只是保留图依赖，不是制造非零物理梯度。OPES 旧路径和 export 路径有各自的零梯度处理，不能一概套用这一要求。

力的有限差分保持物理历史/状态固定。virial 验证必须采用与盒形变定义一致的扰动（例如固定分数坐标同步形变 position/cell），不能用“固定 Cartesian position 仅扰动 cell”的另一种导数来误判。避开 cutoff、最小镜像切换、clamp 和盆地边界等非光滑点；这些位置另做左右边界测试。

<a id="layers"></a>
## 5. CV、switch、bias 计算层

### 5.1 CV 家族

| 家族 | 当前类 | 开发注意点 |
|---|---|---|
| 配位/结构序 | `CoordNum`, `Q4`, `Q6`, `Tetrahedral` | 邻居定义、归一化、局域/全局归约直接改变科学意义 |
| 晶胞 | `Volume`, `CellParam6d` | 仅依赖 cell 的模型要测试零 position 梯度 |
| 组与区域 | `GeoCenter`, `GroupVector`, `ZoneSelect`, `IdxSelection` | 原子索引应保存为 buffer；类型过滤后的 edges 必须一起传递 |
| 距离/扭转 | `Torsion`, `PeriodicTorsion`, `PairwiseDistanceMean` | 确认 cell 方向、跨边界定义及角度周期；不按类名推断输出单位 |
| 环境/分布 | `EnvSim`, `PairEntropy`, `Wasserstein1D` | 参考结构、核宽、积分网格与 reduction 都属于模型参数 |
| 描述符/ML-CV | `NEPDescriptor3b`, `NEPDescriptor3bOptimized`, `GaussianDiscriminator` | 描述符不等于完整 NEP 势；保留特征顺序、元素顺序和归一化信息 |

`CVPCAReschdule` 在 `modify.py`，从既有 CV 数据构造并保存均值、标准差和投影矩阵；历史拼写是现有 API 的一部分。不要将每条新轨迹分别拟合的 PCA 坐标直接进行跨轨迹比较。

以上是源码能力目录，不表示每个类都经过每种设备、每种几何或 AOTI 的完整验证。GUI 还会按签名和白名单过滤目录，因此“Python 中能导入”不等于“GUI 有对应节点”。

### 5.2 switch 与 reducer

`LessThanCubic`、`MoreThanCubic`、`LessThanRational`、`LessThanRationalProtect` 可作为 CV 构造参数。`Mean`、`SoftMin`、历史 `Mininum1D` 的数学含义不同；不要只根据“最小值”这个名称互换。不同 cutoff 和保护公式也不一定与 PLUMED 同名选项等价。

全局模型输出必须明确怎样从 `[N]` 或 `[N,F]` 变成 `[D]`：mean、sum、选择原子组、投影或拼接。图编辑器的 Collect CV 要求可确定的维数，不允许把随邻居数变化的张量直接当作固定 CV。

### 5.3 bias 家族

- `MetaDGaussianBias`：Gaussian 历史求和。当前 `forward` 接收 `cv, cv_traj, bias_traj`，普通 MetaD 不使用第三项。
- `WTMetaDGaussianBias`：额外按历史 bias 使用 `exp(-bias_traj / (kB*T*(gamma-1)))` 调节 hill 权重。
- `MetaDPDGaussianBias` / `FFWTPDMetaDGaussianBias`：周期版本；必须记录 `cv_wrap` 与 CV 顺序。
- `FlexibleWallBias`：墙势；两侧中心重合可表达 umbrella，系数约定以实现和新手手册为准。
- `OPESGaussianBias` / `OPESPDGaussianBias`：保留的 append-only KDE 近似；别名为 `LegacyOPESGaussianBias` / `LegacyOPESPDGaussianBias`。它们不是独立 `OPESProcedure` 的等价替代。

当前 Gaussian 实现用 `scale` 的非零项选择参与偏置的 CV，不能默认把它理解成对 CV 数值连续缩放。`clamp_factor` 相关辅助函数存在，但常规 Gaussian 求和中的截断调用被注释；不要从配置项存在推断其已经起效。MetaDProcedure 对总偏置还有独立的上下界 clamp。

<a id="procedures"></a>
## 6. 模型过程与数据接口

### 6.1 公共扩展点

| 基类 | 子类覆写 | 返回 |
|---|---|---|
| `MetaDProcedure` | `_cal_bias(pos, cell, side_array, cv_traj)` | `(scalar_bias, cv)` |
| `WTMetaDProcedure` | `_cal_bias(pos, cell, side_array, cv_traj, bias_traj)` | `(scalar_bias, cv)` |
| `CVOnlyProcedure` | `_cal_cv(pos, cell, side_array)` | CV tensor |
| `TorchPathSampling` | `_cal_commitor(pos, cell, side_array)` | `(status, commitor)` |
| `AddForce` | `_add_force(pos, cell)` | `(forces, virial_matrix)`；旧字典路径 |
| `OPESProcedure` | `_cal_cv(...)`，以及第 7 节 hooks | 固定 `[D]` CV 和各 hook 结果 |

优先覆写这些方法，不要为了新增一个 CV 重写整个 `forward`。`AddForce` 不在当前 `make_export_adapter` 的独立支持范围内，不能从旧 ABI 可用推断可直接导出 `.pt2`。

### 6.2 TorchScript 字典 ABI

Bias 输入除了三个结构 tensor，还有 `cv_traj[H,D]`、`bias_traj[H]`、标量 `saved_cv_nums`。有效历史为前 `count` 行；普通 MetaD 的过程不读取 `bias_traj`，但统一交接仍保留该项。CVOnly 和 Monitor 的旧路径只要求三个结构输入。

Bias/CVOnly 输出必须包含：

| 键 | 形状/含义 |
|---|---|
| `cv_now` | GPUMD 消费为固定 `[D]`；离线 CVOnly 可保留逐原子结构 |
| `bias` | 标量 float tensor |
| `forces` | `[N,3]`，附加偏置力 |
| `virial` | `[9]`，第 4 节定义的顺序 |

旧 `forward` 会在输入字典中写入结果，并可能返回输入键本身。比较后端时检查约定输出，不要求 TorchScript 的额外输入键也出现在 AOTI 输出中。CVOnly 明确返回零 bias/force/virial，不执行偏置求导。

Monitor 输出是标量 `status` 和一维 `commitor[D]`；后者拼写只有一个 t，是已有 ABI，不能擅自改成 OPES 的 `committor`。status 的盆地含义由模型给出，MD 如何停止还由 C++ 配置和入口决定。

### 6.3 AOTI 有序张量 ABI v1

权威常量位于 `base/artifact.py`；上层用名称组装，不在调用点散布槽位数字。

| route | 有序输入 | 有序输出 |
|---|---|---|
| `bias` / `cvonly` | `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums` | `cv_now, bias, forces, virial` |
| `monitor` | `positions, cell, side_array` | `status, commitor` |
| `opes` | `positions, cell, side_array, opes_step`，再接 8 个 state tensor | 先 8 个更新后的 state，再接 CV/偏置/诊断 |

当前代表性输入默认 `side_array=int64`、`saved_cv_nums=int32`、`opes_step=int64`；其他 dtype 以保存的 schema 为准。运行前把输入变为 contiguous。

重要：AOTI loader 在外部读取 count 并截取有效历史前缀，导出图消费动态长度历史。不能绕开 `ArtifactRunner` 后将未裁剪的容量数组直接交给原始 loader，指望它自行忽略无效尾部。CVOnly 的 AOTI 接口虽不使用历史，仍保留公共六输入布局。

<a id="opes"></a>
## 7. OPES 状态机与重启

### 7.1 更新顺序和算法语义

当前独立实现针对单 walker 的 METAD / EXPLORE：

```text
当前结构 + 旧 state
  → 计算 CV、旧 state 下的概率与 bias、force、virial
  → 计算已施加 extra bias 的权重和 excluded/status
  → 根据首步标志、宽度统计窗口、PACE 决定更新
  → deposition → merge / recursive merge → 归一化与诊断
  → 返回新 state；容量失败返回可重试状态与失败标志
```

偏置形式为 `kBT * prefactor * log(P/Z + epsilon)`。METAD 与 EXPLORE 的 prefactor、kernel 权重和宽度处理不同，不能只改日志标签。首次更新跳过、更新前偏置与更新后 state 的配对也是重启等价性的一部分。

export 路径使用固定容量和 active mask，并通过 tensor 条件及可导出的循环表达压缩；旧 TorchScript 有相应过程式实现。维护时必须对照两条路径的操作顺序，而不仅比较单次输出。

### 7.2 状态 ABI

`OPES_STATE_VERSION=1`；8 个 state tensor 按下列顺序传递，部署时使用 float64（包括以浮点保存的计数/标志）：

| 名称 | 形状 |
|---|---|
| `opes_kernel_centers` | `[K,D]` |
| `opes_kernel_sigmas` | `[K,D]` |
| `opes_kernel_heights` | `[K]` |
| `opes_state_scalars` | `[14]` |
| `opes_sigma0` | `[D]` |
| `opes_av_cv` | `[D]` |
| `opes_av_m2` | `[D]` |
| `opes_state_metadata` | `[18+4D]` |

`opes_state_scalars` 的零基槽位：

| 索引 | 含义 | 索引 | 含义 |
|---:|---|---:|---|
| 0 | active kernel 数 nker | 7 | neff |
| 1 | counter（初始为 1） | 8 | 累计 work |
| 2 | sum_weights | 9 | adaptive counter |
| 3 | sum_weights2 | 10 | first update flag |
| 4 | Zed | 11 | 压缩前累计 deposition 数 |
| 5 | KDE normalization | 12 | capacity exceeded flag |
| 6 | rct | 13 | state ABI version |

metadata 前 18 项依次保存：version、D、pace、kBT、barrier、biasfactor、prefactor、epsilon、kernel cutoff、compression threshold、explore、adaptive sigma、fixed sigma、no_zed、recursive merge、calc_work、adaptive stride、has_sigma_min。后面接 `sigma0, sigma_min, periodic_min, period` 四个 `[D]` 向量。不要只验证 shape 而忽略这些状态演化参数。

状态后面的有序输出为：`cv_now, bias, forces, virial, opes_probability, opes_rct, opes_zed, opes_neff, opes_nker, opes_work, opes_deposited, opes_merge_count, opes_last_height, opes_last_sigma, opes_logweight, opes_extra_bias, opes_excluded, status, committor`。

### 7.3 Hooks 与 checkpoint

- `_cal_extra_bias(pos, cell, side_array, cv)`：报告**已由其他机制施加**的偏置，参与权重，不再施加它的力。不能仅在这个 hook 写墙势就认为动力学受到墙约束。
- `_cal_excluded_region(cv)`：非零区域禁止沉积，不等于在那里自动清除已有偏置。
- `_cal_status(cv)` / `_cal_committor(cv)`：状态和诊断；`OPESRectangularRegion` / `OPESBasinStatus` 可辅助定义区域。
- `evaluate_cv(...)`：只计算 CV；`initialize_state(K)`：创建完整状态，不要手填少数几个计数器。

`OPES_STATE.pt` 是 C++ checkpoint archive，不是可执行 TorchScript 模型，也不随部署格式改成 `.pt2`。除上述状态，它还保存 next-step 等重启信息。精确续跑需要它与同一 MD 时刻的 `restart.xyz` 配对，并验证加载后的力刷新不消耗下一步状态更新。

命令中的可选 checkpoint 路径也用于后续保存；若要保留来源文件，先在新工作区复制。KERNELS 日志只有沉积记录，不含完整归一化/压缩状态，不能替代 exact checkpoint。

容量耗尽时必须保持最后一致的 checkpoint；TorchScript 可按已有逻辑扩大容量并 padding，AOTI 的 K 为静态，扩大容量需重建包。`.pt ↔ .pt2` 续跑需要相同科学参数、状态版本和相容容量。

独立 OPES 仍有算法所需的 adaptive sigma；被移除的旧 `AdaptiveSigma` 类没有重新引入。这是两个不同功能，不能据旧类删除而误删 OPES 宽度统计。

<a id="artifacts"></a>
## 8. 模型产物、导出和 manifest

### 8.1 两条构建路径

旧 `.pt` 仍由 `torch.jit.script(model)` 与 `torch.jit.save` 生成，不由 `torch.export` 转换而来。已有独立脚本不因为增加 AOTI 就自动改变行为。

统一 API：

```python
export_model_bundle(
    model, example_inputs, output_stem,
    route="bias", formats=("torchscript", "aoti"),
    deployment_backend="aoti",
    neighbor_rc=neighbor_rc, max_neighbors=max_neighbors,
    scientific_metadata=scientific_metadata,
    build_source=build_source, workflow=workflow_path, structure=structure_path,
)
```

这些变量必须由任务显式提供。`formats` 接受后端名称序列，不接受字符串 `"dual"`；`dual` 是部分 CLI 模板选项对两个格式的简称。返回 `ArtifactBundle(torchscript, aoti, manifest)`，未请求的格式为 `None`；默认拒绝覆盖。

构建链路：复制 eager 模型 → adapter 检查 → `.pt` script/save/reload → AOTAutograd joint capture（bias/OPES）→ `torch.export.export(strict=False)` → `aoti_compile_and_package` → Python loader 数值自检 → 发布产物与 manifest。

直接 adapter 有 `torch.func.grad` 实现，但当前 bias/OPES 的实际打包路径采用 `_capture_bias_joint` / `_capture_opes_joint` 生成显式 ATen 前后向联合图，规避直接嵌套 grad/export 的已遇到问题。这条实现使用 PyTorch 私有 API；不能只将文档中的 `torch.func.grad` 当作完整内部架构。

OPES 在 PyTorch 2.13/cu129 下有额外的正确性约束：`_aoti_compile_configs()` 最后强制设置 `allow_buffer_reuse=False` 和 `inplace_buffers=False`，防止初始步等零值标量诊断被编译器复用到同一输出存储。顺序是“通用默认值 → 调用者 overrides → OPES 强制值”，因此调用者不能重新打开这两项；其他 route 不受影响。最终值写入 manifest 的 `aoti_compile_options`，便于部署审计。该防护不替代 eager/AOTI 严格自检，也不允许放宽 `1e-10` 容差或静默回退。

构建在临时目录内进行，普通编译/自检失败不发布半成品。最后逐个 `os.replace`，manifest 最后发布；这不是能抵抗进程崩溃、磁盘错误或并发写入的多文件事务。不要在旧任务运行中覆写同一 stem；正式发布使用新目录、哈希和完整 bundle 检查。

### 8.2 Shape 与导出限制

- 当前 AOTI 构建门禁是 Linux、CUDA example inputs、PyTorch 基础版本 2.13.0。
- N、D、OPES K 静态；E 动态范围 `0..N*max_neighbors`；MetaD 有效历史长度 `0..H`。
- 代表性捕获样本要求至少 2 条有向边、bias/CVOnly 历史容量至少 2；这是捕获条件，运行时仍测试 0/1 边和 0/1 历史。
- `aot_inductor.check_lowerbound=False` 用来支持 0/1 特殊维度；loader 仍应显式约束负值、容量和 shape，不能把关闭 lowerbound 理解为允许任意输入。
- `audit_unregistered_tensors` 检查未注册的直接 tensor 属性；嵌套普通 Python 容器里的 tensor 等情况还需开发者审计，不能宣称它是完整对象图审计器。
- 不允许 Python `.item()` 决定 export 图中可变的 OPES 分支/切片/循环。history 的主机端裁剪是明确的 loader 边界，不等于图内已消除所有同步开销。

### 8.3 Manifest v1

`schema="pygas-artifact-v1"`，`schema_version=1`，`abi_version=1`。

| 字段组 | 内容与用途 |
|---|---|
| `route`, `artifact_backends`, `deployment_backend` | 路线、生成格式、manifest 默认选择的执行格式 |
| `n_atoms`, `cv_size` | 模型几何/CV 静态尺寸 |
| `neighbor_rc`, `max_neighbors`, `max_edges`, `max_cv_nums` | 邻居与历史合同 |
| `opes_kernel_capacity`, `opes_state_version` | OPES 固定容量和版本 |
| `abi.input_names/output_names`, `abi.inputs/outputs` | 顺序、dtype、device、shape、动态范围等 tensor 描述 |
| `toolchain` | torch 版本、所需 LibTorch 基础版本、CUDA、Python/platform、C++ ABI、GPU/compute capability |
| `scientific` | CV 名称/顺序/单位/level/周期/reducer、识别到的偏置参数、OPES 初始化信息等 |
| `sources` | build source/workflow/structure 路径及 SHA-256；未提供时可为 null |
| `artifacts` | 各产物相对文件名、SHA-256 和字节数 |
| `git_commit`, `build_command`, `created_utc` | 来源版本、命令与生成时间 |
| `aoti_compile_options` | 影响部署正确性的已记录编译选项；当前 OPES 必含两个 `false`，其他 route 可为空 |

未填写 CV metadata 时会出现 `model_native_unspecified` 等占位信息；“有 manifest”不代表科学参数已完整记录。发布前应消除这种未决定义。构建脚本哈希也不会自动涵盖全部传递导入源码，需同时保留仓库 commit 和未提交 diff。

`.pt2` 内置 `pygas.*` metadata 保存部署相关信息，但不是外部完整 manifest 的副本。分发时保留配对的 `.pt2` 和 manifest；同时保留 `.pt` 作为兼容产物。

### 8.4 Python loader

`ArtifactRunner(path, device)` 支持 `.pt`、`.pt2` 或 `.manifest.json`；manifest 根据 `deployment_backend` 选产物，而不是按可用环境静默降级。

`.pt2` 路径核对文件路径/哈希、torch 完整版本、CUDA、C++ ABI、compute capability，再校验输入 dtype、device 类型、rank、静态/动态尺寸，裁剪历史并执行。`.pt` 继续 `torch.jit.load`，不要求给旧模型补 manifest。

`WTMetaDReweighting.from_artifact()` 对 `.pt` 保持模块反射，对 `.pt2`/manifest 读取科学 metadata，因此仅做 metadata 重加权不必在 CPU 上执行 CUDA `.pt2`。`from_pt()` 保留。

<a id="workflow"></a>
## 9. 图编辑器、配置与工作区

### 9.1 三种配置不要混用

| 配置 | 职责 |
|---|---|
| Python `dicts`：`Settings` / `Info` / 各类参数区 | 模型实例化；类工厂通常叫 `from_dict`，以实际签名为准 |
| `workflow.yaml` | 编辑器的规范图：version、mode、settings、nodes、edges |
| `GAScfg.yaml` | MD 消费端的容量、间隔、邻居与状态/日志配置，不重新定义模型内部 CV |
| `task.yaml` | 工作区输入、产物、交接信息 |
| `fes.yaml` / flooding config | 离线分析的网格、温度、列和时间轴 |

### 9.2 图编译

`build_catalog()` 用 AST 扫描四类模块，再按支持的构造/forward 签名过滤。图编译经过：节点与端口验证 → 必需节点与连接检查 → 拓扑排序 → 固定 CV 维数解析 → 静态类/方法渲染 → 构建脚本/模型交接路径生成。

当前图模式是 `metad / cvonly / opes`；Monitor 主要走独立模板/手写模型，不能宣称所有 route 都有相同图编辑功能。`switch` 常作为构造依赖，不是每步运行的普通 tensor 边；types filter 的位移和过滤后 `side_array` 必须共同下游传递。

v1 或缺失 version 保持原 TorchScript 行为；v2 缺省双格式与 AOTI 部署，增加 `artifact_formats`、`deployment_backend`、`pt2_path`、`manifest_path`。后端必须属于生成格式，产物需共用一致 stem；CPU/Windows 应显式选择 TorchScript，不应等待 AOTI 自动失败后回退。

`workflow.yaml` 是可编辑事实来源，`workflow.md` 是渲染；不要只改生成的 Python 再假定 GUI 已同步。手写脚本任务则保留其源码为事实来源，不强行伪造图。

旧 `yaml_to_build.py` 读取 `meta/settings/info/config/modules/pipeline`（`model_type` 在 meta 中），与规范图不同，仍引用 `TorchMetaD` 等历史类名；当前 `base.combine` 未定义这些名字。应视为待迁移工具，使用前检查生成脚本，而非承诺它与新图流程同等可用。

### 9.3 工作区布局

```text
workspace/<task>/
  task.yaml
  workflow.yaml / workflow.md    # 图任务才有
  input/                        # 保留来源结构、参考数据
  simulation/                   # build source、模型、GAScfg、run.in
  results/                      # 原始 GPUMD 日志、轨迹、checkpoint
  analysis/                     # CV-time、FES、验证/复现报告
```

使用 [manage_workspace.py](../agents/skills/pygas-manage-workspace/scripts/manage_workspace.py) 的 `init/status` 管理真实计算。必要参数包括结构、mode、cv-size、neighbor-rc、max-neighbors；这些值由任务决定，不从本文示例复制科学默认值。路径边界检查覆盖越出工作区、符号链接等情况，但不提供对不可信 Python 表达式的执行隔离。

<a id="deployment"></a>
## 10. GPU-Sampling 对接

本章是独立的跨仓库接口规范。每次更新本章或相关集成代码，都必须与**用户指定的 GPU-Sampling 分支**实际源码核对；当前指定为 `GPU-Sampling-dev`，以后仅随用户明确要求变更。不得以正式 `GPU-Sampling` 分支、其他工作树或旧报告替代而不说明。

本次核对记录：

- 日期：2026-09-04；本机仓库：`D:/data/software/GPUMD`。
- 实际分支：`GPU-Sampling-dev`；HEAD：`3332787be85bb9d57af00c7518967f372a28bc27`。
- 已核对：下表的 runner、MetaD、Monitor、OPES，以及 `run.cu` 入口分派、`gas-neighbor-list.cuh` 邻居容量处理。
- 工作树有用户改动：`FFS_src/FFS_WORKFLOW_MANUAL.md` 和未跟踪的 `FFS_src/remote-runner/`；本次未修改、未把它们当作已提交接口依据。已核对的 `src/main_sampling` 文件未报告未提交改动。
- 核对性质：源码/历史日志审计；本次文档整理不等于重新编译并验证全部 C++ routes。

后续更新时先读取 branch/commit/status，再核对入口参数、配置解析、张量布局/所有权、力和 virial、history/state、日志列、停止/重启、loader 校验。记录分支与 commit，若工作区未提交改动影响接口则同时记录 diff；不为写文档擅自切分支或清理用户工作树。指定分支无法取得时标记“待核对”，不要猜测行为。

### 10.1 C++ 源码定位

以下路径相对于**GPUMD 仓库根目录**，不属于 pyGAS 安装包：

| 路径 | 责任 |
|---|---|
| `src/main_sampling/gas-model-runner.cuh/.cu` | 统一 `GASModelRunner`，内部成员分派 TorchScript/AOTI；目前不是两个独立公开 Runner 子类 |
| `src/main_sampling/gas-metad.cu` | bias/CVOnly 数据、历史、力和输出对接 |
| `src/main_sampling/gas-monitor.cu` | Monitor 与 FFS 事件判定 |
| `src/main_sampling/gas-opes.cu` | OPES 状态、checkpoint、日志和停止 |
| `src/main_sampling/run.cu` | `run.in` 关键字分派、每步调用和终止处理 |
| `src/main_sampling/gas-neighbor-list.cuh` | 共享 CUDA cell-list 邻居、周期小网格去重、边索引转换 |
| `tools/aoti-runner-smoke.cu` | 独立 `gas-aoti-smoke` loader 自检 |
| `doc/aoti.md`, `doc/opes.md` | 消费端部署与 OPES 说明 |
| `agents/skills/gpumd-gpu-sampling-wsl/` | 工具链预检、构建与比较脚本 |

Runner 按后缀选择 backend：`.pt` 构造字典并读取字典；`.pt2` 按包内名称排列 tensor vector，输入 contiguous，传入当前 CUDA stream，再映射回名称。选择 `.pt2` 后失败是错误，不偷偷换 `.pt`。

邻居 kernel 按 `max_neighbors` 限制写入，但继续计数；route 检测实际 count 超容量后报错，不能把被截断邻居视为有效完整输入。C++ 的 `from_blob` 可共享 GPUMD GPU buffer，不拥有底层数据；新增异步调用或缓存时必须保证 buffer 生命周期、布局和 CUDA stream 顺序，不能假定转成 tensor 就复制了数据。

当前 Python/C++ 检查**不完全对称**：Python 校验 SHA-256 和通用输入 schema；当前 C++ 外部 JSON 处理是有限字段提取，核对版本、route、N/D/容量等，并检查输入 dtype/CUDA、历史范围和输出数，尚未实现同等完整的文件哈希、所有 schema/名称及每维 shape 校验。其他约束部分由路由/编译包保障。部署规范中的完整门禁是目标要求，不应误写成每项都已在 C++ runner 显式实现。

### 10.2 配置和日志

常用入口形式（用实际文件名替换 MODEL）：

```text
GASMD MODEL GAScfg.yaml [GASGaussian.txt]
PathSampling MODEL GAScfg.yaml
FFSampling MODEL GAScfg.yaml
OPES MODEL GAScfg.yaml [OPES_STATE.pt]
```

方括号是语法说明，不应原样写入 `run.in`；MODEL 选择 `.pt` 或 `.pt2`，C++ 不直接执行 manifest JSON。

通用 GAScfg 字段包括 `n_atoms, cv_size, neighbor_rc, max_neighbors, max_cv_nums, cv_storage_interval, cv_change_interval, cv_log_interval, debug_interval`。`MetaCell` / `Observe` 等旧选项按消费端解析规则使用；不要只凭 YAML 布尔值推断“存在标志”的关闭行为。OPES 另有 `opes_max_kernels`、state/log 路径/间隔、stop 设置。生成器参数以 `write_gascfg.py --help` 为准。

`GASGaussian.txt` 的主要约定是历史 bias 加 CV 分量，不是标准 PLUMED HILLS 的原样文件；`GASCVlog.txt` 列随路线变化。Monitor 当前有模型 status 分支和 `ffs_enabled` 的 CV 界面分支：默认 legacy target<=1 时非零 status 终止，启用 FFS 时事件可由配置界面重新计算。原模型 status 不一定等于输出 event status。应直接测试使用入口的边界与停止步，不能照抄旧文档的所有限制或假定已全面修复。

### 10.3 工具链与兼容性

`.pt` 保留已有兼容路径，但“在两个 CUDA 环境跑过”不是任意 PyTorch/LibTorch/算子版本都兼容的保证。当前项目把 CUDA 11.8 工作环境保留在 TorchScript 路线。

`.pt2` 按目标栈构建，当前主要验证环境为 PyTorch/LibTorch 2.13.0 的 cu129 和 cu132；项目 loader 采取严格匹配政策（版本、CUDA 主次、ABI、GPU compute capability），不是在这里宣称所有 AOTI 产物在理论上都绝无兼容空间。Windows/CPU 的模型执行继续 `.pt`。目标机操作系统/glibc/libstdc++、驱动和动态库仍需预检，不能只看 `nvidia-smi` 顶部版本。

CMake 保留 C++17；`ENABLE_GAS_AOTI` 和 `BUILD_GAS_AOTI_SMOKE` 控制额外能力，不满足对应 LibTorch API 时要明确报告 TorchScript-only。WSL 打包 `-lcuda` 问题通过进程级 `LIBRARY_PATH=/usr/lib/wsl/lib` 解决，不复制/替换系统驱动库。

<a id="analysis"></a>
## 11. 轨迹分析、重加权与动力学

### 11.1 轨迹标注

[analyze_trajectory.py](../agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py) 按帧建立邻居、执行模型、写 extxyz/CSV，支持 `.pt`、`.pt2` 和 manifest。结构量写入 `Atoms.info`，逐原子量写入 `Atoms.arrays`；长度恰为 N 的一维结果必须显式 `--attach atom` 或 `structure`，不自动猜测。

默认 CV-time 图横轴是 frame，不自动等于 fs/ps。要求不同时间单位时必须从轨迹/模拟间隔明确转换。OPES 模型分析包含自身状态推进，并非自动加载真实 MD 的 exact checkpoint；仅重算 CV、固定历史偏置 replay 和完整状态 replay 是三个不同任务。

### 11.2 WTMetaD

当前入口是 `WTMetaDReweighting`：`from_parameters/from_pt/from_artifact` → hills 读取 → `compute_rbias` → FES；另有 `sum_hills_free_energy` 和 `benchmark_reconstruction`。结果类包括 `WTMetaDRBiasResult`、`WTMetaDFESResult`、`WTMetaDSumHillsResult`、`WTMetaDBenchmarkResult`。

```bash
pygas reweight MODEL.pt GASGaussian.txt fes.yaml
# MODEL.pt2 或 MODEL.manifest.json 可作为参数来源
```

不写 Gaussian 参数时使用当前目录 `GASGaussian.txt`。默认输出 `GASrGaussian.txt`、`GASFES.txt`、`FES.png`；CLI 可覆盖路径。多个 WTMetaD 子模块需要明确 `--bias-name`。FES 的 grid min/max/bins、周期范围、温度和 CV 顺序都必须对齐。

`modify.py` 的旧 `ReweightingWTMetadNumpy` / `ReweightingWTMetaD` 不应替代现行主入口。把 CVlog 恢复成 hills 也需要存储间隔与 bias 时序证据，不能每一行 CVlog 都当一次 deposition。

### 11.3 OPES 与 flooding

```bash
pygas opes-reweight OPES_COLVAR opes-fes.yaml
pygas opes-flooding OPES_COLVAR --config flooding.yaml
```

OPES 日志需要 `#! FIELDS` 列名；分析拒绝无表头输入，避免按位置读错列。重加权使用 `exp(beta * total instantaneous bias)`，含显式选择的 extra-bias 列；不把 rct/zed 当作 WTMetaD 的时变偏移量。结果记录 ESS、有限网格比例和分块比较，不只画一张 FES。

flooding 对真实 step 轴积分，支持不等间隔日志，拒绝重复/倒退步骤，并在首次到达目标状态停止积分。机械 smoke 证明日志/停止/checkpoint 可用，不证明过渡区无偏、barrier 合理或物理动力学收敛；速率结论仍需独立轨迹与科学假设验证。

<a id="extension"></a>
## 12. 如何扩展和修改代码

### 12.1 最小 CVOnly 开发样例

以下是**接口测试**，不是生产反应坐标：只取第一个原子的 x，不具平移不变性。保存为真实 Python 源文件后执行（TorchScript 需要取得类源码）。

```python
import torch
from pydyn.sampling.base.combine import CVOnlyProcedure


class FirstAtomX(CVOnlyProcedure):
    def __init__(self):
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.cv_size = 1

    def _cal_cv(self, pos, cell, side_array):
        return pos[0, 0].reshape(1)


model = FirstAtomX().double().eval()
inputs = {
    "positions": torch.tensor([[0.25, 0.0, 0.0]], dtype=torch.double),
    "cell": torch.eye(3, dtype=torch.double),
    "side_array": torch.empty((0, 2), dtype=torch.int64),
}
scripted = torch.jit.script(model)
output = scripted(dict(inputs))
torch.testing.assert_close(output["cv_now"], torch.tensor([0.25], dtype=torch.double))
assert output["forces"].shape == (1, 3)
assert torch.count_nonzero(output["forces"]).item() == 0
assert torch.count_nonzero(output["virial"]).item() == 0
```

生产模板参见 [CVOnly](../agents/skills/pygas-build-cv-model/assets/build_cvonly_cn.py)、[WTMetaD](../agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py)、[Monitor](../agents/skills/pygas-build-monitor-model/assets/build_path_cn.py)、[OPES](../agents/skills/pygas-opes/assets/build_alanine_phi_psi_opes.py)。不要直接继承其中示例的 cutoff、索引或盆地科学选择。

### 12.2 按修改类型定位

| 要改什么 | 需要同时检查 |
|---|---|
| 新 CV/switch | 对应 base 层、buffer、dtype/device、数学极限、导数、GUI catalog/端口/维数、模板和手册 |
| 新 bias | 历史前缀和空历史、周期/单位、clamp、force/virial、科学 metadata、重加权能否正确识别 |
| 新公共输入/输出 | combine/opes、artifact 常量/manifest、Python Runner、C++ Runner/route、validator、checkpoint、四方对照；必要时升级 ABI |
| OPES 更新规则 | 过程式与 tensor 路径、metadata/version、rollback、两向 cross-restart、固定 CV replay |
| CLI/GUI | parser、生成脚本、路径约束、v1 回归、前端控件、双语言新手说明 |
| 日志/分析 | header/列 schema、旧文件兼容、解析器、图表标签、单位/时间轴、独立 fixture |

不可训练 tensor 用 `register_buffer`，可训练权重用 `nn.Parameter`；不要在 `forward` 中从磁盘读参数或创建固定设备常量。多元素模型保留 atom/type/feature 的顺序。旧接口保持可调用，升级采用显式新版本，而不是靠文件后缀之外的猜测静默改语义。

<a id="testing"></a>
## 13. 测试体系与复现方法

### 13.1 仓库内回归

| 测试文件 | 实际关注点 |
|---|---|
| [test_skill_workflows.py](../tests/test_skill_workflows.py) | 模板构建→保存后验证→轨迹/重加权、umbrella/monitor、工作区、逐原子歧义 |
| [test_graph_workflow.py](../tests/test_graph_workflow.py) | 图类型/维数/生成、OPES 图、过滤邻居、PBC 梯度、路径安全、v1/v2、前端控件 |
| [test_opes.py](../tests/test_opes.py) | 更新公式/顺序、周期 merge、EXPLORE、flooding、adaptive width、metadata、rollback、TS restart |
| [test_opes_analysis.py](../tests/test_opes_analysis.py) | header、瞬时偏置权重、首达积分、不规则 step、错误输入和输出文件 |
| [test_artifact.py](../tests/test_artifact.py) | joint graph、动态历史、断开梯度、TS bundle/manifest、tensor 审计、metadata 重加权、哈希拒绝 |
| [test_export_opes.py](../tests/test_export_opes.py) | OPES joint graph、零 cell 梯度、TS/ordered ABI 的状态交叉 |

特别注意：`test_export_opes.py` 测的是捕获后的 joint module，不是每次 pytest 都编译 CUDA `.pt2` 并执行 C++。64 项通过不等于 64 项完整 GPU 部署测试。

```bash
python -m pytest tests -q
python -m pytest tests/test_graph_workflow.py tests/test_skill_workflows.py -q
python -m pytest tests/test_opes.py tests/test_opes_analysis.py -q
python -m pytest tests/test_artifact.py tests/test_export_opes.py -q
```

### 13.2 部署验证层级

1. 构建源代码可追踪；实际 `.pt` 保存后 reload；用真实 cutoff 邻居检查 CV/bias/force/virial 或 monitor/state。
2. 相同输入比较 eager、`.pt`、Python `.pt2`、独立 C++ `.pt2`；浮点默认 `rtol=atol=1e-10`，整数状态/形状/status/步号精确相等。
3. 边数 `0/1/2/正常/上界/溢出`，history `0/1/H`，非正交 cell、周期平移、多 CV、断开 position/cell 梯度。
4. 平滑样本中心有限差分，默认 `rtol=1e-5, atol=1e-8`；状态固定，区分位置导数与应变导数。
5. GPU-Sampling 实际 route smoke；OPES 还要 uninterrupted vs split、两向 `.pt ↔ .pt2`、容量失败与 paired checkpoint。
6. 长时间科学结果使用固定轨迹 replay 或统计比较；独立 MD 轨迹受混沌影响，不要求长时逐帧一致来证明算法等价。

这些是**要求执行的门禁清单**；是否完成必须看对应环境与 route 的报告，不能把清单本身当作 PASS。

常用工具：

```bash
python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py --help
python agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py --help
python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py --help
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py --help
```

GPUMD checkout 中使用已构建的匹配运行环境：

```bash
GPU_SAMPLING_EXECUTABLE=/absolute/path/gpu-sampling python -m pytest tests/gpusampling -q
gas-aoti-smoke MODEL ROUTE N D MAX_EDGES MAX_HISTORY [OPES_CAPACITY]
```

第二行是参数形式说明，不是带字面大写参数的可直接执行算例。完整 checkpoint 和 MD parity 需要额外作业，不由单个 loader smoke 替代。

### 13.3 性能与复现报告

至少预热后 5 轮，分别记录模型调用与端到端 MD 的每步 median/p95、显存和 artifact 大小；两后端使用同一科学输入、seed、势函数、初态与 commit。10,000 次调用用于观察 allocated-memory 增长；它不证明没有 CUDA allocator reserved-memory 变化或临时文件泄漏，后两项应另测。

现有报告的 p95 是**多轮平均每次耗时的分位数**，不是每个调用延迟的 p95。吞吐比 `T_old/T_new` 与耗时减少 `1-T_new/T_old` 也不是同一百分比。不要把 Python 调用耗时一概叫“纯 GPU kernel 时间”，或把两个 CUDA/模型算例的百分比直接相减。

`reproduction.json` 至少记录：schema、环境和两仓库 commit/dirty diff、命令、输入/模型/势函数哈希、seed、维度/容量、容差、逐项误差、state/停止步判定、计时方法、原始轮次、资源观测和覆盖限制；Markdown 给人阅读。固定历史报告不覆盖写入，新验证使用新目录。

原始计算保留在 `workspace/`，适合公开的小 fixture、比较脚本与预期不变量放进 `tests/`。发布前将可公开的报告摘要随版本保存；新 clone 不应依赖个人工作区才能知道验证结论。

<a id="evidence"></a>
## 14. 已有验证报告汇总

本节把关键结果写入受版本管理的开发文档；原始记录仍留在本机工作区。以下是**历史报告复核**，不是撰写本文时重跑了全部 GPU/PLUMED 实验。另一次运行应给新报告、环境和日期。

### 14.1 当前双后端与 cu129 部署基线

迁移与 cu129 报告记录相同 pyGAS `14d6c3f` / GPUMD `3332787b` commit、RTX 4090/sm_89，但 torch CUDA 构建和性能算例不同。

| 验证 | 记录结果 | 证据范围 |
|---|---|---|
| cu129 pyGAS pytest | 历史迁移报告：64 passed；2026-09-18 当前提交态文件：65 passed，22 warnings，63.10 s（Windows torch 2.13 CPU） | Python 回归；不是 C++ 测试 |
| cu129 GPU-Sampling pytest | 8 passed，16.31 s | 既有 MetaD/Monitor 集成套件 |
| cu132 迁移 | 17 个 route 输入对照，最大绝对误差 `1.110223e-16` | 报告列出的输入/状态组合 |
| cu132 cross-backend state | schema/metadata exact；浮点最大误差 `1.110223e-16` | 不应把浮点误差称为全 tensor bitwise exact |
| cu132 有限差分 | force `1.614771e-14`；virial `3.892026e-14` | 已测平滑 fixture，不代表全部 CV |
| cu129 CVOnly | C++ 两格式加载、边数边界/越界通过；配对 MD CV/thermo 最大误差 0 | 22 原子 alanine 自检，100 预热 + 1000 计时步，5 轮/backend |
| 跨 CUDA 旧产物 | cu132 生成 `.pt` 在 cu129 与 eager 最大误差 0；cu132 `.pt2` 被版本门禁拒绝 | 一个旧 bias fixture，不是所有旧模型普遍保证 |

| 性能算例 | TorchScript | AOTI | 耗时减少 |
|---|---:|---:|---:|
| cu132 迁移报告模型调用 | 0.807841 ms/call | 0.137102 ms/call | 83.03% |
| cu129 CVOnly 模型调用 | 0.302293 ms/call | 0.155546 ms/call | 48.54% |
| cu129 CVOnly 完整 MD | 2.09310 ms/step | 1.92463 ms/step | 8.05% |

两份报告各自的 10,000-call allocated-memory 增长均为 0。83.03%、48.54%、8.05% 对应不同计时对象，不是相互矛盾的数据，也不代表所有任务都有同样收益。

2026-09-18 对本次 OPES buffer 防护另做了 cu129 真机发布门禁：WSL Ubuntu-22.04、PyTorch `2.13.0+cu129`、CUDA 12.9、RTX 4090/sm_89。新生成 dual bundle 后，manifest 的两项防护均为 `false`；eager、TorchScript 和 AOTI 连续推进覆盖 0/1/2/8 条边，OPES state、bias、force、virial 与诊断均通过 `rtol=atol=1e-10`，观测最大绝对误差为 AOTI state `1.0588e-22`、TorchScript logweight `8.8818e-16`；`.pt → .pt2` 与 `.pt2 → .pt` 两向状态续跑通过。此轮没有重编译 GPU-Sampling C++，所以不能扩写为新的 C++ route 或端到端 MD 通过记录。

本机原始路径（新 clone 缺失是预期行为）：

- `workspace/export-migration-validation/reproduction.json` 与 `reproduction.md`。
- `workspace/export-cu129-20260904/analysis/reproduction.json` 与 `reproduction.md`。
- `workspace/export-cu129-20260904/results/pygas-tests.log`、`gpu-tests.log`、逐轮 MD 目录。
- cu129 完整自检源为 `workspace/export-cu129-20260904/simulation/verify_stack.py`。

cu129 自检保留原结构非周期标记，不能据该孤立小分子结果宣称已经验证所有 partial-PBC 行为。目标远端 GPU/OS/LibTorch 尚未确认，不将本机 PASS 写成远端部署 PASS。

### 14.2 独立 OPES 的既有科学验证

历史报告日期 2026-09-01：`workspace/opes-alanine-validation/analysis/FINAL_VALIDATION_REPORT.md`。记录 pyGAS 当时 `opes` 分支基线 `39f12ad616c4fcca85abb4b26c7d21855af015de`、GPUMD 基线 `256ae010959f05fcf3f5d9cb0ef4caf703c11152`，参考 LAMMPS + PLUMED 2.9.4；不能把这些结果标成当前 cu129 重测。

| 项目 | 历史报告结果 |
|---|---|
| 冻结 CV、固定 sigma METAD | 最大 bias 差 `1.4569e-8 eV`，kernel 数相等 |
| 冻结 CV、adaptive sigma METAD | 最大 bias 差 `4.2938e-9 eV`，沉积宽度差 `<5.47e-14 rad` |
| 冻结 CV、EXPLORE | 最大 bias 差 `1.0990e-7 eV`，宽度/高度/kernel 数相等 |
| 500 ps alanine 独立轨迹 FES | 共同 72×72 周期网格，重叠区对齐 RMSE `0.05855 eV`，共同低自由能区 `0.03247 eV` |
| exact split restart | 当时测试保存的 OPES state 与 archive hash 一致；MD 文本存在约一 ULP 转换差异 |
| flooding | 停止/checkpoint 与实际 step 轴积分机械验证通过；不作为物理速率验证 |

固定 CV 数学一致性、跨 backend 一致性、跨引擎统计一致性是三类不同证据。保留各自容差，不把 PLUMED 输出精度下的 `1e-7` 差异拿来套 `1e-10` 后端单步门禁，也不能反过来放宽后端数值门禁。

### 14.3 本次开发文档整理的检查

2026-09-04，在 pyGAS `dev` 的上述代码基线上（本次仅修改文档/维护规范）：

- 本机 cu129 wrapper 执行 `python -m pytest /mnt/d/data/software/pygas/tests -q`：**64 passed，22 warnings，96.72 s**。warning 是 TorchScript 弃用提示，本次没有修改旧 `.pt` 行为。
- 第 12.1 节最小样例从真实 Python 文件执行并通过，执行源码与文档代码块逐字比对一致。
- 检查开发指南、README 和两份新手手册共 51 个本地文件链接；开发指南目录锚点、代码围栏和表格列数检查通过。
- `git diff --check` 通过；GPU-Sampling 指定分支的源码/dirty-state 核对见第 10 章。
- 本次没有重新执行 GPU-Sampling 集成测试、AOTI 编译、远端部署或 PLUMED 长轨迹；第 14.1/14.2 节相关结果仍是注明来源的历史记录。

<a id="limitations"></a>
## 15. 已知限制与后续改进

本次文档整理不实现下列改动；它们是后续可独立审查的工程项。

| 优先关注点 | 当前事实 / 建议验证 |
|---|---|
| C++ 与 Python 校验对齐 | 补全 manifest 解析、SHA-256、名称/schema 和 shape 校验；新增损坏/错配文件负例 |
| Bundle 发布可靠性 | 现为 staging 后逐文件 replace；如需崩溃/并发安全，使用带版本目录与单一发布指针的设计并测试失败恢复 |
| 私有 export API | AOTAutograd/FakeTensor/ShapeEnv 是版本敏感层；集中封装，升级 torch 前执行完整 route/gradient/restart 回归 |
| 遗留代码/文档 | 历史 YAML 生成器类名、旧 README 例子和旧分析类不代表现行 API；迁移时先加兼容性测试，不直接删除用户依赖 |
| API 表面 | `base/__init__.py` wildcard 导出较宽；可逐步明确稳定 API 和内部 API，避免一次性破坏旧脚本 |
| 科学 metadata | 占位单位/reducer、可空 source 哈希需要发布前完整性检查，不能依赖开发者记忆 |
| CV 覆盖 | 当前 pytest 不是所有 colvar 的导数/几何矩阵；逐类补数学极限、空边、FP32/64、script/export 测试 |
| 几何与 neighbor parity | 多镜像/partial-PBC/高倾斜/小 bin 数需目标 GPU 测试；types filter 后 edges 必须同步 |
| Monitor/FFS | 消费端已有多分支事件规则，旧文字未必覆盖当前分支；新增入口→边界→event/log/stop 的矩阵测试 |
| 历史/容量同步成本 | count 的 `.item()`、邻居溢出检查、contiguous 和日志都有可能影响端到端性能；先 profile 再优化 |
| 复现实验可移植性 | 某些历史报告引用临时验证脚本，未全部进入 tests；逐步把小 fixture 和脚本正式版本化 |

独立 OPES 目前不宣称支持 PLUMED MPI 多 walker、实验性 kernel neighbor list 或 `OPES_EXPANDED`。也不把 8 项既有 GPU 集成测试描述为完整 OPES C++ matrix。

常见排错顺序：格式/后缀 → 配对 manifest 与哈希 → Python/LibTorch/CUDA/ABI/GPU → N/D/dtype/device → 邻居/history/K 容量 → CV 顺序/单位/周期/reducer → 梯度/状态更新顺序 → 日志时序与分析输入。shape 或 state 错误不能通过放宽数值容差解决。

<a id="maintenance"></a>
## 16. Skills、文档维护与提交规范

9 个 portable skills 的责任分工：

| skill | 维护范围 |
|---|---|
| [pygas-workflow](../agents/skills/pygas-workflow/SKILL.md) | 总路由、闭环与跨模块约定 |
| [pygas-build-bias-model](../agents/skills/pygas-build-bias-model/SKILL.md) | MetaD/WTMetaD/墙势模板 |
| [pygas-build-cv-model](../agents/skills/pygas-build-cv-model/SKILL.md) | CVOnly 与 level/reducer |
| [pygas-build-monitor-model](../agents/skills/pygas-build-monitor-model/SKILL.md) | status/commitor 和停止边界 |
| [pygas-check-gpumd-contract](../agents/skills/pygas-check-gpumd-contract/SKILL.md) | 保存产物验证、GAScfg/run.in 对接 |
| [pygas-manage-workspace](../agents/skills/pygas-manage-workspace/SKILL.md) | 目录、任务来源、产物配对与状态 |
| [pygas-analyze-trajectory](../agents/skills/pygas-analyze-trajectory/SKILL.md) | 逐帧模型调用、extxyz/CSV/图 |
| [pygas-reweight-metad](../agents/skills/pygas-reweight-metad/SKILL.md) | WTMetaD hills/rbias/FES/收敛 |
| [pygas-opes](../agents/skills/pygas-opes/SKILL.md) | OPES 算法/状态、PLUMED 对照与 flooding |

每个 skill 的 `SKILL.md`、references、assets、scripts 和 `agents/openai.yaml` 都属于维护范围，但按实际受影响内容修改，不进行无语义字符串替换。`.agents/` 是被忽略的机器私有目录，不放 portable 项目规范；用户级 GPU skill 的同步是 Git 之外的独立动作。

本指南承担整体架构、接口和证据索引；[中文新手手册](pyGAS_User_Guide_CN.md) / [英文新手手册](pyGAS_User_Guide_EN.md) 承担用户工作流与科学说明。**每次修改代码都要核对并更新本指南的受影响章节，再交付或提交**；若确实不影响开发文档，在交付说明中记录核对结论。功能更新提交前还要同步两份新手手册的可用命令、产物、行为和限制；新增或调整 ABI、状态槽位、核心模块或测试口径不得只修改新手手册。

GPU-Sampling 相关更新还必须按第 10 章核对指定分支，更新分支/commit/日期及 dirty-state 说明。该维护约定同时记录在项目 `AGENTS.md` 和用户授权的项目记忆中。

提交前检查：

- 源码、模板、图生成与文档使用相同 API 名称和 shape；旧 v1/`.pt` 的兼容性有回归证据。
- 新失败路径有测试，不吞错、不静默 fallback，不把假设写成科学默认值。
- 测试报告标明环境、commit、容差、计时范围以及未验证项；未运行的 GPU 测试明确说明。
- 文档的仓库内链接可解析；普通 clone 能读到核心结论，不依赖 Git 忽略工作区。
- 保留用户现有改动；两个仓库分别审查/提交。当前工作约定在 pyGAS `dev` 与 GPUMD `GPU-Sampling-dev` 开发，未经明确授权不合并正式分支。

<a id="local-cu129"></a>
## 附录：本机 CUDA 12.9.1 工具链

以下是 2026-09-04 的**本机部署快照**，不属于其他开发者的必需绝对路径：

| 项目 | WSL 路径/值 |
|---|---|
| Python | `/home/tensor/gpu-sampling-py213-cu129/bin/python` |
| Torch / LibTorch | `2.13.0+cu129`；LibTorch 来自同一 wheel 的 `torch` 目录 |
| Toolkit | `/home/tensor/toolchains/cuda-12.9.1`；NVCC `12.9.86` |
| GPU-Sampling | `/home/tensor/GPUMD/build-py213-cu129/gpu-sampling` |
| 独立 loader | `/home/tensor/GPUMD/build-py213-cu129/gas-aoti-smoke` |
| 隔离命令 wrapper | `/home/tensor/toolchains/cu129.sh` |
| 已验证设备 | WSL Ubuntu 22.04、RTX 4090/sm_89 |

```bash
bash /home/tensor/toolchains/cu129.sh python /absolute/path/build_model.py
# 在包含 run.in 的模拟目录内：
bash /home/tensor/toolchains/cu129.sh /home/tensor/GPUMD/build-py213-cu129/gpu-sampling
```

wrapper 只选择当前子进程环境，不把旧构建脚本自动改为 dual，也不修改系统默认 CUDA。远端部署应重建匹配环境或提供经过验证的 runtime bundle；仅复制有本机动态库路径的可执行文件不是完整安装。完整本机安装、依赖锁和自检来源位于 `workspace/export-cu129-20260904/README.md`。
