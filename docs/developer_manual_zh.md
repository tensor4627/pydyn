# PyDyn 开发者手册

[算子编译、融合与适配开发指南](#算子编译融合与适配开发指南)

## 显式回调调度

`Simulation.attach(callback, interval)` 用 `CallbackObserver` 包装 `callback(sim)`。`pydyn.observers` 中的 `scheduled_interval` 与 `due_observers` 统一通用／准备路径和原生分段的调度判断。只有精确匹配的受支持调用实现具有可跳过的间隔；未知对象和覆盖后的调用保留逐步语义。知道调度不表示信任回调内容，每次调用后仍检查结构并在常驻路径发布状态。结构签名包含注册、间隔、被包装 callable 身份和调用实现；任意可变闭包内容属于运行数据。保持累计步数、注册顺序、不自动触发第 0 步、先提交后观察及失败锁定。前端调度不修改数值内核。公开使用方法见 [前端参考](python_frontend_zh.md) 及 notebook。


## 准备后的动力学执行

最多 128 个节点/请求的准备序列现生成固定的 Python 调用顺序，源码只使用内部数字绑定名，不拼接用户提供的文本。有请求的节点保留嵌套上下文管理器有效期，无请求节点不创建 `ExitStack`。钩子可信类型判断移至准备阶段，不透明回调返回后仍检查结构；超长序列保留解释执行。法向 NPT 融合片段提前准备轴索引、维度和时间参数，启动前对当前数组和返回的力统一检查一次；不缓存设备数组指针、几何有效性或力有效性。`tools/_prepared_runtime_reference.py` 与 `_prepared_fusion_reference.py` 冻结原解释器和融合片段供配对测速。Python 调用计数与吞吐测速分别运行；生成的调用顺序仍由 Python 执行，并非原生 MD 循环。

可选 `_native_npt` 扩展只持有静态法向轴、原子数、时间系数及 Python 分配器/类型引用。每次调用重新取得并检查当前连续 FP64 CuPy 数组和设备，再分配独立输出；不保存跨调用的设备指针或系数。每段仿射演化只启动一次 CUDA 内核，在块共享内存中按原顺序计算系数，再更新独立输出，禁用 FMA 收缩。位置和晶胞仍在原有的两个几何通知边界分别发布；力请求保留原作用域，不支持的返回布局使用同一力结果回退到 CuPy。内核遵循当前 CuPy 流，预热使用独立临时状态，内核错误交给已有失败轨迹处理，执行器不进入 checkpoint。只有标准序列、配置及提供者通过检查后才选中；auto 模式的此片段不包含物理力内核。测试工具 `tools._native_execution_reference.native_path(False)` 可禁用原生选择；`python -m tools.benchmark_native_execution` 使用输入速度，分别测量 generic/CuPy/仅原生仿射/native 并记录实际原生启动次数。应以独立进程交替重复，`--profile` 和 `--diagnostic` 与无探针完整步计时分开。

原生链执行器在准备阶段绑定四阶子步时间。控压链在当前流的一个 CUDA 内核内完成全部递推；原子温控链由 C++ 调度子步，每个子步从当前动量重新计算动能项并调用原有 CuPy 求和。动能 `pow(p, 2.0)` 单独编译，保留与 CuPy 默认一致的 FMA 选项；链递推禁用 FMA。临时存储由每次调用独立持有，所有当前数组在写入前检查。原有验证、动态温度/自由度、链末端哑元及原位更新语义不变。覆盖链辅助方法时回退，并作为不透明回调边界；修改这些方法或四阶权重后须重新准备。预热只使用临时状态。测试工具 `tools._native_chains_reference.chain_path(False)` 在准备阶段禁用链特化，提供仅原生仿射对照；链调用计数确认实际执行，不能仅依据二进制存在。本轮仍非完整 C++ 模拟循环，Python 分派减少本身不证明吞吐提升。

准备后的原生温控链可将动量缩放与下一子步动能项生成合并：先舍入并发布每个更新后的 FP64 动量，再计算 `pow(p, 2.0)/m`，每个子步仍执行一次原有 CuPy 求和，每次调用独立持有临时存储。最后一个子步只缩放，不跨子步解析递推动能。控压驱动力内核可先逐元素相加物理和动能 virial，再提取分量，避免总张量临时数组。内置分量提取延后至回退时执行；自定义分量回调保留原有顺序。不支持的存储继续使用普通表达式。

`Simulation.prepare()` 通过 `pydyn.dynamics._execution` 构建实例独有的计划；`compile_force_plan` 仍只扩展属性请求，不证明缓存有效。计划节点绑定算子调用、原请求作用域和几何通知。公开 run 入口、独立 step 入口及不透明回调边界检查结构签名；不支持的 ensemble 覆盖仍调用原 step。标量温压目标和数组内容保持动态输入，不将固定指针或编译计划写入 checkpoint。

内置法向 MTTK NPT 的首个相邻动量/位置片段可由 `pydyn.dynamics._npt_fusion` 执行。一个系数内核加一个流演化内核，保留半步/整步系数、单位转换、有序 MTK 修正和禁用 FMA 收缩的 FP64 运算。输出独立持有存储。力布局不支持时，使用已取得的力结果调用 `MomentumOp._apply_forces`，避免重复求值；其他提供者和未知钩子保持边界。预热只使用临时状态。动态邻居准备、提供者快照、链演化及偏置提交仍独立执行。

以原容差验证准备/通用轨迹和沉积历史跨模式续算。性能对照使用相同初态的通用执行、仅准备分派、准备加融合三条路径，仅在测试工具中禁用融合。准备成本与无探针完整步分开统计，不从局部内核收益或波动内的中位数变化推断吞吐改善。首轮实现保持显式开启的实验功能。


## HotPP 真实联合验证

`tests/gpu_checks/hotpp_consistency.py` 必须独立运行，因为 pytest 的公共 fixture
会模拟 Torch。脚本以同一权重比较普通 MiaoForceModel、PreparedInference 和
独立 ASE `(i,j,S)` 邻居表＋eager FP64 模型；可选 TorchScript 输入须逐张量匹配
eager 权重。检查缓存复用、原位坐标更新、`publish_fresh_cache`、完整 virial，
并逐步对照 NVE/NVT/NPT 的位置、速度、盒子及温控/压控状态，NPT 盒子必须实际变化。
记录模型、结构和代码哈希，机器相关结果不入库。分段小体系短跑不替代性能测速
或长时间系综分布验证。

## Prepared 与 resident 执行约定

device 准备按 `op_list` 收集并按身份去重 evaluator。可选的系综字段仅补充兼容性检查与不透明边界失效，不决定 resident 力路由。hybrid 力请求继续使用各算子自己的 evaluator。resident 降低和绑定要求恰好一个算子 evaluator；缺失或多个路由时，在分配之前返回明确的回退原因，hybrid 报告也保留 resident 的拒绝原因。prepared 签名同时冻结可选的兼容路由。

`pydyn.dynamics._execution` 将算子结构和路由冻结在实例专属计划中。公共 run、直接 step 入口及不透明回调之后重新验证结构；数值数组与热力学目标保持实时读取。生成调用序列仅绑定内部数值名称，保留力请求作用域、算子顺序、几何通知和异常退出。原生 pointwise 降低只接受不可变的受支持程序，不编译任意用户源码。未知算子形成显式 Python 边界，在确认游标继续前完整失效并验证 provider；部分步骤失败后锁定轨迹。

可选 resident 后端拥有设备状态缓冲区，在独立数据上预热，并捕获受支持的内置 graph 节点。普通力提供者的资格检查使用核心接口。共享 NEP 候选近邻适配器要求三维全周期和版本化 ABI。已注册的集成可为受支持的情况提供驻留绑定，其他提供者走受检 Python 路径。报告区分实际执行的原生区域、hybrid 边界和 fallback。恢复物理状态后重新准备计划。分别验证普通与原生完整步、续算和提供者缓存。

`_native_npt` 需设置 `PYDYN_BUILD_NATIVE_NPT=1` 和对应 GPU 的 `CUDA_ARCHES` 构建。设置 `PYDYN_WITH_TORCH=ON`，可在 wheel 或源码安装中同时构建 `_native_npt` 和 `_native_device`。用 `--no-build-isolation` 复用当前 CUDA PyTorch 工具链。源码变更或切换构建选项后使用新的构建目录。二进制与测速结果不纳入版本库。默认安装独立于采样包。

## NEP 批处理与独立轨迹组

`NEPBatch` 拼接相互隔离的轨迹坐标与完整有向邻居 CSR，在每个力求值边界调用一次
原生 E/F/virial 计算。每行使用所属副本的固定晶胞。各副本的独立邻居服务检查几何和
重建边界，副本势函数发布具有独立存储、按精确几何标记的力数据。批量 ABI v1 使用
内置邻居实现的整数周期镜像。经覆写的邻居方法和旧 NEP 库走带检查的笛卡尔位移
CSR 路径。

`ParallelSimulation` 检查状态绑定、力路由、时钟、设备、算子布局及副本间的存储
隔离。轨迹组复用普通模拟的步前逻辑、算子请求作用域、几何钩子和步完成流程。各
副本的算子同步推进，该副本完成提交后运行其观察者。部分执行失败会使缓存失效并
锁定轨迹组。恢复时创建新模拟，并在新批次第一次力求值前重新绑定。

## 原生 NEP 后端约定

`pydyn/forces/native/nep_bridge.cu` 持有 GPUMD NEP 对象和 GPU 缓冲区，
内部搜索路径在 GPU 上把 AoS 坐标转换并周期性包裹为 SoA。CuPy 输出视图保留 engine 所有者，
在模型对象销毁或原子数变化后，旧视图仍保持有效；同一 engine 的下次求值会覆盖力。
原生 virial 顺序 `xx yy zz xy xz yz yx zx zy` 转为完整笛卡尔张量。
普通调用以 N、坐标、盒子、元素和 PBC 的精确快照缓存完整 E/F/virial，
不依赖 context；动量和偏置历史变化不使物理势失效，几何/元素原位编辑须失效。
固定盒子的 fresh 调用复用元数据。
`invalidate_results()` 同时清除结果与静态绑定，保留 GPU 分配。
独立校验的元数据快照在结果失效后保留：仅元素变化时下载编号并向量化映射。
新库提供 `pydyn_nep_configure_cell`，NPT 只传小型盒子/PBC，不再上传元素类型。
旧库兼容路径复用主机类型映射，但变盒时仍上传类型；须重新构建库才能启用新入口。
更换 engine 时清空元数据。fresh 始终重算并清除旧快照；仅显式设置
`publish_fresh_cache=True` 才发布新快照和完整结果，默认 False。
`evaluation_count`、`type_mapping_count`、`configuration_count` 分别统计实际求值、
类型映射和原生元数据更新次数。拒绝非默认 CUDA stream。

新库还提供 `pydyn_nep_configure_device_cell`：盒子参数是 GPU 指针，PBC 和可选类型
仍是主机指针。engine 持有 GPU `Box`/`ExpandedBox`，内核直接读取；构建补丁
`tools/nep_device_patch.py` 检查源码锚点，不支持的布局明确拒绝。求逆和扩展在 GPU
完成，保留原生 FP64/FP32 精度划分，但不承诺与 CPU 运算逐位一致。配置时只下载
有效性、大小盒选择、三个网格维数，共五个整数；主机分配/调度及原生邻居重建检查
仍会同步。GPU 和主机路径在变盒时均强制重建邻居。配置失败后清除元数据快照，
因为 GPU 缓冲区可能已被修改；恢复旧盒子也必须重新配置。

构建脚本 `tools/build_nep_backend.py` 只修改构建目录中的 GPUMD 源码副本：
把主机端 `exit(1)` 转为异常、保证析构不抛异常、禁用隐式 `run.in`/DFT-D3。
另禁用 `neighbor.out` 诊断及计数下载；GPU 盒子补丁修改几何读取和邻居失效，
不改 NEP 描述符/力公式。记录源码、补丁、设备盒子头文件和库的哈希，不修改外部 checkout。
当前适配基于 GPUMD `256ae010`；内部搜索路径仍受原生邻居容量和密度限制。
模型、构建快照、二进制和机器相关验证证据不入库；分发后端须保留 GPL-3.0-or-later 声明。

旧库的 `neighbor.out` 诊断输出由 Git 忽略；整个 `benchmarks/` 同样忽略。
验证脚本默认写入 `benchmarks/fast/nep_native`。实际求值前及任何失败调用都会清空结果，
保证失败时不暴露旧结果。PyDyn 近邻路径检查坐标／盒子有限性，原生内部路径只
校验盒子；两者均不扫描全部输出有限性，调用方须按需检查输出。

### 外部近邻和共享服务约定

新库导出 `pydyn_nep_configure_types` 和 `pydyn_nep_compute_external`。
后者接收设备 AoS 坐标、int32 邻居编号、int64 CSR 行起点、FP64 笛卡尔周期像位移
及安全行容量上界。打包内核按元素相关的径向／角向 cutoff 筛选并生成原生 SoA 平面。
构建补丁跳过 `find_neighbor_list_small_box`，改用动态 stride；各类盒子均复用
现有显式位移描述符、力和 ZBL 内核，不执行其内部搜索，也不受固定 2000 stride
限制。容量增长不截断，int32 平面索引溢出明确拒绝。累加顺序可与原生不同。
Python 候选 cutoff 略向外扩以覆盖 FP32 边界误差，物理 cutoff 由原生筛选保持。
必须保留不同周期像，包括自身周期像，不能仅按原子对去重。

可选 ABI `pydyn_nep_compute_candidates` 用 int64 周期像三元组和设备 FP64 行优先
盒子代替笛卡尔偏移。只有精确内置 Verlet／共享视图在库支持时使用；旧库与未知
提供者保留筛选偏移路径。候选 CSR 行起点和整数像仅在重建时更新；打包内核以
相同的非 FMA FP64 运算生成当前偏移，再执行原生 FP32 元素相关径向／角向 cutoff。
必须筛选整个候选图，包括 skin 和其他组件更大的 cutoff，候选最大行数仍是容量上界。

`SharedNeighborList.bind` 在绑定前收集全部 `NeighborRequest`，不接受不支持外部
近邻或已经执行的组件。每轨迹的主 Verlet 表按最大 cutoff 加 skin 建立；精确几何
快照控制刷新，小 cutoff 复用主表几何内核的距离平方，每种筛选掩码只压缩一次，
再共同索引各边数组。候选边仅在重建时排序，相同需求
复用数组和 CSR。数组按只读借用约定使用，近邻安全检查独立于力缓存。
各消费者直接检查自身多周期像、MIC 和容量契约，或委托具有相同声明的内置视图。
`NeighborRequest(image_mode="minimum", max_neighbors=...)` 声明全 PBC、FP64、
唯一最小像和容量要求，晶胞高度须严格大于两倍 cutoff。`find_minimum_pairs` 复用
主服务已校验的当前晶胞，以一个 GPU 扫描检查周期像、重复边及容量并生成有序 int64 边。
仅相同需求、相同构型共享检查结果；晶胞变化后即使不重建拓扑也须重新校验。
host box 传输仍存在。未知提供者保留完整检查，不能通过同名方法或信任标志跳过。
物理力合成规则不变。

筛选几何按需生成：仅 NEP 查询候选表时不生成笛卡尔偏移、筛选掩码或筛选 CSR；
其他消费者仍从同一个已校验图获取精确 cutoff 视图。
内置 NEP 共享路径一次查询直接获取 CSR；自定义外部提供者仍检查类型和索引范围。
CSR 行起点从有序中心编号在 GPU 直接查找，容量取建表时已经统计的候选最大行数，
是安全上界而非本步实际最大值，因此不再逐步下载容量标量。空行和 Verlet 复用时
邻居跨 cutoff 也必须满足上界。消费者边界仍做精确几何匹配，检测未通知的原位修改。

纯几何快照把 FP64 坐标、整数元素及盒子的精确比较合并为一次扫描／归约，
保留参数、PBC 和类型检查；不支持的布局退回通用比较，不使用近似相等或假定修改已通知。
邻居安全检查独立地合并有限性、元素、不变盒子位移和盒子变化标志，仅同步一次状态。
变盒策略默认 `cell_policy="lammps"`：参考和当前盒子的周期方向高度都严格大于
两倍候选半径且全 PBC 时，用盒子角点位移扣减 skin。轴对齐盒子的原点固定为零，
只需高角点位移；一般盒子取八角点位移中的最大两项之和。剩余 skin 不得为负，
在带浮点保护余量的半 skin 阈值处或超过阈值即重建。采用的是 LAMMPS
`Neighbor::check_distance` 描述的规则，保留 PyDyn 的保守浮点余量和调度外安全检查。
保存建表时每个原子的整数绕行数，以融合 GPU 扫描扣除该固定绕行数对应的周期像
偏移变化，再检查位移。不可逐步重新包裹来比较，否则会隐藏整盒跳跃。
无 PBC 时只检查笛卡尔原子位移；小盒子多周期像及混合 PBC 变盒时仍用仿射安全界，
不能把单盒角点界直接用于任意周期像倍数或无界的非周期分数坐标。
`cell_policy="deformation"` 显式选择旧仿射策略，`"rebuild"` 在任意变盒时重建，
共享服务将策略传给主表。各策略使用相同搜索、周期像排序、精确快照和 NEP 候选 ABI。
外部 NEP 入口不需要主机盒子；PyDyn Verlet
仅在盒子改变时下载以校验和计算形变界；主机 PBC 直接读取，设备 PBC 仍须下载。
不能宣称整条路径没有 CPU 传输或同步。共享搜索不代表完整 MD 加速，
还须计入筛选、快照、CSR／SoA 转换和显式周期像内核成本。
`tests/test_shared_neighbors.py` 对照独立 ASE 周期像近邻；
`tests/test_nep_external.py` 覆盖盒子／周期像、ZBL、逐元素 cutoff、空表和元素变化
的原生 E/F/virial 一致性。这不等于独立 NEP 公式验证或长时间系综验证。

`tests/test_nep_contract.py` 不执行 GPU 计算。可选 GPU 测试需要
`PYDYN_NEP_LIBRARY` 与 Ga/N 模型的 `PYDYN_NEP_MODEL`。
`tools/validate_nep_backend.py` 使用 GaN 检查静态数值、九分量应变导数、
未包裹坐标和 100 步轨迹，再测完整 NVE；该脚本会启动 GPU 工作，应明确选择执行。
原生对照证明接口一致性，不等价于独立 NEP 实现验证；旧驱动器的测速结论不能直接
套用到更新后的上游驱动器。

### NPT + sampling 优化进度

本节记录早期内置采样集成的实现与短测。当前执行和验证入口见
[独立 pyGAS 集成](#独立-pygas-集成)。

以下基线针对 `6d1a464`，具体实现状态另列。用户提供的 RTX 5090
完整 NPT + sampling 步计时为：PyDyn Shared 13.195 ms，原生
GPUMD/GPU-Sampling 约 6.147 ms；尚未独立复现。NEP、邻居列表和
cache/snapshot 的分项分别为 4.227、2.036、0.684 ms，需先确认是否嵌套，
才能归因或相加。原生完整步计时也没有采用相同的探针设置。

1. **配对诊断工具已实现。** `python -m tools.benchmark_sampling_pairs` 为新旧路径分别创建独立轨迹，保持相同输入并交替运行顺序。无分项探针的完整步测速与带同步的诊断分开运行。诊断记录包含/扣除子调用的墙钟耗时，以及 `pydyn_nep_compute_candidates` 和旧过滤 CSR 的实际调用数；候选路径未启用时直接失败。报告记录动态库/模型/源码身份、组间波动、诊断 p95 和探针开销。这些数据不是独立 CUDA 内核耗时。显存采样区分包含其他进程的设备用量、CuPy 池和 Torch 分配峰值，不能据此声称精确的单进程总峰值。原生产任务的历史差距仍需使用其实际输入复现。
2. **候选图直接生成 sampling pairs 已实现。** `NeighborView.find_minimum_pairs` 更新共享候选图后直接按采样 cutoff 筛选，FP64 位移和距离平方运算顺序与普通过滤路径一致，禁用 FMA 收缩。融合扫描生成选择结果并检查最小周期像，稳定压缩保留重建时的排序并生成 int64 pairs，发布前完成重复边和容量检查（按行路径见第 16 项）。容量按有效采样邻居计数，不按更大的主候选图计数；不同周期像不通过去重静默丢弃。仅通过检查的结果进入精确几何/request 缓存。其他消费者的普通视图与笛卡尔偏移仍按需生成。即使无需重建，几何变化后也须重新筛选距离；公开接口及采样 ABI 不变。
3. **采样生命周期比较已融合。** 当前 CUDA 设备上的连续 FP64 数组通过一次 GPU 扫描/归约比较偏置自身持有的坐标和晶胞快照，仅回读一个检查状态。每次调用仍精确比较数值并检测原位修改；不支持的存储布局保留分别调用 `array_equal` 的回退。NaN 仍不相等，检查遵循当前 CuPy 流。快照的独立所有权与创建时机不变。`--comparison geometry` 对照冻结的 `512adb8` 分别检查实现，两条轨迹都使用候选 pairs；诊断单独记录检查与快照复制耗时。跨提供者快照复用仍待开发：必须定义内部有效期，保留晶胞/元素/PBC 和参数失效、未知提供者检查、回滚及续算安全性。不能只凭步号复用，NPT 子步会在同一步内改变几何。
4. **对角 NPT 仿射演化已融合。** 内置的仅含法向分量配置（各向同性、各向异性或选定法向轴）对位置、动量和晶胞行向量采用 FP64 逐分量指数演化。私有分派依据配置保证对角结构，不通过近似比较设备数值猜测；含剪切分量、自定义配置和不支持的 dtype 保留 `solve_linear_evolution` 的对称特征值分解。融合内核保留零速率 `exprel` 极限、负子步、MTK 修正、当前 CuPy 流和输出独立所有权，不改算子分裂、链递推、力求值规划或 checkpoint 状态。`tests/test_npt_linear_flow.py` 对照标量解析解、谱分解参考、定向轨迹和回退；真实 NEP 采样测试在既有容差下对照沉积历史轨迹及续算。后续第 5–16 项已优化候选排序、输出校验、NPT 系数准备、精确比较、原子动能准备、晶胞动量驱动力运算、邻居分箱前处理、搜索命中缓存、输出流交接、静态外功梯度后处理、箱内稳定排序和 sampling 按行压缩。快照创建及跨提供者生命周期共享仍是独立待研究项；进一步修改仍须独立的无探针完整步对照。

5. **候选图重建排序已按中心原子分行。** 两遍计数/填充搜索本身已输出连续的中心行。最大行长不超过 1024 时，通过块内双调排序按 `(j,Sx,Sy,Sz)` 排列新生成的各行，周期像采用有符号 int64 比较，保留重复键和不同周期像；生成的 CSR 行边界沿用至下次重建。更长的行保留全局字典序排序。此私有原位操作只接受独立持有的搜索输出，不能处理借用视图；不改变搜索几何、保护余量、skin、容量、重建调度或精确快照失效规则。`tools/_neighbor_sort_reference.py` 保留旧全局排序，供独立配对轨迹使用；`tests/test_candidate_sort.py` 覆盖空行、块容量边界、大整数周期像、重复边保留和回退。

6. **采样输出处理减少重复主机传输。** 同设备上的普通 CUDA 张量，若均为连续 FP64 且合计不超过 131072 个元素，则合并到最多 1 MiB 的临时存储后统一归约有限值状态；更大或异构输出保留分别归约、堆叠标量状态后一次回读的路径。合并检查失败时重新检查原张量，定位首个无效字段。必需输出的形状、dtype 和设备检查保留，CPU、混合设备和张量子类继续串行验证，并按字典顺序报告首个失败字段。不缓存检查结论：候选求值和提交时均重新检查可变输出。适配器只在同设备、同 CUDA 流上复用固定 virial 排列索引，转换后的 virial 仍独立持有重排存储。历史、克隆、事务顺序和 checkpoint 内容不变。`tools/_sampling_outputs_reference.py` 保留串行检查及每次创建索引的实现，供回归和完整步配对测试使用。

7. **仅含法向压控的 NPT 演化直接准备轴系数。** 内置配置和连续 FP64 操作数在小内核中由晶胞动量及质量计算三个指数/exprel 系数对，再用第二个内核更新晶胞、位置或动量，避免构造速率矩阵、速度数组及单位换算后的力数组。动量更新保留法向速率的有序求和和 `active_count * N` 的 MTK 分母，修正仍施加于非活跃轴；源项除质量/换算单位先于乘时间步及 exprel。系数每次重新计算，不跨状态变化复用。含剪切、自定义配置、覆写速率构造方法和不支持的布局保留矩阵/谱分解路径。`tools/_npt_coefficients_reference.py` 在配对轨迹和测速中恢复原矩阵准备流程。

8. **精确几何比较直接归约到状态标量。** 力缓存和 sampling 的已检查连续 FP64 快照使用并行块比较及每次独立的状态标量，避免完整布尔掩码和额外归约。浮点数仍按数值精确相等比较：NaN 不匹配、正负零匹配；同 dtype 整数 species 保留全部位。PBC、参数、扩展、dtype、形状和设备检查仍在原有边界执行，不支持的存储保留通用比较，每次在当前 CUDA 流初始化独立状态。`tools/_geometry_reduction_reference.py` 保留原掩码归约用于配对验证。

9. **原子温控器合并动能逐元素准备。** 内置 NHC 在支持的连续 FP64 数组上用一个逐元素内核计算 `pow(p, 2.0)/m`，保留原 CuPy 求和，将求和后的能量单位换算移入随后执行的链式内核。每个四阶子步仍根据当前动量重新计算动能，不跨子步沿用旧值。链权重、递推、虚拟端点、动量缩放、验证和 checkpoint 不变。自定义算子、实例方法覆写和不支持的存储继续使用原准备路径，`tools/_thermostat_kinetic_reference.py` 保留该实现供配对验证。

10. **晶胞动量驱动力运算已融合。** 经检查的内置路径保留原总/动能 virial、静态外功梯度和动态晶胞体积计算。一个小内核提取法向或对称剪切分量，减去外功梯度（或体积乘动态目标），按原顺序加入活跃法向 MTK 修正和轴耦合，关闭 FMA 后更新晶胞动量。不会把静态非静水外功替换成瞬时目标压力。未知配置、分量/耦合方法覆写及不支持的数组保留原分量运算。输入只读借用，仅更新原晶胞动量；`tools/_npt_drive_reference.py` 保留未融合运算，用于精确分量测试和完整轨迹测速。

11. **cell-bin 前处理融合 winding 和分箱运算。** 保留原 FP64 分数坐标和笛卡尔包裹矩阵乘法，检查内核合并有限值/范围校验与整数 winding 生成；另一内核按原顺序完成减原点、缩放、floor、clip 和 int64 cell ID 构造，并关闭 FMA。分箱内核同时将内部生成且已 clip 的 ID 计入长度受限的 int64 直方图，省去通用 bincount 的范围回读；任意外部 ID 仍需通用校验。非法分数坐标仍在发布候选图前报错，状态标量每次独立且遵循当前流。全周期边界恒为零/一，省去无用的极值归约和回读；混合及非周期晶胞仍使用实际极值。不支持的存储和 bin 范围保留原数组运算，搜索距离运算、周期像枚举、排序、cutoff、skin 和重建判据不变；第 12 项另述 count 阶段缓存及按需 fill。`tools/_cell_prepare_reference.py` 保留原前处理，用于精确候选图及轨迹对照。

12. **搜索计数时缓存有界的行前缀。** 对 128–65,536 个原子，count 内核在不超过 64 MiB、当前流独占的临时数组中保留每原子前 64 条邻居/周期像记录，同时继续统计全部边。容量内的行按原扫描顺序直接写入 CSR；溢出行执行原来的精确 fill 搜索。显式周期像、FP64 cutoff 运算、带符号 int64 winding 还原、排序和重建判据不变。小体系及临时空间超预算的体系保留两遍搜索。`tools/_cell_capture_reference.py` 冻结原两遍建表，用于候选图和轨迹对照。这是以临时显存换取减少重复距离计算，不是增加邻居数上限。

13. **采样输出统一进行流交接。** 保留原 Torch virial 重排；对当前共同 CUDA 设备上的精确类型、连续 FP64 张量，若生产流与消费流不同，在全部输出就绪后统一记录并等待一个事件。同一流无需事件。每个输出仍通过独立 DLPack capsule 持有 Torch 存储，保留 bias/force 借用别名以及重排后 virial 的独立所有权。张量子类、其他布局/dtype/设备及共轭或负视图保留逐张量通用转换。模型、有限值和 commit 校验不变，不引入主机就绪令牌或无管理指针。`tools/_output_handoff_reference.py` 保留原逐项流协商，用于测试和测速对照。

14. **静态外功梯度后处理已融合。** 经检查的连续 FP64 路径保留 CuPy 原来的带选主元 LU 分解，再用一个当前流内核完成行列式符号/log/exp 后处理和两次 3×3 矩阵乘法。保留奇异状态、张量外功模型、压力/sigma 原位修改和独立输出所有权；目标压力为零时也不跳过计算。未知 LU 签名或结果布局、显式线性代数错误检查、自定义外功对象及不支持的存储沿用原表达式。`tools/_work_gradient_reference.py` 冻结原表达式，用于矩阵、非静水/剪切轨迹及沉积历史续算对照。性能验收依据完整步配对计时，不以矩阵微基准替代。

15. **箱内原子采用稳定局部排序。** 对内部共同生成的 IDs、计数和偏移，先将原子编号分散写入各箱，再在当前流中用 bitonic 排序恢复每箱原子编号升序。结果与原稳定全局 `argsort` 顺序相同，候选扫描顺序和有界捕获前缀不变。临时数组和输出均由本次调用独立持有；单箱超过 1024 项或索引范围不支持时保留全局排序，空表返回独立 int32 空数组。`tools/_cell_bin_reference.py` 保留原建图实现，用于精确候选图和独立轨迹对照。该私有生产者路径不接受任意外部 CSR。

16. **最小周期像 pairs 按候选 CSR 行压缩。** 经检查的路径按候选顺序扫描每行，将选择结果压成位图并计算有效边数，同时检查显式周期像与 MIC 的一致性、跨 warp 分块重复边及有效行容量。仅对行计数求前缀和；错误字位于扫描范围之外，总边数和错误状态一次回读，检查通过后才分配并发布 pairs。第二个内核按原顺序写出 int64 pairs，不再生成全局有效边索引数组。FP64 距离运算、精确几何快照和按 request 缓存不变。缺少规范 CSR 行边界或存储不支持时保留候选掩码压缩；未知提供者仍独立检查。`tools/_pair_compaction_reference.py` 冻结原方法，用于测试和测速。

性能验收仍逐项进行：稳定的局部分项收益与无探针完整步结果分开报告。完整步中位数下降若小于组间波动，不能认定吞吐量已改善。单独的状态回读或标量分派微基准不足以支持改变快照所有权或删除精确比较；跨提供者快照有效期复用仍是独立研究项。

验收应包括现有容差下与原生 NEP 的能量/力/完整位力一致性、独立 ASE
`(i,j,S)` 邻居对照、cutoff 穿越、空列表与容量失败、晶胞/周期像模式及支持的
回退路径、原地修改、真实 CV/偏置 NPT、沉积高斯和断点续算。
性能验收以无分项探针的稳态完整步为准，固定输入、NEP/CV 产物、设备、
cutoff/skin、系综、步长和输出频率；记录预热与 GPU 后台负载，至少五组配对
重复，报告中位数/p95、力求值次数、重建次数、候选/有效边数、同步及显存占用。
诊断使用扣除子调用的分项计时或 CUDA 时间线，单独说明探针开销；不能用单个
内核或纯 NEP 的提升代替完整步收益。机器相关原始报告与产物哈希保存在已忽略
的输出目录，不写入维护文档。

[English](developer_manual.md) | 中文

本手册介绍 PyDyn 的架构与扩展约定。
适用于添加力模型、系综、状态扩展、最小化器、观察器或示例的贡献者。

## 设计原则

### 温压控链融合

原子/正则自旋 NHC 与 MTTK 晶胞热浴把每个子步的串行链递推合并为一个 FP64 CUDA
内核。三个四阶权重、子循环数、正反向 kick、末端虚拟变量和算子顺序均不变。
原子/自旋动能归约与动量缩放仍逐子步执行；压控链在内核中对活跃分量求和，
缩放后重新计算动能。不开启 fast-math/FMA 收缩，遵循当前 CuPy 流，链状态留在 GPU，
checkpoint 格式不变。非连续或非 FP64 链数组仍走原 CuPy 递推；校验、自由度与
动量缩放语义仍由算子负责。`tests/test_chain_fusion.py` 覆盖不同链长/子循环、
负时间步、非默认流和等向/定向/剪切 NPT 对照；数值一致不等于系综统计收敛。

- 运行时数组数据存放在 CuPy 中。仅在 ASE I/O 等边界 API 处转换为 NumPy。
- 使用 [`pydyn/forces/properties.py`](../pydyn/forces/properties.py) 中的规范力属性名称。
- 在输入/输出边界明确标示单位，并在算子和力模型内部使用 PyDyn 内部单位。
- 优先使用精简协议，避免全局类型耦合。公共结构协议位于
  [`pydyn/protocols.py`](../pydyn/protocols.py)。
- 状态扩展必须通过描述符注册，并应携带足够的元数据，以拒绝不兼容的复用。
- 示例是 API 接口的一部分。当功能引入新工作流时，应添加或更新示例。

## 包结构

| 领域 | 文件 | 职责 |
| --- | --- | --- |
| 状态与扩展 | [`pydyn/state.py`](../pydyn/state.py) | 原子数组、ASE 转换、扩展注册表 |
| 模拟上下文与调度 | [`pydyn/context.py`](../pydyn/context.py), [`pydyn/schedules.py`](../pydyn/schedules.py) | 热力学目标、压力转换、调度值 |
| 动力学驱动器 | [`pydyn/dynamics/driver.py`](../pydyn/dynamics/driver.py) | 初始化、步进、观察器生命周期 |
| 系综与算子 | [`pydyn/dynamics/ensembles`](../pydyn/dynamics/ensembles) | 算子分裂动力学 |
| 动力学初始化器 | [`pydyn/dynamics/initializer.py`](../pydyn/dynamics/initializer.py) | 速度和正则自旋动量初始化 |
| Monte Carlo | [`pydyn/mc`](../pydyn/mc) | move、sampler、独立驱动器和嵌入式 updater |
| 力模型与路由 | [`pydyn/forces`](../pydyn/forces) | 力属性提供器与求值器 |
| 最小化 | [`pydyn/minimize`](../pydyn/minimize) | 自由度适配器、FIRE、优化驱动器 |
| 邻居表 | [`pydyn/neighbors`](../pydyn/neighbors) | CUDA 和小晶胞邻居表 |
| 观察器 | [`pydyn/observers.py`](../pydyn/observers.py) | 日志记录、验证、轨迹、检查点 |
| 插件 | [`pydyn/plugins.py`](../pydyn/plugins.py) | 可选的运行时注册辅助工具 |
| 示例 | [`examples`](../examples/README.md) | 可执行的工作流文档 |
| 测试 | [`tests`](../tests) | 回归测试与协议矩阵 |

## 算法子系统边界

`pydyn.dynamics`、`pydyn.mc` 和 `pydyn.minimize` 各自拥有算法与驱动器。
动力学包包括原子 MD、自旋 LLG 和 TSPIN；其公共类采用惰性导出。
导入动力学包、基础算子或插件时，不应加载 CuPy、Torch 或具体 GPU 积分器。

三种驱动器共享 State 及扩展、上下文、力求值、观察器和结构协议。
`Simulation` 按 `dt` 推进物理时间，`MonteCarlo` 按 sweep/attempt 采样且没有
物理时间字段，`Minimization` 按广义力收敛条件或最大迭代数停止。
嵌入式 MC 通过 updater 协议组合，不要求统一驱动器继承体系。

`MTTKBarostatExtension.static_external_work()` 保留对动力学外功数据类型的
函数内导入；状态扩展仍位于 `state.py`，因此这里保留了跨子系统的类型依赖。

## 模拟生命周期

`Simulation.initialize()` 按以下顺序执行：

1. 如果系综提供 `validate_context`，则验证系综的模拟上下文。
2. 将调度解析为 `ResolvedSimulationContext`。
3. 运行初始化器。
4. 让每个算子扩展状态。
5. 验证必需的状态扩展。
6. 验证必需的力属性。
7. 应用约束。
8. 初始化可选 updater。
9. 初始化观察器。

`Simulation.step()` 会针对当前时钟再次解析模拟上下文，调用
`ensemble.step(state, conditions, dt)`，推进时间与步数计数，运行可选 updater，然后通知观察器。

这意味着调度的目标应力会在每一步求值，而状态扩展在每个 `Simulation` 实例中只初始化一次。

## 力属性协议

力提供器可以是 `ForceModel` 的子类，也可以是任何满足 `ForceProviderLike` 的对象。

规则：

- 当能力验证应采用严格模式时，声明 `implemented_properties`。
- 在 `compute(state, context, properties)` 中，使用相同的规范键将每个明确请求的结果写入
  `self.results`。
- 使用 `begin_compute()` 前完整声明 `cache_state_fields`、`cache_context_fields`
  和 `cache_parameter_key()`。任一字段声明为 `None` 表示未知，默认不复用结果；
  空集合才表示无此类依赖。旧的 `cache_inputs_same` 钩子已由这些声明替代。
- 不要返回诸如 `"energy"` 的临时属性名称；应使用 `POTENTIAL_ENERGY` 或
  `MAGNETIC_ENERGY`。

最小力模型：

```python
import cupy as cp
from pydyn import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class HarmonicForce(ForceModel):
    implemented_properties = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    cache_state_fields = frozenset(("r",))
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return (self.k,)

    def __init__(self, k):
        super().__init__()
        self.k = k

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return

        if FORCES in properties:
            self.results[FORCES] = -self.k * state.r
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = 0.5 * self.k * cp.sum(state.r**2)
        if VIRIAL in properties:
            self.results[VIRIAL] = cp.zeros((3, 3), dtype=float)
```

通过 `ForceEvaluator` 使用：

```python
from pydyn import ForceEvaluator

force_evaluator = ForceEvaluator.from_model(HarmonicForce(k=1.0))
```

对于混合提供器，请使用 `ForceRegistry.register(properties, model)`。

力提供器能力声明依次查找实例属性与完整 Python MRO。
`ForceModel.implemented_properties = []` 是兼容占位符，不代表空能力集合；
子类显式声明的空列表代表空集合，`None` 则将验证交给返回结果。显式 registry
路由继续保持既有优先级。

DPA4C 是限定版本的适配器，要求 Torch 2.11.0 / CUDA 12.8。升级时必须在目标
环境重新验证 DeepMD 私有 runner/输入接口、图顺序和 dtype、能量/力/维里输出，
以及 fresh/cache 等价性。元数据测试须可独立于该环境运行；未经真实模型执行验证
不可放宽版本锁。

### 可选加速力计算生命周期

`ForceEvaluator.compute_fresh()` 优先使用 provider 的 fresh 方法，否则要求
可靠的 `invalidate_results()`，先失效再普通计算；两种能力均没有时明确报错。
`invalidate_results()` 清除结果和输入快照，保留独立管理的邻居表与 runtime。
全量失效也必须清除无 State 依赖的 provider 结果。
通过 evaluator 计算发生异常时清除失败 provider 的结果，不发布部分输出。

精确快照只复制声明字段，比较值、shape、dtype、设备、扩展类型、`N` 和参数键，
不使用数值容差。扩展字段写作 `spin.spins` 等属性路径；context 字段是 context
属性名。legacy 自旋方向、模长和完整磁矩在修改通知中属于同一失效域，
`spin.momenta` 独立。参数键可含标量、数组和嵌套 list/tuple/dict；参数或权重未纳入键时，
更改后必须显式调用 `sim.invalidate_caches()`，编译模型权重变更应重建 provider。
动能、kinetic virial 和完整 conserved energy 仍按当前动量与扩展状态组装。

优化 Verlet 自己保存独立力数组，并检查 provider 身份、`N` 和参数键；它要求
geometry-only、无约束和无 hook。外部原地修改几何后调用
`sim.invalidate_caches({"r"})`，同时通知积分器和 provider。

`OptimizedMiaoForceModel` 与 `DPA4CForceModel` 支持构造参数
`publish_fresh_cache=False`。开启后 fresh 成功即保存精确快照供普通读取复用；
HotPP 发布 runtime 已产生的属性，DPA4C 只发布本次请求并物化的属性。
DPA4C 开启时立即验证输出，不将尚未完成有限值检查的 batch 结果发布为缓存。
关闭时保留原 fast 路径；`begin_batch()`/`end_batch()` 的有限值检查机制仍有效。

### 算子需求规划与修改通知

具体 op 类显式声明 `planning_mode = "read_then_write"` 才参与规划，保证
`required_properties` 的所有读取先于 `modifies` 的所有写入，且只访问当前结构。
规划器按 evaluator/provider 逆向扫描，在输入不变区间合并请求；实际计算仍在
原 op 的读取处发生，顺序和时间系数不变。路由或声明变化会重新规划。
未知子类、实例覆盖 apply 和内部访问预测结构的 `SIBSpinOp` 保持不透明，
后者仍对当前态和预测态各求一次力。首版不跨 step、constraints 或任意 observer 前瞻。

updater 的 `update()` 返回修改字段集合；空集合表示无持久修改，`None` 或未识别
字段表示未知。Simulation 在每个 updater 后立即通知相关 evaluator 和积分器。
MC proposal 的 `metadata["changed_fields"]` 仅在接受并 commit 后汇总到
`sampler.last_changed_fields`；拒绝不报告持久修改。完整能量试探在 apply 后先
失效再计算，拒绝则回滚并清除 trial 缓存；已接受 trial 的精确有效结果可以保留。
`synchronize()` 只对声明完整精确缓存的 provider 使用普通读取，未知 adapter 强制刷新。

### Verlet 邻居服务

`VerletCudaNeighborList` 在 `cutoff + skin` 构建 GPU 全表或半表，并在每次
返回时按请求的物理 cutoff 过滤。它支持正交和斜晶胞、混合周期性、整数镜像、
变胞与显式失效。默认安全检查可在 `every`/`delay` 调度允许复用之前提前重建。

offset 是 FP64 CuPy 数组，满足
`edge = state.r[j] - state.r[i] + offset`；`last_image_shifts` 提供相应的
整数镜像。消费者必须根据自身累加约定选择全表或半表。checkpoint 不保存邻居缓存，
因此恢复运行时应调用 `invalidate("restart")`。

## 系综与算子协议

一个 `Ensemble` 通常是 `(operator, timestep_fraction)` 的有序列表。
算子声明以下元数据：

- `required_properties`：`ForceEvaluator` 所需的力属性。
- `required_extensions`：步进前所需的状态扩展。
- `modifies`：算子修改的状态字段或扩展。

最小算子：

```python
from pydyn.dynamics import Operator
from pydyn.forces.properties import FORCES


class MyMomentumOp(Operator):
    required_properties = (FORCES,)
    modifies = ("p",)

    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator

    def apply(self, state, context, dt):
        results = self.force_evaluator.compute(state, context, properties=[FORCES])
        state.p += dt * results[FORCES]
```

最小系综：

```python
from pydyn.dynamics import Ensemble, PositionOp


class MyEnsemble(Ensemble):
    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator
        self.op_list = [
            (MyMomentumOp(force_evaluator), 0.5),
            (PositionOp(), 1.0),
            (MyMomentumOp(force_evaluator), 0.5),
        ]
```

`Simulation.initialize()` 会验证 `ensemble.required_properties` 和
`ensemble.required_extensions`，因此元数据并非仅用于文档说明。

## 状态扩展

扩展可添加自旋、恒温器变量或恒压器变量等可选状态域。

规则：

- 定义稳定的 `descriptor`，例如 `"spin"` 或 `"nh_thermostat"`。
- 扩展名必须为非空字符串，不得以 `_` 开头或覆盖 State 的数据、方法、属性。
  注册失败不修改注册表；重复注册已有扩展名会替换扩展；删除未注册名称为空操作，
  不会删除 State 核心字段。
- 通过 `state.register_extension(extension)` 注册。
- 实现 `copy()`，使缓存状态与复制状态相互独立。
- 实现 `configure_same_as(other)`，使缓存和复用的模拟能够检测不兼容配置。
- 对于动态辅助变量，将配置元数据与动态变量分开存储。例如，
  `NHThermostatExtension` 会存储恒温器质量，以及创建这些质量时使用的 `t_tau`、
  `tchain`、目标温度和粒子自由度。

用法：

```python
spin = state.get_extension("spin", required=True)
```

若扩展不存在，`required=True` 会抛出包含有用信息的异常。

定长自旋温度使用 `SpinExtension.get_spin_temperature` 的方向矢量估计式；
`SpinMTTKNPT` 委托给该实现，并复用分母接近零时的处理。对于只依赖方向的
哈密顿量，磁矩大小不得额外缩放这一诊断量。

## 最小化架构

最小化分为三个部分：

- `DOFAdapter`：将状态变量的一个子集映射到优化器坐标。
- `FIRE`：根据广义力更新坐标。
- `Minimization`：管理循环、力求值、收敛检查和观察器。

适配器声明 `required_properties`，然后将力求值器的结果投影到自身的自由度空间。
这样，原子、晶胞、自旋和复合优化就可以统一使用同一个驱动器。

参考示例：

- [atomic-fire](../examples/minimize/atomic-fire/README.md)
- [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md)

`AtomDOF.set_x` 和 `CellDOF.set_x` 可将 `state.r` / `state.box` 替换为输入
坐标的视图。旧数组引用和 DLPack 视图不会跟随替换。提供器必须重新读取当前数组，
并在存储身份或布局改变时重建视图及捕获执行；调用方不可假设最小化各步之间几何
缓冲区身份不变。

## Monte Carlo 扩展架构

`pydyn.mc` 核心刻意采用结构协议，并且不依赖具体拓扑。`MoveLike` 验证状态并
返回 `ProposalLike`，但不了解目标分布；`TargetDistributionLike` 将能量差转为
log target-weight ratio；只有 move 提供
`log q(current|trial) - log q(trial|current)`；`EnergyLike` 提供总能量，并可选
提供局部差分。`MetropolisSampler` 在 log 空间组合这些量，并拥有调度、RNG、
缓存和统计。上述通用协议均不导入 canonical spin 类。

### Proposal 事务

pending proposal 只能沿一条终止路径完成：

```text
pending --apply--> applied --commit--> committed
   |                    |
   +------revert------> reverted
```

`PatchProposal` 只保存受影响的数组元素，不复制完整 `State`。重复 apply、commit
或 revert 都会报错。pending 状态直接拒绝不会写数组；apply 后拒绝会按逆序恢复
patch。sampler 内部发生非预期异常时，会尽力回滚、使 provider 缓存失效、不增加
计数，并重新抛出异常。非有限 trial 能量属于确定性普通拒绝，不得污染当前状态
或能量缓存。

局部差分与全能量路径的执行顺序有意不同：

```python
# 此时 current state 尚未修改。
current = energy.total_energy(state, conditions)
proposal = move.propose(state, conditions, rng)
delta = energy.delta_energy(state, proposal, conditions)

if delta is None:
    proposal.apply()
    trial = energy.total_energy(state, conditions)
    delta = trial - current
# 否则 proposal 仍为 pending，trial = current + delta。
```

局部差分接受时，sampler 才 apply/commit，并使 provider 的旧状态缓存失效。
全能量接受时，provider 已缓存 trial state。全能量拒绝会 revert，并使 trial
缓存失效。MD 等外部所有者修改状态后必须调用 `synchronize()`。

`MetropolisSampler.state_dict()` 序列化的是能量缓存，而 `load_state_dict`
会拒绝能量与缓存不一致的恢复状态。嵌入式场景中两次 MC 更新之间缓存有意
保持过期，因此嵌入式 checkpoint 必须经过 `MonteCarloUpdater.state_dict()`，
或向 `MetropolisSampler.state_dict()` 传入 `state` 和 `conditions`；两条路径
都会在序列化前用当前状态刷新缓存。刷新只触及能量缓存，不影响 attempt
计数器和随机流，续跑保持确定性。updater 快照是版本化映射，包含 cadence
（`interval`、`attempts`）和嵌套的 sampler 状态；`load_state_dict` 在触及
sampler 之前拒绝未知字段、不支持的版本和 cadence 不一致。

`AttemptRandomStream` 从 `(master_seed, attempt_index)` 派生 NumPy generator。
一次 attempt 内的 move 选择、proposal 数据和接受判据共享该 generator。move
不得使用 NumPy 或 CuPy 全局 RNG，只把少量 trial 数据传到状态所在的 CuPy
后端。只有完成的接受/拒绝才推进 attempt index；异常不推进。

### 新增 move 或 target

新的固定拓扑 move 应实现 `name`、`validate`、`propose`、`default_attempts` 和
可序列化的 `state_dict`。metadata 必须包含可选局部能量 provider 所需的完整
old/new 信息。所有热力学项都应留在 move 外部；非对称 proposal 只报告自身的
proposal-density ratio。新的 target 可独立在 `log_weight_ratio` 中加入化学势、
压力、Jacobian 或其他系综项。

原子位移 move 可以使用同一事务机制 patch `state.r` 的一行，但必须使力和邻居
缓存失效，并保持元素种类、动量和所有 extension 不变。元素交换必须明确质量、
电荷、按元素索引参数、动量和 extension 数据策略；只改变 `atomic_number` 不是
有效实现。

插入/删除和 GCMC 需要单独设计 `StateTopologyEditor`。它必须同步 resize 所有
核心数组，让每个 extension 声明插入/删除行为，重建邻居/力缓存，支持变化 `N`
的 observer 和 checkpoint，并保存完整的被删除粒子记录以便回滚。target 和
proposal 还必须加入化学势、体积、粒子数因子与 proposal 概率。不得用固定行
patch 类伪装 GCMC。

### Driver 与 updater 生命周期

`MonteCarlo` 解析静态 canonical conditions，拥有 sweep 计数和 observer 调用，
但没有 `time` 字段。`MonteCarloUpdater` 在 `Simulation` 中复用相同 sampler。
Simulation 在 ensemble state extension、状态验证、力属性检查和 constraint 之后
初始化 updater。每个 updater 在完整 MD step 的时间/步数计数更新后、observer
之前运行。不添加 updater 时，原有 conditions 解析和轨迹路径保持不变。

首版只提供 canonical Cartesian spin 位移和固定长度旋转 move。总能量重算始终
是规范回退路径；局部差分和静态邻居拓扑只能改善模型开销，不能成为正确性要求。
GPU 热路径中应避免每个 proposal 都进行全数组验证或 host 同步。

## 观察器

观察器是可调用对象，其参数为具备模拟驱动器接口的对象。可选的 `initialize()` 和
`finalize()` 钩子由驱动器管理。

应尽可能使用内置观察器：

- `TableLogger`：用于标量文本日志。
- `ConsoleLogger`：用于终端诊断。
- `HistoryRecorder`：用于测试。
- `StateValidator`：用于 NaN/Inf 检查。
- `TrajectoryWriter`：用于 ASE 轨迹输出。
- `CheckpointWriter`：用于最新状态的检查点输出。

自定义观察器：

```python
class MaxForcePrinter:
    def __call__(self, driver):
        if driver.step_count % 100 == 0:
            print(driver.step_count, driver.current_forces)
```

除非观察器有意用作诊断/控制工具，否则不应修改模拟状态。

## 分方向 NPT 开发说明

`BarostatConfig` 定义启用的晶胞分量及其耦合。修改 NPT 行为时，请遵循以下规则：

- 启用的分量必须有与之匹配的目标应力条目。
- 需要某个轴的分量也要求该轴具有周期性边界条件。
- 耦合的法向分量必须使用相同的调度。
- 静态目标应力可以报告守恒能量；调度的目标应力对守恒能量返回 `None`。
- 薄层压力仍是以完整晶胞体积归一化的三维应力。

示例与检查：

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)
- [`tests/test_npt_emt.py`](../tests/test_npt_emt.py)

## 插件注册表

当外部包希望按名称注册力类或系综类时，
[`pydyn/plugins.py`](../pydyn/plugins.py) 中的插件注册表非常有用。

```python
from pydyn.plugins import ForcePlugin, register_plugin, create_force_model


class MyPluginForce(ForcePlugin):
    name = "my_force"
    version = "0.1"
    implemented_properties = []

    def compute(self, state, context, properties=None):
        ...


register_plugin(MyPluginForce, plugin_type="force")
model = create_force_model("my_force")
```

插件类必须继承匹配的插件基类、声明 `name`，并通过运行时 `validate()`。

## 示例规范

添加面向用户的能力时，应添加或更新示例。

使用当前布局：

- `examples/minimize/...`
- `examples/dynamics/...`
- `examples/spin/...`
- 共享输入放在 `examples/assets/...` 下

入口点应命名为 `run.py`，接受 `--steps`，默认将输出写入 `outputs/` 目录，
并在本地 README 中说明启用的自由度。

## 测试矩阵

开发过程中运行针对性测试，然后运行完整测试套件：

```bash
python -m pytest tests/test_forces.py -q
python -m pytest tests/test_ensembles.py -q
python -m pytest tests/test_examples.py -q
python -m pytest -q
```

有关当前测试套件的组织方式，请参阅 [TESTING.md](../TESTING.md)。

为以下内容添加测试：

- 新的规范力属性和结果验证。
- 新的算子元数据和必需的力属性。
- 状态扩展的复制/配置兼容性。
- 模拟或最小化的初始化失败。
- 新系综的物理趋势冒烟测试。
- 当示例属于公共工作流时，对其执行冒烟测试。

## 贡献检查清单

交付变更前：

- 在适当情况下，从 [`pydyn/__init__.py`](../pydyn/__init__.py) 导出公共 API 名称。
- 运行时数组保留在 CuPy 上。
- 单位要么采用内部单位，要么在边界处显式转换。
- 力属性使用规范常量。
- 算子声明必需的属性、必需的扩展以及修改的状态字段。
- 状态扩展实现 `copy()` 和有意义的配置比较。
- 示例和文档链接到新工作流。
- 已在 CUDA/CuPy 环境中运行针对性测试和完整的 `python -m pytest -q`。


## 独立 pyGAS 集成

可选偏置提供者位于 `pygas.pydyn`。独立 pyGAS 维护模型定义、编译、导出、
采样历史以及 PyDyn 偏置续算格式。PyDyn 提供力的组合与求值、近邻服务、轨迹
生命周期通知和组件状态收集。

### 构建与选择执行路径

在同一个 CUDA 环境安装两包。用 `--no-build-isolation` 构建 PyDyn wheel 时，设置
`PYDYN_WITH_TORCH=ON` 将两个原生扩展加入 wheel。`pydyn.dynamics.resident_api`
提供 `RESIDENT_API_VERSION == 1` 时，独立适配器在该接口上注册。普通 PyDyn 提供者
查找独立于 pyGAS。先实例化独立提供者，再调用 `prepare(backend="device")`，根据报告
检查原生片段及交接边界。[安装与组装模拟](user_manual_zh.md#原生-pygas-采样)

| 准备结果 | 集成边界 |
| --- | --- |
| `resident`，含静态 TorchScript 片段 | 原生循环通过 LibTorch 执行偏置模型和 NEP 候选求力。Python 发布完整步状态，并处理到期日志及观察器。 |
| `hybrid`，含静态 TorchScript 片段 | 求力仍在原生循环中，为间隔未知的观察器逐步返回 Python。 |
| `hybrid`，受检力请求 | 受支持的原生积分节点在明确边界调用普通提供者和 hook，例如 eager、MetaD 或非单位权重。 |
| `fallback` 或普通执行 | 运行 PyDyn 普通力提供者和 pyGAS hook，采用可用的局部准备执行。 |

eager、AOTI 和依赖历史的采样使用受检提供者路径。具体配置能否运行、采用何种路径，
视产物与模型兼容性、以及可用混合算子而定。

### 受检力提供者和生命周期

`PyGASForceModel` 实现 PyDyn 的 `ForcePlugin` 和 `SimulationHook` 接口。用
`LinearCombinationForceModel` 组合物理与偏置提供者，通过 `ForceEvaluator`
提供力属性，并将每个偏置实例注册一次为 hook。初始化验证各个用力算子的实际路由。
`pygas.runtime.BiasRuntime` 管理历史及 OPES 状态。求值产生独立的带修订号候选，
完整积分后在 observer 之前提交一次。初始化发布第 0 步力包，后续力请求使用收到
几何通知后的坐标与晶胞。带 hook 的轨迹失败后锁定。

组合力独立持有输出并使用标准提供者失效接口。偏置缓存按力包代次更新，查询和续算
可以复用沉积前的力包。原生 NEP 沿用 CUDA 默认流约定。

采样需求声明最小像语义及容量。仅类型精确为内置 `NeighborView` 且需求匹配时，
才复用服务检查后的有序边，替代适配器重复排序/求逆与 runtime 重复扫描输入有限性、
索引和容量。私有 runtime 路径仍检查形状、设备、总边容量、步号、历史和全部输出。
公开 `BiasRuntime.evaluate` 始终完整检查。未知提供者或 `debug_neighbor_checks=True`
保留严格路径。元素顺序与配置的 GPU 副本比较，避免逐次下载并建立 Python 元组；
精确几何保护和 CUDA 流同步仍保留。`test_checked_neighbors.py` 覆盖严格路径对照及
包含温压控状态的完整续算。

### 静态采样的驻留契约

适配器要求精确类型为内置 `LinearCombinationForceModel`，组合原始 NEP 与 pyGAS
偏置各一个，两者权重均为 `1.0`，偏置为唯一 hook，并使用同一受检近邻服务的匹配视图。
适配器为 `static` 和 `pairs_v1` 提供原始 TorchScript，接受内存编译或从磁盘加载的模型。
准备阶段与执行边界检查提供者、路由、模型和配置。PyDyn 持有原生执行资源，pyGAS
持有模型和运行时状态。

原生循环使用动态设备边执行模型及其 autograd 导数。检查偏置、CV、力和完整维里，
按原有顺序转换维里，并分别持有物理量和总量缓冲区。驱动在运行段结束时清除过期力
缓存，适配器向 pyGAS 发布已提交的力包和时钟。同一步先写采样日志，再按注册顺序
调用观察器。公开边界的几何修改按已提交的步号和 revision 刷新力包，日志行记录观察器
修改前的力包。

### 发布与恢复 checkpoint

`pygas.pydyn.save_checkpoint` 通过组件收集器将物理状态、完整恒温恒压状态和已提交
采样力包保存到一个原子替换的 Torch 文件。恢复前核对配置、力路由、权重、物理势标识
和模型指纹。用新建的提供者和模拟对象恢复。初始化时重新发布力包，设备计划重新准备
执行资源。计划资源与原生计数只属于当前执行。

### GPU-Sampling ABI 参考

2026-09-18 核查兄弟 GPUMD `GPU-Sampling-dev@3332787be85bb9d57af00c7518967f372a28bc27`，
读取 `src/main_sampling/gas-metad.cu`、`gas-opes.cu`、`gas-model-runner.cu`。
未提交改动仅在 `FFS_src/FFS_WORKFLOW_MANUAL.md` 与 `FFS_src/remote-runner/`，保持原样，
不影响本次接口源码检查。输入为行晶格、Å、FP64 几何和 int64 有向边；输出为 eV、
eV/Å 及 xx,yy,zz,xy,xz,yz,yx,zx,zy 九分量维里，转换为 PyDyn 完整 3×3 矩阵。
GPUMD 在当前偏置求值后添加计划高斯，step 0 不沉积；OPES 使用独立八 tensor 状态
和显式步号 ABI。源码检查不替代真实模型验证，也不是 MD 一致性测试。

### 验证入口

设置 `PYDYN_NEP_MODEL` 为 Ga/N 势、`PYDYN_NEP_LIBRARY` 为编译后的后端，启用
`tests/gpu_checks/sampling/test_nep_cache.py`。四步 MetaD/NPT 回归比较共享路径与
禁用缓存的 GPUMD 搜索，检查物理势仅计算五次、类型映射仅建立一次，并以绝对容差
1e-10 检查断点续算。它不证明系综收敛，也不要求不同近邻后端逐位相等。

在真实 CUDA 环境中安装独立 pyGAS，绕过 `tests/conftest.py` 的共享 mock
运行联调测试。

```bash
python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q
```

`test_external_pygas.py` 对照 eager、内存 TorchScript 和落盘 `.pt` 经同一个
独立偏置接口执行的普通 MD，覆盖完整步提交顺序、observer 和共享近邻下的续算。
先用独立 pyGAS 的 `pygas-manage-workspace` 技能初始化任务。工具链匹配时，可用
`python -m tests.gpu_checks.sampling.run_cuda workspace/TASK --dual` 检查保存的
TorchScript 和 AOTI 产物。使用 `--reuse-artifacts DIR` 检查已有产物。
在 pyGAS 源码目录运行模型、运行时和导出回归。

驻留回归需要用 `PYDYN_PAIRS_MODEL` 与 `PYDYN_PAIRS_LIBRARY` 提供 Ga/N 势及支持
候选 ABI v1 的库，并安装可选原生扩展。在同一隔离采样目录运行 `test_resident_pygas.py`。
MTTK NPT 测例对照普通与驻留 TorchScript，核对完整维里、完整步日志和回调刷新、
checkpoint 续算以及 eager、非单位权重和 MetaD 的受检混合执行。

### 候选采样邻居验证

`tools/_sampling_pairs_reference.py` 冻结 `ae2ad15` 的旧过滤实现，仅供测试和短测子进程使用，不是生产回退或运行选项。回归将新旧路径与严格适配器、独立 ASE 邻居对照，覆盖 cutoff/容量边界、错误后修复及沉积历史续算。设置 `PYDYN_PAIRS_MODEL`、`PYDYN_PAIRS_LIBRARY` 和 `PYDYN_PAIRS_STRUCTURE` 后，可用 `tests/gpu_checks/sampling/test_nep_pairs.py` 验证实际用户势；结构须支持其显式 3 Å 工程 CV。测试检查原生 E/F/完整 virial 一致性，以及候选/过滤/严格路径下 NVE/NVT/NPT 与 MetaD 全状态续算，沿用既有容差，不代表长期系综统计验证。

### 常驻设备执行

`_resident_state` 先分配再发布实例拥有的状态及扩展缓冲区。
`_resident_execution` 检查支持域并使用独立数据预热 graph 片段。
`_native_device.ResidentProgram` 在受支持的连续 NEP 积分循环中释放 GIL。
这个循环可运行符合条件的静态 TorchScript 采样。结构、布局或模型配置变化使计划
失效，数组数值仍是运行时输入。

恒温链图保持 CuPy 动能归约和四阶子步。限定用途的 cuBLAS 桥接沿用已核验的 FP64 GEMM 选择和带主元批量 LU，计算动能 virial 及静态外功梯度，不替换行列式算法或用零压力捷径省略张量外功。仿射核仅写后端拥有的存储，保持有序 MTK 运算并禁用 FMA 收缩。原生控制复用现有 CUDA 分箱、搜索、排序及 pairs 内核，保留带符号周期像、严格 cutoff、容量检查和精确快照。沿用大胞角点运动 skin 判据和小胞仿射保守界；非默认重建调度保留 Python 路径。NEP 经候选 ABI v1 在传统默认流调用，借用物理力不被总力或偏置覆盖。几何、分配、重建和验证的必要回读保留为明确的 C++ 边界。

受支持的混合计划转换原生积分节点，并在明确的 Python 边界调用独立偏置提供者。
eager、TorchScript 和 AOTI 的模型求值、DLPack 交接、张量与几何检查及独立历史
结果均由 pyGAS 管理。根据实际力提供者、系综和扩展检查准备报告。

可选扩展使用当前 Torch 环境的 CMake 路径并核对 CUDA/C++ ABI；扩展缺失可回退，已安装但不兼容必须报错。报告须区分原生覆盖范围、逐步 Python observer 等混合执行。准备不推进轨迹或提交历史；清除时等待在途工作并分离状态，恢复清除计划。旧局部图及原生链对照放在独立测试检出中。无探针区间、同步诊断、cProfile 和显示图节点的 CUDA 时间线分开运行，统计真实 NEP 调用和复制，图/分配器显存与逻辑缓冲区分别说明。本轮不以中间片段的性能门槛替代完整路径验证。

原生恒温链图在释放 Python 持有的捕获缓冲区前等待自身最后一次提交的事件；跨流重放也使用同一原生事件，不重复维护 CuPy 事件生命周期。

### 类型化逐原子算子编译器

`pydyn.dynamics.compiler` 分离不可变表达式 IR、CUDA 生成、算子转换和按读写依赖分段。`PointwiseOp` 的独立与准备后执行使用同一程序。首版支持逐分量 FP64 运算及顺序执行的 `r`／`p` 写入；字段和函数名使用固定白名单，用户标签不进入源码。单程序最多 32 个 Store、32 层表达式、256 个表达式节点；融合片段最多 8 个算子，使用保守的 96 运算规模预算。单个程序超过融合预算时仍独立执行。这是源码规模限制，尚非寄存器占用调优或自动调优。

内置算子按精确类型和定义时保存的方法身份识别；未知提供者及覆盖实现保留受检查的外部节点。求力保留在片段首节点的原请求边界，后续力／属性请求会切断融合。存在 hook 时，几何修改算子终止片段，保持通知时点。仅在片段写入前允许回退；已经取得的力结果消费一次，不重复调用提供者。自定义逐分量程序没有隐式 hook 或提供者调用；首节点请求作用域可包含其后的纯数学计算，但不会移入后续求力调用。

生成器使用显式 FP64 最近舍入指令并禁用隐式 FMA 收缩；基础动量算子显式保留原内核的 FMA，时间系数与单位转换保留主机运算顺序。C++17 十六进制常量保持 FP64 数值。预热只使用独立临时状态；每次启动重新绑定当前数组和力指针，遵循当前 CuPy 流。在写入前检查存储重叠、设备、dtype、布局和力参数。状态写入沿用基础逐原子算子的原位语义，不修改借用的物理力。程序配置纳入准备计划校验，checkpoint 不保存编译计划。

生成的逐原子片段由准备后分派器执行。设备后端另提供下述原生 NPT 算子程序，以已有归约图及逐算子内核作为显式节点。显式的纯状态 PointwiseOp 程序已可作为独立图节点接入；任意 Python 操作和自定义归约仍保留外部边界；内核次数减少不代表已经证明完整步吞吐提升。

### 带读写语义的原生 NPT 指令 IR

`compiler/npt.py` 将每个已识别的原始算子转换为不可变指令，携带来源下标和实际子步长。动量和位置保留独立指令。准备阶段可在几何有效期内合并已知的原生 NEP 求力请求。显式几何指令使原生结果失效，求力指令保留精确坐标和晶胞比较。C++ `ResidentProgram` 在原生运行段执行校验后的操作码。图槽位、压力链时间数组及压力驱动系数由实际算子列表生成，支持重复节点及不同压力链子循环数。全局归约保留原 CuPy 捕获顺序、单位转换及每个子步重算动能的语义。

可选设备扩展公开 `operator_plan_abi=4`，已安装但不兼容的扩展须重编译。`configure_plan` 一次性校验操作码和资源，安装或执行后禁止替换。编译／预热使用独立数据，捕获不重放真实状态；运行失败不重放可能已经部分完成的参考步骤。原生存储、模型身份、流交接及 checkpoint 契约沿用常驻后端。算子和晶胞配置方法在定义时保存身份，覆盖实现不得静默进入编译路径；新编译器拒绝的适用条件也不得被旧固定模式绕过。兼容路径用于未贯通的集成组合及测试工具中的基线对照，不提供生产测速开关。

### 已验证的优化负结果与清理约定

以下为同算例、同卡配对实验的历史结论，不是不同版本之间的累计收益。主算例为 GaN 27,648 原子、NPT 300 K／0 GPa／1 fs、skin 0.3 Å、NEP 与工程 umbrella；五组独立进程，预热20步、计时200步。表中的“未确认”表示收益未超过波动或并非五组均改善，不表示所有硬件和模型上永远无效。

| 尝试 | 完整步证据（ms/步） | 处理及再次尝试条件 |
|---|---|---|
| 恒温链先复制到固定工作区再重放图 | 7.004 → 6.983；组间标准差0.027／0.040；每步多16次D2D复制 | 删除已经无生产调用的搬运式 `ThermostatGraph`。保留直接绑定常驻状态的图，不能恢复同样搬运方案仅以提交数减少作为收益证据。 |
| 原生 NPT 指令表合并动量／位置 | 独立5.055，融合5.067；标准差0.044／0.048 | 删除指令融合转换、双步长字段及对应解释器分支；私有指令ABI升级为2。标准列表保持14条含边界指令。普通 auto／兼容执行器共用的原有仿射核仍保留，不能据这个消融删除整套积分核。 |
| 仅固定 Python 调用序列／早期局部融合 | 早期 generic 8.842、plan 9.047、fused 8.798，未确认稳定改善 | 不再作为独立加速方向重复开发；计划冻结、力请求及回退基础仍被后续执行器使用，予以保留。 |
| 分模式仿射系数计算 | 五组均慢0.025–0.049 | 已在此前回退，不重新引入相同特化。 |
| 恒温 scale/next-terms 与 virial 加法合并 | 7.032 → 7.014，小于标准差0.023／0.029 | 未证明单独吞吐收益；目前被有效常驻后端复用，不能把历史 Python 调度结果当作当前原生后端消融。保留数学实现，不宣称独立收益；移除前需隔离依赖并在当前后端实测。 |
| umbrella 专用解析公式／填充容量模型路径 | 不满足“原始 pyGAS 模型负责科学计算”的现行边界 | 专用公式已移除；原始模型及旧协议兼容读取保留，不把模型替换当作MD引擎优化。 |
| TorchScript 图优化开关 | 同模型GPUMD关闭4.003，开启4.217 | 当前采样关闭图优化，未证明开启收益；换模型或工具链后才重新对照，并验证续算。 |

新原生算子计划约5.067与旧特化C++约5.068相当，明显优于Python调度约6.950；保留它的组合能力和常驻执行。NVE/NVT逐原子编译已有独立正向证据，也不因NPT没有新增融合收益一并删除。既有缓存、安全检查、原始模型、默认auto模式和checkpoint兼容契约不受本次清理影响。

重试负结果须说明发生了什么变化（如状态搬运被取消、瓶颈占比、输入规模、模型或工具链），先冻结参考，再做同卡交替配对完整步测试。分项探针、时间线和端到端计时分别运行；五组均改善且中位数差超过双方组间标准差较大者才确认吞吐提升。原始报告及冻结实验产物留在忽略的 `benchmarks/`，不为已否决路线新增生产开关。

显式 PointwiseOp 使用操作码8：准备时通过现有有界生成器编译独立内核，在独立状态上预热，再捕获对常驻数组的提交。原生C++只重放图，不逐步调用Python apply/launch。片段持有生成内核和图池的生命周期；资源槽位与求力归约槽位分别记录，不能按“最后一张图”推断。算子metadata和modifies属性的原始实现均须匹配，覆盖后回退或使现有计划失效。坐标写入保留显式几何节点，归约和历史边界不跨越。

### 普通原子指令（设备 ABI 4）

算子语义转换、常驻状态绑定和力提供者请求分别处理。基础位置和动量使用已有 FP64 逐原子生成器，动量保留原显式 FMA。原子恒温链直接绑定自身扩展。Berendsen 捕获原幂运算、求和及单位转换顺序，先裁剪缩放平方再开方。零温在设备上选择恒等缩放。温度和自由度定义必须是受支持的内置实现。

压力资源按需分配。无偏置 NEP 跳过 pairs 筛选与模型执行，独立持有物理力副本并保留当前几何检查。共用原生游标要求 Python 边界成功后明确确认；失败后不重放部分执行的步骤。捕获图的所有输入必须持有到最后一次执行事件完成。

### 分层原生算子覆盖表

全部 14 种具体内置及显式算子都有原生数值节点。每个节点可以是生成的单核，
也可以是已有核与归约的捕获序列。受支持的共享近邻 NEP 组合可以在普通 NVE、
NHC NVT、Berendsen NVT 及法向 NPT 中连续常驻执行。静态 TorchScript 适配器将
该循环用于符合条件的 pyGAS 采样。其他采样配置、磁力提供者和 CuPy RNG 使用受检
Python 边界。

| 具体算子 | 路径 | 保留边界或限制 |
|---|---|---|
| `base.PositionOp` | NVE/NVT | NEP 常驻路径内无 |
| `base.MomentumOp` | NVE/NVT | 其他提供者保留受检查求力边界 |
| `BerendsenTemperatureOp` | Berendsen NVT | 混合模式保留温度校验边界 |
| `NoseHooverChainThermostatOp` | NHC NVT/NPT | 混合模式保留链校验边界 |
| `MTTKNPTBarostatOp` | normal NPT | 混合模式保留温度校验边界 |
| `npt.BoxMomentumOp` | normal NPT | 其他提供者保留受检查 virial 边界 |
| `npt.MomentumOp` | normal NPT | 其他提供者保留受检查求力边界 |
| `npt.PositionOp` | normal NPT | 几何 hook 保留原位置 |
| `npt.BoxOp` | normal NPT | 几何 hook 保留原位置 |
| `PointwiseOp` | supported atomic lists | 显式仅状态 IR，不包含任意 Python |
| `TSPINDriftOp` | TSPINNVE/TSPINNVT (hybrid) | 磁力提供者仍经受检查外部边界 |
| `TSPINKickOp` | TSPINNVE/TSPINNVT (hybrid) | MAGNETIC_FORCES 请求 |
| `TSPINNoseHooverChainThermostatOp` | TSPINNVT (hybrid) | 活动域／链校验 |
| `SIBSpinOp` | SpinLLG/SpinNVT/SpinNPT (hybrid) | 一次 RNG、两次磁力请求、独立预测态 |

`_hybrid_execution` 按实际 `op_list` 顺序绑定数值图，再由连续执行器共用的指令游标提交节点，直到遇到 Python 边界。边界记录包含原算子索引、属性请求及真实态／预测态。Python 在原属性规划作用域内调用受检查提供者接口，导入允许的数组替换、检查冻结结构后确认边界。失败锁定游标和轨迹，不重放参考路径。时间／步数更新、updater、采样提交和 observer 仅在整步结束后沿用驱动原顺序。未知算子、方法覆盖及自定义 ensemble.step 保留原实现。

Canonical spin 的活动掩码和活动自由度被冻结，修改后须重新准备；自旋坐标、动量以及受检查的正有限惯量仍是运行时输入。活动行保留原升序，非活动行不变，每个恒温链子步重新执行原动能归约。SIB 保留原分量公式、一次 `cupy.random.randn(N, 3)`，两次磁力求值复用同一份噪声；预测态采用独立 `State.copy()`，不替换成另一种归一化公式。捕获的前因子、噪声及预测缓冲区始终由执行器持有。保存的裸常驻数组是实时视图，保留历史必须复制。

使用匹配的模型身份和力路由恢复受支持的采样 checkpoint，然后重新准备所需的
执行模式。SIB 分段对照使用相同初始 CuPy 随机状态。确认加速需要五组完整步配对
全部改善，且中位数差超过两路径组间标准差的较大者。`tools/benchmark_native_execution.py`
支持 `--ensemble nve|nhc|berendsen|npt`。`tools/benchmark_layered_spin.py` 在明确标注的
小测例上报告磁力模型求值与 Python 交接次数。

自旋测速明确区分夹具：`benchmark_layered_spin --fixture bulk32` 使用 32 位点验证体系，`--fixture pair` 使用双位点体系，限制 Heisenberg 参考提供者昂贵的逐轴去重比较开销。每组两条路径的夹具和参数完全相同，小夹具结果不能外推大体系吞吐。Canonical spin 的跨模式状态恢复使用独立持有的 `State.copy()` 快照验证，不新增磁盘 checkpoint 格式。

图捕获和预热之前必须校验链存储，修复输入后重新准备也遵守这一顺序。重新准备先刷新正则自旋活动自由度再冻结元数据；改变活动域后，调用方仍须提供兼容的链状态，不自动重置质量或历史。当前小型自旋夹具未证明混合执行有吞吐收益；原生数值节点覆盖保留为显式实验能力，不提升为默认路径。

## 算子编译、融合与适配开发指南

本章说明如何使用和扩展当前算子执行框架。所有示例中的 `sim` 都指已构造、但尚未推进轨迹的 `pydyn.dynamics.Simulation`；模型、结构和 GPU 环境由调用方准备。示例用于演示接口，不能直接作为新的物理积分方案。现有算子的覆盖范围见前面的“分层原生算子覆盖表”。

### 1. 选择执行方式

算子列表仍是计算流程的唯一组装入口。每项是 `(operator, coefficient)`，执行顺序就是列表顺序，传给算子的实际时间为 `sim.dt * coefficient`。`prepare()` 不替你更换系综或重新排列算子。

| 调用 | 用途 | 边界 |
|---|---|---|
| 不调用 `prepare()` | 原有通用执行 | 按原 `apply()`／系综逻辑运行 |
| `prepare(optimize=True, backend="auto")` | 准备调度并编译可融合的逐原子片段 | 仍可由 Python 驱动，不保证整步原生 |
| `prepare(optimize=True, backend="device")` | 请求常驻状态和原生指令执行 | 实际可能为 `resident`、`hybrid` 或 `fallback` |
| `prepare(False)` | 发布状态并清除执行计划 | 不恢复初始状态、不回滚已完成步骤 |

```python
from pydyn.dynamics.compiler import format_execution_plan

report = sim.prepare(backend="auto")
print(format_execution_plan(report))
sim.run(1000)
```

若目标是使用已支持的 C++ 连续执行，将上例的后端改为 `device`。不要把 `device` 理解为更激进的逐原子融合开关：当前常驻路径以原生节点串联和图提交为主，未将整个 `op_list` 变成一个 CUDA 核。

`prepare()` 在必要时执行正常初始化；编译和预热使用独立临时数据，不试跑真实轨迹。修改算子结构、注册定义、时间系数、设备或数组布局后须重新准备。数组数值和支持的温压调度仍是运行时输入。默认执行方式不因提供了注册定义而自动切换。

### 2. 融合发生在哪里

逐原子生成器将相邻、可描述的运算组合为一个 CUDA 核，保留列表顺序和每个算子的时间系数。当前片段最多包含 8 个程序，追加程序时还受 96 个表达式运算的保守预算限制。后续求力／属性请求、不透明算子以及有 hook 时的位置几何通知会切断片段；归约和邻居访问不属于该逐原子 IR 的表达能力。不能为了提高融合比例删除这些语义边界。

| 报告字段／类型 | 含义 |
|---|---|
| `fused_kernel` | 多个逐原子程序生成一个核 |
| `standalone_kernel` | 单个逐原子程序生成一个核 |
| `native_numerical_nodes` | 原生数值节点，内部可能含多个核与归约 |
| `python_operator` | 混合计划中的局部 Python 算子 |
| `boundary` | 逐原子规划器保留的外部边界 |
| `execution_type` | 整条计划实际为常驻、混合或回退执行 |
| `instruction_range` | 混合计划的半开指令区间，右端不包含在内 |
| `graph_submissions` | 该混合节点每步的静态图提交数，不是 CUDA 核数量 |

连续原生计划也会显示 `atomic_momentum`、`force_request` 等指令名称。这些是指令类别，不应与 `fused_kernel` 混为一谈。不同后端提供的报告字段可以不同；通过 `.get()` 读取可选字段，不依赖固定图槽位。

### 3. 新算子优先直接使用 PointwiseOp

只需要逐原子表达式时，用一份不可变程序同时定义独立和编译执行。以下例子对动量乘固定因子，仅演示算子接口，不是恒温器：

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field

scale = PointwiseOp(
    PointwiseProgram((Store("p", field("p") * 0.99),)),
    label="ScaleMomentum",
)
# 位置必须由你的积分方案决定；这里的 1 只是插入示例。
sim.ensemble.op_list.insert(1, (scale, 1.0))
report = sim.prepare(backend="device")
```

`field("p")`、`field("r")` 是当前原子当前笛卡尔分量；`field("m")` 是该原子质量。`Store` 按元组顺序执行，后面的语句读到前面已经更新的值。读取字段不是把数组下载到 CPU，也不是将当前位置固化为常量。

| IR 操作 | 当前公开适配范围 |
|---|---|
| 读取 | `field("r")`、`field("p")`、`field("m")` |
| 写入 | `Store("r", ...)`、`Store("p", ...)` |
| 时间参数 | `timestep()`，等于本算子的 `sim.dt * coefficient` |
| 运算 | 加、减、乘、除、取负；`exp`、`expm1`、`sqrt`、显式 `fma` |
| 常量 | 有限实数，单位由算子定义负责 |
| 不支持 | 跨原子索引、邻居遍历、归约、随机数、任意 Python/CUDA 文本、自旋扩展写入 |

底层 IR 为内置动量算子保留了 `force`，但公开 `PointwiseOp` 和 `register_pointwise` 都拒绝含 `force` 的程序。自定义求力算子应走受检查的提供者路径，不能把旧力地址嵌入表达式。

需要时间相关表达式时，例如参考位置漂移，可写：

```python
from pydyn.dynamics.compiler import timestep

drift = PointwiseOp(
    PointwiseProgram((
        Store("r", field("r") + timestep() * field("p") / field("m")),
    )),
    label="ReferenceDrift",
)
```

不要在已有积分器里再随意插入这个漂移而造成重复积分。IR 不自动推断单位；尤其力到动量的单位换算不能照搬位置表达式。生成器保留有序 FP64 运算，`fma(a, b, c)` 显式允许融合乘加；它不等价于所有情况下分别舍入的 `a*b+c`，必须与参考算法一致。

### 4. 为已有 Python 类注册适配

需要保留自己的类和通用实现时，注册与其等价的静态程序：

```python
from pydyn.dynamics.ensembles.base import Operator
from pydyn.dynamics.compiler import register_pointwise

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    modifies = ("p",)
    required_properties = ()
    required_extensions = ()

    def apply(self, state, context, dt):
        state.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
sim.prepare(backend="device")
```

注册者必须保证 `apply()` 与 IR 对所有实例具有相同数值和副作用语义。框架检查类型、元数据和方法身份，不自动证明数学等价。`modifies` 必须与写集合一致，属性和扩展请求必须为空。只匹配注册的精确类；子类不会继承注册。覆盖实现／元数据会回退或使已准备计划失效，重新注册后也须重新准备。

注册程序是类级静态定义，不会读取 `self.factor` 等实例参数。如果不同实例需要不同常量，分别构造 `PointwiseOp`；改变参数时创建新的不可变程序并重新准备。需要每步动态参数但现有 IR 无法表达时，先保留 Python 算子，不要把准备时数值冒充运行时输入。添加注册无需修改 C++ 指令循环。

### 5. 暂时无法编译的算子

普通算子仍可直接实现 `apply(state, context, dt)`。如未注册且不能由内置适配器识别，在符合混合后端条件的列表中会形成局部 Python 节点。不要为了让它进入编译路径伪造 `planning_mode`、`modifies` 或请求元数据。

```python
class CustomMomentumOp(Operator):
    planning_mode = "opaque"
    modifies = ("p",)

    def apply(self, state, context, dt):
        # 保留无法由当前 IR 表达的自定义逻辑。
        state.p = state.p.copy() * 0.99
```

若无法准确声明修改字段，使用 `modifies = None`，它表示未知修改，不等于空元组。该边界阻断属性预取，调用前后完整失效提供者结果；随后检查计划结构、导入允许的数组替换，再继续下一条原生指令。具有未知修改的算子保留位置和晶胞几何通知。提供者必须支持结果失效，否则不建立这种局部混合计划。

```mermaid
flowchart LR
    A[原生节点] --> B[返回 Python 边界]
    B --> C[失效缓存并调用原 apply]
    C --> D[失效缓存、校验与重新绑定]
    D --> E[确认边界并继续原生节点]
    C --> F[异常：锁定轨迹，不重放]
    D --> F
```

步内交接不更新时间／步数、不提交历史、不触发整步 observer；这些仍在整步完成后执行。部分执行失败后不能通过 `prepare(False)` 解除轨迹锁定。常驻数组是实时视图，保存历史用 `.copy()` 或 `State.copy()`；不允许其他线程或流并发修改。图、指针和游标位置不写入 checkpoint。

自定义整个 `ensemble.step()`、全列表无原生节点或状态布局不受支持时，沿用原路径。采样驻留条件不满足时，优先尝试支持的混合计划。混合交接有校验与调度成本，性能取决于完整步实测。

### 6. 扩展复杂原生算子的代码位置

归约、链状态、自旋和求力适配仍由内置实现维护，不能通过当前公开静态注册直接扩展。需要新增这类能力时，按以下职责修改并分别验证，不另写固定系综循环。

| 文件 | 责任 |
|---|---|
| `pydyn/dynamics/compiler/ir.py` | 不可变表达式、合法字段和程序大小检查 |
| `pydyn/dynamics/compiler/registry.py` | 精确类注册及原方法／效果校验 |
| `pydyn/dynamics/compiler/planner.py` | 逐原子转换、配置签名和融合边界 |
| `pydyn/dynamics/compiler/codegen.py` | 有序 FP64 CUDA 生成、布局检查和启动 |
| `pydyn/dynamics/compiler/npt.py` | 按实际列表生成普通原子 MD 原生指令；文件名保留历史命名 |
| `pydyn/dynamics/_hybrid_execution.py` | 原生片段、局部 Python 交接和报告 |
| `pydyn/dynamics/_resident_execution.py` | 常驻状态与 NEP／原始静态 pyGAS 的连接 |
| `pydyn/dynamics/resident_api.py` | 公开的可选常驻力提供者注册和绑定 |
| `pydyn/dynamics/native/instruction_cursor.h` | 共用指令游标、暂停确认与失败状态 |

新的内置适配应声明原方法身份、状态需求、读写集合和请求时点，先校验后写入；编译／捕获只用独立临时数据。任何被捕获的输入都须持有到最后一次图执行完成。跨 CuPy/Torch/NEP 的流和所有权契约不因增加原生节点而简化。修改私有二进制接口时同步 ABI 并拒绝不兼容旧扩展。

### 7. 验证与性能验收

开发时先运行受影响测试；最终交付前运行一次全套。真实 GPU 测试在计算节点运行，使用当前 Python 环境配套扩展，并让子进程能够使用本作业 GPU。

```bash
python -m pytest tests/gpu_checks/native/test_operator_registry.py       --confcutdir=tests/gpu_checks/native -q
python -m pytest tests/ -q
```

新增适配至少覆盖：原始／准备路径相同初态对照、不同时间系数、准备无副作用、结构与注册失效、数组替换、几何通知顺序、未知节点阻断预取、失败后不重放。使用 cProfile 或调用计数确认原生片段未偷偷执行 Python `apply()`；不能只检查报告文字。数值对照保留现有容差，涉及力／virial 时同时检查科学定义和存储所有权。

性能比较使用独立初态和新进程，在同卡交替进行五组预热 20 步、计时 200 步的短测。完整步只在计时边界同步，分项探针、调用计数和时间线另跑，单列准备成本。记录真实求力、Python 交接、图提交与轨迹误差；五组均改善且中位数差超过两路径组间标准差的较大者才确认提速。数据放入忽略的 `benchmarks/`。本接口扩展没有新增融合性能结论，不恢复开发手册已记录的无收益方案。

### 可选执行适配器

由维护力实现的包同时提供普通 Python 力提供者和可选常驻适配器。普通
`ForceEvaluator` 路径使用提供者原有的运行依赖。适配器声明该提供者的哪些实例
配置可以交给 PyDyn 设备循环，并保持等价的求力和生命周期语义。运行方先加载
适配器，再调用 `prepare(backend="device")`。PyDyn 从注册表发现适配器，加载
可选包由调用方负责。

加载适配器时检查 `pydyn.dynamics.resident_api.RESIDENT_API_VERSION`。版本 `1`
支持共享邻居 NEP，并可附加原始静态 `pairs_v1` TorchScript 模型。若接口模块
缺失或版本不受支持，继续使用普通力提供者。设备准备还会检查与当前 CUDA/PyTorch
环境配套的可选数值扩展和 LibTorch 设备扩展、NEP 候选表 ABI、经检查的共享邻居服务、全三维 PBC，以及
支持的连续 FP64 状态和算子。在准备报告中查看 `execution_type` 和 `fallbacks`。

#### 注册示例

此适配器处理普通 evaluator 路由中的单个单位权重 NEP 分量，模型、hook 和分量
发布均为空。将已配置共享邻居的精确 `NEPForceModel` 实例传给 `make_evaluator()`，
让模拟使用返回的 evaluator 求力。

```python
from pydyn import ForceEvaluator, LinearCombinationForceModel, NEPForceModel
from pydyn.dynamics import SimulationHook
from pydyn.dynamics.resident_api import (
    RESIDENT_API_VERSION, ResidentBinding, register_resident_provider,
)

def matches(model):
    return (
        tuple(model.components) == ("physical",)
        and type(model.components["physical"]) is NEPForceModel
        and model.weights["physical"] == 1.0
        and not model.retain_component_energy
    )


def configuration_key(model):
    return id(model.components["physical"]), tuple(model.weights.items())


def build_binding(evaluator, model):
    return ResidentBinding(ForceEvaluator.from_model(model.components["physical"]))


def trusted_hook(hook):
    return False  # This physical-only binding accepts an empty hook list.


def make_evaluator(physical):
    if RESIDENT_API_VERSION == 1:
        register_resident_provider(
            LinearCombinationForceModel, matches=matches, binding=build_binding,
            key=configuration_key, hook_type=SimulationHook, trusted_hook=trusted_hook,
        )
    return ForceEvaluator.from_model(LinearCombinationForceModel({"physical": physical}))
```

#### 匹配与回退

`matches(provider)` 检查实例配置。对于力组合，应核对分量的精确类型和身份、权重、
求力语义及其他等价性前提。PyDyn 检查内置组合的原方法和属性，以及物理 NEP 的
原方法，适配器负责核对自己包内的类型语义。多个包可以注册同一提供者类型。公开适配器要求有且只有
一个匹配，内置适配器继续负责自己识别的旧配置，子类须独立注册。使用相同回调
对象重复注册为幂等操作，同一匹配回调改绑到其他工厂、键函数或 hook 契约会报
`ValueError`。`key(provider)` 用不可变且可安全比较的值记录匹配路由的分量身份、
方法身份和配置，随步推进的轨迹数据直接保留在运行时。准备签名只冻结实际路由
用到的注册项和键。无关提供者注册时计划继续有效，当前路由的配置变化后重新
调用 `prepare()`。

`build_binding(evaluator, provider)` 为普通 `ForceEvaluator` 和 `ForceRegistry`
的唯一提供者返回 `ResidentBinding`。`base` 是只含物理 NEP 模型的普通 evaluator，
`hooks` 是按模拟顺序列出的同一批 hook 实例。`trusted_hook(hook)` 检查精确注册类型
的支持配置和原方法。准备和后续校验可重复调用绑定工厂及资格探测，函数应保持纯粹。
`unsupported(sim)` 可以返回具体回退原因，`check_neighbor_service(service)` 与
`neighbor_parameters(service)` 提供经检查的共享邻居契约。续算后首次检查式求力可按
默认重建调度延迟创建共享服务的 Python 主邻居表，常驻计划仍然有效。实际重建调度
变化时，计划失效。外部配置缺少可用且唯一的注册匹配时，保留 Python 求力和生命周期
调用，受支持的数值节点可使用混合执行。内置适配器拒绝的配置走其原有的准备路径。

#### 静态模型与完成步生命周期

可选偏置绑定遵循现有的静态 `pairs_v1` ABI。`artifact` 提供原始 TorchScript 字节，
`history` 提供模型的 CUDA 张量状态字典，`cv_size` 提供正的 CV 维数。原生程序填入 `positions`、
`cell` 以及两列分别为中心和邻居的动态 `side_array`。程序在同一设备上校验有限 FP64 输出
`cv_now`、标量 `bias`、`(N, 3)` 的 `forces` 和 9 分量的 `virial`。virial 的顺序为
`xx, yy, zz, xy, xz, yz, yx, zx, zy`。静态模型的轨迹状态须显式保存在传入的张量中。
`key()` 冻结绑定配置，`model_signature()` 追踪完整序列化模型，`validate(execution)` 检查执行时的
集成约束。空模型和零 CV 维数对应仅有物理 NEP 的执行。沉积历史、使用其他输入输出
ABI 或依赖逐步 Python hook 的模型走经检查的路径。

`execution` 参数通过 `sim` 提供当前模拟，通过 `service` 提供经检查的共享邻居服务。
执行 `publish(execution)` 时，用 `committed_step` 读取完成步号，用 `committed_values()`
取得模型输出张量的独立副本。副本可在调用方当前设备对应的 Torch 流上使用。核心先使旧的
Python 力缓存失效，再调用公开绑定。适配器在 observer 之前发布独立持有的历史和公开结果，
并按正的 `log_interval` 调用 `write_logs`。

`publish_boundary(execution)` 在公开边界检查适配器的精确几何快照。若坐标或晶胞变化，
调用 `execution.refresh_at_current_step()`。PyDyn 校验计划、处理原生流和调用方流之间的
依赖，通过 `record_calls` 记录求值，并在当前步调用 `publish`。重算期间不推进模拟时间，
也不另行提交一条历史记录。原生刷新失败会锁定轨迹，须从保存状态重新恢复。

仿射参考回退在下个图节点前将返回数组写入 resident buffer，已获取的力包只使用
一次。chain helper 覆盖保留参考递推。CUDA 源码转换逐项验证目标文本恰好出现
一次，未知布局在 capture 前失败。温度 ramp 的链质量使用参考温度，子步使用当前目标。


## UFM 力模型契约

UFM 使用不可变的无序元素对参数，能量平移标志纳入参数缓存键。邻居表必须为
覆盖最大截断的半表，保留不同周期镜像，并只计算一次合法的自镜像边。未知提供者
保留索引、FP64 偏移、周期镜像和重复边检查；仅精确内置 `NeighborView` 可复用
当前几何的已检查数据。单元素快速路径仍先精确比较元素快照。能量平移不改变力
和 virial；此模型通过普通 ForceModel 协议运行，没有 TI 或动力学生命周期依赖。


## 线性力组合契约

组合属于 ForceModel 边界；ForceRegistry 仍按属性路由。固定分量及顺序，权重
只读并在完整步之间原子更新。缓存键包含全部权重和子模型参数键；系数更新、
外部完全失效和失败传播到全部子模型的结果缓存。按完整依赖声明决定精确缓存，
额外分量能量保留在构造时确定。调用下一模型之前复制当前子模型的借用数组，
再累加拥有独立存储的结果；校验分量及总量的 FP64 形状、设备和有限性。
fresh、批边界和失败传播覆盖每个子模型，包括零权重分量。可选集成通过适配器核对
确切组合的驻留资格，其他组合使用受检路径。ForceEvaluator 方法身份纳入 prepared
签名。

### CUDA 图捕获与循环资源回收

Python 提交图捕获时暂缓自动循环垃圾回收，避免旧 CuPy 分配的析构在捕获期间
调用 cudaFree、使新图失效。捕获体异常时终止捕获，随后恢复调用方原有的 GC
设置；begin/end 失败也恢复设置。预热、数值运算和捕获临时数组的所有权不变。


## 力评估器归属与可选组件重启

组件通过纯查询 `force_evaluators()` 声明持有的 evaluator；显式空集合不同于
缺少声明，旧的 `force_evaluator` 属性仍作为兼容来源。驱动器按对象身份
收集实际算子路由及系综、hook、updater 的声明，不猜测 updater 内部结构。
初始化按算子自身的 evaluator 验证属性。prepared signature 冻结归属方法
身份和路由，包括 opaque callback；`SimulationHook` 提供无状态默认方法。

`pygas.pydyn.PyGASForceModel` 同时是可加和的力模型和生命周期 hook。
缓存键跟踪力包代次。完整步的力包在沉积前产生，供下一步首个 kick 复用。
几何通知即使坐标不变也推进代次。完全失效会清除发布结果，随后由提供者
重新发布同一个力包。混合计划中的独立 pyGAS 提供者通过受检 Python 求值。静态驻留
适配器按同一力与 checkpoint 契约发布原生完整步力包。

StatefulComponent 是成对方法的可选协议。`pydyn.checkpoint` 保存稳定注册位置、
共享关系及独立拥有的可移植值，不导入 Torch 或偏置模块。各组件负责配置和
形状校验；NHC/MTTK 保留全部数组、dummy endpoint 和参考数据。加载任何组件前
核对布局与时钟，部分加载失败须重新恢复。payload 不含进程身份、指针或执行
计划。CheckpointWriter 的可选伴随状态先发布不可变文件，再原子发布清单，
使用 `allow_pickle=False` 并校验原子帧和组件状态哈希。该伴随状态补充
原子帧。`pygas.pydyn.load_checkpoint` 将完整偏置 MD 恢复到新的配置模拟，
并校验组合力路由和权重。

准备后的路由保持冻结。失败回调在受检边界执行，其方法身份纳入准备签名。


### GaN 偏置的外部对齐与计时边界

安装独立 pyGAS 后，使用 `tests/gpu_checks/sampling/nep_parity.py` 并显式传入
`--model`、`--library`、`--gpumd`、`--output`。该工具通过 pyGAS 自带脚本
生成 GPUMD 输入，并导出同一原始模型的 TorchScript/AOTI，
核对实际 GPU-Sampling 的 E/F/virial 和 CV 日志三列，并检查 PyDyn 精确续跑。
旧日志六位有效数字的输出精度与力包误差分别报告。

将已通过的输入目录传给 `tests/gpu_checks/sampling/lammps_parity.py`
（`--inputs`、`--model`、`--library`、`--lammps`、`--output`，可选
`--plumed-kernel`）。`--metal-pressure-factor` 应来自对应 LAMMPS 源码的
`force->nktv2p`，不能用新版物理常数重建旧可执行文件的 virial。每帧显式
PLUMED 距离图都须等于完整 MIC 截断图。偏置能量使用同帧 PLUMED COLVAR；
独立检查并报告原始 thermo 的时序，包括先 `getBias` 后 `performCalc` 的版本。

`tools/benchmark_native_execution.py` 记录实际执行覆盖，并分开记录
初始化、准备、预热和无探针的稳态 MD。使用相同初始数组、势、原始模型及工具链，
至少五对交替的新进程测量，核对最终状态与实际执行覆盖。报告空闲 GPU 检查、
中位数和跨次平均耗时的 P95；分配器数据不含原生 NEP，不能当作总峰值显存。
短工程测例不代表科学收敛，也不代表大型生产体系的吞吐。

可移植 WSL 工具显式接收调用者环境，按当前 Python 版本推导 site-packages。
核验报告记录实际安装的 PyDyn 和 pyGAS 版本或源码修订。

## 固定名义磁矩求场契约

`InterfacialDMIForceModel` 使用显式有向半镜像键及 s=m/固定名义磁矩的球外延拓。
精确缓存包含几何、自旋方向、名义磁矩/倒数和全部键/法向/D/mask 参数；公开入口
先验证再查缓存，失败清空结果。法向为极矢量，自旋/D/磁场为轴矢量，覆盖反射。

`EagerSOCMiaoForceModel` 持有冻结的模型。调用方传入的模块会深拷贝，
可信的 `model_file` 则从同一份字节缓冲区加载并计算检查点身份哈希。
每次均在 fresh 原始磁矩叶张量上开启梯度，包括调用方处于 no_grad/inference 模式时。禁止复用含 mi/si/几何派生量的
字典或已消费计算图。保留原模型的内部特征定义，读取完整 `magnetic_forces_p`，
复制为独立 FP64 输出，再乘固定名义磁矩一次形成 SPIN_TORQUES。禁用结果缓存。
近邻保留自身几何安全检查，未知提供者须声明 full/cutoff 并通过完整数据验证。
验证后的边用当前 FP64 坐标和笛卡尔镜像偏移按模型截断筛选，保留原顺序与不同周期镜像。

`MiaoForceModel(..., spin=True)` 在每次 TorchScript 模型调用内禁用 JIT 优化。
方向、几何与完整磁力请求共享自旋特征。预热优化可能省去磁矩长度的径向梯度，
而后续的 `magnetic_forces` 请求需要该梯度。退出模型调用时恢复调用方的 JIT 设置。

SIB 保留两次场请求和独立预测状态。`SpinExtension.copy()` 分别复制方向、大小及
倒数，保持非单位中间态和名义磁矩精确值。子类构造函数仍通过 `spins=` 接收当前
磁矩。标记位点保留几何，名义磁矩和方向恒零。
本次接口不提供原子力/virial 路由。

测试位于 `tests/test_interfacial_dmi.py` 和独立 real-Torch 目录：
`python -m pytest tests/gpu_checks/spin_fields --confcutdir=tests/gpu_checks/spin_fields -q`。
常规测试通过子进程调用后者，避免共享 Torch mocks。覆盖完整梯度、原始磁矩有限差分、
径向场、名义磁矩缩放、时间步收敛、O(3)、置换、输入/计算图/实例独立性、缓存及 marker。
可选真实 HOTPP 测试使用相同权重和独立 ASE 近邻/FP64 对照。
`tools.validate_spin_fields` 接受外部已加载模型及 ASE full 标签，明确记录 Tesla
换算，将拟合误差与适配误差分开，仅做至多 8 步的验证。

### 完整驱动器检查点格式

[English](developer_manual.md#complete-driver-checkpoint-format)

`Simulation`、`MonteCarlo` 和 `Minimization` 通过
`pydyn._driver_checkpoint.CheckpointDriver` 共享完整检查点入口。NPZ 格式保存
带类型的 JSON 记录、单位、驱动器种类、全局完成步或 sweep 计数、科学配置、
完整的核心 State 数组及各驱动器的进度状态。读取使用 `allow_pickle=False`。
外部模型路径和可执行类由调用方配置的对象决定。输出配置和目标运行长度
独立于科学配置签名。

标量温度和 FIRE 的实数控制参数按精确数值匹配，支持等值的 Python 和 NumPy 标量。
数组仍校验 dtype，整型控制参数和布尔标志仍校验类型。

回调状态使用相同的配对导出和载入协议。校验有状态回调的相对注册顺序与调用间隔，
共享对象只恢复一次。恢复后，驱动器在打开每个输出写入器前为其预留分段，
包括经观察器列表添加或由 `attach()` 包装的写入器。写入器关闭后再打开时沿用同一分段。
FIRE 先初始化观察器再加载其状态，
首次运行时沿用已初始化的观察器。普通函数可以使用外部输出目的地；若函数持有影响积分的隐藏历史，
应由支持检查点的组件管理该历史。

发布时在目标目录写入临时文件，关闭后用 `os.replace` 替换目标文件。
周期保存发生在生命周期回调和观察器执行后的完整边界，使用全局计数，
跨恢复和连续多次 `run()` 生效。MD 驱动器将周期运行切分至下一保存步，
使 native 和 prepared 执行可以发布同一个边界。恢复先校验格式、单位、
驱动器种类、科学配置和核心布局，再写入状态。MD 适配器核对时钟、算子系数及
组件注册位置和共享关系，独立构造缺少的内置链模板，并就地恢复已注册对象。
一旦开始写入状态，后续失败将锁定驱动器，须用新配置的实例重新尝试。

力模型签名描述配置和属性路由。内置提供者使用精确类的方法，自定义提供者
显式实现 `checkpoint_identity()`，返回字符串键、标量、列表和实数或布尔
NumPy 数组组成的可移植数据。自定义提供者须标识决定力的配置，子类须自行
声明身份。组合记录有序的组件名和权重。NEP 和 HotPP 的文件加载适配器
对实际载入的字节计算哈希。DPA4C 使用适配器的产物哈希与执行身份。内存传入
的 eager 模块声明前向配置，参数和
buffer 分别按形状、数据类型及内容哈希标识。力缓存、近邻容量和后端求值次数
属于临时状态。需要保存运行状态的适配器提供成对的
`state_dict(state, conditions)` 和
`load_state_dict(payload, state, conditions)`，其中包括下一次使用会影响科学
结果的已提交偏置力包。
遍历科学配置时，记录通过注册表和组合模型访问的各个物理力模型。共享模型的历史
只存一份，加载前校验其路由槽位。兼任偏置 hook 的模型沿用组件状态。携带额外
物理模型历史的文件使用 v2，使旧版读取器能明确拒绝；v1 已能完整表示的轨迹仍使用 v1。

内置驱动器的进度包括 MD 时间、扩展和组件历史、SIB 噪声流、
MC 采样尝试流和计数，以及 FIRE 的速度、混合系数和正功计数。恢复 CUDA
随机流要求 CuPy 版本和随机数发生器布局相同。自定义随机组件须为所持有的随机流提供可移植状态。新实例从检查点恢复时
跳过启动初始化。prepared plan、native graph 指针和运行时句柄由常规执行
接口重新建立。科学状态成功恢复后才预留观察器分段。内置文件写入器使用排他的同级路径预留。自定义观察器或 hook 可通过
`start_output_segment()` 接入。

#### 扩展检查点支持

`pydyn.checkpoint.read_checkpoint_frame()` 从 v1 或 v2 驱动器检查点中仅读取公共
原子帧和步数。分析路径只依赖 NumPy，转换为 ASE 对象时再导入 ASE。采用相同核心
`State` 的新系综可直接使用这个接口提取原子帧。

在 `Simulation` 下精确续跑时，沿用 MD 适配器和现有算子的保存协议。新增的自定义
系综或算子用 `checkpoint_config()` 声明科学参数。无历史的组件声明
`checkpoint_stateless = True`。持有历史的组件（包括持有随机流的组件）实现
`state_dict(state, conditions)` 和 `load_state_dict(payload, state, conditions)`。
在新建的驱动器上预先注册所需的状态扩展。若扩展通常在初始化时创建，也可以在适配器中
补上恢复时准备扩展布局的逻辑。

步进方式不同的新驱动器可以复用 `CheckpointDriver` 和 NPZ 格式。由
`_checkpoint_adapter()` 提供 `configuration`、`collect` 和 `restore`，分别
描述配置、收集进度和恢复进度。在回调和延迟力检查均成功完成的步边界发布检查点。
用新进程恢复，再将第一个续跑步与连续运行对照。

### HotPP 常驻执行

用 `python -m tests.gpu_checks.hotpp_without_native` 在禁止导入 `hotpp.native_cuda` 的进程中检查图重放、诊断和重启。
联用独立 pyGAS 的 Native CUDA 专项可单独运行
`python -m pytest tests/gpu_checks/sampling/native_cuda_hotpp.py --confcutdir=tests/gpu_checks/sampling`。

flash、fused 和 native_cuda 均可显式启用 `compensated=True`。为兼容旧版 HotPP，
仅在开启时向推理实例传入此关键字。常驻执行签名固定该选项。
关闭时保留旧的物理模型标识和检查点字段，存档中缺少此字段表示关闭。
native_cuda 的径向求值可选择直接计算（`False`）或插值（`"inline"`）。
普通与常驻私有实例均须与配置一致，两种模式不能交叉恢复。

可选 LibTorch 扩展声明 `hotpp_replay_abi = 1`。仅原始 OptimizedMiaoForceModel、
匹配的共享全向视图、固定缓冲区的短程 FP32 推理、分散补边和提供
`raw_cuda_graph_exec()` 的图可以进入原生路径。native_cuda 通过 `fresh_native()` 共享冻结权重，
持有独立的推理实例、输入、输出和可执行图。每个运行段启动前核对原生图句柄和缓冲区地址。
Torch 图后端沿用独立推理实例。两种后端均在独立几何上捕获图。
C++ 保留图的所有者，释放前等待最后一次重放事件完成。观察器可另用常规推理图。

Native CUDA 的坐标和镜像偏移须匹配捕获图的几何精度。旧版使用 FP32；
FP64 需要 `hotpp_geometry64_abi = 1`，普通回放和原生桥接都使用对应精度的打包内核，
在模型计算相对位移之前保留双精度。安装 wheel 后，在源码目录外用 `python -I`
运行 `tests/gpu_checks/installed_hotpp.py`。所有目标均检查 Native CUDA，仅 SM80 及以上
额外检查编译版 Flash。无卡可用 `bash tests/hotpp_install.sh` 验证配置选择。
交叉编译成功不能证明对应卡上的运行兼容性。

原生近邻服务按当前坐标、晶胞和整数镜像以 FP64 计算距离，按候选顺序筛选严格小于截断的边，
常规路径回读边数。不带偏置的 native_cuda 常驻路径可使用 `hotpp_native_bridge_abi = 1`，
在原有检查位置分别合并动量和质量、几何及输出状态。每个候选边最多贡献一条物理边，
当本次候选总数不超过容量时，打包内核可在设备读取前缀和。否则仍在写入任何图输入前
回读并检查实际边数。`hotpp_count_readbacks` 记录成功完成打包且回读边数的次数。
采样继续使用原有接口。所有空位都用截断外自环填充。部分推进后如遇错误，须从新实例恢复。

独立的 `hotpp_cell_cache_abi = 1` 提供 `hotpp_cell_hits` 和 `hotpp_cell_refreshes` 计数。
每次更新力都检查坐标和晶胞的有限性。将当前晶胞的九个 FP64 分量逐项与上次经主机
验证的独立副本比较，完全相等时才复用晶胞、逆矩阵、高度和设备逆矩阵。任一变化都
重新检查行列式、条件数和逆矩阵。Verlet 失效判据始终基于上次邻居重建的参考几何。
添加偏置前把能量、力和所需维里复制到轨迹独立持有的 FP64 缓冲区。数值和邻居检查保留主机回读。
`hotpp_replays` 单独记录实际模型重放次数。模型身份和推理选项参与续跑检查，重新准备时可增加边容量。

在已安装匹配的 HotPP 源码、独立 pyGAS 和 PyDyn 原生模块的 CUDA 环境中运行
`python -m pytest tests/gpu_checks/hotpp_resident.py --confcutdir=tests/gpu_checks -q`。
工程测试生成模型权重，用独立 ASE 邻居和 FP64 模型计算作参照。
