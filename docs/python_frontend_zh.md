# PyDyn Python 前端参考

本文面向“用 Python 组装模拟，在支持的后端高效运行”的工作流。PyDyn 的前端仍是自己的 `Simulation`、`State` 和算子接口；ASE 用于结构构造、文件读写以及可选的 Calculator，未替代 MD 驱动。可直接执行的示例见 [Jupyter notebook](../examples/notebooks/md_frontend.ipynb)。

## 安装与启动

在已安装 PyDyn、ASE、与设备相配套的 CuPy/CUDA 环境中安装 notebook 依赖：

```bash
python -m pip install jupyterlab ipykernel matplotlib
python -m ipykernel install --user --name pydyn --display-name "Python (PyDyn)"
python -m jupyterlab examples/notebooks/md_frontend.ipynb
```

选择 `Python (PyDyn)` kernel。在集群上，kernel 必须位于已分配的 GPU 计算节点；在登录节点打开网页不代表 kernel 已获得 GPU。项目不在 notebook 中硬编码队列、个人路径或安装命令。

默认 notebook 使用生成的 32 原子 Cu 晶体和 EMT 势。EMT 在 CPU 上求力，PyDyn 状态和积分依赖 CUDA 与 CuPy。可选 NEP＋sampling 路径需要提供 `pygas.pydyn` 接口的独立 pyGAS、匹配环境的 CUDA PyTorch 和 NEP 动态库。[采样安装手册](user_manual_zh.md#原生-pygas-采样)

## 一次模拟由哪些对象组成

| 对象 | 职责 | 示例 |
|---|---|---|
| `State` | 当前坐标、动量、质量、晶胞和扩展状态 | `State().from_atoms(atoms)` |
| 力模型和 `ForceEvaluator` | 求能量、力、virial，并管理提供者请求 | `ForceEvaluator.from_model(physical)` |
| `SimulationContext` | 温度、压力调度和约束 | `target_temp=300.0` |
| 系综／算子 | 定义积分顺序和时间系数 | `MTTKNPT(...)` |
| `Simulation` | 初始化、准备、运行和生命周期 | `Simulation(state=..., ...)` |
| observer／回调 | 在完成步后记录、分析或交互 | `sim.attach(record, interval=100)` |

使用关键字参数和带单位的变量名，避免连续位置参数使数值含义不清。PyDyn 的 `dt`、恒温和恒压阻尼时间使用 ps；`1 fs = 0.001 ps`。坐标与 cutoff 使用 Å，温度使用 K，压力通过 `TargetStress(..., unit="GPa")` 显式指定单位。

```python
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import Simulation, MTTKNPT, BarostatConfig, MaxwellBoltzmannDistribution

# state 和 evaluator 由上表中的状态／力模型步骤创建。
context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 0.0, "y": 0.0, "z": 0.0}, unit="GPa"),
    constraints=[],
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig.iso(p_tau=1.0),
    force_evaluator=evaluator,
)
sim = Simulation(
    state=state,
    context=context,
    dt=0.001,
    initializer=[MaxwellBoltzmannDistribution(target_temp=300.0)],
    ensemble=ensemble,
)
```

以上片段说明接口组合；完整输入创建、运行和资源清理都在 notebook 中。它的温压和时间步是短测参数，实际体系仍需独立验证。

## 自定义周期回调

```python
records = []

def record(simulation):
    records.append({
        "step": simulation.step_count,
        "time_ps": simulation.time,
        "temperature_K": float(simulation.conditions.get_temperature(simulation.state)),
    })

registration = sim.attach(record, interval=100)
```

`callback` 必须可调用，签名为 `callback(sim)`；返回值忽略。额外参数可用闭包或 `functools.partial` 绑定。间隔必须是正整数，不接受 `True`、0 或负数。这里不完全复制 ASE 的调用签名：PyDyn 明确传入当前模拟对象。

- 首次调用发生在第 `interval` 个完成步，不自动观察第 0 步。需要初态记录时，先 `sim.initialize()`，再显式调用 `record(sim)`。
- 多次 `run()` 共享总步数。例如 `interval=3` 时，`run(2); run(5)` 在总步数 3、6 调用。
- 到期回调按注册顺序执行。每一步的顺序是积分与约束、更新时间和步数、updater、采样提交、observer。
- `attach()` 返回一个 `CallbackObserver` 注册对象。可通过 `sim.observers.remove(registration)` 移除；准备后的模拟需要重新 `prepare()`。
- 回调函数持有的文件等资源由调用者管理；`attach()` 不代理被包装对象自己的 `initialize()`／`finalize()`。带生命周期的 observer 继续放在 `observers=[...]` 中。

通用、准备和常驻路径共用已知间隔判断。常驻后端运行到最近一个到期事件再交给 Python；显式注册的自定义函数不再因为函数未知而每步返回。直接放入 `sim.observers` 的未知 callable 仍逐步调用，其内部可以自行判断间隔，以保持旧行为；仅添加一个 `interval` 属性并不声明可跳过调用。覆盖内置 observer 调用方法同样保留逐步行为。

## 回调读取与修改状态

```python
snapshots = []

def keep_frame(simulation):
    snapshots.append(simulation.state.copy())

sim.attach(keep_frame, interval=100)
```

常驻模式下 `sim.state` 对象保持身份，其数组是实时视图。保存数组历史使用 `.copy()`，保存完整状态使用 `State.copy()`；直接把 `sim.state.r` 放入列表可能得到不断变化的视图。准备、清除或重新绑定后，旧裸数组引用不保证代表当前状态。

```python
def rescale_momenta(simulation):
    simulation.state.p *= 0.999
    simulation.invalidate_caches({"p"})

# 这是改变动力学的干预示例，不是默认的温控设置。
# sim.attach(rescale_momenta, interval=100)
```

在回调或公开运行边界修改数据时，通知受影响缓存；不知道修改范围时用 `sim.invalidate_caches()`。常驻后端在回调后验证并发布修改，同布局替换数组会在边界导入。形状、dtype、设备、原子种类、PBC、算子和模型配置变化不能当作普通数值更新，须重新准备。禁止从其他线程或流并发改写状态。

observer 是完成步边界，不是任意半步插入点。改变积分算法用算子、hook 或 updater；当前原生后端对不支持的自定义逻辑会报告回退。采样历史仍由 pyGAS 管理，不应在 observer 中手工重复提交。

## 准备与执行

| 调用 | 含义 |
|---|---|
| `sim.run(nsteps)`，未准备 | 通用 Python 路径 |
| `sim.prepare()` | `backend="auto"`，准备可用分派与局部优化 |
| `sim.prepare(backend="device")` | 请求可用的常驻设备／原生路径，以报告为准 |
| `sim.step()` | 完成一步及其 updater、提交和 observer |
| `sim.prepare(optimize=False)` | 清除计划并保留当前轨迹状态 |
| `sim.finalize()` | 关闭 observer 和生命周期资源 |

```python
try:
    report = sim.prepare(backend="device")
    print(report["execution_type"], report["fallbacks"])
    sim.run(1000)
finally:
    try:
        sim.prepare(optimize=False)
    finally:
        sim.finalize()
```

未初始化的模拟在准备时执行正常初始化，其余编译和预热使用独立数据，不推进轨迹。报告保留字典形式，包含实际 `backend`、`execution_type`、优化与回退片段、Python 边界、内存范围及准备时间。`resident` 表示原生计算循环可以分段运行，不代表没有 observer、回读或 CPU 参与。

准备冻结算子结构、时间步、路由、布局及回调注册。新增、移除或替换回调，修改注册间隔或可识别的调用实现后，应在下一次执行前重新准备。回调返回后也会检查；回调内部改变冻结结构会停止本次执行，不会静默使用旧计划。函数闭包中积累的记录等运行数据不会被冻结，也不会深度追踪任意 Python 闭包内容。

需要连续吞吐时使用 `run(nsteps)`；每步单独调用 `step()` 会重复入口检查和交接。读取 GPU 标量、写文件及复杂回调都有实际成本，稀疏回调可以减少交接频率。这里不为增加回调后的吞吐作未经测量的承诺。

## 原始 NEP＋pyGAS 产物

在 notebook 的参数单元设置 `PROFILE = "nep_sampling"` 和实际文件路径。两个 profile 默认使用 `backend="auto"`。以下是单 CV 静态模型的 `sampling.json` 示例。

```json
{"mode": "static", "cv_size": 1, "neighbor_rc": 3.0, "max_neighbors": 64, "log_interval": 100}
```

数值必须符合你的模型。全三维 PBC、FP64、右手晶胞、严格大于两倍采样 cutoff 的晶胞高度和有效邻居容量要求仍有效。模型文件决定 CV 与偏置参数，notebook 不根据文件名猜测模型类型，也不重写 umbrella 公式。

`NEPForceModel` 加载物理模型，`pygas.pydyn.PyGASForceModel` 加载采样模型。
`SharedNeighborList.bind` 合并近邻搜索请求，PyDyn 的 `LinearCombinationForceModel`
和 `ForceEvaluator` 组合物理与偏置力，同一个 bias 通过 `hooks=[bias]` 管理生命周期。
如环境已安装匹配的原生扩展和独立 pyGAS 适配器，可选 `backend="device"`。
符合条件的单位权重 NEP 与静态 TorchScript 组合可驻留执行，其他组合保留受检 Python
边界。以准备报告为准。见[构建与资格条件](user_manual_zh.md#静态-torchscript-的实验性驻留执行)。

## 保存与续算

`TrajectoryWriter`、普通 `CheckpointWriter` 和 `state.to_atoms()` 输出原子结构。
采样任务可用独立 pyGAS 的检查点同时保存 NPT 链与采样历史。

```python
import hashlib
from pygas.pydyn import save_checkpoint, load_checkpoint

physical_id = "NEP:" + hashlib.sha256(NEP_MODEL.read_bytes()).hexdigest()
save_checkpoint(sim, OUTPUT / "checkpoint.pt", physical_id=physical_id)
```

恢复时，重新创建相同配置的 State、力模型、bias、系综和 Simulation，使用 `initializer=[]`，不要先调用 `initialize()` 或 `prepare()`。随后执行：

```python
load_checkpoint(fresh_sim, OUTPUT / "checkpoint.pt", physical_id=physical_id)
fresh_sim.attach(record, interval=100)
fresh_sim.prepare(backend="auto")
fresh_sim.run(100)
```

续算要求 pyGAS 模型身份、物理势、时间步、系综和组合力配置一致。恢复后重新注册回调并准备 PyDyn 执行后端，结束时按前述方式清理资源。采样轨迹运行失败后，使用新的模拟对象从已成功写入的检查点恢复。
