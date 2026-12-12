# H–He 液体的各向同性 NPT 模拟

[run.py](run.py) 用 MTTK NPT 同步缩放三个方向，保持晶胞形状，去除质心动量。
温度单位为 K，目标静水压单位为 GPa，正值表示压缩。
程序要求 HotPP Flash 原生常驻执行，准备报告不匹配时会退出。

## 运行条件

- Linux 或 WSL、CUDA、匹配的 PyTorch 和 CuPy，PyDyn 需构建原生 NPT 模块及带 HotPP replay ABI 1 的 LibTorch 模块。参见[用户手册](../../../docs/user_manual_zh.md#加速-hotpp-简明教程)。
- 准备可信的完整 HotPP eager 模型和三维全周期 H–He 结构。程序直接读取输入结构，不自动扩胞。模型用 `torch.load(..., weights_only=False)` 加载，只运行可信的模型和任务目录。
- 使用支持 `backend="flash"` 的 HotPP 版本。默认开启 `radial_table="inline"` 与 `compensated=True`，可分别加 `--no-inline-radial`、`--no-compensated` 关闭。生产前应对自己的权重和代表性构型核对能量、力和维里，确认温压与密度属于势的适用范围。

## 从新任务开始

从 PyDyn 源码根目录运行。输入路径和物理参数由调用者提供。下例 0.1 fs 步长下先运行 10 ps 的平衡段，检查后再进行 100 ps 的生产段。这些长度仅演示流程，请根据体系的弛豫和统计误差调整。

```bash
driver=examples/dynamics/npt-hotpp-hhe/run.py
out=workspace/hhe-npt-01
python "$driver" --model model.pt --structure POSCAR_6400 \
  --temperature-K "${T_K:?set temperature in K}" --pressure-GPa "${P_GPA:?set pressure in GPa}" \
  --dt-fs 0.1 --equil-steps 100000 --production-steps 1000000 \
  --t-tau-ps 0.1 --p-tau-ps 1.0 --seed 1234 \
  --log-every 200 --traj-every 1000 --checkpoint-every 5000 \
  --outdir "$out" --stop-after-equil
```

新任务要求输出目录不存在。启动时按目标温度随机生成动量，不使用结构文件中的初速度。
`--stop-after-equil` 在平衡段末尾存档退出。检查 `thermo.csv` 中的温度、压力、密度和扩展能量随时间的变化，比较分块平均值及漂移。达到设定步数并不证明采样已平衡。

```bash
# 如果还需要平衡，在进入生产段前将平衡总数增加至 200000 步。
python "$driver" --outdir "$out" --resume --equil-steps 200000 --stop-after-equil

# 确认平衡后开始生产，或从最新存档继续未完成任务。
python "$driver" --outdir "$out" --resume
```

- `--production-steps` 是跨作业的生产总步数，续跑时只能增加。用 `--max-steps N` 限制本次作业最多推进的步数。每次需要在平衡终点等待检查时都要传 `--stop-after-equil`。
- 不传 `--stop-after-equil` 时自动跨越平衡终点，恒温链、压强控制和原子动量连续，生产步数从下一步起算。输入已充分平衡且接受重新采样初始动量时可选 `--equil-steps 0`。
- 进程收到 SIGTERM、SIGINT 或 SIGUSR1 后在下一段完整步结束时存档退出，每段最多 500 步。须为编译、当前段和文件写入预留时间。强制终止时只能从上一个完整存档继续。同一任务目录只允许一个写进程。
- 近邻 skin 默认 0.5 Å，图容量按准备时的物理有向边数预留约 20%。高压收缩可能使邻居增多。超限后用 `--resume --edge-capacity N` 增大**全体系有向边总容量**。如果尚未产生存档，请指定新目录重启。容量调整会重新捕获图。

## 文件和续跑

`config.json` 记录输入路径和任务设置。`latest.npz` 是原子替换的完整存档，含原子、热浴和压强控制状态。重启时重建执行计划，沿用原有参数。移动任务时可重新指定相同模型和结构的路径。

每次启动在独立的 `part-*` 目录写入以下文件。

| 文件 | 内容 |
|---|---|
| `run.json` | 起始步、设备、输入哈希、Flash 层号、执行路径和边容量 |
| `thermo.csv` | 全局步、阶段、生产步、时间、瞬时温度与压强、体积、密度、势能、动能、物理总能量、扩展能量。能量为全体系 eV。日志时通过公共力接口读取能量和维里，可能触发独立的诊断图捕获。 |
| `equil-end.npz` | 该段到达平衡终点时额外保留的完整存档 |
| `production.extxyz` | 只在生产段按生产步数间隔和生产终点保存坐标、晶胞、时间及步数 |
| `last.extxyz` | 正常完成或主动暂停时的末帧，动量已转换到 ASE 单位 |
| `status.json` | 本次正常结束或主动暂停的状态与最终步号 |

使用 NPZ 恢复，不能用 XYZ 代替完整存档。遇到掉电等强制中断时，旧分段可能比最近一次完整存档更长。合并输出时，以新分段 `run.json` 的 `start_step` 为界，舍弃此前分段中超过该步的记录。统计时筛选 `phase=production`，需要等间距数据时再按 `production_step` 筛除暂停或终点产生的额外日志行。
