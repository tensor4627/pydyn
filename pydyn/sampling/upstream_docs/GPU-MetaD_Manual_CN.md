# GPU-MetaD 中文手册

## 介绍
GPU-MetaD 是基于 GPUMD 开发的增强采样动力学插件。支持多种增强采样方案，如伞采样、元动力学采样等。

GPU-MetaD 控制程序 **pygas** 通过 Python 编写，主要使用库为 PyTorch。与 GPUMD 通过 libtorch-c++ 链接。

## 安装与使用
程序安装与使用包含两个部分：
1. 包含 GPU-MetaD 接口的 GPUMD 程序编译（下称 GPUMD-Sampling）
2. Python 控制程序 pygas 的安装

### GPUMD-Sampling 的安装
#### 从源码编译
使用我们提供的 `CMakeLists.txt`，您可以方便地从源码编译。  
您需要下载与本地工作环境的 PyTorch 版本一致的 libtorch-c++，并修改 CMakeLists 中对应的路径：

```cmake
# Set the libtorch path
list(APPEND CMAKE_PREFIX_PATH "path/to/your_libtorch")
```

我们推荐使用 CMake ≥ 3.18 版本以及支持 C++17 的 gcc/nvcc 进行编译。  
下载分支后，可按如下步骤编译：

```bash
cd src
mkdir build && cd build
cmake .. && make -j8
```

对于 4.0 以后的 GPUMD 版本，第三代计算能力的 GPU 可能逐渐失去某些函数支持。建议选择更高计算能力的编译方案。

### pygas 的安装
您可以直接从 GitLab 仓库获取对应包：

```bash
git clone https://gitlab.com/tensor4627/pygas.git
pip install -e .
```

### 制作控制增强采样流程的脚本
pygas（Python GPU-sampling Assembling Script）是制作增强采样流程脚本的主要程序。主要组成如下：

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

`base/` 文件夹包含各种增强采样计算模块，包括 CV（colvar.py）、Bias（bias.py）、SwitchFunction（switch.py）等。  
`example/` 文件展示了如何通过继承 combine 基类实现增强采样的例子。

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
        "sigma":torch.tensor([0.2,0.15]), # 单位问题，需要调整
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

我们使用 **ASE** 接口读取和处理原子数据。请确保原子结构与实际模拟一致，除非 CV 设计非常鲁棒。

配置采用字典形式（推荐方式），各计算模块支持 `from_dict` 方法获取数据。通常只需修改：
- **cv_size**：多维 CV 的最终形状，例如配位数 + 体积设为 2
- **valuable_bonds_number**：需考虑的原子键对，例如所有碳碳键 `[[6,6]]`，只考虑 C–O 键 `[[6,8],[8,6]]`

其他关键配置：
- **CN**：配位数 CV，由 `CoordNum.from_dict` 解析，需要 switch function（此处使用 rational）
- **Volume**：CV 可按单位缩放
- **MetaDGaussianBias**：普通 MetaD 高斯沉积势，可为每个 CV 设置 sigma、权重和 scale，如不希望对体积施加 bias，可设置 scale=[1,0]
- **FlexibleWallBias**：限制 CV 区域的二次势，`lb/ub` 为上下界，`lk/uk` 为强度，`lstep/ustep` 控制移动（未使用可设为 0）

```python
class MultiCVMetaD(TorchMetaD):
    def __init__(self, dicts):
        super().__init__(dicts)
        # NeighborList
        self.neighbor = PCVectorTypesFilter.from_dict(dicts)

        # CV
        self.cn = CoordNum.from_dict(dicts)
        self.vol = Volume.from_dict(dicts)

        # SwitchFunc
        self.swcn = Mean()

        # Bias
        self.metad = MetaDGaussianBias.from_dict(dicts)
        self.cnwall = FlexibleWallBias.from_dict(dicts)

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        # 获取 typewise neighbor_list
        pcvector, side_array = self.neighbor.forward(pos, cell, side_array)
        
        # 计算 CV
        cn = self.cn.forward(pcvector, side_array)
        cn_mean = self.swcn.forward(cn)
        vol = self.vol.forward(cell)
        
        # 组合 MultiCV
        now_cv = torch.stack((cn_mean, vol), dim=0).reshape(-1)
        cv_save = now_cv.detach().clone()
        
        # 计算 Bias
        bias = self.metad.forward(now_cv, cv_traj) # +0*cell.sum()+0*pos[0,:].sum() for unused parameter
        return bias, cv_save
    
model = MultiCVMetaD(multiConfig)
model.eval()

path = "example/GASCVModel-CarbonCD.pt"
scripted_model = torch.jit.script(model)
scripted_model.save(path)
```

在 `MultiCVMetaD.__init__` 中定义各种 CV 和 Bias，通过 `multiConfig` 初始化。  
在 `_cal_bias` 中完成 CV 计算与组合，并传递给 Bias，同时附加坐标和晶格的 0 梯度项。  
最后保存 `.pt` 脚本文件。

### 将脚本加入 GPUMD-Sampling 流程中
GPUMD-NEP 需要读取：初始结构 `model.xyz`、参数脚本 `run.in`、力场文件 `nep.txt`。  
MetaD 只需在 `run.in` 中加入：

```
MetaD model.pt GAScfg.yaml
```

第二项为脚本文件，第三项为 GPU-Sampling 所需输入参数。

示例 `GAScfg.yaml`：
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

配置说明：
- **cv_storage_interval**：高斯峰存储频率（对应 PLUMED 的 PACE）  
- **cv_size**：与 pygas 中一致  
- **n_atoms**：与 `model.xyz` 第一行一致  
- **max_cv_nums**：最大高斯峰数，确保与 cv_storage_interval 的乘积大于总模拟步数  
- **cv_change_interval**：CV 更新速率，普通 MetaD 通常设为 1

邻居列表配置：
- **neighbor_rc**：截断半径  
- **neighbor_1~neighbor_2**：原子序号范围，左闭右开，-1 表示全局

程序配置：
- **debug_interval**：0 为正常运行，1 为 debug 模式，输出 CV 中间信息

### 输出和处理
默认情况下，CV 轨迹存储于 `GASCVlog.txt`：
- 第一列：bias  
- 后续列：CV 值  
- 最后一列：平均偏置力

沉积高斯峰存储于 `GASGaussian.txt`，规则同上，仅少最后一列偏置力。  
可从已有 `GASGaussian.txt` 续算，需保留对应 `restart.xyz` 文件，并修改 run.in：

```
MetaD model.pt GAScfg.yaml GASGaussian.txt
```

我们提供统一模板，可一站式生成 NEP 力场误差分析、CV 波动图绘制及势能面重建。详情请参见文章链接。


## GUI
当您下载了 pygas 源码并切换到含有 GUI 的分支时，您可以使用 GUI 配置增强采样模拟脚本。
您首先需要进入仓库根目录并在一个可以运行 pygas 的环境下 `pip install -e .`

直接使用 `pygas gui  --open` 即可启动图形界面
