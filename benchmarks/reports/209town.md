# 209town Bundle Adjustment 技术评测报告

## 摘要

本报告评估 CUDA BA 求解器在 InsightAT 导出的 209town 快照上的求解质量与运行时间，并用单独生成的合成数据观察规模增长趋势。真实快照实验与合成压力测试使用不同输入，结果分开统计。

| 实验 | 核心结果 | 解释 |
| --- | --- | --- |
| 209town 快照 · CUDA Schur FP32 Graph | 通过 417/417 个快照，P50/P90/P95 = 25.99/84.04/91.90 ms | 417 个 BA 子问题；CUDA 时间包括输入打包、分配、求解和写回 |
| 209town · InsightAT 原生 Ceres | 双方均成功完成 417/417 个对照快照，逐快照 Ceres / CUDA 耗时比 P50 为 8.47× | Ceres Total 与 CUDA 计时边界不同，详见实验设置 |
| 全局 BA · 209 张影像 | 7 个快照，cuda-ba 耗时中位数 66.84 ms，默认 Ceres 耗时中位数 830.48 ms，稀疏 Ceres/cuDSS 耗时中位数 888.39 ms | 每次求解的三维点数、观测数和 Ceres 后端见第 5 节 |
| 209town · 观测最多的快照 | `ba_000413`：1,132,942 观测；CUDA 22.70 ms，Ceres 639.80 ms | BA 类型：固定相机逐点精化 |
| 少影像、无焦距先验 | 3 张影像的快照 `ba_000004`，Ceres 焦距漂移 +8.14%；50 步时 ba_000004 默认差值 Full/Schur +1.837%/+1.314%；收紧 CG 后最低为 +0.121%/+0.122%；300 步时最大 CUDA/Ceres 目标差 +0.000052% | 长预算结果支持弱可观测解释；有限 LM/PCG 预算仍有收敛差异。缺少真实焦距真值，不能判断绝对焦距误差。 |
| 合成规模压力测试 | 240,000 → 3,840,000 观测；CUDA Schur 41.3 → 942.8 ms；相对 Ceres DENSE_SCHUR + CUDA 的加速比 22.7× → 62.6× | 加速比随规模变化；这是独立生成的 Brown 场景，不能直接外推到 209town。 |

## 1. 问题定义与数据

Bundle Adjustment（BA）联合估计相机位姿、相机内参和三维点，使观测到的二维特征位置与三维点经相机模型投影后的像素位置尽量一致。一个重投影观测由相机索引、三维点索引和二维像素坐标组成。快照还包含固定变量、先验、损失函数和参考结果；回放器按快照内容构造问题。

| 数据项 | 规模 | 说明 |
| --- | --- | --- |
| 209town 原始影像数 | 209 | 源航拍数据规模 |
| 快照目录 | `benchmarks/data/209town/ba_snapshot/run_20261129_095516_54481` | InsightAT 导出的 BA snapshot run |
| 导出 BA 快照数 | 417 | 每个快照保存重建流程中的一次 BA 调用 |
| 合成规模数据 | 300–4,800 相机；30,000–480,000 点 | 单独生成的 Brown BA 压力负载，见第 6 节 |

**数据来源与快照语义。** 209town 是一次无人机航拍重建数据，InsightAT 在重建过程中记录每次 BA 调用并导出可回放快照。因此 209 张源影像对应本次重建中的多个 BA 子问题；快照数统计 BA 调用次数，不代表影像数量。原始快照、下载地址和校验方式见 [209town 数据说明](../data/209town/README.md)，压缩包通过 [GitHub Release](https://github.com/huluoboge/cuda-ba/releases/tag/benchmark-209town-2026-11-29) 分发。

### InsightAT 导出的 BA 任务

每个快照是一道可单独回放的 BA 问题。任务类型来自 InsightAT 的重建阶段，以及这次调用允许调整的变量。

| BA 任务 | 任务说明 | 导出快照数 | 选入 Ceres 耗时对照的快照数 |
| --- | --- | --- | --- |
| 两视图 | 重建初始化时，用候选的两张影像调整相对位姿和共同观测的三维点。 | 2 | 2 |
| 全局 | 对当前已加入重建的场景做整体调整，优化可动位姿、三维点和允许变化的内参。 | 248 | 248 |
| 固定相机逐点精化 | 固定所有相机位姿和内参，只优化三维点坐标。 | 59 | 59 |
| 局部 | 只调整局部窗口内的可动相机和相关三维点，窗口内的其他相机提供固定约束。 | 108 | 108 |

209 张是源数据的影像总数。重建过程中会在同一批影像上多次调用 BA，所以导出了更多快照。表里的 **BA 快照数** 统计调用次数。**影像数、三维点数和观测数** 则描述一次求解的规模，分别是参与求解的相机位姿数（含固定相机）、问题中的三维点数，以及影像中看到这些点的次数。同一个三维点出现在多张影像上时，每张影像上的测量各算一条观测。

### 求解器与评价指标

对观测集合 \(\mathcal{O}\)，BA 最小化加权重投影残差及快照指定的先验项：

$$ E(x)=\sum_{(i,j)\in\mathcal{O}} \rho\!\left(\|r_{ij}(x)\|^2\right) + E_{\mathrm{prior}}(x), \qquad r_{ij}=\left(\pi(X_j;T_i,K_g)-u_{ij}\right)/\sigma_{ij}. $$

其中 \(T_i\) 是相机位姿，\(X_j\) 是三维点，\(K_g\) 是共享内参组，\(u_{ij}\) 是观测像素，\(\sigma_{ij}\) 是快照中的观测像素标准差，\(\rho\) 是快照指定的损失函数；先验项包含焦距、位姿、内参和相机中心距离约束。

| 项目 | 定义 |
| --- | --- |
| FullPCG | 在包含相机位姿、共享内参和三维点的阻尼正规方程上做 PCG；通过雅可比乘积隐式应用 Gauss–Newton Hessian。 |
| SchurPCG | 先消去三维点，在相机位姿与共享内参的隐式 Schur 补上做 PCG，再回代点增量。 |
| 固定相机逐点精化 | 当相机位姿和内参固定时，各三维点可独立优化；按逐点 LM 路径执行。 |
| CUDA Graph / Host | Graph 由设备控制 PCG 收敛循环；Host 由主机分批检查。二者是控制方式，FP32/FP64 是数值精度。 |
| 目标函数差 | 100 × (CUDA 最终目标函数 / 快照参考目标函数 − 1)。本次快照通过门限为 1%。 |
| 像素 RMSE | 最终重投影残差的像素均方根误差；用于报告拟合量级，不等价于相机姿态或三维点真值误差。 |
| PCG 次数 | 一次 BA 求解中线性迭代的累计次数；反映迭代工作量，不单独代表端到端耗时。 |

## 2. 实验设置与计时边界

| 路径 | 硬件 / 后端 | 配置 |
| --- | --- | --- |
| CUDA Schur FP32 Graph | NVIDIA GeForce RTX 5090 D v2；23.4 GiB；Intel Core Ultra 7 270K Plus；driver 590.48.01；CUDA Toolkit 12.8.93 | FP32；graph；LM 上限 50；CG 容差 0.1、单次 PCG 上限 100；Release / SM 120；预热 1 次、计时 3 次 |
| CUDA Schur FP32 Host | NVIDIA GeForce RTX 5090 D v2；23.4 GiB；Intel Core Ultra 7 270K Plus；driver 590.48.01；CUDA Toolkit 12.8.93 | FP32；host；LM 上限 50；CG 容差 0.1、单次 PCG 上限 100；Release / SM 120；预热 1 次、计时 3 次 |
| CUDA Schur FP64 Graph | NVIDIA GeForce RTX 5090 D v2；23.4 GiB；Intel Core Ultra 7 270K Plus；driver 590.48.01；CUDA Toolkit 12.8.93 | FP64；graph；LM 上限 50；CG 容差 0.1、单次 PCG 上限 100；Release / SM 120；预热 1 次、计时 3 次 |
| CUDA Schur FP64 Host | NVIDIA GeForce RTX 5090 D v2；23.4 GiB；Intel Core Ultra 7 270K Plus；driver 590.48.01；CUDA Toolkit 12.8.93 | FP64；host；LM 上限 50；CG 容差 0.1、单次 PCG 上限 100；Release / SM 120；预热 1 次、计时 3 次 |
| InsightAT 原生 Ceres | 2.3.0 | 每个快照预热 1 次，计时 3 次，LM 上限 50 步。 |
| InsightAT 原生 Ceres（指定稀疏路径） | SPARSE_SCHUR / CUDA_SPARSE / 24 CPU 线程 | 成功回放 25/25 个全局 BA 快照。每个快照预热 1 次，计时 3 次，LM 上限 50 步。 |
| 合成 Ceres 多配置 | CUDA dense / cuDSS / SuiteSparse / PCG | 自动微分、显式线性后端；8 CPU 线程；每档共享同一初值与观测；预热 1 次、计时 3 次 |

本批 `problem.isat_ba` 保存了原始运行的参考解和残差指标。本文的 Ceres 耗时来自 InsightAT 可执行程序 `isat_ba_replay` 对相同输入的重新求解。快照没有保存原始求解耗时和线性后端配置。场景旁的 `sfm_timing.json` 记录的是整个重建阶段的时间。

**Ceres 对照覆盖范围。** 纳入所有可计时的快照。共选中 417 个快照，各任务的数量见第 1 节。

**Ceres 实际使用的后端。** 下表按快照统计，以每个快照的计时日志为准。InsightAT 根据快照的相机位姿数及配置门限选择稠密或稀疏 Schur 路径，可用的线性代数库也影响后端选择。

| 实际线性求解器 / 后端 / CPU 线程数 | 成功回放的快照数 |
| --- | --- |
| DENSE_SCHUR / CUDA / 24 CPU 线程 | 417 |

`DENSE_SCHUR` 先消元，再对剩下的系统做稠密 Cholesky 分解。`CUDA` 指的是执行这个分解的 NVIDIA GPU 后端。固定相机逐点精化没有自由相机块，日志仍会列出配置的求解器。线程数是 Ceres 在 CPU 上计算残差和雅可比矩阵时使用的线程数。 [Ceres 线性求解文档](https://github.com/ceres-solver/ceres-solver/blob/master/docs/source/nnls_solving.rst#dense_schur--sparse_schur)

合成压力测试的 Ceres 基准使用自动微分与 `SPARSE_SCHUR / CUDA_SPARSE (cuDSS)`。

**计时边界。** CUDA 真实快照耗时包括输入打包、设备分配、求解和结果写回；InsightAT Ceres 报告 `ceres::Solve` 的 Total，从 Ceres 预处理开始计时，图构建和结果写回不计入。两者都不含快照读取。因此真实快照的 Ceres / cuda-ba 耗时比是端到端路径的实际对照，不是严格同边界的内核速度比。比值大于 1 表示 Ceres 耗时较高，小于 1 表示 cuda-ba 耗时较高。合成实验的 CUDA 与合成 Ceres 计时均覆盖基准适配器的输入处理、求解与回写。

**重复次数与波动。** 每例三次计时，报告中位数；图中的范围为最小值至最大值。三次重复用于描述本次运行分布，不足以估计跨机器或跨环境的统计置信区间。

## 3. 209town 求解质量与性能

### 3.1 求解质量

参考解取自快照中存储的 InsightAT Ceres 结果。目标函数差比较完整因子目标；像素 RMSE 只衡量重投影拟合，用于解释图像平面残差，不代表独立测量的相机姿态或三维点误差。

| BA 任务 | BA 快照数 | CUDA RMSE P50 (px) | CUDA RMSE P90 (px) | 参考 RMSE P50 (px) | RMSE 差 P50 | 目标函数差 P50 | 目标函数差最大值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 两视图 | 2 | 0.8392 | 0.8498 | 0.8392 | -0.0000% | -0.000034% | -0.000016% |
| 全局 | 248 | 1.3356 | 1.5156 | 1.3352 | +0.0001% | -0.000101% | -0.000002% |
| 局部 | 108 | 2.1507 | 2.5558 | 2.1506 | +0.0052% | -0.000139% | +0.002060% |
| 固定相机逐点精化 | 59 | 0.9986 | 1.0195 | 0.9986 | +0.0000% | -0.000061% | -0.000001% |

重投影 RMSE 同时受快照初值、共视结构和噪声影响。表中按同类任务比较 CUDA 与参考解。

### 3.2 运行时间分布

![按规模和样本分布的耗时](209town-assets/latency.png)

散点为单个快照的多次计时中位数。直方图的每个纵轴值为该系列落入同一对数耗时区间的样本比例。配对直方图只使用图中所有配置都通过的同一批快照。

| 配置 | 通过数 | P50 (ms) | P90 (ms) | P95 (ms) | 最大目标函数差 |
| --- | --- | --- | --- | --- | --- |
| CUDA Schur FP32 Graph | 417/417 | 25.99 | 84.04 | 91.90 | +0.0021% |
| CUDA Schur FP32 Host | 417/417 | 32.69 | 115.98 | 126.55 | +0.0021% |
| CUDA Schur FP64 Graph | 417/417 | 25.09 | 87.85 | 98.59 | +0.0021% |
| CUDA Schur FP64 Host | 417/417 | 31.98 | 116.82 | 130.17 | +0.0021% |

P50 是快照耗时的中位数，P90/P95 描述慢速尾部。直方图显示各耗时区间的快照占比，散点显示单个快照在给定影像数或三维点数下的耗时。

### 3.3 固定精度的 Graph 与 Host 对照

这里每行都按相同快照 ID 配对，分别比较相同精度下的 Host 与 Graph。耗时比定义为同一快照的 Host 耗时 / Graph 耗时，再对这些比值取中位数；大于 1 表示 Graph 较快，小于 1 表示 Host 较快。目标函数差为 Graph / Host − 1 的逐例中位数，用于检查切换控制方式是否改变结果。

| 精度 | BA 任务 | 配对快照数 | Host P50 (ms) | Graph P50 (ms) | 逐快照 Host / Graph 耗时比 P50 | Graph / Host 目标函数差 P50 |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 全部 | 417 | 32.69 | 25.99 | 1.380× | +0.000000% |
| FP32 | 两视图 | 2 | 5.57 | 3.70 | 1.505× | +0.000000% |
| FP32 | 全局 | 248 | 57.14 | 45.01 | 1.313× | +0.000000% |
| FP32 | 局部 | 108 | 28.99 | 12.19 | 2.287× | +0.000000% |
| FP32 | 固定相机逐点精化 | 59 | 10.39 | 10.58 | 0.982× | +0.000000% |
| FP64 | 全部 | 417 | 31.98 | 25.09 | 1.347× | +0.000000% |
| FP64 | 两视图 | 2 | 5.65 | 3.80 | 1.487× | +0.000000% |
| FP64 | 全局 | 248 | 60.35 | 47.12 | 1.304× | +0.000000% |
| FP64 | 局部 | 108 | 28.92 | 11.76 | 2.377× | +0.000000% |
| FP64 | 固定相机逐点精化 | 59 | 10.17 | 10.32 | 1.001× | +0.000000% |

此对照隔离了 Graph/Host 控制方式；FP32 与 FP64 的影响需在相同控制方式下另行比较。


## 4. 同一快照上的 Ceres 对比

一组耗时对照对应一个快照。cuda-ba 和 InsightAT 的 Ceres 从该快照读取同一份输入，包括初值、观测和约束。双方均成功完成后，各自取重复计时的中位数，得到这一组的两个耗时。表中的耗时比定义为每个快照的 `Ceres 耗时 / cuda-ba 耗时`，再对逐快照比值取中位数；大于 1 表示 Ceres 用时更长，小于 1 表示 cuda-ba 用时更长。

例如，快照 `ba_000407` 在 CUDA Schur FP32 Graph 下耗时 186.88 ms，在 InsightAT Ceres 下耗时 4,631.99 ms。这两列耗时在统计中计为一组。

### CUDA Schur FP32 Graph

| BA 任务 | 双方均完成的快照数 | CUDA P50 (ms) | Ceres P50 (ms) | 逐快照 Ceres / CUDA 耗时比 P50 |
| --- | --- | --- | --- | --- |
| 全部 | 417 | 25.99 | 258.02 | 8.47× |
| 两视图 | 2 | 3.70 | 9.11 | 2.49× |
| 全局 | 248 | 45.01 | 445.43 | 10.50× |
| 局部 | 108 | 12.19 | 49.51 | 4.29× |
| 固定相机逐点精化 | 59 | 10.58 | 279.72 | 25.69× |

### CUDA Schur FP32 Host

| BA 任务 | 双方均完成的快照数 | CUDA P50 (ms) | Ceres P50 (ms) | 逐快照 Ceres / CUDA 耗时比 P50 |
| --- | --- | --- | --- | --- |
| 全部 | 417 | 32.69 | 258.02 | 6.74× |
| 两视图 | 2 | 5.57 | 9.11 | 1.65× |
| 全局 | 248 | 57.14 | 445.43 | 8.39× |
| 局部 | 108 | 28.99 | 49.51 | 1.93× |
| 固定相机逐点精化 | 59 | 10.39 | 279.72 | 26.03× |

### CUDA Schur FP64 Graph

| BA 任务 | 双方均完成的快照数 | CUDA P50 (ms) | Ceres P50 (ms) | 逐快照 Ceres / CUDA 耗时比 P50 |
| --- | --- | --- | --- | --- |
| 全部 | 417 | 25.09 | 258.02 | 8.03× |
| 两视图 | 2 | 3.80 | 9.11 | 2.43× |
| 全局 | 248 | 47.12 | 445.43 | 10.36× |
| 局部 | 108 | 11.76 | 49.51 | 4.49× |
| 固定相机逐点精化 | 59 | 10.32 | 279.72 | 26.04× |

### CUDA Schur FP64 Host

| BA 任务 | 双方均完成的快照数 | CUDA P50 (ms) | Ceres P50 (ms) | 逐快照 Ceres / CUDA 耗时比 P50 |
| --- | --- | --- | --- | --- |
| 全部 | 417 | 31.98 | 258.02 | 6.34× |
| 两视图 | 2 | 5.65 | 9.11 | 1.64× |
| 全局 | 248 | 60.35 | 445.43 | 8.08× |
| 局部 | 108 | 28.92 | 49.51 | 1.90× |
| 固定相机逐点精化 | 59 | 10.17 | 279.72 | 25.71× |


## 5. 209town 真实快照的规模分布

以下两种分档使用 **CUDA Schur FP32 Graph** 和 InsightAT 原生 Ceres 的回放结果。

### 全局 BA 按影像数分档

纳入 248 个成功完成的全局 BA 快照，覆盖 104 种影像规模（3–209 张）。图上每个点对应一次 BA 调用。同一影像数可能对应多次调用，各次调用的初值、点数、观测和收敛步数可以不同。

![全局 BA 按影像数的耗时分布](209town-assets/global_by_images.png)

表中的点数和观测数是各档快照的中位数。两边耗时列使用同一批成功完成的快照，Ceres 列取默认回放的结果。样本较少时，P90 主要反映这几次调用的耗时范围。

| 影像数区间 | 全局 BA 快照数 | 三维点中位数 | 观测中位数 | 双方均完成的快照数 | cuda-ba P50 / P90 (ms) | Ceres P50 / P90 (ms) | 逐快照 Ceres / cuda-ba 耗时比 P50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1–9 | 18 | 4,624 | 16,734 | 18 | 20.61 / 31.16 | 74.44 / 180.17 | 3.69× |
| 10–19 | 31 | 14,449 | 60,219 | 31 | 21.60 / 39.01 | 177.61 / 735.14 | 8.47× |
| 20–29 | 23 | 28,744 | 146,927 | 23 | 29.62 / 51.90 | 311.77 / 1,335.25 | 12.62× |
| 30–49 | 40 | 44,424 | 246,271 | 40 | 47.52 / 80.91 | 953.71 / 2,264.50 | 19.92× |
| 50–79 | 67 | 15,841 | 115,784 | 67 | 55.11 / 92.57 | 455.39 / 1,368.14 | 9.09× |
| 80–99 | 42 | 20,858 | 155,564 | 42 | 48.23 / 92.47 | 426.58 / 2,048.08 | 11.38× |
| 100–139 | 8 | 23,672 | 176,570 | 8 | 82.52 / 100.87 | 1,480.71 / 2,178.91 | 14.33× |
| 140–179（实际均为 161） | 6 | 36,939 | 279,022 | 6 | 62.78 / 100.91 | 461.16 / 1,207.08 | 7.98× |
| 180–199（实际均为 193） | 6 | 44,402 | 333,007 | 6 | 74.97 / 129.44 | 558.83 / 2,071.38 | 8.33× |
| 200–208 | 0 | — | — | 0 | — | — | — |
| 209 | 7 | 46,875 | 350,645 | 7 | 66.84 / 168.84 | 830.48 / 5,186.05 | 12.42× |

#### 全局 BA：每次调用的观测规模与耗时

![全局 BA 按观测数的逐例耗时与加速比](209town-assets/global_by_observations.png)

左图每个散点是一条双方都完成的全局 BA 快照；实线按观测数排序后分成 8 个等样本组，标出组内 P50，阴影为 P10–P90。右图是同一快照的 Ceres / cuda-ba 耗时比。三角点只覆盖成功完成稀疏后端回放的配对子集。

| 观测数等样本分组 | 快照数 | 影像数 P50 | 点数 P50 | cuda-ba P50 / P90 (ms) | Ceres P50 / P90 (ms) | 逐快照 Ceres / cuda-ba 比值 P50 |
| --- | --- | --- | --- | --- | --- | --- |
| Q1: 4,660–59,553 | 31 | 9 | 7,940 | 20.69 / 36.90 | 106.28 / 265.14 | 5.55× |
| Q2: 59,556–99,648 | 31 | 18 | 14,382 | 39.51 / 84.14 | 222.95 / 1,182.12 | 9.55× |
| Q3: 99,722–122,508 | 31 | 62 | 15,428 | 43.82 / 84.30 | 455.39 / 1,161.18 | 10.26× |
| Q4: 122,808–138,950 | 31 | 74 | 18,054 | 46.66 / 92.32 | 289.12 / 1,393.42 | 9.78× |
| Q5: 140,112–158,970 | 31 | 84 | 20,291 | 46.43 / 90.04 | 476.78 / 1,669.26 | 12.62× |
| Q6: 160,145–182,588 | 31 | 95 | 23,264 | 49.92 / 91.19 | 390.70 / 2,105.06 | 13.30× |
| Q7: 183,892–277,852 | 31 | 38 | 42,026 | 52.47 / 78.08 | 1,325.49 / 1,938.43 | 18.43× |
| Q8: 279,016–352,069 | 31 | 161 | 46,875 | 67.51 / 156.81 | 625.15 / 3,973.39 | 12.02× |

全部 248 个配对全局快照的逐例 Ceres / cuda-ba 比值 P50 为 **10.50×**（P10–P90：4.58–24.32×）。按观测数分组的 P50 比值为 5.55–18.43×，并不随观测数单调增长。

同一观测规模内仍有明显离散，说明观测数不是完整的复杂度刻画。快照记录了初始残差、LM 步数和 PCG 次数，可用于进一步解释难例；当前快照指标没有直接给出独立的外点计数，因此不能把耗时离散单独归因于外点。


#### 速度差异与问题规模 / 求解工作量的关系

下表给出 248 个配对全局快照的 Spearman 秩相关系数 ρ。正值表示指标越大，耗时或耗时比通常越大；这是相关性描述，不代表该指标单独造成了耗时变化。

| 快照指标 | 与 CUDA 耗时 ρ | 与 Ceres 耗时 ρ | 与 Ceres / CUDA 比值 ρ |
| --- | --- | --- | --- |
| 影像数 | +0.64 | +0.44 | +0.15 |
| 三维点数 | +0.33 | +0.56 | +0.56 |
| 观测数 | +0.49 | +0.62 | +0.50 |
| 初始像素 RMSE | +0.11 | +0.38 | +0.52 |
| CUDA LM 尝试步数 | +0.70 | +0.64 | +0.53 |
| CUDA 累计 PCG 迭代数 | +0.86 | +0.56 | +0.25 |
| Ceres LM 迭代数 | +0.54 | +0.64 | +0.65 |

CUDA 耗时与累计 PCG 次数的相关性高于与影像数或观测数的相关性，说明求解工作量是这批真实任务速度离散的重要解释变量。初始像素 RMSE 只能部分描述初值难度，不能替代外点数量或几何可观测性分析。


### 原生 Ceres 稠密与稀疏后端对照

两次回放调用同一个 InsightAT BA 求解库，使用同一个快照和相同的计时设置。稀疏版将切换门限设为 1，让全局 BA 进入 InsightAT 的 `SPARSE_SCHUR` 路径。只有日志在每次运行都确认 `SPARSE_SCHUR / CUDA_SPARSE` 的快照才进入这张表。比值定义为同一快照的默认 Ceres 耗时 / 稀疏 Ceres 耗时；大于 1 表示稀疏路径较快，小于 1 表示默认路径较快。

| 影像数区间 | 三方均完成的快照数 | cuda-ba P50 (ms) | 默认 Ceres P50 (ms) | 稀疏 Ceres/cuDSS P50 (ms) | 逐快照默认 Ceres / 稀疏 Ceres 耗时比 P50 |
| --- | --- | --- | --- | --- | --- |
| 1–9 | 2 | 17.49 | 62.88 | 72.27 | 0.87× |
| 10–19 | 2 | 26.74 | 432.77 | 432.03 | 0.99× |
| 20–29 | 2 | 26.66 | 215.88 | 233.09 | 0.92× |
| 30–49 | 2 | 37.50 | 433.48 | 459.34 | 0.95× |
| 50–79 | 2 | 41.70 | 209.75 | 244.01 | 0.86× |
| 80–99 | 2 | 65.12 | 1,191.98 | 1,186.75 | 0.97× |
| 100–139 | 2 | 64.98 | 654.12 | 695.87 | 0.93× |
| 140–179 | 2 | 66.20 | 462.48 | 541.42 | 0.84× |
| 180–199 | 2 | 78.24 | 573.77 | 649.17 | 0.86× |
| 209 | 7 | 66.84 | 830.48 | 888.39 | 0.94× |

同一输入上的稀疏与默认路径达到相同的最终目标函数值，比较精度以 Ceres 日志为准。

### 200 张影像及以上的全局 BA 明细

本段共 7 次全局 BA 调用。每次有 208 个可调整的相机位姿。表中记录每个快照的实际规模与 Ceres 日志中的后端。

| 快照编号 | 影像数 | 三维点数 | 观测数 | cuda-ba (ms) | 默认 Ceres (ms) | 稀疏 Ceres/cuDSS (ms) | 默认 Ceres 实际配置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ba_000407` | 209 | 47,077 | 352,069 | 186.88 | 4,631.99 | 4,565.11 | DENSE_SCHUR / CUDA / 24 CPU 线程 |
| `ba_000408` | 209 | 46,779 | 349,914 | 66.59 | 800.21 | 888.39 | DENSE_SCHUR / CUDA / 24 CPU 线程 |
| `ba_000409` | 209 | 46,779 | 349,882 | 57.62 | 581.39 | 686.58 | DENSE_SCHUR / CUDA / 24 CPU 线程 |
| `ba_000411` | 209 | 47,218 | 352,009 | 156.81 | 5,194.59 | 5,173.62 | DENSE_SCHUR / CUDA / 24 CPU 线程 |
| `ba_000412` | 209 | 46,875 | 350,645 | 66.84 | 830.48 | 885.65 | DENSE_SCHUR / CUDA / 24 CPU 线程 |
| `ba_000414` | 209 | 47,168 | 351,823 | 136.12 | 5,180.36 | 5,131.39 | DENSE_SCHUR / CUDA / 24 CPU 线程 |
| `ba_000415` | 209 | 46,825 | 350,625 | 55.65 | 588.90 | 682.79 | DENSE_SCHUR / CUDA / 24 CPU 线程 |

同为 209 张影像，cuda-ba 耗时从 55.65 ms（`ba_000415`）到 186.88 ms（`ba_000407`）。这两次求解分别尝试 6 和 50 个 LM 步，累计执行 381 和 1308 次 PCG。这组快照中有 3 次 cuda-ba 求解用满 50 步预算。

### 各类任务按观测数分档

每种 BA 任务按观测数分为四个快照数接近的档。表中影像数、点数和观测数是每档的中位规模。CUDA 耗时分位数按该档所有成功完成的快照统计。Ceres 耗时使用双方都完成的快照。

![真实快照的规模与耗时](209town-assets/scaling_real.png)

#### 全局

| 档内观测中位数 | BA 快照数 | 影像 / 点中位数 | CUDA P50 / P90 (ms) | 设备缓冲 P50 (MiB) | PCG 次数 P50 | Ceres 快照数 / P50 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 59,554 | 62 | 13 / 12,620 | 25.55 / 64.31 | 24.85 | 417 | 62 / 170.10 |
| 122,658 | 62 | 66 / 17,300 | 46.48 / 90.25 | 40.59 | 612 | 62 / 365.44 |
| 159,558 | 62 | 87 / 21,946 | 46.47 / 91.07 | 51.28 | 558 | 62 / 433.74 |
| 278,434 | 62 | 46 / 44,402 | 67.01 / 115.27 | 85.94 | 480 | 62 / 794.31 |


从最小档到最大档，观测数中位数增至 **4.68×**，CUDA P50 耗时为原来的 **2.62×**。

观测最多的是 `ba_000407`，352,069 条，CUDA 耗时 **186.88 ms**。这个快照的 Ceres 耗时 **4,631.99 ms**。

#### 局部

| 档内观测中位数 | BA 快照数 | 影像 / 点中位数 | CUDA P50 / P90 (ms) | 设备缓冲 P50 (MiB) | PCG 次数 P50 | Ceres 快照数 / P50 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 12,488 | 27 | 9 / 3,671 | 12.12 / 12.87 | 6.13 | 65 | 27 / 39.98 |
| 16,041 | 27 | 9 / 4,942 | 12.27 / 13.32 | 6.86 | 68 | 27 / 46.25 |
| 22,179 | 27 | 9 / 6,823 | 12.39 / 13.48 | 7.86 | 64 | 27 / 54.82 |
| 29,587 | 27 | 9 / 8,241 | 10.42 / 13.24 | 8.63 | 54 | 27 / 58.44 |


从最小档到最大档，观测数中位数增至 **2.37×**，CUDA P50 耗时为原来的 **0.86×**。

观测最多的是 `ba_000326`，34,799 条，CUDA 耗时 **12.81 ms**。这个快照的 Ceres 耗时 **57.76 ms**。

#### 固定相机逐点精化

| 档内观测中位数 | BA 快照数 | 影像 / 点中位数 | CUDA P50 / P90 (ms) | 设备缓冲 P50 (MiB) | PCG 次数 P50 | Ceres 快照数 / P50 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 354,369 | 14 | 58 / 90,978 | 8.14 / 8.91 | 18.35 | 0 | 14 / 189.58 |
| 443,253 | 15 | 72 / 113,092 | 9.99 / 10.51 | 22.92 | 0 | 15 / 252.96 |
| 513,592 | 15 | 87 / 134,032 | 11.22 / 11.81 | 26.67 | 0 | 15 / 284.38 |
| 597,638 | 15 | 102 / 156,458 | 12.97 / 22.17 | 31.06 | 0 | 15 / 353.87 |


从最小档到最大档，观测数中位数增至 **1.69×**，CUDA P50 耗时为原来的 **1.59×**。

观测最多的是 `ba_000413`，1,132,942 条，CUDA 耗时 **22.70 ms**。这个快照的 Ceres 耗时 **639.80 ms**。

共视结构、固定变量数和初值质量随快照变化，因此同一规模也会有不同耗时。


## 6. 合成数据压力测试：Brown BA 规模扩展

这是单独生成的合成负载；209town 实际有 209 张影像。此测试从相机数 / 点数 300 / 30,000 扩展到 4,800 / 480,000，每点 8 条观测，种子 7，像素噪声 σ=0.2 px，两组共享内参，平方损失。每条路径预热 1 次、计时 3 次，LM 步数上限 50。Ceres 使用 8 个 CPU 线程，所有求解器使用同一生成初值、观测、噪声与平方损失。4,800 相机档的单次补测以 n=1 标注，不作为三次计时的 P50 分布估计。相机数 / 点数逐档增加，每个点关联指定数量的相机观测。

![受控规模实验的耗时和设备缓冲](209town-assets/scaling_synthetic.png)

耗时包含参数打包、构建求解器输入、求解和写回，范围由计时样本最小值和最大值给出；单元格中的 n 是该 P50 的重复计时数。设备缓冲图使用 CUDA 求解器自报分配量；Ceres 曲线均为 CPU/GPU 后端实际计时。

**Ceres 配置均显式指定，不读取 InsightAT 的运行时默认值。** 所有 Ceres 路径使用自动微分、double 参数、LM、函数/梯度/参数容差 1e−8 / 1e−12 / 1e−12、每线性步最多 100 次内迭代、η=0.1。`DENSE_SCHUR + CUDA` 对约化 Schur 系统做 GPU 稠密 Cholesky；`SPARSE_SCHUR + CUDA_SPARSE` 用 cuDSS 做稀疏 Cholesky；`SPARSE_SCHUR + SuiteSparse` 用 CPU CHOLMOD 做稀疏 Cholesky；`ITERATIVE_SCHUR + SCHUR_JACOBI` 用 Ceres PCG 和 Schur-Jacobi 预条件器。稠密/稀疏 Schur 路径本身都是直接 Cholesky 求解，cuDSS 只用于此处的稀疏配置。

| 相机数 | 点数 | 观测数 | CUDA Schur FP32 Graph P50 (ms) | CUDA Full FP32 Graph P50 (ms) | Ceres SPARSE_SCHUR + CUDA_SPARSE (cuDSS) P50 (ms) | Ceres DENSE_SCHUR + CUDA dense Cholesky P50 (ms) | Ceres SPARSE_SCHUR + SuiteSparse Cholesky P50 (ms) | Ceres ITERATIVE_SCHUR + SCHUR_JACOBI PCG P50 (ms) | 像素 RMSE 范围 | CUDA Schur FP32 Graph 相对最快 Ceres 加速比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | 30,000 | 240,000 | 41.3 (n=3) | 104.0 (n=3) | 1,039.5 (n=3) | 938.8 (n=3) | 1,347.1 (n=3) | 5,425.3 (n=3) | 0.254337 px | 22.73× (Ceres DENSE_SCHUR + CUDA dense Cholesky) |
| 600 | 60,000 | 480,000 | 76.6 (n=3) | 208.5 (n=3) | 2,247.2 (n=3) | 1,991.2 (n=3) | 3,067.9 (n=3) | 11,326.7 (n=3) | 0.254185 px | 25.98× (Ceres DENSE_SCHUR + CUDA dense Cholesky) |
| 1,200 | 120,000 | 960,000 | 220.3 (n=3) | 658.3 (n=3) | 5,658.0 (n=3) | 4,634.1 (n=3) | 7,456.6 (n=3) | 25,978.8 (n=3) | 0.254403 px | 21.03× (Ceres DENSE_SCHUR + CUDA dense Cholesky) |
| 2,400 | 240,000 | 1,920,000 | 445.0 (n=3) | 1,299.4 (n=3) | 16,985.8 (n=3) | 12,821.2 (n=3) | 20,723.9 (n=3) | 58,260.0 (n=3) | 0.254274 px | 28.81× (Ceres DENSE_SCHUR + CUDA dense Cholesky) |
| 4,800 | 480,000 | 3,840,000 | 942.8 (n=3) | 2,752.5 (n=3) | 76,405.5 (n=3) | 59,006.8 (n=3) | — | 113,466.3 (n=1) | 0.254352 px | 62.59× (Ceres DENSE_SCHUR + CUDA dense Cholesky) |

像素 RMSE 范围列给出该规模下有计时结果的路径的最小到最大值。加速比定义为同一规模下最快 Ceres 配置的 P50 耗时 / CUDA Schur FP32 Graph 的 P50 耗时；数值大于 1 表示 CUDA Schur 更快，括号中标出该档最快的 Ceres 配置。表中 `—` 表示该配置没有可用计时结果。

### 各规模下 Ceres 相对 CUDA-BA 的加速比

![逐规模加速比曲线](209town-assets/scaling_speedup.png)

每个比值按同一规模、同一组生成数据的重复计时中位数计算：`Ceres P50 / CUDA Schur P50`。比值大于 1 表示 CUDA Schur 用时更短；`n` 是该 Ceres 档的计时样本数。最后一列是 CUDA-BA 内部的 FullPCG / SchurPCG 耗时比。

| 相机数 | 点数 | 观测数 | Ceres SPARSE_SCHUR + CUDA_SPARSE (cuDSS) / CUDA Schur | Ceres DENSE_SCHUR + CUDA dense Cholesky / CUDA Schur | Ceres SPARSE_SCHUR + SuiteSparse Cholesky / CUDA Schur | Ceres ITERATIVE_SCHUR + SCHUR_JACOBI PCG / CUDA Schur | CUDA Full / CUDA Schur |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | 30,000 | 240,000 | 25.17× (n=3) | 22.73× (n=3) | 32.61× (n=3) | 131.35× (n=3) | 2.52× |
| 600 | 60,000 | 480,000 | 29.32× (n=3) | 25.98× (n=3) | 40.03× (n=3) | 147.80× (n=3) | 2.72× |
| 1,200 | 120,000 | 960,000 | 25.68× (n=3) | 21.03× (n=3) | 33.85× (n=3) | 117.92× (n=3) | 2.99× |
| 2,400 | 240,000 | 1,920,000 | 38.17× (n=3) | 28.81× (n=3) | 46.57× (n=3) | 130.93× (n=3) | 2.92× |
| 4,800 | 480,000 | 3,840,000 | 81.04× (n=3) | 62.59× (n=3) | — | 120.35× (n=1) | 2.92× |

这些合成档保持每点 8 条观测，规模从 24 万到 384 万观测。比值随规模上升表示该配置在本组规模范围内比 CUDA Schur 增长更快；比值下降则表示它增长较慢。该趋势只适用于这组共视结构、初值、噪声、求解容差和硬件。

| 求解路径 | 首档 → 末档观测 | 首档 → 末档耗时 (ms) | 耗时增长 | 设备缓冲首档 → 末档 (MiB) | 末档求解路径耗时 / CUDA Schur 耗时 |
| --- | --- | --- | --- | --- | --- |
| CUDA Schur FP32 Graph | 240,000 → 3,840,000 | 41.30 → 942.80 | 22.83× | 72.40 → 1098.52 | 1.00× |
| CUDA Full FP32 Graph | 240,000 → 3,840,000 | 104.03 → 2752.50 | 26.46× | 75.95 → 1155.39 | 2.92× |
| Ceres SPARSE_SCHUR + CUDA_SPARSE (cuDSS) | 240,000 → 3,840,000 | 1039.47 → 76405.46 | 73.50× | — | 81.04× |
| Ceres DENSE_SCHUR + CUDA dense Cholesky | 240,000 → 3,840,000 | 938.76 → 59006.76 | 62.86× | — | 62.59× |
| Ceres SPARSE_SCHUR + SuiteSparse Cholesky | 240,000 → 1,920,000 | 1347.07 → 20723.94 | 15.38× | — | 46.57× |
| Ceres ITERATIVE_SCHUR + SCHUR_JACOBI PCG | 240,000 → 3,840,000 | 5425.31 → 113466.33 | 20.91× | — | 120.35× |

各求解器的首末档统计使用该求解器有计时值的最小与最大规模；缺少计时值的规模以 `—` 显示，不纳入耗时增长计算。CUDA PCG 次数和 Ceres PCG 内迭代数保留在逐档 JSON 与日志中。

合成配置按 Ceres 2.3 API 设置。CUDA dense Cholesky、cuDSS 和 SuiteSparse 的具体实现受本机 Ceres 构建影响；启动时检查可用库，求解后核对 Summary 中实际使用的 solver/backend；未能匹配的配置不记录耗时，表中记为 `—`。


## 7. 少影像焦距先验消融

![有无焦距先验的相对焦距漂移](209town-assets/focal_drift.png)

样本包含 39 个全局 BA 快照，每个快照涉及 3–15 张影像。每个快照有 1 组共享相机内参；因此 39 表示 39 个独立快照，不是单个问题里有 39 组焦距。CUDA 使用 FP64 Graph 的 FullPCG 和 SchurPCG，分别设 50 与 300 步上限。Ceres 回放同一批快照。

消融只删除焦距先验，使用相同的快照初值、其他因子和约束。漂移定义为 `100 × (最终 fx − 初始 fx) / |初始 fx|`。CUDA 与 Ceres 按快照对照无先验目标函数。输入焦距和 Ceres 结果都不是独立标定真值。

| CUDA 配置 / LM 上限 | 全局 BA 快照数 | 中位 \|漂移\| 先验开/关 | 最大 \|漂移\| 先验开/关 | Ceres 无先验最大漂移 | 无先验最大焦距差 (px) | CUDA/Ceres 目标差范围 |
| --- | --- | --- | --- | --- | --- | --- |
| Full / FP64 / Graph / 50 | 39 | 0.042% / 0.435% | 0.408% / 4.188% | +8.140% (`ba_000004`) | 324.26 | -0.000627% … +1.836797% |
| Schur / FP64 / Graph / 50 | 39 | 0.042% / 0.436% | 0.408% / 5.565% | +8.140% (`ba_000004`) | 276.99 | -0.000659% … +1.313996% |
| Full / FP64 / Graph / 300 | 39 | 0.042% / 0.435% | 0.408% / 8.122% | +8.140% (`ba_000004`) | 1.28 | -0.000966% … +0.000052% |
| Schur / FP64 / Graph / 300 | 39 | 0.042% / 0.436% | 0.408% / 8.117% | +8.140% (`ba_000004`) | 1.64 | -0.000966% … +0.000048% |

**代表例 ba_000004（300 步配置）。** 3 张影像，初始焦距 7158.41 px。保留先验时 CUDA 焦距为 7158.89 px；删除先验后 CUDA 为 7739.84 px、Ceres 为 7741.12 px。两种求解器的无先验焦距相近，表示它们找到相似的低代价解；这本身不能证明该焦距接近真实焦距。

两边逐例校验消融后的初始目标函数和残差维数。焦距先验使解留在输入焦距附近；移除先验后，若 CUDA 与 Ceres 都出现相近漂移和相近目标值，证据更支持问题存在弱可观测方向，而非 CUDA 独有的数值发散。该判断仍受快照初值和观测几何限制。


### 固定 LM 预算的 PCG 容差实验

以最终目标函数评价调参效果。每个快照保持原始 LM 步数上限，并对照同一份无焦距先验的 Ceres 解。

| 快照编号 | 配置 / LM 上限 | CUDA−Ceres 目标差（默认 → 最佳） | CG 容差 / 上限 | 累计 CG 次数 |
| --- | --- | --- | --- | --- |
| ba_000003 | Full PCG / 50 | +1.182732% → -0.000896% | 1e-05 / 100 | 1671 |
| ba_000004 | Full PCG / 50 | +1.836797% → +0.121273% | 0.0001 / 100 | 1580 |
| ba_000003 | Schur PCG / 50 | +0.478829% → -0.000896% | 1e-05 / 100 | 815 |
| ba_000004 | Schur PCG / 50 | +1.313996% → +0.121578% | 1e-05 / 100 | 751 |

### 固定焦距后的代价剖面

Ceres 在无焦距先验快照中固定不同的共享焦距，并重新优化其余自由变量。每条曲线对应一个快照；纵轴相对该快照采样到的最低目标函数归一化。

![固定焦距代价剖面](209town-assets/focal_profile.png)

横轴为相对输入焦距的偏移百分比。曲线平坦表示在该范围内目标函数对焦距变化不敏感。

### 相关工作

PBA 工作介绍了大规模 BA 的 PCG 求解路径；PBA 手册讨论少视图条件下对初始化的敏感性。Wu 等人关于径向畸变自标定的后续论文分析了特定几何构型中的参数歧义。它们为本实验提供理论背景，不能替代本数据上的对照实验，也没有直接证明本次焦距漂移的原因。
[Multicore Bundle Adjustment（CVPR 2011）](https://grail.cs.washington.edu/projects/mcba/pba.pdf) · [PBA 手册 §3](https://grail.cs.washington.edu/projects/mcba/manual.pdf) · [Critical Configurations for Radial Distortion Self-Calibration（CVPR 2014）](https://openaccess.thecvf.com/content_cvpr_2014/papers/Wu_Critical_Configurations_For_2014_CVPR_paper.pdf)

## 8. 结论与局限性

求解质量通过快照目标函数和像素残差衡量，真实位姿与地面点的精度需要独立测量。

| 问题 | 实测结论 | 解释范围 |
| --- | --- | --- |
| 数值复现 | CUDA Schur FP32 Graph 的 417/417 个快照通过检查。 | 最大相对参考目标差见第 3 节。 |
| 原生 Ceres 对照 | 双方均完成 417 个相同快照，逐快照 Ceres / CUDA 耗时比 P50 为 8.47×。 | CUDA 与 Ceres 的计时范围见第 2 节。 |
| 规模增长 | 合成数据从 240,000 增至 3,840,000 观测；CUDA Schur 41.3 → 942.8 ms，CUDA Full 2,752.5 ms；末档 Ceres：Ceres SPARSE_SCHUR + CUDA_SPARSE (cuDSS) 76,405.5 ms；Ceres DENSE_SCHUR + CUDA dense Cholesky 59,006.8 ms；Ceres ITERATIVE_SCHUR + SCHUR_JACOBI PCG 113,466.3 ms | 这是可控合成负载上的容量趋势，不能当作 209town 或其他实景数据预测。 |
| 少图像无焦距先验 | Ceres 最大漂移 +8.14%；ba_000004 的 50 步 Full/Schur 差值 +1.837%/+1.314%；收紧 CG 后最低 +0.121%/+0.122%；300 步最大差值 +0.000052%。 | 长预算下两者到达近似目标值，支持弱可观测解释；50 步差值说明有限迭代时仍有收敛差异。需独立焦距真值判断物理准确性。 |

**主要限制。** 本报告覆盖一个航拍数据集和一张 GPU。各档记录的是这次重建实际触发的 BA 调用。估计其他数据集或 GPU 的性能需要在相应环境重新测量。合成压力测试采用生成器设定的共视结构、噪声和初值。评估真实焦距、位姿和三维点精度需要独立真值。

## 附录：复现数据

原始 InsightAT 快照不随 Git 历史保存，请先按 [209town 数据说明](../data/209town/README.md) 下载并解压。结果目录说明见 [209town benchmark results README](../results/209town/README.md)。

| 文件 | 用途 |
| --- | --- |
| [209town-fp32-graph.json](../results/209town/209town-fp32-graph.json) | 结构化结果与逐例指标 (JSON) |
| [209town-fp32-host.json](../results/209town/209town-fp32-host.json) | 结构化结果与逐例指标 (JSON) |
| [209town-fp64-graph.json](../results/209town/209town-fp64-graph.json) | 结构化结果与逐例指标 (JSON) |
| [209town-fp64-host.json](../results/209town/209town-fp64-host.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-50-full-keep.json](../results/209town/209town-focal-50-full-keep.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-50-full-off.json](../results/209town/209town-focal-50-full-off.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-50-schur-keep.json](../results/209town/209town-focal-50-schur-keep.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-50-schur-off.json](../results/209town/209town-focal-50-schur-off.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-full-keep.json](../results/209town/209town-focal-full-keep.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-full-off.json](../results/209town/209town-focal-full-off.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-schur-keep.json](../results/209town/209town-focal-schur-keep.json) | 结构化结果与逐例指标 (JSON) |
| [209town-focal-schur-off.json](../results/209town/209town-focal-schur-off.json) | 结构化结果与逐例指标 (JSON) |
| [209town-ceres-focal-300.json](../results/209town/209town-ceres-focal-300.json) | 结构化结果与逐例指标 (JSON) |
| [209town-ceres-focal-50.json](../results/209town/209town-ceres-focal-50.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-full-0.00001-100.json](../results/209town/209town-tune-full-0.00001-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-full-0.0001-100.json](../results/209town/209town-tune-full-0.0001-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-full-0.001-100.json](../results/209town/209town-tune-full-0.001-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-full-0.001-300.json](../results/209town/209town-tune-full-0.001-300.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-full-0.01-100.json](../results/209town/209town-tune-full-0.01-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-full-0.01-300.json](../results/209town/209town-tune-full-0.01-300.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-schur-0.00001-100.json](../results/209town/209town-tune-schur-0.00001-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-schur-0.0001-100.json](../results/209town/209town-tune-schur-0.0001-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-schur-0.001-100.json](../results/209town/209town-tune-schur-0.001-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-schur-0.001-300.json](../results/209town/209town-tune-schur-0.001-300.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-schur-0.01-100.json](../results/209town/209town-tune-schur-0.01-100.json) | 结构化结果与逐例指标 (JSON) |
| [209town-tune-schur-0.01-300.json](../results/209town/209town-tune-schur-0.01-300.json) | 结构化结果与逐例指标 (JSON) |
| [209town-ceres-focal-300.log](../results/209town/209town-ceres-focal-300.log) | 原始控制台输出 (log) |
| [209town-ceres-focal-50.log](../results/209town/209town-ceres-focal-50.log) | 原始控制台输出 (log) |
| [209town-ceres-all.json](../results/209town/209town-ceres-all.json) | 结构化结果与逐例指标 (JSON) |
| [209town-ceres-all.log](../results/209town/209town-ceres-all.log) | 原始控制台输出 (log) |
| [209town-ceres-sparse.json](../results/209town/209town-ceres-sparse.json) | 结构化结果与逐例指标 (JSON) |
| [209town-ceres-sparse.log](../results/209town/209town-ceres-sparse.log) | 原始控制台输出 (log) |
| [synthetic.json](../results/209town/synthetic.json) | 结构化结果与逐例指标 (JSON) |
| [synthetic-300-30000-cuda.log](../results/209town/synthetic-300-30000-cuda.log) | 原始控制台输出 (log) |
| [synthetic-300-30000-sparse-schur-cudss.log](../results/209town/synthetic-300-30000-sparse-schur-cudss.log) | 原始控制台输出 (log) |
| [synthetic-300-30000-dense-schur-cuda.log](../results/209town/synthetic-300-30000-dense-schur-cuda.log) | 原始控制台输出 (log) |
| [synthetic-300-30000-sparse-schur-suitesparse.log](../results/209town/synthetic-300-30000-sparse-schur-suitesparse.log) | 原始控制台输出 (log) |
| [synthetic-300-30000-iterative-schur-jacobi.log](../results/209town/synthetic-300-30000-iterative-schur-jacobi.log) | 原始控制台输出 (log) |
| [synthetic-600-60000-cuda.log](../results/209town/synthetic-600-60000-cuda.log) | 原始控制台输出 (log) |
| [synthetic-600-60000-sparse-schur-cudss.log](../results/209town/synthetic-600-60000-sparse-schur-cudss.log) | 原始控制台输出 (log) |
| [synthetic-600-60000-dense-schur-cuda.log](../results/209town/synthetic-600-60000-dense-schur-cuda.log) | 原始控制台输出 (log) |
| [synthetic-600-60000-sparse-schur-suitesparse.log](../results/209town/synthetic-600-60000-sparse-schur-suitesparse.log) | 原始控制台输出 (log) |
| [synthetic-600-60000-iterative-schur-jacobi.log](../results/209town/synthetic-600-60000-iterative-schur-jacobi.log) | 原始控制台输出 (log) |
| [synthetic-1200-120000-cuda.log](../results/209town/synthetic-1200-120000-cuda.log) | 原始控制台输出 (log) |
| [synthetic-1200-120000-sparse-schur-cudss.log](../results/209town/synthetic-1200-120000-sparse-schur-cudss.log) | 原始控制台输出 (log) |
| [synthetic-1200-120000-dense-schur-cuda.log](../results/209town/synthetic-1200-120000-dense-schur-cuda.log) | 原始控制台输出 (log) |
| [synthetic-1200-120000-sparse-schur-suitesparse.log](../results/209town/synthetic-1200-120000-sparse-schur-suitesparse.log) | 原始控制台输出 (log) |
| [synthetic-1200-120000-iterative-schur-jacobi.log](../results/209town/synthetic-1200-120000-iterative-schur-jacobi.log) | 原始控制台输出 (log) |
| [synthetic-large-2400-240000-cuda.log](../results/209town/synthetic-large-2400-240000-cuda.log) | 原始控制台输出 (log) |
| [synthetic-large-2400-240000-sparse-schur-cudss.log](../results/209town/synthetic-large-2400-240000-sparse-schur-cudss.log) | 原始控制台输出 (log) |
| [synthetic-large-2400-240000-dense-schur-cuda.log](../results/209town/synthetic-large-2400-240000-dense-schur-cuda.log) | 原始控制台输出 (log) |
| [synthetic-large-2400-240000-sparse-schur-suitesparse.log](../results/209town/synthetic-large-2400-240000-sparse-schur-suitesparse.log) | 原始控制台输出 (log) |
| [synthetic-large-2400-240000-iterative-schur-jacobi.log](../results/209town/synthetic-large-2400-240000-iterative-schur-jacobi.log) | 原始控制台输出 (log) |
| [synthetic-large-4800-480000-cuda.log](../results/209town/synthetic-large-4800-480000-cuda.log) | 原始控制台输出 (log) |
| [synthetic-large-4800-480000-sparse-schur-cudss.log](../results/209town/synthetic-large-4800-480000-sparse-schur-cudss.log) | 原始控制台输出 (log) |
| [synthetic-large-4800-480000-dense-schur-cuda.log](../results/209town/synthetic-large-4800-480000-dense-schur-cuda.log) | 原始控制台输出 (log) |
| [synthetic-large-4800-480000-sparse-schur-suitesparse.log](../results/209town/synthetic-large-4800-480000-sparse-schur-suitesparse.log) | 原始控制台输出 (log) |
| [synthetic-large-4800-480000-iterative-schur-jacobi-once.log](../results/209town/synthetic-large-4800-480000-iterative-schur-jacobi-once.log) | 原始控制台输出 (log) |
