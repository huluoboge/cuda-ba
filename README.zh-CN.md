# cuda bundle adjustment

[English](README.md) | 简体中文

> 本文与英文版 [README.md](README.md) 内容保持一致，修改任一版本时请同步更新另一版本。

本项目提供面向 CUDA 的 Brown–Conrady bundle adjustment。自有求解器在同一套
Levenberg–Marquardt 迭代里联合优化相机位姿、三维点和共享内参。

## 目录与目标

- `src/`：本项目自己的 CUDA 求解器和头文件，使用 `cba` 命名空间，按 MIT
  许可发布。
- `third_party/pba/`：原版及修改后的 Parallel Bundle Adjustment 源码，作为
  独立的 Classic PBA 目标，按其 GPLv3 许可发布。
- `benchmarks/`：用 Classic PBA 和 CUDA 求解器做可重复的性能、收敛和数值比较。

Classic PBA 不会链接进 `cba::cba`。如果分发包含 Classic PBA 的 benchmark 或
可执行文件，需要同时遵守 `third_party/pba/COPYING` 中的 GPLv3 条款。

## 模型

内参顺序是 `fx, fy/fx, cx, cy, k1, k2, k3, p1, p2`。切向畸变使用 Bentley
约定：`p1` 主要影响水平方向，`p2` 主要影响竖直方向。位姿由世界到相机的
旋转 `R`（行主序）和相机中心 `C` 组成，相机坐标为 `R (X - C)`。每一步把 `R`
左乘 `exp(w)`，并给 `C` 加上增量，所以每个位姿是 6 个自由度。
`rotationFromQuaternion` 和 `quaternionFromRotation` 负责与 Hamilton 四元数
互相转换，分量顺序与 Eigen 系数一致，为 `[x, y, z, w]`。

## 固定参数

固定的参数会直接从线性系统中移除，而不是把雅可比列置零，所以固定得越多，求解越快：

- `Calibration::fixed` 是九个内参的位掩码，任意组合都可以。
  `fixedDistortion(FreeDistortion::K1K2)` 以及其他模式（`None`、`K1`、
  `K1K2K3`、`All`）生成常用的"只开前几项"掩码。固定的分量保持原值。需要不同
  掩码的相机应放在不同的内参组里。
- `Pose::fixed` 移除一个位姿。做 local BA 时，把窗口外的位姿都固定即可。此时
  相机雅可比只为自由位姿或自由内参的观测保存。
- `Point::fixed` 把点从 Schur 消元中移除。
- `Problem::scale_gauge = {anchor, pose}` 与固定的 `anchor` 一起消除相似变换
  规范自由度：`pose` 与 anchor 中心的距离保持初值，它的中心只在这个球面上移动。
- 没有任何位姿或内参是自由的时候，`solveCuda` 对每个点独立做 LM，不走 PCG。
  `refinePointsCuda` 做同样的事，并且忽略相机的固定标记。

## 求解

每一步先线性化重投影误差，再用预条件共轭梯度解正规方程，然后按当前阻尼决定
是否接受更新。Huber 阈值的单位是像素；小于等于 0 时退化为平方损失。

可用的求解选项包括完整法方程 PCG、隐式 Schur PCG、FP32 线性化、异步 CUDA
stream，以及 CUDA Graph 控制的 PCG。`DeviceGraph` 需要 CUDA 12.4 或更新版本。

## 构建

需要 CMake 3.24、C++17，以及带 cuBLAS、cuSOLVER 的 CUDA Toolkit。下面的
`120` 应按本机 GPU 修改：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
ctest --test-dir build --output-on-failure
./build/cba_test --cuda
```

只构建核心库和 Classic PBA 时，可以关闭 benchmark：

```sh
cmake -S . -B build -DCBA_BUILD_BENCHMARK=OFF
```

如果只需要 MIT 核心库，可以同时关闭 Classic PBA：

```sh
cmake -S . -B build -DCBA_ENABLE_CLASSIC_PBA=OFF \
  -DCBA_BUILD_BENCHMARK=OFF
```

启用原版 PBA CUDA 基线：

```sh
cmake -S . -B build -DCBA_ENABLE_LEGACY_CUDA=ON
```

## 接入

```cmake
add_subdirectory(cuda-ba)
target_link_libraries(my_app PRIVATE cba::cba)
```

```cpp
#include "BrownBundle.h"

cba::Problem problem;
// Fill calibrations, poses, points and observations, then for example:
problem.calibrations[0].fixed = cba::fixedDistortion(cba::FreeDistortion::K1K2);
problem.poses[0].fixed = true;
problem.scale_gauge = {0, 1};

cba::Options options;
options.linear_solver = cba::LinearSolver::SchurPCG;
options.linear_precision = cba::LinearPrecision::Float32;
options.execution_mode = cba::ExecutionMode::AsyncStream;
options.cg_control = cba::CgControl::DeviceGraph;

cba::Summary summary;
if (!cba::solveCuda(problem, options, summary)) {
    // summary.error
}
```

`solveCuda` 会就地更新 `problem` 里未固定的位姿、点和内参。`summary` 给出初始
与最终代价、接受的迭代次数和共轭梯度迭代次数。按逐点精化方式求解时，
`summary.point_refinement` 为 true。

## Benchmark

```sh
./build/cba_benchmark --scene pinhole --cameras 48 --points 5000 \
  --track 8 --seed 7 --noise 0.2 --threads 8 --steps 50 --repeats 3
./build/cba_snapshot_benchmark --input /path/to/insightat/ba_snapshot/run_ID \
  --report build/insightat-replay.json
```

快照基准直接回放 InsightAT 的 v2 因子图，对照保存的 Ceres 参考解检查精度，并输出逐 case 的 CUDA 性能和能力结果。
更多输入格式、Classic PBA 对比、FP32、CUDA Graph 和参考 Spirula 思路的 Sim3 粗修正说明，
见 [`benchmarks/README.md`](benchmarks/README.md)。

## 评测报告

- [Benchmark 复现说明](benchmarks/README.md)
- [209town 技术评测报告](benchmarks/reports/209town.md)
- [209town 报告索引与 Release 链接](benchmarks/reports/README.md)
- [209town 快照数据与下载说明](benchmarks/data/209town/README.md)

209town 是一次包含 209 张源影像的无人机航拍数据。InsightAT 在重建过程中
记录了 417 次可回放的 BA 调用快照。原始快照压缩包通过
[GitHub Release 附件](https://github.com/huluoboge/cuda-ba/releases/tag/benchmark-209town-2026-11-29)
分发，不进入 Git 历史。

## 许可

本仓库是多许可证项目：

- `src/` 和本项目自己的测试、benchmark 源文件适用 MIT，详见 [LICENSE](LICENSE)；
  链接 Classic PBA 的 benchmark 可执行文件仍需按 GPLv3 处理。
- `third_party/pba/` 及其修改适用 GPLv3，详见
  [`third_party/pba/COPYING`](third_party/pba/COPYING)。
- 第三方来源和算法参考见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
