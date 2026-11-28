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
约定：`p1` 主要影响水平方向，`p2` 主要影响竖直方向。位姿是世界到相机的
旋转 `R` 和平移 `t`，按行主序存放，相机坐标为 `R X + t`。

坐标系和尺度由调用者固定。把不需要更新的位姿、三维点或内参分量标成固定即可。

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
与最终代价、接受的迭代次数和共轭梯度迭代次数。

## Benchmark

```sh
./build/cba_benchmark --scene pinhole --cameras 48 --points 5000 \
  --track 8 --seed 7 --noise 0.2 --threads 8 --steps 50 --repeats 3
```

更多输入格式、Classic PBA 对比、FP32、CUDA Graph 和参考 Spirula 思路的 Sim3 粗修正说明，
见 [`benchmarks/README.md`](benchmarks/README.md)。

## 许可

本仓库是多许可证项目：

- `src/` 和本项目自己的测试、benchmark 源文件适用 MIT，详见 [LICENSE](LICENSE)；
  链接 Classic PBA 的 benchmark 可执行文件仍需按 GPLv3 处理。
- `third_party/pba/` 及其修改适用 GPLv3，详见
  [`third_party/pba/COPYING`](third_party/pba/COPYING)。
- 第三方来源和算法参考见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
