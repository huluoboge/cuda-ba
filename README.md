# cuda bundle adjustment

在同一套 Levenberg–Marquardt 迭代里联合优化相机位姿、三维点和每台物理相机共享的 Brown–Conrady 内参。

## 模型

内参顺序是 `fx, fy/fx, cx, cy, k1, k2, k3, p1, p2`。切向畸变用 Bentley 约定：`p1` 主要影响水平方向，`p2` 主要影响竖直方向。位姿是世界到相机的旋转 `R` 和平移 `t`，按行主序存放，相机坐标为 `R X + t`。

坐标系和尺度由调用者固定。把不需要更新的位姿、三维点或内参分量标成固定即可。

## 求解

每一步先线性化重投影误差，再用预条件共轭梯度解正规方程，然后按当前阻尼决定是否接受更新。Huber 阈值的单位是像素；小于等于 0 时退化为平方损失。

默认求解器是 FP64 的完整法方程 PCG。更快的路径是隐式 Schur PCG、FP32 线性化，以及整段共轭梯度留在 GPU 上执行：

| 选项 | 取值 |
| --- | --- |
| `linear_solver` | `SchurPCG` |
| `linear_precision` | `Float32` |
| `execution_mode` | `AsyncStream` |
| `cg_control` | `DeviceGraph` |

`DeviceGraph` 需要 CUDA 12.4 或更新的版本。

## 构建

需要 CMake 3.24、C++17，以及带 cuBLAS、cuSOLVER 的 CUDA Toolkit。`120` 是 RTX 5090 的原生架构，按本机 GPU 修改。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
ctest --test-dir build --output-on-failure
./build/cba_test --cuda
```

## 接入

```cmake
add_subdirectory(cuda-ba)
target_link_libraries(my_app PRIVATE cba::cba)
```

```cpp
#include "cba/BrownBundle.h"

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

`solveCuda` 会就地更新 `problem` 里未固定的位姿、点和内参。`summary` 给出初始与最终代价、接受的迭代次数和共轭梯度迭代次数。

## 许可

本项目以 MIT 许可发布。Copyright (c) 2026 huyang0909。全文见 [LICENSE](LICENSE)。
