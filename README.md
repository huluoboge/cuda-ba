# cuda bundle adjustment

English | [简体中文](README.zh-CN.md)

> This document mirrors the Chinese version, [README.zh-CN.md](README.zh-CN.md). When you change either one, update the other in the same change.

CUDA bundle adjustment with Brown–Conrady distortion. The solver jointly
optimizes camera poses, 3D points and shared intrinsics within a single
Levenberg–Marquardt iteration.

## Layout and targets

- `src/`: this project's CUDA solver and headers, in the `cba` namespace,
  released under the MIT license.
- `third_party/pba/`: the original and modified Parallel Bundle Adjustment
  sources, built as a separate Classic PBA target and released under its
  GPLv3 license.
- `benchmarks/`: reproducible performance, convergence and accuracy
  comparisons between Classic PBA and the CUDA solver.

Classic PBA is never linked into `cba::cba`. If you distribute a benchmark or
executable that includes Classic PBA, you must also comply with the GPLv3
terms in `third_party/pba/COPYING`.

## Model

Intrinsics are ordered `fx, fy/fx, cx, cy, k1, k2, k3, p1, p2`. Tangential
distortion uses the Bentley convention: `p1` mainly affects the horizontal
direction and `p2` the vertical direction. A pose is the world-to-camera
rotation `R` and translation `t`, stored row-major, so camera coordinates are
`R X + t`.

The caller fixes the coordinate frame and scale. Mark any pose, 3D point or
intrinsic component that should not change as fixed.

## Solving

Each step linearizes the reprojection error, solves the normal equations with
preconditioned conjugate gradients, and accepts or rejects the update based on
the current damping. The Huber threshold is in pixels; a value of 0 or less
selects squared loss.

Available options include full normal-equation PCG, implicit Schur PCG, FP32
linearization, an asynchronous CUDA stream, and PCG controlled by a CUDA
Graph. `DeviceGraph` requires CUDA 12.4 or later.

## Building

Requires CMake 3.24, C++17, and a CUDA Toolkit with cuBLAS and cuSOLVER.
Change `120` below to match your GPU:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
ctest --test-dir build --output-on-failure
./build/cba_test --cuda
```

To build only the core library and Classic PBA, turn off the benchmark:

```sh
cmake -S . -B build -DCBA_BUILD_BENCHMARK=OFF
```

To build only the MIT core library, also turn off Classic PBA:

```sh
cmake -S . -B build -DCBA_ENABLE_CLASSIC_PBA=OFF \
  -DCBA_BUILD_BENCHMARK=OFF
```

To enable the original PBA CUDA baseline:

```sh
cmake -S . -B build -DCBA_ENABLE_LEGACY_CUDA=ON
```

## Usage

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

`solveCuda` updates the unfixed poses, points and intrinsics in `problem` in
place. `summary` reports the initial and final cost, the number of accepted
iterations, and the number of conjugate gradient iterations.

## Benchmark

```sh
./build/cba_benchmark --scene pinhole --cameras 48 --points 5000 \
  --track 8 --seed 7 --noise 0.2 --threads 8 --steps 50 --repeats 3
```

For the input format, Classic PBA comparisons, FP32, CUDA Graph and the
Spirula-inspired Sim3 coarse correction, see
[`benchmarks/README.md`](benchmarks/README.md) (in Chinese).

## License

This repository uses more than one license:

- `src/` and this project's own test and benchmark sources are MIT; see
  [LICENSE](LICENSE). Benchmark executables that link Classic PBA must still
  be treated as GPLv3.
- `third_party/pba/` and its modifications are GPLv3; see
  [`third_party/pba/COPYING`](third_party/pba/COPYING).
- Third-party sources and algorithm references are listed in
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
