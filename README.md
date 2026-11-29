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
rotation `R`, stored row-major, and the camera center `C`, so camera
coordinates are `R (X - C)`. A step left-multiplies `R` by `exp(w)` and adds
to `C`, so every pose has six degrees of freedom. `rotationFromQuaternion` and
`quaternionFromRotation` convert to and from Hamilton quaternions in Eigen
coefficient order `[x, y, z, w]`.

## Fixed parameters

Fixed parameters are removed from the linear system instead of having their
Jacobian columns zeroed, so fixing more parameters makes a solve cheaper:

- `Calibration::fixed` is a bit mask over the nine intrinsics, and any
  combination is allowed. `fixedDistortion(FreeDistortion::K1K2)` and the
  other modes (`None`, `K1`, `K1K2K3`, `All`) produce the usual "first terms
  only" masks. Fixed terms keep their values. Cameras that need different
  masks belong in different calibration groups.
- `Pose::fixed` removes a pose. For local BA, fix the poses outside the
  window. Camera Jacobians are then stored only for observations of free
  poses or free intrinsics.
- `Point::fixed` removes a point from the Schur elimination.
- `Problem::scale_gauge = {anchor, pose}` removes the similarity gauge
  together with a fixed `anchor`: `pose` keeps its initial distance from the
  anchor's center, and only its center moves on that sphere.
- When no pose or intrinsic is free, `solveCuda` refines each point with an
  independent LM, without PCG. `refinePointsCuda` does the same while
  ignoring the camera fixed flags.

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

`solveCuda` updates the unfixed poses, points and intrinsics in `problem` in
place. `summary` reports the initial and final cost, the number of accepted
iterations, and the number of conjugate gradient iterations.
`summary.point_refinement` is set when the solve ran as per-point refinement.

## Benchmark

```sh
./build/cba_benchmark --scene pinhole --cameras 48 --points 5000 \
  --track 8 --seed 7 --noise 0.2 --threads 8 --steps 50 --repeats 3
./build/cba_snapshot_benchmark --input /path/to/insightat/ba_snapshot/run_ID \
  --report build/insightat-replay.json
```

The snapshot benchmark replays InsightAT v2 factor graphs and reports CUDA
performance, supported constraints and accuracy against the saved Ceres reference.
For the input format, Classic PBA comparisons, FP32, CUDA Graph and the
Spirula-inspired Sim3 coarse correction, see
[`benchmarks/README.md`](benchmarks/README.md) (in Chinese).

## Evaluation reports

- [Benchmark reproduction guide](benchmarks/README.md)
- [209town technical evaluation report](benchmarks/reports/209town.md)
- [209town report index and release links](benchmarks/reports/README.md)
- [209town snapshot data and download instructions](benchmarks/data/209town/README.md)

The 209town source scene is a 209-image UAV survey. InsightAT recorded 417
individual BA calls as replayable snapshots during reconstruction. The raw
snapshot archive is distributed as a
[GitHub Release asset](https://github.com/huluoboge/cuda-ba/releases/tag/benchmark-209town-2026-11-29)
and is intentionally not stored in Git history.

## License

This repository uses more than one license:

- `src/` and this project's own test and benchmark sources are MIT; see
  [LICENSE](LICENSE). Benchmark executables that link Classic PBA must still
  be treated as GPLv3.
- `third_party/pba/` and its modifications are GPLv3; see
  [`third_party/pba/COPYING`](third_party/pba/COPYING).
- Third-party sources and algorithm references are listed in
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
