// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cba {

enum Intrinsic : unsigned { Fx, Aspect, Cx, Cy, K1, K2, K3, P1, P2, IntrinsicCount };

struct Calibration {
    double values[IntrinsicCount]{1, 1};
    uint32_t fixed = 0;
};

struct Pose {
    double rotation[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double translation[3]{};
    uint32_t calibration = 0;
    bool fixed = false;
};

struct Point {
    double xyz[3]{};
    bool fixed = false;
};

struct Observation {
    uint32_t pose, point;
    double u, v;
    double scale = 1;
};

struct Problem {
    std::vector<Calibration> calibrations;
    std::vector<Pose> poses;
    std::vector<Point> points;
    std::vector<Observation> observations;
};

enum class LinearSolver { FullPCG, SchurPCG };
enum class CoarseCorrection { Disabled, SpirulaSim3, SpirulaSim3Always };
enum class AllocationMode { Synchronous, CudaAsyncPool };
enum class LinearPrecision { Float64, Float32 };
enum class ExecutionMode { DefaultStream, AsyncStream };
enum class CgControl { HostBatches, DeviceGraph };

struct Options {
    int max_steps = 50;
    int max_cg_iterations = 100;
    double initial_damping = 1e-3;
    double cg_tolerance = 0.1;
    double relative_cost_tolerance = 1e-8;
    double huber_pixels = 4;
    LinearSolver linear_solver = LinearSolver::FullPCG;
    CoarseCorrection coarse_correction = CoarseCorrection::Disabled;
    AllocationMode allocation_mode = AllocationMode::Synchronous;
    LinearPrecision linear_precision = LinearPrecision::Float64;
    ExecutionMode execution_mode = ExecutionMode::AsyncStream;
    CgControl cg_control = CgControl::HostBatches;
};

struct Summary {
    double initial_cost = 0;
    double final_cost = 0;
    int accepted_steps = 0;
    int attempted_steps = 0;
    std::string error;
    uint64_t cg_iterations = 0;
    uint64_t device_buffer_bytes = 0;
    uint32_t coarse_builds = 0;
    uint32_t coarse_applications = 0;
    uint64_t host_to_device_bytes = 0;
    uint64_t device_to_host_bytes = 0;
    uint64_t host_checkpoints = 0;
    uint32_t cg_graph_launches = 0;
};

// A nonpositive Huber threshold selects squared loss.
bool solveCuda(Problem& problem, const Options& options, Summary& summary);

} // namespace cba
