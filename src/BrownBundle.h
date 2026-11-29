// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cba {

enum Intrinsic : unsigned { Fx, Aspect, Cx, Cy, K1, K2, K3, P1, P2, IntrinsicCount };

struct Calibration {
    double values[IntrinsicCount]{1, 1};
    // Bit i keeps values[i] constant; any combination is allowed.
    uint32_t fixed = 0;
};

enum class FreeDistortion { None, K1, K1K2, K1K2K3, All };

// Calibration::fixed bits for the distortion terms that `free` keeps constant.
constexpr uint32_t fixedDistortion(FreeDistortion free) {
    constexpr uint32_t tangential = (1u << P1) | (1u << P2);
    switch (free) {
    case FreeDistortion::None: return tangential | (1u << K1) | (1u << K2) | (1u << K3);
    case FreeDistortion::K1: return tangential | (1u << K2) | (1u << K3);
    case FreeDistortion::K1K2: return tangential | (1u << K3);
    case FreeDistortion::K1K2K3: return tangential;
    case FreeDistortion::All: return 0;
    }
    return 0;
}

struct Pose {
    // World-to-camera rotation, row-major. Camera coordinates are R (X - C).
    double rotation[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double center[3]{};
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

// Keeps |C[pose] - C[anchor]| at its initial value. The anchor pose must be fixed, so the
// pair removes all seven similarity gauge freedoms.
struct ScaleGauge {
    int32_t anchor = -1;
    int32_t pose = -1;
};

struct CalibrationBounds {
    static constexpr double infinity = std::numeric_limits<double>::infinity();
    double lower[IntrinsicCount]{-infinity, -infinity, -infinity, -infinity, -infinity,
                                 -infinity, -infinity, -infinity, -infinity};
    double upper[IntrinsicCount]{infinity, infinity, infinity, infinity, infinity,
                                 infinity, infinity, infinity, infinity};
};

struct FocalPrior {
    uint32_t calibration;
    // Residual: sqrt(weight) * (fx - target).
    double target, weight;
};

struct CenterDistancePrior {
    uint32_t first_pose, second_pose;
    // Residual: sqrt(weight) * (distance - target) / target.
    double target, weight;
};

// Tikhonov factors use the input poses and calibrations as their targets.
struct PoseRegularization {
    uint32_t pose;
    double weight;
};

struct CalibrationRegularization {
    uint32_t calibration;
    double weight;
};

struct Problem {
    std::vector<Calibration> calibrations;
    std::vector<Pose> poses;
    std::vector<Point> points;
    std::vector<Observation> observations;
    ScaleGauge scale_gauge;
    // Empty or one box per calibration. Bounds apply only to free components.
    std::vector<CalibrationBounds> calibration_bounds;
    std::vector<FocalPrior> focal_priors;
    std::vector<CenterDistancePrior> center_distance_priors;
    std::vector<PoseRegularization> pose_regularization;
    std::vector<CalibrationRegularization> calibration_regularization;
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
    // Evaluate the algebraic Brown projection for any nonzero depth.
    bool algebraic_projection = false;
};

struct Summary {
    double initial_cost = 0;
    double final_cost = 0;
    // For point refinement, the largest per-point LM step counts.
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
    bool point_refinement = false;
};

// A nonpositive Huber threshold selects squared loss. Fixed poses, points and intrinsic
// components are removed from the linear system. When no camera parameter is free, the
// solve runs as independent per-point refinement.
bool solveCuda(Problem& problem, const Options& options, Summary& summary);

// Refines unfixed points with every pose and calibration held constant, regardless of
// their fixed flags. Uses max_steps, initial_damping, relative_cost_tolerance,
// huber_pixels, algebraic_projection, allocation_mode and execution_mode.
bool refinePointsCuda(Problem& problem, const Options& options, Summary& summary);

// Hamilton quaternions in Eigen coefficient order [x, y, z, w].
inline void rotationFromQuaternion(const double q[4], double r[9]) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const double x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
    r[0] = 1 - 2 * (y * y + z * z);
    r[1] = 2 * (x * y - z * w);
    r[2] = 2 * (x * z + y * w);
    r[3] = 2 * (x * y + z * w);
    r[4] = 1 - 2 * (x * x + z * z);
    r[5] = 2 * (y * z - x * w);
    r[6] = 2 * (x * z - y * w);
    r[7] = 2 * (y * z + x * w);
    r[8] = 1 - 2 * (x * x + y * y);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline void quaternionFromRotation(const double r[9], double q[4]) {
    const double trace = r[0] + r[4] + r[8];
    if (trace > 0) {
        const double s = 2 * std::sqrt(trace + 1);
        q[3] = 0.25 * s;
        q[0] = (r[7] - r[5]) / s;
        q[1] = (r[2] - r[6]) / s;
        q[2] = (r[3] - r[1]) / s;
    } else if (r[0] > r[4] && r[0] > r[8]) {
        const double s = 2 * std::sqrt(1 + r[0] - r[4] - r[8]);
        q[3] = (r[7] - r[5]) / s;
        q[0] = 0.25 * s;
        q[1] = (r[1] + r[3]) / s;
        q[2] = (r[2] + r[6]) / s;
    } else if (r[4] > r[8]) {
        const double s = 2 * std::sqrt(1 + r[4] - r[0] - r[8]);
        q[3] = (r[2] - r[6]) / s;
        q[0] = (r[1] + r[3]) / s;
        q[1] = 0.25 * s;
        q[2] = (r[5] + r[7]) / s;
    } else {
        const double s = 2 * std::sqrt(1 + r[8] - r[0] - r[4]);
        q[3] = (r[3] - r[1]) / s;
        q[0] = (r[2] + r[6]) / s;
        q[1] = (r[5] + r[7]) / s;
        q[2] = 0.25 * s;
    }
}

} // namespace cba
