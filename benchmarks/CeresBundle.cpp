// SPDX-License-Identifier: MIT
#include "CeresBundle.h"

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <ceres/version.h>

#include <Eigen/Geometry>
#include <array>
#include <thread>
#include <vector>

namespace cba::bench {
namespace {

using cba::IntrinsicCount;
using cba::Observation;
using cba::Problem;

template<typename T>
bool projectBrown(const T* k, const T* q, T* pixel) {
    if (!(q[2] > T(1e-12)) || !(k[0] > T(0)) || !(k[1] > T(0))) return false;
    const T iz = T(1) / q[2];
    const T x = q[0] * iz, y = q[1] * iz;
    const T xx = x * x, yy = y * y, xy = x * y;
    const T r2 = xx + yy, r4 = r2 * r2;
    const T rad = T(1) + r2 * (k[4] + r2 * (k[5] + r2 * k[6]));
    const T p1 = k[7], p2 = k[8];
    const T dx = x * rad + T(2) * p2 * xy + p1 * (r2 + T(2) * xx);
    const T dy = y * rad + T(2) * p1 * xy + p2 * (r2 + T(2) * yy);
    const T fx = k[0];
    const T fy = fx * k[1];
    pixel[0] = fx * dx + k[2];
    pixel[1] = fy * dy + k[3];
    return true;
}

struct BrownResidual {
    double u, v, scale;

    template<typename T>
    bool operator()(const T* pose, const T* point, const T* calibration, T* residual) const {
        const T relative[3]{point[0] - pose[3], point[1] - pose[4], point[2] - pose[5]};
        T rotated[3];
        ceres::AngleAxisRotatePoint(pose, relative, rotated);
        T pixel[2];
        if (!projectBrown(calibration, rotated, pixel)) return false;
        const T inv_scale = T(1) / T(scale);
        residual[0] = (pixel[0] - T(u)) * inv_scale;
        residual[1] = (pixel[1] - T(v)) * inv_scale;
        return true;
    }
};

void angleAxis(const double* rotation, double* step) {
    Eigen::Matrix3d matrix;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) matrix(row, col) = rotation[3 * row + col];
    const Eigen::AngleAxisd axis(matrix);
    const Eigen::Vector3d w = axis.angle() * axis.axis();
    step[0] = w.x();
    step[1] = w.y();
    step[2] = w.z();
}

void rotationMatrix(const double* step, double* rotation) {
    const Eigen::Vector3d w(step[0], step[1], step[2]);
    const double angle = w.norm();
    const Eigen::Matrix3d matrix = angle == 0
        ? Eigen::Matrix3d::Identity()
        : Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) rotation[3 * row + col] = matrix(row, col);
}

} // namespace

CeresSolveResult solveCeres(Problem& problem, int max_steps, int threads, const std::string& config) {
    CeresSolveResult result;
    std::vector<std::array<double, 6>> poses(problem.poses.size());
    std::vector<std::array<double, 3>> points(problem.points.size());
    std::vector<std::array<double, IntrinsicCount>> calibrations(problem.calibrations.size());
    for (size_t i = 0; i < poses.size(); ++i) {
        angleAxis(problem.poses[i].rotation, poses[i].data());
        for (int j = 0; j < 3; ++j) poses[i][3 + j] = problem.poses[i].center[j];
    }
    for (size_t i = 0; i < points.size(); ++i)
        for (int j = 0; j < 3; ++j) points[i][j] = problem.points[i].xyz[j];
    for (size_t i = 0; i < calibrations.size(); ++i)
        for (unsigned j = 0; j < IntrinsicCount; ++j)
            calibrations[i][j] = problem.calibrations[i].values[j];

    ceres::Problem ceres_problem;
    for (const Observation& obs : problem.observations) {
        const int group = int(problem.poses[obs.pose].calibration);
        ceres_problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<BrownResidual, 2, 6, 3, IntrinsicCount>(
                new BrownResidual{obs.u, obs.v, obs.scale}),
            nullptr, poses[obs.pose].data(), points[obs.point].data(), calibrations[group].data());
    }

    for (size_t i = 0; i < poses.size(); ++i)
        if (problem.poses[i].fixed) ceres_problem.SetParameterBlockConstant(poses[i].data());
    for (size_t i = 0; i < points.size(); ++i)
        if (problem.points[i].fixed) ceres_problem.SetParameterBlockConstant(points[i].data());
    for (size_t i = 0; i < calibrations.size(); ++i) {
        std::vector<int> fixed;
        for (unsigned j = 0; j < IntrinsicCount; ++j)
            if ((problem.calibrations[i].fixed >> j) & 1) fixed.push_back(int(j));
        if (fixed.size() == IntrinsicCount)
            ceres_problem.SetParameterBlockConstant(calibrations[i].data());
        else if (!fixed.empty())
            ceres_problem.SetManifold(calibrations[i].data(),
                                      new ceres::SubsetManifold(IntrinsicCount, fixed));
    }

    int workers = threads > 0 ? threads : int(std::thread::hardware_concurrency());
    if (workers < 1) workers = 1;
#if CERES_VERSION_MAJOR < 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR < 3)
    result.error = "Ceres 2.3 or newer is required for the configured CUDA backends";
    return result;
#else
    ceres::Solver::Options options;
    options.max_num_iterations = max_steps;
    options.max_linear_solver_iterations = 100;
    options.num_threads = workers;
    options.function_tolerance = 1e-8;
    options.gradient_tolerance = 1e-12;
    options.parameter_tolerance = 1e-12;
    options.eta = 0.1;
    options.minimizer_progress_to_stdout = false;
    if (config == "sparse-schur-cudss") {
        if (!ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::CUDA_SPARSE)) {
            result.error = "Ceres CUDA_SPARSE (cuDSS) is not available";
            return result;
        }
        options.linear_solver_type = ceres::SPARSE_SCHUR;
        options.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
    } else if (config == "dense-schur-cuda") {
        if (!ceres::IsDenseLinearAlgebraLibraryTypeAvailable(ceres::CUDA)) {
            result.error = "Ceres CUDA dense linear algebra is not available";
            return result;
        }
        options.linear_solver_type = ceres::DENSE_SCHUR;
        options.dense_linear_algebra_library_type = ceres::CUDA;
    } else if (config == "sparse-schur-suitesparse") {
        if (!ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::SUITE_SPARSE)) {
            result.error = "Ceres SuiteSparse is not available";
            return result;
        }
        options.linear_solver_type = ceres::SPARSE_SCHUR;
        options.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
    } else if (config == "iterative-schur-jacobi") {
        options.linear_solver_type = ceres::ITERATIVE_SCHUR;
        options.preconditioner_type = ceres::SCHUR_JACOBI;
    } else {
        result.error = "unknown Ceres configuration: " + config;
        return result;
    }
    ceres::Solver::Summary summary;
    ceres::Solve(options, &ceres_problem, &summary);
    if (summary.termination_type == ceres::FAILURE) {
        result.error = summary.message.empty() ? "Ceres solve failed" : summary.message;
        return result;
    }
    const bool valid =
        (config == "sparse-schur-cudss" && summary.linear_solver_type_used == ceres::SPARSE_SCHUR &&
         summary.sparse_linear_algebra_library_type == ceres::CUDA_SPARSE) ||
        (config == "dense-schur-cuda" && summary.linear_solver_type_used == ceres::DENSE_SCHUR &&
         summary.dense_linear_algebra_library_type == ceres::CUDA) ||
        (config == "sparse-schur-suitesparse" && summary.linear_solver_type_used == ceres::SPARSE_SCHUR &&
         summary.sparse_linear_algebra_library_type == ceres::SUITE_SPARSE) ||
        (config == "iterative-schur-jacobi" && summary.linear_solver_type_used == ceres::ITERATIVE_SCHUR &&
         summary.preconditioner_type_used == ceres::SCHUR_JACOBI);
    if (!valid) {
        result.error = "Ceres did not use the explicitly requested solver backend";
        return result;
    }
#endif
    for (size_t i = 0; i < poses.size(); ++i) {
        if (problem.poses[i].fixed) continue;
        rotationMatrix(poses[i].data(), problem.poses[i].rotation);
        for (int j = 0; j < 3; ++j) problem.poses[i].center[j] = poses[i][3 + j];
    }
    for (size_t i = 0; i < points.size(); ++i) {
        if (problem.points[i].fixed) continue;
        for (int j = 0; j < 3; ++j) problem.points[i].xyz[j] = points[i][j];
    }
    for (size_t i = 0; i < calibrations.size(); ++i)
        for (unsigned j = 0; j < IntrinsicCount; ++j)
            if (!((problem.calibrations[i].fixed >> j) & 1))
                problem.calibrations[i].values[j] = calibrations[i][j];
    result.steps = summary.num_successful_steps;
    for (const ceres::IterationSummary& iteration : summary.iterations)
        result.linear_iterations += iteration.linear_solver_iterations;
    result.ok = true;
    return result;
}

} // namespace cba::bench
