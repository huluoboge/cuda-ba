// SPDX-License-Identifier: MIT
#include "BrownProjection.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace cba;

namespace {

std::array<double, 2> pixels(const Pose& pose, const Point& point, const Calibration& c,
                             Jacobian* jac = nullptr) {
    double rotated[3]{}, q[3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) rotated[i] += pose.rotation[i * 3 + j] * point.xyz[j];
        q[i] = rotated[i] + pose.translation[i];
    }
    Projection projection;
    if (!project(c.values, q, projection, jac != nullptr))
        throw std::runtime_error("invalid test projection");
    if (jac) linearize(pose, point, c, rotated, projection, 1, *jac);
    return {projection.pixel[0], projection.pixel[1]};
}

void checkJacobian() {
    const Calibration calibration{{910, 0.97, 740, 518, -0.07, 0.018, -0.003, 0.004, -0.013}};
    const double rotation[6]{0.12, -0.28, 0.17, 0.21, -0.45, 0.11};
    const Pose pose = updatePose({}, rotation);
    const Point point{{1.18, -0.91, 3.42}};
    Jacobian j;
    const auto value = pixels(pose, point, calibration, &j);
    constexpr double h = 1e-5;
    for (int col = 0; col < 18; ++col) {
        auto perturb = [&](double delta) {
            Pose p = pose;
            Point x = point;
            Calibration c = calibration;
            if (col < 6) {
                double step[6]{};
                step[col] = delta;
                p = updatePose(p, step);
            } else if (col < 15) {
                c.values[col - 6] += delta;
            } else {
                x.xyz[col - 15] += delta;
            }
            return pixels(p, x, c);
        };
        const auto a = perturb(h);
        const auto b = perturb(-h);
        for (int row = 0; row < 2; ++row) {
            const double exact = row == 0 ? j.x[col] : j.y[col];
            const double numeric = (a[row] - b[row]) / (2 * h);
            if (std::abs(numeric - exact) > 2e-6 * std::max(1.0, std::abs(exact)))
                throw std::runtime_error("finite difference mismatch at column " + std::to_string(col));
        }
    }

    const double* k = calibration.values;
    const double xyz[3]{0.5, -0.9, 1.5};
    Projection projection;
    if (!project(k, xyz, projection, false)) throw std::runtime_error("invalid Bentley test point");
    const double x = xyz[0] / xyz[2], y = xyz[1] / xyz[2];
    const double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
    const double rad = 1 + k[K1] * r2 + k[K2] * r4 + k[K3] * r6;
    const double u = k[Fx] * (x * rad + k[P1] * (r2 + 2 * x * x) + 2 * k[P2] * x * y) + k[Cx];
    const double v = k[Fx] * k[Aspect] *
        (y * rad + 2 * k[P1] * x * y + k[P2] * (r2 + 2 * y * y)) + k[Cy];
    if (std::abs(projection.pixel[0] - u) > 1e-10 ||
        std::abs(projection.pixel[1] - v) > 1e-10 || !std::isfinite(value[0]))
        throw std::runtime_error("Bentley projection mismatch");
}

void checkCudaJointSolve() {
    Problem p;
    Calibration exact{{980, 1.02, 712, 513, -0.08, 0.014, -0.002, 0.003, -0.006}};
    exact.fixed = (1u << Fx) | (1u << Aspect) | (1u << Cx) | (1u << Cy);
    p.calibrations.push_back(exact);
    const Calibration second{{870, 0.98, 640, 405, -0.052, 0.011, -0.001, -0.004, 0.005}};
    p.calibrations.push_back(second);
    for (int i = 0; i < 8; ++i) {
        Pose pose;
        pose.translation[0] = 0.55 * (i % 4) - 0.7;
        pose.calibration = i / 4;
        pose.translation[1] = (i % 2 == 0 ? -0.25 : 0.25);
        pose.fixed = i != 2;
        p.poses.push_back(pose);
    }
    for (int i = 0; i < 81; ++i)
        p.points.push_back({{(i % 9 - 4) * 0.38, (i / 9 - 4) * 0.3,
                             2.2 + (i % 7) * 0.21}, i % 3 != 0});
    for (uint32_t image = 0; image < p.poses.size(); ++image) {
        for (uint32_t point = 0; point < p.points.size(); ++point) {
            const auto xy = pixels(p.poses[image], p.points[point], p.calibrations[p.poses[image].calibration]);
            p.observations.push_back({image, point, xy[0], xy[1]});
        }
    }

    {
        Problem points_only = p;
        for (auto& pose : points_only.poses) pose.fixed = true;
        for (auto& calibration : points_only.calibrations)
            calibration.fixed = (1u << IntrinsicCount) - 1;
        points_only.points[0].xyz[1] += 0.1;
        Options point_options;
        point_options.linear_solver = LinearSolver::SchurPCG;
        point_options.huber_pixels = 0;
        Summary result;
        if (!solveCuda(points_only, point_options, result) ||
            !(result.final_cost < 1e-10) || result.cg_iterations != 0)
            throw std::runtime_error("Schur failed to update points with fixed cameras");
    }
    const auto targetPoint = p.points[0];
    const auto targetPose = p.poses[2];
    p.poses[2].translation[0] += 0.08;
    p.points[0].xyz[1] += 0.1;
    for (unsigned i = K1; i < IntrinsicCount; ++i) p.calibrations[0].values[i] = 0;
    p.calibrations[1].values[Fx] += 30;
    p.calibrations[1].values[Aspect] -= 0.031;
    p.calibrations[1].values[Cx] += 12;
    p.calibrations[1].values[Cy] -= 10;
    for (unsigned i = K1; i < IntrinsicCount; ++i) p.calibrations[1].values[i] = 0;
    Options options;
    options.cg_tolerance = 1e-3;
    options.huber_pixels = 0;
    {
        Problem full_step = p, schur_step = p;
        Options precise = options;
        precise.max_steps = 1;
        precise.max_cg_iterations = 600;
        precise.cg_tolerance = 1e-11;
        Summary full, schur;
        precise.linear_solver = LinearSolver::FullPCG;
        if (!solveCuda(full_step, precise, full)) throw std::runtime_error(full.error);
        precise.linear_solver = LinearSolver::SchurPCG;
        if (!solveCuda(schur_step, precise, schur)) throw std::runtime_error(schur.error);
        if (full.accepted_steps != 1 || schur.accepted_steps != 1 ||
            std::abs(full.final_cost - schur.final_cost) > 1e-7 * full.final_cost)
            throw std::runtime_error("full and Schur trial costs disagree");
        auto checkClose = [](const auto& a, const auto& b) {
            for (size_t j = 0; j < std::size(a); ++j)
                if (std::abs(a[j] - b[j]) > 1e-9 * std::max(1.0, std::abs(a[j])))
                    throw std::runtime_error("full and Schur LM updates disagree");
        };
        for (size_t i = 0; i < p.poses.size(); ++i) {
            checkClose(full_step.poses[i].rotation, schur_step.poses[i].rotation);
            checkClose(full_step.poses[i].translation, schur_step.poses[i].translation);
        }
        for (size_t i = 0; i < p.points.size(); ++i)
            checkClose(full_step.points[i].xyz, schur_step.points[i].xyz);
        for (size_t i = 0; i < p.calibrations.size(); ++i)
            checkClose(full_step.calibrations[i].values, schur_step.calibrations[i].values);
    }
    options.linear_solver = LinearSolver::SchurPCG;
    const Problem joint_initial = p;
    Summary summary;
    if (!solveCuda(p, options, summary)) throw std::runtime_error(summary.error);
    if (!(summary.final_cost < 1e-6 && summary.accepted_steps > 0))
        throw std::runtime_error("joint CUDA solve did not converge");
    Problem async_problem = joint_initial;
    Options async_options = options;
    async_options.allocation_mode = AllocationMode::CudaAsyncPool;
    Summary async_summary;
    if (!solveCuda(async_problem, async_options, async_summary) ||
        std::abs(async_summary.final_cost - summary.final_cost) > 1e-7)
        throw std::runtime_error("CUDA async-pool solve disagrees with synchronous solve");
    Problem coarse_problem = joint_initial;
    Options coarse_options = options;
    coarse_options.coarse_correction = CoarseCorrection::SpirulaSim3Always;
    Summary coarse_summary;
    if (!solveCuda(coarse_problem, coarse_options, coarse_summary))
        throw std::runtime_error(coarse_summary.error);
    if (!(coarse_summary.final_cost < 1e-6 && coarse_summary.accepted_steps > 0 &&
          coarse_summary.coarse_builds > 0) ||
        std::abs(coarse_summary.final_cost - summary.final_cost) > 1e-7)
        throw std::runtime_error("Spirula coarse correction disagrees with Schur PCG");
    auto checkFloatSolve = [&](Options variant) {
        Problem fp32 = joint_initial;
        variant.linear_precision = LinearPrecision::Float32;
        Summary result;
        if (!solveCuda(fp32, variant, result)) throw std::runtime_error(result.error);
        if (!(result.final_cost < 1e-6) || result.accepted_steps < 1 ||
            fp32.calibrations[0].values[Fx] != joint_initial.calibrations[0].values[Fx] ||
            fp32.poses[0].translation[0] != joint_initial.poses[0].translation[0])
            throw std::runtime_error("FP32 solve disagrees with FP64 or changed fixed parameters");
        for (size_t group = 0; group < p.calibrations.size(); ++group)
            for (unsigned i = 0; i < IntrinsicCount; ++i)
                if (std::abs(fp32.calibrations[group].values[i] - p.calibrations[group].values[i]) > 1e-4)
                    throw std::runtime_error("FP32 and FP64 shared calibration disagree");
        return result;
    };
    const Summary fp32 = checkFloatSolve(options);
    if (fp32.device_buffer_bytes >= summary.device_buffer_bytes)
        throw std::runtime_error("FP32 linear buffers should be smaller");
    checkFloatSolve(coarse_options);
    Options fp32_default = options;
    fp32_default.linear_solver = LinearSolver::FullPCG;
    fp32_default.execution_mode = ExecutionMode::DefaultStream;
    checkFloatSolve(fp32_default);
#ifdef CBA_TEST_CUDA_GRAPH
    Options graph_options = async_options;
    graph_options.cg_control = CgControl::DeviceGraph;
    const Summary graph = checkFloatSolve(graph_options);
    if (graph.cg_graph_launches != uint32_t(graph.attempted_steps) ||
        graph.host_checkpoints != uint64_t(graph.attempted_steps) + 2)
        throw std::runtime_error("PCG graph should require one host checkpoint per LM attempt");
    Problem limited = joint_initial;
    graph_options.max_steps = 1;
    graph_options.max_cg_iterations = 1;
    Summary limited_graph;
    if (!solveCuda(limited, graph_options, limited_graph) || limited_graph.cg_iterations != 1 ||
        limited_graph.cg_graph_launches != 1)
        throw std::runtime_error("PCG graph should honor the iteration limit");
#endif
    for (unsigned i = K1; i < IntrinsicCount; ++i)
        if (std::abs(p.calibrations[0].values[i] - exact.values[i]) > 1e-4)
            throw std::runtime_error("shared distortion was not recovered");
    for (unsigned i = 0; i < K1; ++i)
        if (p.calibrations[0].values[i] != exact.values[i])
            throw std::runtime_error("fixed calibration changed");
    for (unsigned i = 0; i < IntrinsicCount; ++i)
        if (std::abs(p.calibrations[1].values[i] - second.values[i]) > 1e-4)
            throw std::runtime_error("second shared calibration was not recovered");
    if (std::abs(p.poses[2].translation[0] - targetPose.translation[0]) > 1e-4 ||
        std::abs(p.points[0].xyz[1] - targetPoint.xyz[1]) > 1e-4)
        throw std::runtime_error("pose or point was not recovered");
    std::cout << "CUDA joint solve: " << summary.initial_cost << " -> " << summary.final_cost << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        checkJacobian();
        std::cout << "Bentley projection and 18 Jacobian columns passed\n";
        if (argc == 2 && std::strcmp(argv[1], "--cuda") == 0) checkCudaJointSolve();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
