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
    double q[3];
    cameraPoint(pose, point.xyz, q);
    Projection projection;
    if (!project(c.values, q, projection, jac != nullptr))
        throw std::runtime_error("invalid test projection");
    if (jac) linearize(pose, q, projection, 1, *jac);
    return {projection.pixel[0], projection.pixel[1]};
}

double distance(const Pose& a, const Pose& b) {
    double d2 = 0;
    for (int i = 0; i < 3; ++i) d2 += (a.center[i] - b.center[i]) * (a.center[i] - b.center[i]);
    return std::sqrt(d2);
}

void observeAll(Problem& p) {
    p.observations.clear();
    for (uint32_t image = 0; image < p.poses.size(); ++image)
        for (uint32_t point = 0; point < p.points.size(); ++point) {
            const auto xy = pixels(p.poses[image], p.points[point], p.calibrations[p.poses[image].calibration]);
            p.observations.push_back({image, point, xy[0], xy[1]});
        }
}

void checkQuaternion() {
    const double step[6]{0.4, -1.1, 2.3};
    const Pose pose = updatePose({}, step);
    double q[4], r[9];
    quaternionFromRotation(pose.rotation, q);
    rotationFromQuaternion(q, r);
    for (int i = 0; i < 9; ++i)
        if (std::abs(r[i] - pose.rotation[i]) > 1e-12) throw std::runtime_error("quaternion round trip failed");
    const double half[4]{0, 0, std::sin(0.25), std::cos(0.25)};
    rotationFromQuaternion(half, r);
    if (std::abs(r[3] - std::sin(0.5)) > 1e-12) throw std::runtime_error("quaternion is not Hamilton [x, y, z, w]");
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
        pose.center[0] = 0.7 - 0.55 * (i % 4);
        pose.calibration = i / 4;
        pose.center[1] = (i % 2 == 0 ? 0.25 : -0.25);
        pose.fixed = i != 2;
        p.poses.push_back(pose);
    }
    for (int i = 0; i < 81; ++i)
        p.points.push_back({{(i % 9 - 4) * 0.38, (i / 9 - 4) * 0.3,
                             2.2 + (i % 7) * 0.21}, i % 3 != 0});
    observeAll(p);

    {
        Problem points_only = p;
        for (auto& pose : points_only.poses) pose.fixed = true;
        for (auto& calibration : points_only.calibrations)
            calibration.fixed = (1u << IntrinsicCount) - 1;
        for (auto& point : points_only.points)
            if (!point.fixed) {
                point.xyz[0] += 0.03;
                point.xyz[1] -= 0.05;
            }
        points_only.points[0].xyz[1] += 0.1;
        Options point_options;
        point_options.linear_solver = LinearSolver::SchurPCG;
        point_options.huber_pixels = 0;
        Summary result;
        if (!solveCuda(points_only, point_options, result) || !result.point_refinement ||
            !(result.final_cost < 1e-10) || result.cg_iterations != 0)
            throw std::runtime_error("point refinement failed with fixed cameras: " + result.error);
        for (size_t i = 0; i < p.points.size(); ++i)
            for (int k = 0; k < 3; ++k)
                if (std::abs(points_only.points[i].xyz[k] - p.points[i].xyz[k]) > 1e-7)
                    throw std::runtime_error("point refinement did not recover the points");

        Problem direct = p;
        for (auto& point : direct.points) point.xyz[2] += 0.04;
        const Problem before = direct;
        Summary direct_summary;
        if (!refinePointsCuda(direct, point_options, direct_summary) ||
            !(direct_summary.final_cost < direct_summary.initial_cost) ||
            std::memcmp(direct.poses.data(), before.poses.data(), sizeof(Pose) * direct.poses.size()) != 0 ||
            std::memcmp(direct.calibrations.data(), before.calibrations.data(),
                        sizeof(Calibration) * direct.calibrations.size()) != 0)
            throw std::runtime_error("refinePointsCuda changed cameras or did not descend");
    }
    const auto targetPoint = p.points[0];
    const auto targetPose = p.poses[2];
    p.poses[2].center[0] += 0.08;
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
            checkClose(full_step.poses[i].center, schur_step.poses[i].center);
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
            fp32.poses[0].center[0] != joint_initial.poses[0].center[0])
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
    if (std::abs(p.poses[2].center[0] - targetPose.center[0]) > 1e-4 ||
        std::abs(p.points[0].xyz[1] - targetPoint.xyz[1]) > 1e-4)
        throw std::runtime_error("pose or point was not recovered");
    std::cout << "CUDA joint solve: " << summary.initial_cost << " -> " << summary.final_cost << '\n';
}

// A free reconstruction whose gauge is removed by a fixed anchor and a scale pose, with
// only k1 and k2 free in a calibration whose other terms stay at nonzero values.
void checkCudaGaugeAndPartialDistortion() {
    Problem truth;
    Calibration k{{940, 1.01, 700, 520, -0.06, 0.012, -0.002, 0.002, -0.003}};
    k.fixed = (1u << Fx) | (1u << Aspect) | (1u << Cx) | (1u << Cy) | fixedDistortion(FreeDistortion::K1K2);
    truth.calibrations.push_back(k);
    for (int i = 0; i < 12; ++i) {
        const double step[6]{0.03 * (i % 3) - 0.03, 0.02 * (i % 4) - 0.03, 0.01 * i - 0.05};
        Pose pose = updatePose({}, step);
        pose.center[0] = 0.45 * (i % 4) - 0.7;
        pose.center[1] = 0.4 * (i / 4) - 0.4;
        pose.center[2] = 0.05 * (i % 5);
        truth.poses.push_back(pose);
    }
    for (int i = 0; i < 150; ++i)
        truth.points.push_back({{(i % 15 - 7) * 0.2, (i / 15 - 4.5) * 0.18, 2.4 + (i % 7) * 0.25}});
    observeAll(truth);
    truth.poses[0].fixed = true;
    truth.scale_gauge = {0, 7};
    const double target_distance = distance(truth.poses[0], truth.poses[7]);

    Problem p = truth;
    p.calibrations[0].values[K1] = 0;
    p.calibrations[0].values[K2] = 0;
    for (size_t i = 1; i < p.poses.size(); ++i) {
        const double step[6]{0.004, -0.003, 0.002, 0.02, -0.015, 0.01};
        p.poses[i] = updatePose(p.poses[i], step);
    }
    // The solver keeps the initial distance, so start the scale pose on the true sphere.
    const double initial_distance = distance(p.poses[0], p.poses[7]);
    for (int c = 0; c < 3; ++c)
        p.poses[7].center[c] = p.poses[0].center[c] +
            (p.poses[7].center[c] - p.poses[0].center[c]) * target_distance / initial_distance;
    for (auto& point : p.points) point.xyz[1] += 0.02;

    Options options;
    options.huber_pixels = 0;
    options.cg_tolerance = 1e-4;
    options.max_cg_iterations = 300;
    for (LinearSolver linear : {LinearSolver::FullPCG, LinearSolver::SchurPCG}) {
        Problem solved = p;
        options.linear_solver = linear;
        Summary summary;
        if (!solveCuda(solved, options, summary)) throw std::runtime_error(summary.error);
        if (!(summary.final_cost < 1e-8))
            throw std::runtime_error("gauge solve did not converge: " + std::to_string(summary.final_cost));
        if (std::abs(distance(solved.poses[0], solved.poses[7]) - target_distance) > 1e-12)
            throw std::runtime_error("scale gauge distance changed");
        for (unsigned i = 0; i < IntrinsicCount; ++i) {
            const bool free = i == K1 || i == K2;
            if (!free && solved.calibrations[0].values[i] != p.calibrations[0].values[i])
                throw std::runtime_error("fixed intrinsic changed");
            if (free && std::abs(solved.calibrations[0].values[i] - k.values[i]) > 1e-6)
                throw std::runtime_error("free distortion term was not recovered");
        }
        for (size_t i = 0; i < truth.poses.size(); ++i)
            for (int c = 0; c < 3; ++c)
                if (std::abs(solved.poses[i].center[c] - truth.poses[i].center[c]) > 1e-6)
                    throw std::runtime_error("gauge-fixed solve did not return the true poses");
    }

    Problem invalid = p;
    invalid.poses[0].fixed = false;
    Summary rejected;
    if (solveCuda(invalid, options, rejected)) throw std::runtime_error("unfixed gauge anchor was accepted");
    std::cout << "CUDA gauge and partial distortion solve passed\n";
}

// Local BA: most cameras are fixed, so the solver should allocate camera Jacobians only
// for the observations of the free window.
void checkCudaLocalWindow() {
    Problem truth;
    truth.calibrations.push_back({{900, 1, 640, 480}, (1u << IntrinsicCount) - 1});
    for (int i = 0; i < 40; ++i) {
        Pose pose;
        pose.center[0] = 0.15 * i - 3;
        truth.poses.push_back(pose);
    }
    for (int i = 0; i < 400; ++i)
        truth.points.push_back({{(i % 40) * 0.16 - 3.2, (i / 40 - 5) * 0.12, 4 + (i % 9) * 0.2}});
    for (uint32_t point = 0; point < truth.points.size(); ++point)
        for (uint32_t image = 0; image < truth.poses.size(); ++image) {
            if (std::abs(truth.poses[image].center[0] - truth.points[point].xyz[0]) > 1.2) continue;
            const auto xy = pixels(truth.poses[image], truth.points[point], truth.calibrations[0]);
            truth.observations.push_back({image, point, xy[0], xy[1]});
        }
    Problem local = truth, all_free = truth;
    for (size_t i = 0; i < local.poses.size(); ++i) {
        local.poses[i].fixed = i < 16 || i >= 22;
        all_free.poses[i].fixed = i == 0 || i == 39;
        if (!local.poses[i].fixed) {
            const double step[6]{0.002, -0.001, 0.001, 0.01, 0.01, -0.01};
            local.poses[i] = updatePose(local.poses[i], step);
            all_free.poses[i] = local.poses[i];
            all_free.poses[i].fixed = false;
        }
    }
    Options options;
    options.huber_pixels = 0;
    options.linear_solver = LinearSolver::SchurPCG;
    Summary local_summary, free_summary;
    if (!solveCuda(local, options, local_summary) || !(local_summary.final_cost < 1e-10))
        throw std::runtime_error("local window solve failed: " + local_summary.error);
    if (!solveCuda(all_free, options, free_summary))
        throw std::runtime_error(free_summary.error);
    if (!(local_summary.device_buffer_bytes * 3 < free_summary.device_buffer_bytes * 2))
        throw std::runtime_error("fixed cameras still occupy most solver buffers");
    for (size_t i = 0; i < local.poses.size(); ++i)
        for (int c = 0; c < 3; ++c)
            if (std::abs(local.poses[i].center[c] - truth.poses[i].center[c]) > 1e-7)
                throw std::runtime_error("local window did not recover its poses");
    std::cout << "CUDA local window solve passed: buffers " << local_summary.device_buffer_bytes
              << " vs " << free_summary.device_buffer_bytes << " bytes\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        checkJacobian();
        checkQuaternion();
        std::cout << "Bentley projection, 18 Jacobian columns and quaternions passed\n";
        if (argc == 2 && std::strcmp(argv[1], "--cuda") == 0) {
            checkCudaJointSolve();
            checkCudaGaugeAndPartialDistortion();
            checkCudaLocalWindow();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
