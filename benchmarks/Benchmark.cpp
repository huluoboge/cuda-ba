// SPDX-License-Identifier: MIT
#include "Dataset.h"

#include "BrownProjection.h"
#ifdef PBA_BENCH_CERES
#include "CeresBundle.h"
#endif
#include <pba/pba.h>
#ifdef PBA_BENCH_LEGACY_CUDA
#include <pba/SparseBundleCU.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace cba::bench;
using namespace cba;
using Clock = std::chrono::steady_clock;
constexpr uint32_t kFixedIntrinsics = (1u << IntrinsicCount) - 1;

struct BenchmarkOptions {
    SceneOptions scene;
    int steps = 50;
    int repeats = 3;
    int warmup = 0;
    int threads = 0;
    std::string solver = "all";
    std::string ceres_config;
    std::string linear = "both";
    std::string preconditioner = "block-jacobi";
    std::string allocation = "sync";
    std::string precision = "fp64";
    std::string stream = "async";
    std::string cg_control = "host";
    std::string input;
    std::string output;
    int free_poses = -1;
    std::string free_distortion = "all";
};

FreeDistortion freeDistortion(const std::string& name) {
    if (name == "none") return FreeDistortion::None;
    if (name == "k1") return FreeDistortion::K1;
    if (name == "k1k2") return FreeDistortion::K1K2;
    if (name == "k1k2k3") return FreeDistortion::K1K2K3;
    if (name == "all") return FreeDistortion::All;
    throw std::invalid_argument("invalid free distortion: " + name);
}

void usage(std::ostream& out) {
    out << "Usage: cba_benchmark [--scene pinhole|brown] [--solver all|classic|legacy-gpu|cuda|joint|frozen|ceres|compare]\n"
        << "                     [--linear full|schur|both] [--ceres-config sparse-schur-cudss|dense-schur-cuda|sparse-schur-suitesparse|iterative-schur-jacobi]\n"
        << "                     [--preconditioner block-jacobi|spirula-sim3|spirula-sim3-always]\n"
        << "                     [--allocation sync|async-pool]\n"
        << "                     [--precision fp64|fp32]\n"
        << "                     [--stream default|async]\n"
        << "                     [--cg-control host|graph]\n"
        << "                     [--cameras N] [--points N] [--track N] [--seed N]\n"
        << "                     [--noise PX] [--steps N] [--repeats N] [--warmup N] [--threads N]\n"
        << "                     [--input FILE | --output FILE]\n"
        << "                     [--free-poses N] [--free-distortion none|k1|k1k2|k1k2k3|all]\n"
        << "Pinhole: fixed known calibration, classic CPU double and CUDA.\n"
        << "--free-poses keeps N central poses free and fixes the rest at the truth (local BA);\n"
        << "  0 with a fixed calibration runs per-point refinement.\n"
        << "--free-distortion limits the free distortion terms of jointly solved calibrations.\n"
        << "Brown: two shared calibrations, CUDA with joint or frozen calibration.\n"
        << "Ceres presets are explicit: sparse/dense Schur direct Cholesky, SuiteSparse Cholesky, or Iterative Schur PCG.\n";
}

template <class T>
T number(const std::string& text) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid number: " + text);
    return value;
}

BenchmarkOptions parse(int argc, char** argv) {
    BenchmarkOptions opt;
    bool set_generation = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string val = argv[i];
        if (key == "--solver") opt.solver = val;
        else if (key == "--ceres-config") opt.ceres_config = val;
        else if (key == "--linear") opt.linear = val;
        else if (key == "--preconditioner") opt.preconditioner = val;
        else if (key == "--allocation") opt.allocation = val;
        else if (key == "--precision") opt.precision = val;
        else if (key == "--stream") opt.stream = val;
        else if (key == "--cg-control") opt.cg_control = val;
        else if (key == "--steps") opt.steps = number<int>(val);
        else if (key == "--repeats") opt.repeats = number<int>(val);
        else if (key == "--warmup") opt.warmup = number<int>(val);
        else if (key == "--threads") opt.threads = number<int>(val);
        else if (key == "--input") opt.input = val;
        else if (key == "--output") opt.output = val;
        else if (key == "--free-poses") opt.free_poses = number<int>(val);
        else if (key == "--free-distortion") opt.free_distortion = val;
        else {
            set_generation = true;
            if (key == "--cameras") opt.scene.cameras = number<int>(val);
            else if (key == "--points") opt.scene.points = number<int>(val);
            else if (key == "--track") opt.scene.track = number<int>(val);
            else if (key == "--seed") opt.scene.seed = number<unsigned>(val);
            else if (key == "--noise") opt.scene.noise = number<double>(val);
            else if (key == "--scene" && val == "pinhole") opt.scene.scene = Scene::Pinhole;
            else if (key == "--scene" && val == "brown") opt.scene.scene = Scene::Brown;
            else throw std::invalid_argument("invalid option or scene: " + std::string(key) + " " + val);
        }
    }
    if (opt.steps < 1 || opt.repeats < 1 || opt.threads < 0 || opt.warmup < 0)
        throw std::invalid_argument("expected positive steps/repeats and nonnegative warmup/threads");
    if ((opt.solver == "ceres" || opt.solver == "compare") && opt.ceres_config.empty())
        throw std::invalid_argument("--solver ceres|compare requires an explicit --ceres-config");
    if (!opt.input.empty() && (set_generation || !opt.output.empty()))
        throw std::invalid_argument("--input cannot be combined with generation options or --output");
    if (opt.linear != "both" && opt.linear != "full" && opt.linear != "schur")
        throw std::invalid_argument("invalid linear solver");
    if (opt.preconditioner != "block-jacobi" && opt.preconditioner != "spirula-sim3" &&
        opt.preconditioner != "spirula-sim3-always")
        throw std::invalid_argument("invalid preconditioner");
    if (opt.allocation != "sync" && opt.allocation != "async-pool")
        throw std::invalid_argument("invalid allocation mode");
    if (opt.precision != "fp64" && opt.precision != "fp32")
        throw std::invalid_argument("invalid linear precision");
    if (opt.stream != "default" && opt.stream != "async")
        throw std::invalid_argument("invalid CUDA stream mode");
    if (opt.cg_control != "host" && opt.cg_control != "graph")
        throw std::invalid_argument("invalid PCG control mode");
    if (opt.preconditioner != "block-jacobi" && opt.linear == "full")
        throw std::invalid_argument("Spirula coarse correction applies only to Schur PCG");
    if (opt.free_poses < -1) throw std::invalid_argument("expected nonnegative --free-poses");
    freeDistortion(opt.free_distortion);
    return opt;
}

void applyConstraints(Problem& p, const Dataset& d, const BenchmarkOptions& opt) {
    if (opt.free_poses >= 0 && opt.free_poses < int(p.poses.size())) {
        const int begin = (int(p.poses.size()) - opt.free_poses) / 2;
        for (int i = 0; i < int(p.poses.size()); ++i)
            if (i < begin || i >= begin + opt.free_poses) {
                p.poses[i] = d.truth.poses[i];
                p.poses[i].fixed = true;
            }
    }
    constexpr uint32_t distortion = fixedDistortion(FreeDistortion::None);
    const uint32_t fixed = fixedDistortion(freeDistortion(opt.free_distortion));
    for (auto& k : p.calibrations)
        if (k.fixed != kFixedIntrinsics) k.fixed = (k.fixed & ~distortion) | fixed;
}

void checkClassicModel(const Problem& problem) {
    for (const auto& k : problem.calibrations) {
        if (k.fixed != kFixedIntrinsics || k.values[Aspect] != 1 ||
            std::any_of(k.values + K1, k.values + IntrinsicCount, [](double v) { return v != 0; }))
            throw std::invalid_argument("classic comparison requires fixed undistorted calibration with square pixels");
    }
    for (const auto& point : problem.points)
        if (point.fixed) throw std::invalid_argument("classic comparison does not support fixed points");
    for (const auto& obs : problem.observations)
        if (obs.scale != 1) throw std::invalid_argument("classic comparison requires unit observation weights");
}

struct SolveResult {
    int steps;
    int64_t cg_iterations = -1;
    uint64_t device_buffer_bytes = 0;
    uint32_t coarse_builds = 0;
    uint32_t coarse_applications = 0;
    uint64_t host_to_device_bytes = 0;
    uint64_t device_to_host_bytes = 0;
    uint64_t host_checkpoints = 0;
    uint32_t cg_graph_launches = 0;
};

SolveResult runClassic(Problem& problem, const BenchmarkOptions& opt, ParallelBA& solver, bool schur) {
    std::vector<CameraT> cameras(problem.poses.size());
    for (size_t i = 0; i < cameras.size(); ++i) {
        const auto& pose = problem.poses[i];
        auto& cam = cameras[i];
        cam.SetFocalLength(problem.calibrations[pose.calibration].values[Fx]);
        double translation[3];
        for (int r = 0; r < 3; ++r)
            translation[r] = -(pose.rotation[3 * r] * pose.center[0] + pose.rotation[3 * r + 1] * pose.center[1] +
                               pose.rotation[3 * r + 2] * pose.center[2]);
        cam.SetTranslation(translation);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cam.m[r][c] = static_cast<float>(pose.rotation[3 * r + c]);
        if (pose.fixed) cam.SetConstantCamera();
    }

    std::vector<Point3D> points(problem.points.size());
    for (size_t i = 0; i < points.size(); ++i) points[i].SetPoint(problem.points[i].xyz);
    std::vector<Point2D> pixels;
    std::vector<int> point_ids, camera_ids;
    const size_t observations = problem.observations.size();
    pixels.reserve(observations);
    point_ids.reserve(observations);
    camera_ids.reserve(observations);
    for (const auto& obs : problem.observations) {
        const auto& k = problem.calibrations[problem.poses[obs.pose].calibration];
        pixels.emplace_back(obs.u - k.values[Cx], obs.v - k.values[Cy]);
        point_ids.push_back(int(obs.point));
        camera_ids.push_back(int(obs.pose));
    }

    auto* config = solver.GetInternalConfig();
    config->__verbose_level = 0;
    config->__lm_max_iteration = opt.steps;
    config->__lm_mse_threshold = 0;
    config->__cg_schur_complement = schur;
    if (opt.threads > 0) {
        char program[] = "cba_benchmark", flag[] = "-tnum";
        std::string count = std::to_string(opt.threads);
        char* argv[]{program, flag, count.data()};
        solver.ParseParam(3, argv);
    }
    solver.SetFixedIntrinsics(true);
    solver.SetCameraData(cameras.size(), cameras.data());
    solver.SetPointData(points.size(), points.data());
    solver.SetProjection(pixels.size(), pixels.data(), point_ids.data(), camera_ids.data());
    const int steps = solver.RunBundleAdjustment();
    if (config->GetBundleReturnCode() == 'E' || !std::isfinite(solver.GetMeanSquaredError()))
        throw std::runtime_error("classic PBA failed");
    for (size_t i = 0; i < points.size(); ++i) points[i].GetPoint(problem.points[i].xyz);
    for (size_t i = 0; i < cameras.size(); ++i) {
        if (problem.poses[i].fixed) continue;
        const auto& cam = cameras[i];
        auto& pose = problem.poses[i];
        double translation[3];
        cam.GetTranslation(translation);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                pose.rotation[3 * r + c] = cam.m[r][c];
        for (int c = 0; c < 3; ++c)
            pose.center[c] = -(pose.rotation[c] * translation[0] + pose.rotation[3 + c] * translation[1] +
                               pose.rotation[6 + c] * translation[2]);
    }
    return {steps, config->GetIterationsCG()};
}

SolveResult solveClassic(Problem& p, const BenchmarkOptions& opt) {
    ParallelBA solver(ParallelBA::PBA_CPU_DOUBLE);
    return runClassic(p, opt, solver, false);
}

#ifdef PBA_BENCH_LEGACY_CUDA
template<bool Schur>
SolveResult solveLegacyGpu(Problem& p, const BenchmarkOptions& opt) {
    SparseBundleCU solver(0);
    try {
        if (!solver.GetMemCapacity()) throw std::runtime_error("classic CUDA device unavailable");
        auto result = runClassic(p, opt, solver, Schur);
        result.device_buffer_bytes = solver.GetDeviceBufferBytes();
        return result;
    } catch (const char* op) {
        throw std::runtime_error(op ? op : "classic CUDA operation failed");
    }
}
#endif

#ifdef PBA_BENCH_CERES
SolveResult solveCeresBench(Problem& p, const BenchmarkOptions& opt) {
    const CeresSolveResult result = solveCeres(p, opt.steps, opt.threads, opt.ceres_config);
    if (!result.ok) throw std::runtime_error(result.error.empty() ? "Ceres failed" : result.error);
    const int64_t cg_iterations = opt.ceres_config == "iterative-schur-jacobi"
        ? result.linear_iterations : -1;
    return {result.steps, cg_iterations};
}
#endif

#ifdef PBA_BENCH_CUDA
template<LinearSolver Linear>
SolveResult solveBrown(Problem& p, const BenchmarkOptions& opt) {
    cba::Options options;
    options.max_steps = opt.steps;
    options.huber_pixels = 0;
    options.linear_solver = Linear;
    options.coarse_correction = opt.preconditioner == "spirula-sim3"
        ? CoarseCorrection::SpirulaSim3
        : opt.preconditioner == "spirula-sim3-always"
            ? CoarseCorrection::SpirulaSim3Always : CoarseCorrection::Disabled;
    options.allocation_mode = opt.allocation == "async-pool"
        ? AllocationMode::CudaAsyncPool : AllocationMode::Synchronous;
    options.linear_precision = opt.precision == "fp32" ? LinearPrecision::Float32 : LinearPrecision::Float64;
    options.execution_mode = opt.stream == "async" ? ExecutionMode::AsyncStream : ExecutionMode::DefaultStream;
    options.cg_control = opt.cg_control == "graph" ? CgControl::DeviceGraph : CgControl::HostBatches;
    Summary summary;
    if (!solveCuda(p, options, summary)) throw std::runtime_error(summary.error);
    return {summary.accepted_steps, int64_t(summary.cg_iterations), summary.device_buffer_bytes,
            summary.coarse_builds, summary.coarse_applications, summary.host_to_device_bytes,
            summary.device_to_host_bytes, summary.host_checkpoints, summary.cg_graph_launches};
}
#endif

double square(double x) { return x * x; }

std::array<double, 3> center(const Pose& p) { return {p.center[0], p.center[1], p.center[2]}; }

double reprojectionRmse(const Problem& p, const std::vector<Observation>& obs) {
    double sum = 0;
    for (const auto& o : obs) {
        const auto& pose = p.poses[o.pose];
        const auto& point = p.points[o.point];
        double q[3];
        cameraPoint(pose, point.xyz, q);
        Projection uv;
        if (!project(p.calibrations[pose.calibration].values, q, uv, false))
            throw std::runtime_error("invalid depth or focal length in solution");
        sum += square(uv.pixel[0] - o.u) + square(uv.pixel[1] - o.v);
    }
    if (!std::isfinite(sum)) throw std::runtime_error("non-finite reprojection error");
    return std::sqrt(sum / obs.size());
}

double calibrationRmse(const Calibration& p, const Calibration& truth) {
    double sum = 0;
    int count = 0;
    for (int iy = -6; iy <= 6; ++iy)
        for (int ix = -8; ix <= 8; ++ix) {
            const double q[3]{0.1 * ix, 0.1 * iy, 1};
            Projection a, b;
            if (!project(p.values, q, a, false) || !project(truth.values, q, b, false))
                throw std::runtime_error("invalid calibration in solution");
            sum += square(a.pixel[0] - b.pixel[0]) + square(a.pixel[1] - b.pixel[1]);
            ++count;
        }
    return std::sqrt(sum / count);
}

struct Metrics {
    double ms, reprojection, center3d, point3d;
    SolveResult solve;
    std::vector<Calibration> calibrations;
};

Metrics measure(const Problem& p, const Dataset& d, double ms, SolveResult solve) {
    double c = 0, x = 0;
    for (size_t i = 0; i < p.poses.size(); ++i) {
        const auto a = center(p.poses[i]), b = center(d.truth.poses[i]);
        for (int j = 0; j < 3; ++j) c += square(a[j] - b[j]);
    }
    for (size_t i = 0; i < p.points.size(); ++i)
        for (int j = 0; j < 3; ++j) x += square(p.points[i].xyz[j] - d.truth.points[i].xyz[j]);
    return {ms, reprojectionRmse(p, d.initial.observations), std::sqrt(c / p.poses.size()),
            std::sqrt(x / p.points.size()), solve, p.calibrations};
}

void showCalibration(std::string_view name, const std::vector<Calibration>& values, const Problem& truth) {
    for (size_t i = 0; i < values.size(); ++i) {
        std::cout << name << " group=" << i << " grid_rmse_px=" << calibrationRmse(values[i], truth.calibrations[i])
                  << " intrinsics=[";
        for (unsigned j = 0; j < IntrinsicCount; ++j)
            std::cout << (j ? ", " : "") << values[i].values[j];
        std::cout << "]\n";
    }
}

using Solve = SolveResult (*)(Problem&, const BenchmarkOptions&);

void benchmark(std::string_view name, Solve solve, const Dataset& dataset, const BenchmarkOptions& opt,
               bool freeze_calibration) {
    std::vector<Metrics> runs;
    for (int i = -opt.warmup; i < opt.repeats; ++i) {
        Problem p = dataset.initial;
        applyConstraints(p, dataset, opt);
        if (freeze_calibration)
            for (auto& k : p.calibrations) k.fixed = kFixedIntrinsics;
        const auto start = Clock::now();
        const SolveResult result = solve(p, opt);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) runs.push_back(measure(p, dataset, ms, result));
    }
    const double first_ms = runs.front().ms;
    std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) { return a.ms < b.ms; });
    const auto& m = runs[runs.size() / 2];
    const double median_ms = 0.5 * (m.ms + runs[(runs.size() - 1) / 2].ms);
    std::cout << std::setprecision(8) << name << " median_ms=" << median_ms << " first_ms=" << first_ms
              << " min_ms=" << runs.front().ms << " max_ms=" << runs.back().ms << " rmse_px=" << m.reprojection
              << " center_rmse=" << m.center3d << " point_rmse=" << m.point3d
              << " accepted_lm=" << m.solve.steps;
    if (m.solve.cg_iterations >= 0) std::cout << " cg_iterations=" << m.solve.cg_iterations;
    if (m.solve.coarse_builds) std::cout << " coarse_builds=" << m.solve.coarse_builds
                                         << " coarse_applications=" << m.solve.coarse_applications;
    if (m.solve.device_buffer_bytes > 0)
        std::cout << " device_buffers_mib=" << double(m.solve.device_buffer_bytes) / (1024 * 1024);
    if (m.solve.host_checkpoints > 0)
        std::cout << " h2d_bytes=" << m.solve.host_to_device_bytes
                  << " d2h_bytes=" << m.solve.device_to_host_bytes
                  << " host_checkpoints=" << m.solve.host_checkpoints
                  << " cg_graph_launches=" << m.solve.cg_graph_launches;
    std::cout << '\n';
    if (dataset.scene == Scene::Brown) showCalibration(name, m.calibrations, dataset.truth);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            usage(std::cout);
            return 0;
        }
        const BenchmarkOptions opt = parse(argc, argv);
        const Dataset dataset = opt.input.empty() ? simulate(opt.scene) : load(opt.input);
        const auto& p = dataset.initial;
        const bool pinhole = dataset.scene == Scene::Pinhole;
        const bool all = opt.solver == "all";
        const bool compare = opt.solver == "compare";
        const bool ceres = opt.solver == "ceres" || compare;
        if ((pinhole && !all && !ceres && opt.solver != "classic" && opt.solver != "cuda" &&
             opt.solver != "legacy-gpu") ||
            (!pinhole && !all && !ceres && opt.solver != "joint" && opt.solver != "frozen"))
            throw std::invalid_argument("solver is incompatible with this scene");
#ifndef PBA_BENCH_CUDA
        if (!pinhole || opt.solver == "cuda") throw std::runtime_error("this build has no CUDA solver");
#endif
#ifndef PBA_BENCH_LEGACY_CUDA
        if (opt.solver == "legacy-gpu") throw std::runtime_error("this build has no classic CUDA solver");
#endif
#ifndef PBA_BENCH_CERES
        if (ceres) throw std::runtime_error("this build has no Ceres comparison");
#endif
        if (pinhole && (all || opt.solver == "classic" || opt.solver == "legacy-gpu")) checkClassicModel(p);
        if (!opt.output.empty()) save(dataset, opt.output);
        std::cout << std::setprecision(8) << (pinhole ? "pinhole" : "brown")
                  << " cameras=" << p.poses.size() << " groups=" << p.calibrations.size()
                  << " points=" << p.points.size() << " observations=" << p.observations.size()
                  << " max_lm=" << opt.steps << " repeats=" << opt.repeats << " warmup=" << opt.warmup
                  << " precision=" << opt.precision
                  << " stream=" << opt.stream << " cg_control=" << opt.cg_control
                  << " classic_threads=" << opt.threads
                  << " preconditioner=" << opt.preconditioner
                  << " allocation=" << opt.allocation
                  << " free_poses=" << (opt.free_poses >= 0 ? std::to_string(opt.free_poses) : "all")
                  << " free_distortion=" << opt.free_distortion << '\n';
        const auto before = measure(p, dataset, 0, {0});
        std::cout << "initial rmse_px=" << before.reprojection << " center_rmse=" << before.center3d
                  << " point_rmse=" << before.point3d
                  << " truth_rmse_px=" << reprojectionRmse(dataset.truth, p.observations) << '\n';
        if (!pinhole) {
            showCalibration("truth", dataset.truth.calibrations, dataset.truth);
            showCalibration("initial", p.calibrations, dataset.truth);
        }
        if (pinhole && (all || opt.solver == "classic"))
            benchmark("classic_cpu_double", solveClassic, dataset, opt, false);
#ifdef PBA_BENCH_CERES
        if (ceres && !compare)
            benchmark("ceres_" + opt.ceres_config, solveCeresBench, dataset, opt, false);
#endif
#ifdef PBA_BENCH_LEGACY_CUDA
        if (pinhole && (all || opt.solver == "legacy-gpu")) {
            if (opt.linear != "schur") benchmark("classic_cuda_full", solveLegacyGpu<false>, dataset, opt, false);
            if (opt.linear != "full") benchmark("classic_cuda_schur", solveLegacyGpu<true>, dataset, opt, false);
        }
#endif
#ifdef PBA_BENCH_CUDA
        auto runCuda = [&](std::string_view label, bool freeze) {
            const std::string name(label);
            if (opt.linear != "schur" && opt.preconditioner == "block-jacobi")
                benchmark(name + "_full", solveBrown<LinearSolver::FullPCG>, dataset, opt, freeze);
            if (opt.linear != "full")
                benchmark(name + "_schur", solveBrown<LinearSolver::SchurPCG>, dataset, opt, freeze);
        };
        const std::string_view prefix = opt.preconditioner == "block-jacobi" ? "cuda" : "spirula";
        if (pinhole && (all || compare || opt.solver == "cuda")) runCuda(prefix == "cuda" ? "cuda_fixed" : "spirula_fixed", false);
        if (!pinhole && (all || opt.solver == "frozen")) runCuda(prefix == "cuda" ? "cuda_frozen" : "spirula_frozen", true);
        if (!pinhole && (all || compare || opt.solver == "joint")) runCuda(prefix == "cuda" ? "cuda_joint" : "spirula_joint", false);
#endif
#ifdef PBA_BENCH_CERES
        if (compare)
            benchmark("ceres_" + opt.ceres_config, solveCeresBench, dataset, opt, false);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "cba_benchmark: " << e.what() << '\n';
        return 1;
    }
}
