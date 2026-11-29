// SPDX-License-Identifier: MIT
#include "InsightSnapshot.h"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>

namespace {

using namespace cba;
using namespace cba::bench;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Arguments {
    fs::path input, report;
    std::string kind;
    int limit = 0, max_images = 0, warmup = 1, repeats = 3;
    double max_reference_excess = 0.01;
    bool check = false, keep_focal_prior = true;
    Options solve;
};

void usage() {
    std::cout << "Usage: cba_snapshot_benchmark --input FILE|CASE_DIR|RUN_DIR [--check]\n"
              << "       [--kind KIND] [--max-images N] [--limit N] [--report FILE.json]\n"
              << "       [--linear full|schur] [--precision fp64|fp32] [--cg-control host|graph]\n"
              << "       [--steps N] [--max-cg-iterations N] [--cg-tolerance FRACTION]\n"
              << "       [--warmup N] [--repeats N] [--max-reference-excess FRACTION]\n"
              << "       [--focal-prior keep|off]\n"
              << "--check validates the graph and any saved reference on the CPU.\n";
}

template<class T>
T number(std::string_view value) {
    T result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(result))
        throw std::invalid_argument("invalid number: " + std::string(value));
    return result;
}

Arguments parse(int argc, char** argv) {
    Arguments args;
    args.solve.linear_solver = LinearSolver::SchurPCG;
    args.solve.algebraic_projection = true;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--check") {
            args.check = true;
            continue;
        }
        if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string val = argv[i];
        if (key == "--input") args.input = val;
        else if (key == "--report") args.report = val;
        else if (key == "--kind") args.kind = val;
        else if (key == "--limit") args.limit = number<int>(val);
        else if (key == "--max-images") args.max_images = number<int>(val);
        else if (key == "--repeats") args.repeats = number<int>(val);
        else if (key == "--warmup") args.warmup = number<int>(val);
        else if (key == "--steps") args.solve.max_steps = number<int>(val);
        else if (key == "--max-cg-iterations") args.solve.max_cg_iterations = number<int>(val);
        else if (key == "--cg-tolerance") args.solve.cg_tolerance = number<double>(val);
        else if (key == "--focal-prior" && (val == "keep" || val == "off"))
            args.keep_focal_prior = val == "keep";
        else if (key == "--max-reference-excess") args.max_reference_excess = number<double>(val);
        else if (key == "--linear" && val == "full") args.solve.linear_solver = LinearSolver::FullPCG;
        else if (key == "--linear" && val == "schur") args.solve.linear_solver = LinearSolver::SchurPCG;
        else if (key == "--precision" && val == "fp32") args.solve.linear_precision = LinearPrecision::Float32;
        else if (key == "--precision" && val == "fp64") args.solve.linear_precision = LinearPrecision::Float64;
        else if (key == "--cg-control" && val == "graph") args.solve.cg_control = CgControl::DeviceGraph;
        else if (key == "--cg-control" && val == "host") args.solve.cg_control = CgControl::HostBatches;
        else throw std::invalid_argument("invalid option or value: " + std::string(key) + " " + val);
    }
    if (args.input.empty() || args.limit < 0 || args.max_images < 0 || args.warmup < 0 || args.repeats < 1 ||
        args.solve.max_steps < 1 || args.solve.max_cg_iterations < 1 ||
        args.solve.cg_tolerance <= 0 || args.solve.cg_tolerance >= 1 || args.max_reference_excess < 0)
        throw std::invalid_argument("expected --input and valid benchmark limits and tolerances");
    if (args.check && !args.keep_focal_prior)
        throw std::invalid_argument("--focal-prior off requires CUDA replay");
    return args;
}

std::vector<fs::path> snapshotFiles(const fs::path& path) {
    if (fs::is_regular_file(path)) return {path};
    if (!fs::is_directory(path)) throw std::invalid_argument("input does not exist: " + path.string());
    std::vector<fs::path> paths;
    for (const auto& entry : fs::recursive_directory_iterator(path))
        if (entry.path().filename() == "problem.isat_ba" && entry.is_regular_file())
            paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) throw std::invalid_argument("found no problem.isat_ba under " + path.string());
    return paths;
}

Json cudaEnvironment() {
    auto check = [](cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    int device, driver, runtime;
    cudaDeviceProp properties{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&properties, device));
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    return {{"device", device}, {"gpu", properties.name}, {"compute_major", properties.major},
            {"compute_minor", properties.minor}, {"memory_bytes", properties.totalGlobalMem},
            {"driver_api_version", driver}, {"runtime_version", runtime}};
}

Json metrics(const SnapshotMetrics& m) {
    return {{"objective", m.objective}, {"objective_rms", m.objective_rms},
            {"pixel_rmse", m.pixel_rmse}, {"residuals", m.residuals},
            {"nonpositive_depth_observations", m.nonpositive_depth}};
}

Json capabilities(const InsightSnapshot& s) {
    const auto& p = s.initial;
    size_t free_intrinsics = 0, bounded_intrinsics = 0;
    std::vector<size_t> poses_per_calibration(p.calibrations.size());
    for (const Pose& pose : p.poses) ++poses_per_calibration[pose.calibration];
    for (size_t i = 0; i < p.calibrations.size(); ++i) {
        for (unsigned k = 0; k < IntrinsicCount; ++k) {
            if ((p.calibrations[i].fixed >> k) & 1) continue;
            ++free_intrinsics;
            if (!p.calibration_bounds.empty()) {
                const auto& b = p.calibration_bounds[i];
                bounded_intrinsics += std::isfinite(b.lower[k]) || std::isfinite(b.upper[k]);
            }
        }
    }
    const auto fixed_poses = std::count_if(p.poses.begin(), p.poses.end(), [](const Pose& x) { return x.fixed; });
    const auto fixed_points = std::count_if(p.points.begin(), p.points.end(), [](const Point& x) { return x.fixed; });
    const auto shared = std::count_if(poses_per_calibration.begin(), poses_per_calibration.end(),
                                      [](size_t count) { return count > 1; });
    return {{"calibrations", p.calibrations.size()}, {"shared_calibrations", shared},
            {"free_intrinsic_components", free_intrinsics}, {"bounded_intrinsic_components", bounded_intrinsics},
            {"poses", p.poses.size()}, {"fixed_poses", fixed_poses}, {"points", p.points.size()},
            {"fixed_points", fixed_points}, {"observations", p.observations.size()},
            {"huber_delta", s.huber_delta}, {"focal_priors", p.focal_priors.size()},
            {"center_distance_priors", p.center_distance_priors.size()},
            {"pose_regularization", p.pose_regularization.size()},
            {"calibration_regularization", p.calibration_regularization.size()},
            {"weighted_observations", std::count_if(p.observations.begin(), p.observations.end(),
                [](const Observation& x) { return x.scale != 1; })}};
}

bool close(double a, double b, double tolerance) {
    return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

bool numericallyNoWorse(double current, double baseline, double relative) {
    // Allow a small absolute roundoff margin for near-zero objectives.
    return current <= baseline + relative * baseline + 1e-9;
}

double median(const std::vector<double>& sorted) {
    return 0.5 * (sorted[sorted.size() / 2] + sorted[(sorted.size() - 1) / 2]);
}

struct Sample {
    double ms;
    Summary solve;
    SnapshotMetrics final;
    std::vector<double> focal_px;
};

void benchmark(const InsightSnapshot& snapshot, const SnapshotMetrics& initial,
               const std::optional<SnapshotMetrics>& reference, const Arguments& args, Json& result) {
    Options options = args.solve;
    options.huber_pixels = snapshot.huber_delta;
    std::vector<Sample> samples;
    std::vector<double> times;
    double worst_objective = 0;
    for (int i = -args.warmup; i < args.repeats; ++i) {
        Problem state = snapshot.initial;
        Summary summary;
        const auto start = Clock::now();
        const bool ok = solveCuda(state, options, summary);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!ok) throw std::runtime_error(summary.error);
        checkSnapshotConstraints(snapshot.initial, state);
        if (i < 0) continue;
        const auto final = measureSnapshot(snapshot, state);
        if (!close(initial.objective, summary.initial_cost, 1e-7) ||
            !close(final.objective, summary.final_cost, 1e-7))
            throw std::runtime_error("CUDA cost differs from the snapshot objective");
        if (!numericallyNoWorse(final.objective, initial.objective, 1e-10))
            throw std::runtime_error("final objective increased");
        worst_objective = std::max(worst_objective, final.objective);
        times.push_back(ms);
        Sample sample{ms, std::move(summary), final, {}};
        for (const auto& c : state.calibrations) sample.focal_px.push_back(c.values[Fx]);
        samples.push_back(std::move(sample));
    }
    const double first = times.front();
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return a.ms < b.ms; });
    const auto& sample = samples[samples.size() / 2];
    const auto& s = sample.solve;
    const double median_ms = 0.5 * (sample.ms + samples[(samples.size() - 1) / 2].ms);
    result["timing"] = {{"first_ms", first}, {"median_ms", median_ms}, {"min_ms", samples.front().ms},
                        {"max_ms", samples.back().ms}, {"samples_ms", times},
                        {"observations_per_second", snapshot.initial.observations.size() * 1000.0 / median_ms}};
    result["final"] = metrics(sample.final);
    for (size_t i = 0; i < sample.focal_px.size(); ++i) {
        const auto& c = snapshot.initial.calibrations[i];
        Json focal{{"group", i}, {"free", !(c.fixed & (1u << Fx))},
                   {"initial_fx_px", c.values[Fx]}, {"final_fx_px", sample.focal_px[i]}};
        if (snapshot.reference && snapshot.reference->success)
            focal["reference_fx_px"] = snapshot.reference->values.calibrations[i].values[Fx];
        result["focal_lengths"].push_back(std::move(focal));
    }
    result["solver"] = {{"path", s.point_refinement ? "point_refinement" :
        options.linear_solver == LinearSolver::SchurPCG ? "schur_pcg" : "full_pcg"},
        {"accepted_steps", s.accepted_steps}, {"attempted_steps", s.attempted_steps},
        {"cg_iterations", s.cg_iterations}, {"device_buffer_bytes", s.device_buffer_bytes},
        {"host_to_device_bytes", s.host_to_device_bytes}, {"device_to_host_bytes", s.device_to_host_bytes},
        {"host_checkpoints", s.host_checkpoints}, {"cg_graph_launches", s.cg_graph_launches}};
    if (reference) {
        result["objective_delta_reference"] = sample.final.objective - reference->objective;
        result["worst_objective_delta_reference"] = worst_objective - reference->objective;
        if (!numericallyNoWorse(worst_objective, reference->objective, args.max_reference_excess)) {
            result["status"] = "quality_failure";
            result["message"] = "CUDA objective exceeds the configured reference tolerance";
            return;
        }
    }
    result["status"] = "passed";
}

std::optional<Json> runCase(const fs::path& path, const Arguments& args) {
    Json result{{"file", path.string()}, {"id", path.parent_path().filename().string()}, {"kind", "unknown"}};
    const char* failure = "invalid_input";
    try {
        auto snapshot = readInsightSnapshot(path, args.kind, args.max_images);
        if (!snapshot) return std::nullopt;
        result["id"] = snapshot->id;
        result["run_id"] = snapshot->run_id;
        result["kind"] = snapshot->kind;
        result["stage"] = snapshot->stage;
        const auto initial = measureSnapshot(*snapshot, snapshot->initial);
        result["initial"] = metrics(initial);
        result["capabilities"] = capabilities(*snapshot);
        std::optional<SnapshotMetrics> reference;
        if (const auto& ref = snapshot->reference) {
            result["reference"] = {{"success", ref->success}, {"is_ceres", ref->ceres},
                                   {"stored_objective_rms", ref->stored_rms},
                                   {"stored_residuals", ref->stored_residuals}};
            if (ref->success) {
                failure = "invalid_reference";
                // InsightAT round-trips fixed rotations through quaternions before saving them.
                checkSnapshotConstraints(snapshot->initial, ref->values, 1e-12);
                reference = measureSnapshot(*snapshot, ref->values);
                result["reference"].update(metrics(*reference));
                if (ref->stored_residuals != reference->residuals ||
                    !close(ref->stored_rms, reference->objective_rms, 1e-7))
                    throw std::runtime_error("saved reference metrics differ from the recomputed snapshot objective");
            }
        }
        if (args.check) {
            result["status"] = "checked";
        } else {
            failure = "solve_failure";
            if (!args.keep_focal_prior && !snapshot->initial.focal_priors.empty()) {
                result["removed_focal_priors"] = snapshot->initial.focal_priors.size();
                snapshot->initial.focal_priors.clear();
                result["capabilities"]["focal_priors"] = 0;
                const auto ablated_initial = measureSnapshot(*snapshot, snapshot->initial);
                result["initial"] = metrics(ablated_initial);
                // The stored solution was optimized with the prior. Keep its focal length
                // and pixel error for comparison, and validate descent on the ablated graph.
                benchmark(*snapshot, ablated_initial, std::nullopt, args, result);
            } else {
                benchmark(*snapshot, initial, reference, args, result);
            }
        }
    } catch (const UnsupportedSnapshot& e) {
        result["status"] = "unsupported";
        result["message"] = e.what();
    } catch (const std::exception& e) {
        result["status"] = failure;
        result["message"] = e.what();
    }
    return result;
}

struct Totals {
    std::map<std::string, size_t> status;
    size_t count = 0, references = 0;
    size_t max_device_buffer_bytes = 0;
    std::vector<double> measured_ms;

    void add(const Json& row) {
        ++count;
        ++status[row.at("status").get<std::string>()];
        references += row.contains("reference") && row.at("reference").contains("objective");
        if (row.contains("timing")) {
            measured_ms.push_back(row["timing"]["median_ms"].get<double>());
            max_device_buffer_bytes = std::max(max_device_buffer_bytes,
                row["solver"]["device_buffer_bytes"].get<size_t>());
        }
    }

    Json report() {
        Json row{{"cases", count}, {"references_compared", references}, {"statuses", status}};
        if (!measured_ms.empty()) {
            std::sort(measured_ms.begin(), measured_ms.end());
            row["measured_cases"] = measured_ms.size();
            row["median_case_ms"] = median(measured_ms);
            row["total_case_median_ms"] = std::accumulate(measured_ms.begin(), measured_ms.end(), 0.0);
            row["max_case_ms"] = measured_ms.back();
            row["max_device_buffer_bytes"] = max_device_buffer_bytes;
        }
        return row;
    }
};

bool showCase(const Json& row) {
    const auto status = row.at("status").get<std::string>();
    std::cout << row.at("id").get<std::string>() << ' ' << row.at("kind").get<std::string>() << ' ' << status;
    if (row.contains("timing"))
        std::cout << " median_ms=" << row["timing"]["median_ms"].get<double>()
                  << " final_rms=" << row["final"]["objective_rms"].get<double>()
                  << " pixel_rmse=" << row["final"]["pixel_rmse"].get<double>();
    if (row.contains("reference") && row["reference"].contains("objective_rms"))
        std::cout << " ref_rms=" << row["reference"]["objective_rms"].get<double>();
    if (row.contains("message")) std::cout << ' ' << row.at("message").get<std::string>();
    std::cout << std::endl;
    return status == "passed" || status == "checked";
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        usage();
        return argc == 2 ? 0 : 2;
    }
    try {
        const Arguments args = parse(argc, argv);
        const auto paths = snapshotFiles(args.input);
        if (!args.report.empty() && fs::exists(args.report) &&
            std::any_of(paths.begin(), paths.end(), [&](const fs::path& path) {
                return fs::equivalent(path, args.report);
            }))
            throw std::invalid_argument("--report would overwrite an input snapshot");
        Json report{{"report_version", 1}, {"input", args.input.string()}, {"mode", args.check ? "check" : "cuda"},
                    {"kind_filter", args.kind}, {"max_images", args.max_images}, {"limit", args.limit},
                    {"cases", Json::array()}};
        if (!args.check) {
            const auto& o = args.solve;
            report["cuda"] = cudaEnvironment();
            report["options"] = {{"warmup", args.warmup}, {"repeats", args.repeats}, {"steps", o.max_steps},
                {"max_cg_iterations", o.max_cg_iterations}, {"cg_tolerance", o.cg_tolerance},
                {"max_reference_excess", args.max_reference_excess},
                {"focal_prior", args.keep_focal_prior ? "keep" : "off"},
                {"linear", o.linear_solver == LinearSolver::SchurPCG ? "schur" : "full"},
                {"precision", o.linear_precision == LinearPrecision::Float64 ? "fp64" : "fp32"},
                {"cg_control", o.cg_control == CgControl::DeviceGraph ? "graph" : "host"}};
        }
        Totals all;
        std::map<std::string, Totals> by_kind;
        bool success = true;
        std::cout << std::setprecision(8);
        for (const auto& path : paths) {
            auto row = runCase(path, args);
            if (!row) continue;
            success = showCase(*row) && success;
            all.add(*row);
            by_kind[row->at("kind").get<std::string>()].add(*row);
            report["cases"].push_back(std::move(*row));
            if (args.limit && all.count >= size_t(args.limit)) break;
        }
        if (!all.count) throw std::runtime_error("no snapshots matched the requested filters");
        report["summary"] = all.report();
        for (auto& [kind, totals] : by_kind) {
            const Json summary = totals.report();
            report["by_kind"][kind] = summary;
            std::cout << kind << " " << summary.dump() << '\n';
        }
        std::cout << "overall " << report["summary"].dump() << '\n';
        if (!args.report.empty()) {
            std::ofstream out(args.report);
            out << report.dump(2) << '\n';
            out.close();
            if (!out) throw std::runtime_error("could not write report: " + args.report.string());
        }
        return success ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
