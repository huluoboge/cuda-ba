// SPDX-License-Identifier: MIT
#include "InsightSnapshot.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <type_traits>

using namespace cba;
using namespace cba::bench;

namespace {

using Json = nlohmann::json;
namespace fs = std::filesystem;

void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void near(double value, double expected, double tolerance) {
    if (!(std::abs(value - expected) <= tolerance))
        throw std::runtime_error("expected " + std::to_string(expected) + ", got " + std::to_string(value));
}

struct TempDirectory {
    fs::path path = fs::temp_directory_path() / ("cba-insight-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDirectory() { expect(fs::create_directory(path), "could not create fixture directory"); }
    ~TempDirectory() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

struct Fixture {
    Json descriptor = {
        {"format", "isat_ba_problem"}, {"schema_version", 2},
        {"problem_kind", "local"}, {"snapshot_id", "fixture"},
        {"variables", {
            {"intrinsics", {{"count", 1}, {"model", "pinhole_brown_conrady_bentley"},
                {"parameters", {"fx", "aspect", "cx", "cy", "k1", "k2", "k3", "p1", "p2"}}}},
            {"poses", {{"count", 2}, {"convention", "x_cam = R * (X_world - C)"}}},
            {"points", {{"count", 2}}}
        }},
        {"factors", {
            {"reprojection", {{"count", 2}, {"residual_dim", 2}, {"loss", {{"type", "huber"}, {"delta", 3}}}}},
            {"focal_prior", {{"count", 1}, {"residual_dim", 1}, {"loss", {{"type", "none"}}}}},
            {"center_distance_prior", {{"count", 1}, {"residual_dim", 1}, {"loss", {{"type", "none"}}}}},
            {"tikhonov_pose", {{"count", 1}, {"residual_dim", 7}, {"lambda", .25}, {"loss", {{"type", "none"}}}}},
            {"tikhonov_intrinsics", {{"count", 1}, {"residual_dim", 9}, {"lambda", .25}, {"loss", {{"type", "none"}}}}}
        }},
        {"reference_present", true}, {"reference_is_ceres", true},
        {"reference", {{"num_residuals", 22}, {"rmse_px", std::sqrt(2.0 * 849 / 22)}}},
        {"blobs", Json::array()}
    };
    std::vector<char> payload;

    template<class T>
    void blob(const std::string& name, std::initializer_list<size_t> shape, std::initializer_list<T> values) {
        const char* dtype = std::is_same_v<T, double> ? "float64" :
                            std::is_same_v<T, int32_t> ? "int32" :
                            std::is_same_v<T, uint32_t> ? "uint32" : "uint8";
        descriptor["blobs"].push_back({{"name", name}, {"dtype", dtype}, {"shape", shape},
                                        {"offset", payload.size()}, {"size", sizeof(T) * values.size()}});
        const uint16_t endian = 1;
        for (const T& v : values) {
            const auto* bytes = reinterpret_cast<const char*>(&v);
            if (*reinterpret_cast<const unsigned char*>(&endian) == 1)
                payload.insert(payload.end(), bytes, bytes + sizeof(T));
            else
                payload.insert(payload.end(), std::make_reverse_iterator(bytes + sizeof(T)),
                                std::make_reverse_iterator(bytes));
        }
    }

    void state(const std::string& prefix, double focal) {
        blob<double>(prefix + "/intrinsics/values", {1, 9}, {focal, 1, 0, 0, 0, 0, 0, 0, 0});
        blob<double>(prefix + "/poses/rotation", {2, 3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1,
                                                            1, 0, 0, 0, 1, 0, 0, 0, 1});
        blob<double>(prefix + "/poses/center", {2, 3}, {0, 0, 0, 1, 0, 0});
        blob<double>(prefix + "/points/xyz", {2, 3}, {1, 0, 2, 0, 0, -2});
    }

    Fixture() {
        const double inf = CalibrationBounds::infinity;
        state("variables", 100);
        state("reference", 110);
        blob<uint32_t>("variables/intrinsics/fixed_mask", {1}, {510});
        blob<double>("variables/intrinsics/lower", {1, 9}, {80, -inf, -inf, -inf, -inf, -inf, -inf, -inf, -inf});
        blob<double>("variables/intrinsics/upper", {1, 9}, {110, inf, inf, inf, inf, inf, inf, inf, inf});
        blob<int32_t>("variables/poses/camera", {2}, {0, 0});
        blob<uint8_t>("variables/poses/fixed", {2}, {1, 1});
        blob<uint8_t>("variables/points/fixed", {2}, {1, 1});
        blob<int32_t>("factors/reprojection/variables", {2, 3}, {0, 0, 0, 0, 1, 1});
        blob<double>("factors/reprojection/measurement", {2, 2}, {70, 0, 70, 0});
        blob<double>("factors/reprojection/sigma_px", {2}, {2, 2});
        blob<int32_t>("factors/focal_prior/variables", {1, 1}, {0});
        blob<double>("factors/focal_prior/values", {1, 2}, {150, 1});
        blob<int32_t>("factors/center_distance_prior/variables", {1, 2}, {0, 1});
        blob<double>("factors/center_distance_prior/values", {1, 2}, {2, 4});
        blob<int32_t>("factors/tikhonov_pose/variables", {1, 1}, {0});
        blob<int32_t>("factors/tikhonov_intrinsics/variables", {1, 1}, {0});
        blob<uint8_t>("reference/success", {1}, {1});
    }

    void save(const fs::path& path) const {
        const std::string json = descriptor.dump();
        std::ofstream out(path, std::ios::binary);
        out.write("ISAT\1\0\0\0", 8);
        for (int i = 0; i < 8; ++i) out.put(char((uint64_t(json.size()) >> (8 * i)) & 255));
        out << json;
        for (size_t i = json.size(); i % 8; ++i) out.put('\0');
        out.write(payload.data(), std::streamsize(payload.size()));
        expect(bool(out), "could not write fixture");
    }
};

InsightSnapshot checkReader(const fs::path& path) {
    Fixture fixture;
    fixture.save(path);
    expect(!readInsightSnapshot(path, "global"), "kind filter selected the wrong case");
    expect(!readInsightSnapshot(path, "local", 1), "image filter selected too many poses");
    auto snapshot = readInsightSnapshot(path, "local");
    expect(snapshot && snapshot->id == "fixture" && snapshot->reference && snapshot->reference->success,
           "could not read snapshot metadata");
    const auto initial = measureSnapshot(*snapshot, snapshot->initial);
    const auto reference = measureSnapshot(*snapshot, snapshot->reference->values);
    near(initial.objective, 1301.5, 1e-10);
    near(reference.objective, 849, 1e-10);
    near(reference.pixel_rmse, 15, 1e-10);
    near(reference.objective_rms, snapshot->reference->stored_rms, 1e-10);
    expect(initial.nonpositive_depth == 1 && reference.residuals == 22, "incorrect residual or depth count");
    checkSnapshotConstraints(snapshot->initial, snapshot->reference->values);

    fixture.descriptor["factors"]["unknown_factor"] = {{"count", 1}};
    fixture.save(path);
    bool unsupported = false;
    try {
        readInsightSnapshot(path);
    } catch (const UnsupportedSnapshot&) {
        unsupported = true;
    }
    expect(unsupported, "unknown factor table was accepted");
    fixture.descriptor["factors"].erase("unknown_factor");
    fixture.descriptor["blobs"][0]["shape"] = {9};
    fixture.save(path);
    bool invalid = false;
    try {
        readInsightSnapshot(path);
    } catch (const std::runtime_error&) {
        invalid = true;
    }
    expect(invalid, "invalid blob shape was accepted");
    return std::move(*snapshot);
}

void checkCuda(const InsightSnapshot& snapshot, Options options) {
    options.huber_pixels = snapshot.huber_delta;
    options.algebraic_projection = true;
    auto state = snapshot.initial;
    Summary summary;
    if (!solveCuda(state, options, summary)) throw std::runtime_error(summary.error);
    checkSnapshotConstraints(snapshot.initial, state);
    near(state.calibrations[0].values[Fx], 110, 1e-10);
    near(summary.initial_cost, 1301.5, 1e-10);
    near(summary.final_cost, 849, 1e-10);
    near(measureSnapshot(snapshot, state).objective, summary.final_cost, 1e-10);

    InsightSnapshot coupling;
    auto& p = coupling.initial;
    p.calibrations = {{{100, 1}, 511}};
    p.poses.resize(3);
    p.poses[1].center[0] = 1;
    p.poses[2].fixed = true;
    p.points = {{{0, 0, 5}, true}};
    p.observations = {{2, 0, 0, 0, 1}};
    p.center_distance_priors = {{0, 1, 2, 4}};
    p.pose_regularization = {{0, 1}, {1, 1}};
    state = p;
    options.cg_tolerance = 1e-6;
    if (!solveCuda(state, options, summary)) throw std::runtime_error(summary.error);
    near(state.poses[0].center[0], -1.0 / 3, 1e-6);
    near(state.poses[1].center[0], 4.0 / 3, 1e-6);
    near(summary.final_cost, 1.0 / 6, 1e-10);
    near(measureSnapshot(coupling, state).objective, summary.final_cost, 1e-10);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const TempDirectory directory;
        const auto snapshot = checkReader(directory.path / "problem.isat_ba");
        if (argc == 2 && std::string_view(argv[1]) == "--cuda") {
            Options options;
            checkCuda(snapshot, options);
            options.linear_solver = LinearSolver::SchurPCG;
            checkCuda(snapshot, options);
#ifdef CBA_TEST_CUDA_GRAPH
            options.cg_control = CgControl::DeviceGraph;
            options.linear_precision = LinearPrecision::Float32;
            checkCuda(snapshot, options);
#endif
        }
        std::cout << "InsightAT snapshot checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
