// SPDX-License-Identifier: MIT
#include "InsightSnapshot.h"

#include "BrownProjection.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <climits>
#include <fstream>
#include <iterator>
#include <map>
#include <type_traits>

namespace cba::bench {
namespace {

using Json = nlohmann::json;
constexpr uint32_t kFixedIntrinsics = (1u << IntrinsicCount) - 1;

size_t count(const Json& value) {
    if (!value.is_number_unsigned())
        throw std::runtime_error("expected a nonnegative integer in snapshot descriptor");
    return value.get<size_t>();
}

uint64_t littleEndian(const unsigned char* bytes, size_t n) {
    uint64_t value = 0;
    for (size_t i = 0; i < n; ++i) value |= uint64_t(bytes[i]) << (8 * i);
    return value;
}

struct Blob {
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset, size;
};

class Container {
public:
    explicit Container(const std::filesystem::path& path)
        : input_(path, std::ios::binary), size_(std::filesystem::file_size(path)) {
        unsigned char header[16];
        read(0, header, sizeof(header));
        if (littleEndian(header, 4) != 0x54415349)
            throw std::runtime_error("invalid IDC magic, expected ISAT");
        if (littleEndian(header + 4, 4) != 1)
            throw UnsupportedSnapshot("unsupported IDC container version");
        const uint64_t descriptor_size = littleEndian(header + 8, 8);
        if (descriptor_size > size_ - sizeof(header) || descriptor_size > 16 * 1024 * 1024)
            throw std::runtime_error("invalid IDC descriptor size");
        std::string descriptor(size_t(descriptor_size), '\0');
        read(sizeof(header), descriptor.data(), descriptor.size());
        desc = Json::parse(descriptor);
        payload_ = (sizeof(header) + descriptor_size + 7) & ~uint64_t(7);
        if (payload_ > size_) throw std::runtime_error("truncated IDC padding");
        const auto& blobs = desc.at("blobs");
        if (!blobs.is_array()) throw std::runtime_error("expected an IDC blob array");
        for (const auto& b : blobs) {
            const auto name = b.at("name").get<std::string>();
            Blob blob{b.at("dtype").get<std::string>(), {}, count(b.at("offset")), count(b.at("size"))};
            if (!b.at("shape").is_array()) throw std::runtime_error("invalid blob shape: " + name);
            for (const auto& dim : b.at("shape")) blob.shape.push_back(count(dim));
            if (blob.offset > size_ - payload_ || blob.size > size_ - payload_ - blob.offset ||
                !blobs_.emplace(name, std::move(blob)).second)
                throw std::runtime_error("duplicate or out-of-range blob: " + name);
        }
    }

    template<class T>
    std::vector<T> column(const std::string& name, std::initializer_list<size_t> dimensions) {
        const auto it = blobs_.find(name);
        if (it == blobs_.end()) throw std::runtime_error("missing blob: " + name);
        const Blob& blob = it->second;
        const char* dtype = std::is_same_v<T, double> ? "float64" :
                            std::is_same_v<T, int32_t> ? "int32" :
                            std::is_same_v<T, uint32_t> ? "uint32" : "uint8";
        if (blob.dtype != dtype ||
            !std::equal(dimensions.begin(), dimensions.end(), blob.shape.begin(), blob.shape.end()))
            throw std::runtime_error("invalid dtype or shape: " + name);
        size_t elements = 1;
        for (const size_t dim : dimensions) {
            if (dim && elements > SIZE_MAX / dim) throw std::runtime_error("blob too large: " + name);
            elements *= dim;
        }
        if (blob.size % sizeof(T) != 0 || elements != blob.size / sizeof(T))
            throw std::runtime_error("invalid blob byte size: " + name);
        std::vector<T> values(elements);
        read(payload_ + blob.offset, values.data(), blob.size);
        const uint16_t endian = 1;
        if (sizeof(T) > 1 && *reinterpret_cast<const unsigned char*>(&endian) == 0)
            for (T& value : values) {
                auto* bytes = reinterpret_cast<unsigned char*>(&value);
                std::reverse(bytes, bytes + sizeof(T));
            }
        return values;
    }

    Json desc;

private:
    void read(uint64_t offset, void* data, size_t bytes) {
        if (!bytes) return;
        if (bytes > size_ || offset > size_ - bytes ||
            !input_.seekg(std::streamoff(offset)) ||
            !input_.read(static_cast<char*>(data), std::streamsize(bytes)))
            throw std::runtime_error("cannot read IDC container or truncated data");
    }

    std::ifstream input_;
    uint64_t size_, payload_;
    std::map<std::string, Blob> blobs_;
};

size_t tableCount(const Json& table, const std::string& name) {
    const size_t n = count(table.at("count"));
    if (n > INT_MAX) throw UnsupportedSnapshot("table is too large: " + name);
    return n;
}

uint32_t index(int32_t i, size_t n, const char* table) {
    if (i < 0 || size_t(i) >= n) throw std::runtime_error(std::string("invalid index in ") + table);
    return uint32_t(i);
}

bool flag(uint8_t f) {
    if (f > 1) throw std::runtime_error("invalid snapshot flag");
    return f != 0;
}

double finite(double value) {
    if (!std::isfinite(value)) throw std::runtime_error("non-finite snapshot value");
    return value;
}

double nonnegative(double value) {
    if (finite(value) < 0) throw std::runtime_error("negative snapshot weight or RMS");
    return value;
}

double positive(double value) {
    if (finite(value) <= 0) throw std::runtime_error("expected positive snapshot sigma, distance or Huber delta");
    return value;
}

template<size_t N>
void copyValues(const std::vector<double>& values, size_t row, double (&out)[N]) {
    for (size_t k = 0; k < N; ++k) out[k] = finite(values[row * N + k]);
}

void readState(Container& file, const std::string& prefix, Problem& state) {
    const size_t c = state.calibrations.size(), n = state.poses.size(), p = state.points.size();
    const auto intrinsics = file.column<double>(prefix + "/intrinsics/values", {c, IntrinsicCount});
    const auto rotations = file.column<double>(prefix + "/poses/rotation", {n, 3, 3});
    const auto centers = file.column<double>(prefix + "/poses/center", {n, 3});
    const auto points = file.column<double>(prefix + "/points/xyz", {p, 3});
    for (size_t i = 0; i < c; ++i) copyValues(intrinsics, i, state.calibrations[i].values);
    for (size_t i = 0; i < n; ++i) {
        copyValues(rotations, i, state.poses[i].rotation);
        copyValues(centers, i, state.poses[i].center);
    }
    for (size_t i = 0; i < p; ++i) copyValues(points, i, state.points[i].xyz);
}

size_t factorCount(const Json& factors, const std::string& name, size_t dimension) {
    const auto& f = factors.at(name);
    if (count(f.at("residual_dim")) != dimension)
        throw UnsupportedSnapshot("unsupported residual dimension: " + name);
    if (name != "reprojection" && f.at("loss").at("type") != "none")
        throw UnsupportedSnapshot("unsupported loss for " + name);
    return tableCount(f, name);
}

double squared(double x) { return x * x; }

} // namespace

std::optional<InsightSnapshot> readInsightSnapshot(const std::filesystem::path& path, std::string_view kind,
                                                  size_t max_images) {
    Container file(path);
    const auto& d = file.desc;
    if (d.at("format") != "isat_ba_problem" || d.at("schema_version") != 2)
        throw UnsupportedSnapshot("expected InsightAT BA factor-graph schema v2");

    InsightSnapshot snapshot;
    snapshot.id = d.value("snapshot_id", path.parent_path().filename().string());
    snapshot.run_id = d.value("run_id", std::string{});
    snapshot.kind = d.value("problem_kind", std::string{"unknown"});
    if (!kind.empty() && snapshot.kind != kind) return std::nullopt;
    snapshot.stage = d.value("pipeline_stage", std::string{});
    Problem& p = snapshot.initial;
    const auto& variables = d.at("variables");
    const auto& calibrations = variables.at("intrinsics");
    const auto& poses = variables.at("poses");
    if (calibrations.at("model") != "pinhole_brown_conrady_bentley" ||
        calibrations.at("parameters") != Json::array({"fx", "aspect", "cx", "cy", "k1", "k2", "k3", "p1", "p2"}) ||
        poses.at("convention") != "x_cam = R * (X_world - C)")
        throw UnsupportedSnapshot("unsupported intrinsics or pose convention");
    const size_t c = tableCount(calibrations, "intrinsics"), n = tableCount(poses, "poses");
    if (max_images && n > max_images) return std::nullopt;
    const size_t x = tableCount(variables.at("points"), "points");
    const auto& factors = d.at("factors");
    if (!factors.is_object()) throw std::runtime_error("expected an object of factor tables");
    for (const auto& f : factors.items())
        if (f.key() != "reprojection" && f.key() != "focal_prior" && f.key() != "center_distance_prior" &&
            f.key() != "tikhonov_pose" && f.key() != "tikhonov_intrinsics")
            throw UnsupportedSnapshot("unsupported factor table: " + f.key());
    const auto& loss = factors.at("reprojection").at("loss");
    if (loss.at("type") == "huber") snapshot.huber_delta = positive(loss.at("delta").get<double>());
    else if (loss.at("type") != "none") throw UnsupportedSnapshot("unsupported reprojection loss");
    const size_t m = factorCount(factors, "reprojection", 2);
    if (!m) throw UnsupportedSnapshot("CUDA BA requires at least one reprojection factor");
    const size_t nf = factorCount(factors, "focal_prior", 1);
    const size_t nd = factorCount(factors, "center_distance_prior", 1);
    const size_t np = factorCount(factors, "tikhonov_pose", 7);
    const size_t nc = factorCount(factors, "tikhonov_intrinsics", IntrinsicCount);

    // Read and size-check arrays before allocating the corresponding solver state.
    const auto masks = file.column<uint32_t>("variables/intrinsics/fixed_mask", {c});
    const auto lower = file.column<double>("variables/intrinsics/lower", {c, IntrinsicCount});
    const auto upper = file.column<double>("variables/intrinsics/upper", {c, IntrinsicCount});
    const auto pose_camera = file.column<int32_t>("variables/poses/camera", {n});
    const auto pose_fixed = file.column<uint8_t>("variables/poses/fixed", {n});
    const auto point_fixed = file.column<uint8_t>("variables/points/fixed", {x});
    p.calibrations.resize(c);
    p.calibration_bounds.resize(c);
    p.poses.resize(n);
    p.points.resize(x);
    readState(file, "variables", p);
    bool has_bounds = false;
    for (size_t i = 0; i < c; ++i) {
        if (masks[i] & ~kFixedIntrinsics) throw std::runtime_error("invalid intrinsic fixed mask");
        p.calibrations[i].fixed = masks[i];
        for (unsigned k = 0; k < IntrinsicCount; ++k) {
            auto& box = p.calibration_bounds[i];
            box.lower[k] = lower[i * IntrinsicCount + k];
            box.upper[k] = upper[i * IntrinsicCount + k];
            if (!(box.lower[k] <= box.upper[k])) throw std::runtime_error("invalid intrinsic bounds");
            if (!((masks[i] >> k) & 1))
                has_bounds |= box.lower[k] != -CalibrationBounds::infinity ||
                              box.upper[k] != CalibrationBounds::infinity;
        }
    }
    if (!has_bounds) p.calibration_bounds.clear();
    for (size_t i = 0; i < n; ++i) {
        p.poses[i].calibration = index(pose_camera[i], c, "pose calibration");
        p.poses[i].fixed = flag(pose_fixed[i]);
    }
    for (size_t i = 0; i < x; ++i) p.points[i].fixed = flag(point_fixed[i]);

    {
        const auto edges = file.column<int32_t>("factors/reprojection/variables", {m, 3});
        const auto uv = file.column<double>("factors/reprojection/measurement", {m, 2});
        const auto sigma = file.column<double>("factors/reprojection/sigma_px", {m});
        p.observations.reserve(m);
        for (size_t i = 0; i < m; ++i) {
            const uint32_t pose = index(edges[3 * i + 1], n, "reprojection pose");
            const uint32_t point = index(edges[3 * i + 2], x, "reprojection point");
            if (index(edges[3 * i], c, "reprojection calibration") != p.poses[pose].calibration)
                throw UnsupportedSnapshot("reprojection calibration differs from pose calibration");
            p.observations.push_back({pose, point, finite(uv[2 * i]), finite(uv[2 * i + 1]),
                                      positive(sigma[i])});
        }
    }
    if (nf) {
        const auto edges = file.column<int32_t>("factors/focal_prior/variables", {nf, 1});
        const auto values = file.column<double>("factors/focal_prior/values", {nf, 2});
        for (size_t i = 0; i < nf; ++i)
            p.focal_priors.push_back({index(edges[i], c, "focal prior"), finite(values[2 * i]),
                                      nonnegative(values[2 * i + 1])});
    }
    if (nd) {
        const auto edges = file.column<int32_t>("factors/center_distance_prior/variables", {nd, 2});
        const auto values = file.column<double>("factors/center_distance_prior/values", {nd, 2});
        for (size_t i = 0; i < nd; ++i) {
            if (edges[2 * i] == edges[2 * i + 1])
                throw std::runtime_error("center distance prior requires distinct poses");
            p.center_distance_priors.push_back({index(edges[2 * i], n, "center distance"),
                index(edges[2 * i + 1], n, "center distance"), positive(values[2 * i]),
                nonnegative(values[2 * i + 1])});
        }
    }
    if (np) {
        const double weight = nonnegative(factors.at("tikhonov_pose").at("lambda").get<double>());
        for (int32_t i : file.column<int32_t>("factors/tikhonov_pose/variables", {np, 1}))
            p.pose_regularization.push_back({index(i, n, "pose regularization"), weight});
    }
    if (nc) {
        const double weight = nonnegative(factors.at("tikhonov_intrinsics").at("lambda").get<double>());
        for (int32_t i : file.column<int32_t>("factors/tikhonov_intrinsics/variables", {nc, 1}))
            p.calibration_regularization.push_back({index(i, c, "calibration regularization"), weight});
    }

    checkSnapshotConstraints(p, p);
    if (d.at("reference_present").get<bool>()) {
        const auto& metadata = d.at("reference");
        auto& ref = snapshot.reference.emplace();
        ref.values.calibrations = p.calibrations;
        ref.values.poses = p.poses;
        ref.values.points = p.points;
        readState(file, "reference", ref.values);
        ref.success = flag(file.column<uint8_t>("reference/success", {1})[0]);
        ref.ceres = d.value("reference_is_ceres", false);
        ref.stored_rms = nonnegative(metadata.at("rmse_px").get<double>());
        ref.stored_residuals = count(metadata.at("num_residuals"));
    }
    return snapshot;
}

SnapshotMetrics measureSnapshot(const InsightSnapshot& snapshot, const Problem& state) {
    const auto& p = snapshot.initial;
    const double delta = snapshot.huber_delta;
    double cost = 0, pixels = 0;
    size_t nonpositive_depth = 0;
    size_t dim = 2 * p.observations.size();
    for (const auto& o : p.observations) {
        const auto& pose = state.poses[o.pose];
        double xyz[3];
        cameraPoint(pose, state.points[o.point].xyz, xyz);
        nonpositive_depth += xyz[2] <= 0;
        Projection projection;
        if (!project(state.calibrations[pose.calibration].values, xyz, projection, false, true))
            throw std::runtime_error("zero depth in snapshot reprojection");
        const double x = projection.pixel[0] - o.u, y = projection.pixel[1] - o.v;
        const double s = squared(x / o.scale) + squared(y / o.scale);
        pixels += squared(x) + squared(y);
        cost += delta > 0 && s > delta * delta ? delta * (std::sqrt(s) - 0.5 * delta) : 0.5 * s;
    }
    for (const auto& f : p.focal_priors)
        cost += 0.5 * f.weight * squared(state.calibrations[f.calibration].values[Fx] - f.target);
    for (const auto& f : p.center_distance_priors) {
        const auto& a = state.poses[f.first_pose].center;
        const auto& b = state.poses[f.second_pose].center;
        const double distance = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
        cost += 0.5 * f.weight * squared((distance - f.target) / f.target);
    }
    for (const auto& f : p.pose_regularization) {
        const auto& a = state.poses[f.pose];
        const auto& b = p.poses[f.pose];
        double q[4], q0[4], dot = 0;
        quaternionFromRotation(a.rotation, q);
        quaternionFromRotation(b.rotation, q0);
        for (int k = 0; k < 4; ++k) dot += q[k] * q0[k];
        const double sign = dot < 0 ? -1 : 1;
        for (int k = 0; k < 4; ++k) cost += 0.5 * f.weight * squared(sign * q[k] - q0[k]);
        for (int k = 0; k < 3; ++k) cost += 0.5 * f.weight * squared(a.center[k] - b.center[k]);
    }
    for (const auto& f : p.calibration_regularization)
        for (unsigned k = 0; k < IntrinsicCount; ++k)
            cost += 0.5 * f.weight * squared(state.calibrations[f.calibration].values[k] -
                                             p.calibrations[f.calibration].values[k]);
    dim += p.focal_priors.size() + p.center_distance_priors.size() +
        7 * p.pose_regularization.size() + IntrinsicCount * p.calibration_regularization.size();
    return {finite(cost), std::sqrt(2 * (cost / dim)), std::sqrt(finite(pixels) / p.observations.size()),
            dim, nonpositive_depth};
}

void checkSnapshotConstraints(const Problem& p, const Problem& state, double rotation_tolerance) {
    for (size_t i = 0; i < p.calibrations.size(); ++i) {
        for (unsigned k = 0; k < IntrinsicCount; ++k) {
            const double value = finite(state.calibrations[i].values[k]);
            if ((p.calibrations[i].fixed >> k) & 1) {
                if (value != p.calibrations[i].values[k])
                    throw std::runtime_error("fixed intrinsic changed");
            } else if (!p.calibration_bounds.empty()) {
                const auto& b = p.calibration_bounds[i];
                if (value < b.lower[k] || value > b.upper[k])
                    throw std::runtime_error("free intrinsic is outside its bounds");
            }
        }
    }
    auto same = [](const auto& a, const auto& b) {
        return std::equal(std::begin(a), std::end(a), std::begin(b));
    };
    auto sameRotation = [&](const Pose& a, const Pose& b) {
        return std::equal(std::begin(a.rotation), std::end(a.rotation), std::begin(b.rotation),
                          [&](double x, double y) { return std::abs(x - y) <= rotation_tolerance; });
    };
    for (size_t i = 0; i < p.poses.size(); ++i)
        if (p.poses[i].fixed && (!sameRotation(p.poses[i], state.poses[i]) ||
                                !same(p.poses[i].center, state.poses[i].center)))
            throw std::runtime_error("fixed pose changed");
    for (size_t i = 0; i < p.points.size(); ++i)
        if (p.points[i].fixed && !same(p.points[i].xyz, state.points[i].xyz))
            throw std::runtime_error("fixed point changed");
}

} // namespace cba::bench
