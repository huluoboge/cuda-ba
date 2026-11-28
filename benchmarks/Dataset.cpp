// SPDX-License-Identifier: MIT
#include "Dataset.h"

#include "BrownProjection.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <stdexcept>

namespace cba::bench {
namespace {

using namespace cba;
constexpr int kWidth = 1600;
constexpr int kHeight = 1200;
constexpr int kMaxCameras = 10000;
constexpr int kMaxPoints = 1000000;
constexpr int kMaxObservations = 10000000;

void translateFromCenter(Pose& pose, const double (&center)[3]) {
    for (int row = 0; row < 3; ++row) {
        const double* r = pose.rotation + 3 * row;
        pose.translation[row] = -(r[0] * center[0] + r[1] * center[1] + r[2] * center[2]);
    }
}

template <class T, size_t N>
bool readArray(std::istream& in, T (&values)[N]) {
    for (auto& v : values) {
        if (!(in >> v) || !std::isfinite(v)) return false;
    }
    return true;
}

template <class T, size_t N>
void writeArray(std::ostream& out, const T (&values)[N]) {
    for (const auto& v : values) out << ' ' << v;
}

void writeParameters(std::ostream& out, const Problem& problem) {
    for (const Calibration& k : problem.calibrations) {
        out << k.fixed;
        writeArray(out, k.values);
        out << '\n';
    }
    for (const Pose& p : problem.poses) {
        out << p.calibration << ' ' << p.fixed;
        writeArray(out, p.rotation);
        writeArray(out, p.translation);
        out << '\n';
    }
    for (const Point& p : problem.points) {
        out << p.fixed;
        writeArray(out, p.xyz);
        out << '\n';
    }
}

void readParameters(std::istream& in, Problem& p, size_t cameras, size_t points, size_t groups) {
    p.calibrations.resize(groups);
    for (Calibration& k : p.calibrations) {
        if (!(in >> k.fixed) || k.fixed >= (1u << IntrinsicCount) ||
            !readArray(in, k.values) || !(k.values[Fx] > 0 && k.values[Aspect] > 0))
            throw std::runtime_error("invalid calibration in benchmark data");
    }
    p.poses.resize(cameras);
    for (Pose& pose : p.poses) {
        if (!(in >> pose.calibration >> pose.fixed) || pose.calibration >= groups ||
            !readArray(in, pose.rotation) || !readArray(in, pose.translation))
            throw std::runtime_error("invalid pose in benchmark data");
    }
    p.points.resize(points);
    for (Point& point : p.points) {
        if (!(in >> point.fixed) || !readArray(in, point.xyz))
            throw std::runtime_error("invalid point in benchmark data");
    }
}

} // namespace

Dataset simulate(const SceneOptions& s) {
    if (s.cameras < 4 || s.cameras > kMaxCameras || s.points < 1 || s.points > kMaxPoints ||
        s.track < 3 || s.track > s.cameras || s.points > kMaxObservations / s.track ||
        !std::isfinite(s.noise) || s.noise < 0)
        throw std::invalid_argument("expected >=4 cameras, >=1 point, track length 3..cameras, and noise >=0");

    Dataset d{s.scene, {}, {}};
    Problem& truth = d.truth;
    constexpr uint32_t all_fixed = (1u << IntrinsicCount) - 1;
    if (s.scene == Scene::Pinhole) {
        truth.calibrations = {{{980, 1, 800, 600}, all_fixed}};
    } else {
        truth.calibrations = {
            {{980, 1.02, 810, 588, -0.095, 0.023, -0.003, 0.003, -0.005}},
            {{1050, 0.98, 790, 613, -0.068, 0.014, -0.002, -0.004, 0.003}},
        };
    }

    std::mt19937 rng(s.seed);
    std::uniform_real_distribution<double> uniform(-1, 1);
    std::normal_distribution<double> normal;
    const int ncols = int(std::ceil(std::sqrt(s.cameras)));
    const int nrows = (s.cameras + ncols - 1) / ncols;
    for (int i = 0; i < s.cameras; ++i) {
        const double x = 2.6 * (2.0 * (i % ncols) / (ncols - 1) - 1);
        const double y = 1.6 * (2.0 * (i / ncols) / (nrows - 1) - 1);
        const double step[6]{-y * 0.045 + 0.08 * uniform(rng), x * 0.045 + 0.08 * uniform(rng),
                             0.12 * uniform(rng), 0, 0, 0};
        Pose pose = updatePose({}, step);
        const double center[3]{x, y, 0.7 * uniform(rng)};
        translateFromCenter(pose, center);
        pose.calibration = s.scene == Scene::Pinhole ? 0u : unsigned(i % 2);
        pose.fixed = i == 0 || i == s.cameras - 1;
        truth.poses.push_back(pose);
    }

    std::vector<uint32_t> cameras(s.cameras);
    std::iota(cameras.begin(), cameras.end(), 0);
    std::vector<Observation> track;
    track.reserve(s.track);
    truth.points.reserve(s.points);
    d.initial.observations.reserve(size_t(s.points) * s.track);
    for (int attempt = 0; int(truth.points.size()) < s.points && attempt < 50 * s.points; ++attempt) {
        const Point point{{4.4 * uniform(rng), 3.1 * uniform(rng), 6.4 + 2.3 * uniform(rng)}};
        track.clear();
        std::shuffle(cameras.begin(), cameras.end(), rng);
        for (uint32_t i : cameras) {
            const Pose& pose = truth.poses[i];
            double q[3];
            for (int r = 0; r < 3; ++r) {
                q[r] = pose.translation[r];
                for (int c = 0; c < 3; ++c) q[r] += pose.rotation[3 * r + c] * point.xyz[c];
            }
            Projection pixel;
            if (!project(truth.calibrations[pose.calibration].values, q, pixel, false) ||
                pixel.pixel[0] < 16 || pixel.pixel[0] > kWidth - 16 ||
                pixel.pixel[1] < 16 || pixel.pixel[1] > kHeight - 16) continue;
            track.push_back({i, uint32_t(truth.points.size()),
                             pixel.pixel[0] + s.noise * normal(rng),
                             pixel.pixel[1] + s.noise * normal(rng)});
            if (int(track.size()) == s.track) break;
        }
        if (int(track.size()) != s.track) continue;
        truth.points.push_back(point);
        std::sort(track.begin(), track.end(), [](const auto& a, const auto& b) { return a.pose < b.pose; });
        d.initial.observations.insert(d.initial.observations.end(), track.begin(), track.end());
    }
    if (int(truth.points.size()) != s.points)
        throw std::runtime_error("not enough points with requested track length");

    d.initial.calibrations = truth.calibrations;
    d.initial.poses = truth.poses;
    d.initial.points = truth.points;
    for (Pose& pose : d.initial.poses) {
        if (pose.fixed) continue;
        const double step[6]{0.012 * normal(rng), 0.012 * normal(rng), 0.012 * normal(rng),
                             0.06 * normal(rng), 0.06 * normal(rng), 0.06 * normal(rng)};
        pose = updatePose(pose, step);
    }
    for (Point& point : d.initial.points)
        for (double& x : point.xyz) x += 0.09 * normal(rng);
    if (s.scene == Scene::Brown) {
        for (auto& k : d.initial.calibrations) {
            k.values[Fx] *= 1.05;
            k.values[Aspect] += 0.018;
            k.values[Cx] += 12;
            k.values[Cy] -= 8;
            for (int i = K1; i < IntrinsicCount; ++i) k.values[i] = 0;
        }
    }
    return d;
}

void save(const Dataset& d, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("could not open benchmark data for writing: " + path);
    const auto& p = d.initial;
    out << std::setprecision(17) << "PBABENCH1 " << (d.scene == Scene::Pinhole ? "pinhole" : "brown")
        << ' ' << p.poses.size() << ' ' << p.points.size() << ' ' << p.calibrations.size()
        << ' ' << p.observations.size() << '\n';
    writeParameters(out, d.initial);
    writeParameters(out, d.truth);
    for (const Observation& o : p.observations)
        out << o.pose << ' ' << o.point << ' ' << o.u << ' ' << o.v << ' ' << o.scale << '\n';
    out.close();
    if (!out) throw std::runtime_error("could not write benchmark data: " + path);
}

Dataset load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("could not read benchmark data: " + path);
    std::string magic, scene;
    int cameras, points, groups, observations;
    if (!(in >> magic >> scene >> cameras >> points >> groups >> observations) ||
        magic != "PBABENCH1" || (scene != "pinhole" && scene != "brown") ||
        cameras < 1 || cameras > kMaxCameras || points < 1 || points > kMaxPoints ||
        groups < 1 || groups > cameras || observations < 1 || observations > kMaxObservations)
        throw std::runtime_error("invalid benchmark data header");

    Dataset d{scene == "pinhole" ? Scene::Pinhole : Scene::Brown, {}, {}};
    readParameters(in, d.initial, cameras, points, groups);
    readParameters(in, d.truth, cameras, points, groups);
    for (int i = 0; i < cameras; ++i)
        if (d.initial.poses[i].calibration != d.truth.poses[i].calibration)
            throw std::runtime_error("calibration groups differ between initial and truth");
    d.initial.observations.resize(observations);
    for (Observation& o : d.initial.observations) {
        if (!(in >> o.pose >> o.point >> o.u >> o.v >> o.scale) ||
            o.pose >= uint32_t(cameras) || o.point >= uint32_t(points) ||
            !std::isfinite(o.u) || !std::isfinite(o.v) || !std::isfinite(o.scale) || o.scale <= 0)
            throw std::runtime_error("invalid observation in benchmark data");
    }
    std::sort(d.initial.observations.begin(), d.initial.observations.end(), [](const auto& a, const auto& b) {
        return a.point == b.point ? a.pose < b.pose : a.point < b.point;
    });
    return d;
}

} // namespace cba::bench
