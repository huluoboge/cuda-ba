// SPDX-License-Identifier: MIT
#include "BrownProjection.h"

#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <optional>
#include <utility>
#include <stdexcept>
#include <type_traits>

namespace cba {
namespace {

constexpr int kThreads = 128;
constexpr int kTileSize = 256;
constexpr int triangularSize(int width) { return width * (width + 1) / 2; }
constexpr int kPointGram = triangularSize(3);
constexpr int kPartialStride = IntrinsicCount;
constexpr int kGramStride = triangularSize(IntrinsicCount);
constexpr int kCameraColumns = 6 + IntrinsicCount;
constexpr int kGaugeWidth = 5;
constexpr int kPointPackWidth = 32;
constexpr int kPointPackMaxDegree = 32;

struct Block {
    int offset, width, first_column, tile_begin, tile_count;
    size_t gram_offset;
};
struct Tile { int block, begin, end; };
template<class Real> struct Pixel { Real x, y; };
struct CoarseRun { int point, cluster, begin, end; };

// Free intrinsics of one calibration, packed into consecutive solver columns.
struct GroupSlot {
    int offset = -1, width = 0;
    unsigned char index[IntrinsicCount]{};
};

// Per-pose copy of its own and its calibration's columns, so the hot kernels resolve every
// camera column with one 16-byte load. A pose width of 0 means fixed, 5 the scale gauge.
struct alignas(16) CameraSlot {
    int pose, pose_width, group, group_width;
};

// Columns an observation touches, stored per observation so the CG kernels read one
// coalesced word instead of chasing observation -> pose -> calibration. pose is -1 when
// fixed; group packs offset << 4 | width and is 0 when every intrinsic is fixed.
constexpr int kWidthBits = 4;
constexpr int kMaxCameraColumns = INT_MAX >> kWidthBits;
using ObservationColumns = int2;

// First solver column of each parameter block, or -1 when the block is fixed. Observations
// that touch a free pose or intrinsic are sorted before camera_observations.
struct Layout {
    const CameraSlot* camera = nullptr;
    const GroupSlot* group = nullptr;
    const int* point = nullptr;
    const ObservationColumns* observation_camera = nullptr;
    const int* observation_point = nullptr;
    int poses = 0, groups = 0, camera_observations = 0;
    int gauge_pose = -1, gauge_anchor = -1, gauge_column = -1;
    double gauge_distance = 0;
};

struct HostLayout {
    std::vector<int> pose, point;
    std::vector<GroupSlot> group;
    std::vector<CameraSlot> camera;
    int camera_columns = 0, columns = 0, free_points = 0;

    explicit HostLayout(const Problem& p)
        : pose(p.poses.size(), -1), point(p.points.size(), -1), group(p.calibrations.size()) {
        const int gauge = p.scale_gauge.pose;
        for (int i = 0; i < int(pose.size()); ++i)
            if (!p.poses[i].fixed && i != gauge) {
                pose[i] = camera_columns;
                camera_columns += 6;
            }
        if (gauge >= 0) {
            pose[gauge] = camera_columns;
            camera_columns += kGaugeWidth;
        }
        for (size_t i = 0; i < group.size(); ++i) {
            GroupSlot& g = group[i];
            for (unsigned j = 0; j < IntrinsicCount; ++j)
                if (!((p.calibrations[i].fixed >> j) & 1)) g.index[g.width++] = static_cast<unsigned char>(j);
            if (g.width) {
                g.offset = camera_columns;
                camera_columns += g.width;
            }
        }
        columns = camera_columns;
        for (size_t i = 0; i < point.size(); ++i)
            if (!p.points[i].fixed) {
                point[i] = columns;
                columns += 3;
                ++free_points;
            }
        camera.reserve(pose.size());
        for (int i = 0; i < int(pose.size()); ++i) {
            const GroupSlot& g = group[p.poses[i].calibration];
            camera.push_back({pose[i], pose[i] < 0 ? 0 : i == gauge ? kGaugeWidth : 6, g.offset, g.width});
        }
    }

    bool activeCamera(const Problem& p, const Observation& o) const {
        return pose[o.pose] >= 0 || group[p.poses[o.pose].calibration].width > 0;
    }
};

struct Inputs {
    Pose* poses;
    Calibration* calibrations;
    Point* points;
    const Observation* observations;
    Layout layout;
    int nobs;
};

enum class PriorType { Intrinsic, CenterDistance, Rotation, Center };

struct PriorColumns {
    int offset = -1, first = 0, width = 0;
    size_t gram_offset = 0;
};

struct PriorRow {
    PriorType type;
    uint32_t a, b;
    int component;
    double target, scale;
    double reference_quaternion[4]{};
    PriorColumns columns[2]{};
};

template<class Real>
struct PriorJacobian {
    double residual;
    Real values[2][3]{};
};

struct Adjacency {
    std::vector<Block> blocks;
    std::vector<Tile> tiles;
    std::vector<int> observations, point_ranges;
    std::vector<CoarseRun> coarse_runs;
    std::vector<int> coarse_observations, coarse_pairs;
    int camera_blocks = 0, camera_tiles = 0;
    size_t gram_size = 0, point_gram_offset = 0;

    // Fixed blocks get no rows; free point blocks follow the camera blocks in slot order.
    Adjacency(const Problem& p, const HostLayout& layout) {
        const int gauge = p.scale_gauge.pose;
        std::vector<int> pose_block(p.poses.size(), -1), group_block(p.calibrations.size(), -1),
            point_block(p.points.size(), -1);
        auto addBlock = [&](int offset, int width, int first_column) {
            blocks.push_back({offset, width, first_column, 0, 0, gram_size});
            gram_size += triangularSize(width);
            return int(blocks.size()) - 1;
        };
        for (int i = 0; i < int(p.poses.size()); ++i)
            if (layout.pose[i] >= 0 && i != gauge) pose_block[i] = addBlock(layout.pose[i], 6, 0);
        if (gauge >= 0) pose_block[gauge] = addBlock(layout.pose[gauge], kGaugeWidth, 0);
        for (size_t i = 0; i < p.calibrations.size(); ++i)
            if (layout.group[i].width)
                group_block[i] = addBlock(layout.group[i].offset, layout.group[i].width, 6);
        camera_blocks = int(blocks.size());
        point_gram_offset = gram_size;
        for (size_t i = 0; i < p.points.size(); ++i)
            if (layout.point[i] >= 0) point_block[i] = addBlock(layout.point[i], 3, kCameraColumns);

        std::vector<int> offsets(blocks.size() + 1);
        auto visit = [&](auto&& f) {
            for (int i = 0; i < int(p.observations.size()); ++i) {
                const Observation& o = p.observations[i];
                for (int b : {pose_block[o.pose], group_block[p.poses[o.pose].calibration],
                              point_block[o.point]})
                    if (b >= 0) f(b, i);
            }
        };
        visit([&](int b, int) { ++offsets[b + 1]; });
        for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];
        observations.resize(offsets.back());
        auto cursor = offsets;
        visit([&](int b, int i) { observations[cursor[b]++] = i; });
        point_ranges.assign(offsets.begin() + camera_blocks, offsets.end());
        for (int i = 0; i < int(blocks.size()); ++i) {
            if (i == camera_blocks) camera_tiles = int(tiles.size());
            blocks[i].tile_begin = int(tiles.size());
            for (int j = offsets[i]; j < offsets[i + 1]; j += kTileSize)
                tiles.push_back({i, j, std::min(j + kTileSize, offsets[i + 1])});
            blocks[i].tile_count = int(tiles.size()) - blocks[i].tile_begin;
        }
        if (camera_blocks == int(blocks.size())) camera_tiles = int(tiles.size());
    }

    void buildCoarse(const Problem& p, int cluster_size) {
        coarse_runs.clear();
        coarse_observations.clear();
        coarse_pairs.clear();
        const int npoints = int(point_ranges.size()) - 1;
        for (int point = 0; point < npoints; ++point) {
            const int point_begin = int(coarse_observations.size());
            std::vector<std::pair<int, int>> ordered;
            for (int i = point_ranges[point]; i < point_ranges[point + 1]; ++i) {
                const int obs = observations[i];
                ordered.emplace_back(int(p.observations[obs].pose) / cluster_size, obs);
            }
            std::sort(ordered.begin(), ordered.end());
            for (size_t i = 0; i < ordered.size();) {
                const size_t begin = i;
                const int cluster = ordered[i].first;
                while (i < ordered.size() && ordered[i].first == cluster) {
                    coarse_observations.push_back(ordered[i].second);
                    ++i;
                }
                coarse_runs.push_back({point, cluster, point_begin + int(begin),
                                       point_begin + int(i)});
            }
        }
        int run_begin = 0;
        for (int point = 0; point < npoints; ++point) {
            const int run_end = run_begin;
            while (run_begin < int(coarse_runs.size()) && coarse_runs[run_begin].point == point)
                ++run_begin;
            for (int a = run_end; a < run_begin; ++a)
                for (int b = run_end; b <= a; ++b) {
                    coarse_pairs.push_back(a);
                    coarse_pairs.push_back(b);
                }
        }
        for (size_t i = 0; i < coarse_pairs.size(); i += 2) {
            const CoarseRun& a = coarse_runs[coarse_pairs[i]];
            const CoarseRun& b = coarse_runs[coarse_pairs[i + 1]];
            if (a.point != b.point || a.cluster < b.cluster ||
                a.end > int(coarse_observations.size()) || b.end > int(coarse_observations.size()))
                throw std::runtime_error("invalid coarse point-run adjacency");
        }
    }
};

// Point elimination keeps one thread per point and visits that point's original
// observation order. Group threads with similar degrees and interleave their
// rows so a warp reads contiguous Jacobians instead of gathering them by camera.
struct PointPack {
    std::vector<int> points, group_start, observations;
    std::vector<uint8_t> degrees;

    explicit PointPack(const Adjacency& adjacency) {
        const auto& ranges = adjacency.point_ranges;
        const int count = int(ranges.size()) - 1;
        if (ranges.back() - ranges.front() > INT_MAX - 2 * kPointPackWidth * kPointPackMaxDegree)
            return;
        std::array<int, kPointPackMaxDegree + 2> offsets{};
        for (int i = 0; i < count; ++i) {
            const int degree = ranges[i + 1] - ranges[i];
            if (degree > kPointPackMaxDegree) return;
            ++offsets[degree + 1];
        }
        for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];

        points.resize(count);
        degrees.resize(count);
        for (int i = 0; i < count; ++i) {
            const int degree = ranges[i + 1] - ranges[i];
            const int slot = offsets[degree]++;
            points[slot] = i;
            degrees[slot] = static_cast<uint8_t>(degree);
        }
        group_start.reserve((count + kPointPackWidth - 1) / kPointPackWidth);
        observations.reserve(ranges.back() - ranges.front());
        for (int first = 0; first < count; first += kPointPackWidth) {
            const int end = std::min(first + kPointPackWidth, count);
            const auto start = observations.size();
            group_start.push_back(int(start));
            observations.resize(start + kPointPackWidth * degrees[end - 1], -1);
            for (int lane = 0; first + lane < end; ++lane) {
                const int row = first + lane;
                const int begin = ranges[points[row]];
                for (int j = 0; j < degrees[row]; ++j)
                    observations[start + j * kPointPackWidth + lane] = adjacency.observations[begin + j];
            }
        }
    }
};

std::vector<PriorRow> cameraPriors(const Problem& problem, const HostLayout& layout,
                                  const Adjacency& adjacency) {
    if (problem.focal_priors.empty() && problem.center_distance_priors.empty() &&
        problem.pose_regularization.empty() && problem.calibration_regularization.empty()) return {};
    std::vector<const Block*> by_column(layout.camera_columns);
    for (int i = 0; i < adjacency.camera_blocks; ++i) {
        const Block& b = adjacency.blocks[i];
        by_column[b.offset] = &b;
    }
    auto columns = [&](int offset, int first, int width) -> PriorColumns {
        if (offset < 0) return {};
        return {offset + first, first, width, by_column[offset]->gram_offset};
    };
    auto centers = [&](uint32_t pose) {
        const CameraSlot& c = layout.camera[pose];
        return columns(c.pose, 3, c.pose_width - 3);
    };
    auto intrinsic = [&](uint32_t calibration, int parameter, double target, double weight) {
        PriorRow row{PriorType::Intrinsic, calibration, 0, parameter, target, std::sqrt(weight)};
        const GroupSlot& group = layout.group[calibration];
        for (int j = 0; j < group.width; ++j)
            if (group.index[j] == parameter) row.columns[0] = columns(group.offset, j, 1);
        return row;
    };
    std::vector<PriorRow> rows;
    for (const auto& prior : problem.focal_priors)
        if (prior.weight > 0) rows.push_back(intrinsic(prior.calibration, Fx, prior.target, prior.weight));
    for (const auto& prior : problem.center_distance_priors) {
        if (prior.weight == 0) continue;
        PriorRow row{PriorType::CenterDistance, prior.first_pose, prior.second_pose, 0,
                     prior.target, std::sqrt(prior.weight) / prior.target};
        row.columns[0] = centers(row.a);
        row.columns[1] = centers(row.b);
        rows.push_back(row);
    }
    for (const auto& prior : problem.pose_regularization) {
        if (prior.weight == 0 || problem.poses[prior.pose].fixed) continue;
        const auto& pose = problem.poses[prior.pose];
        double q[4];
        quaternionFromRotation(pose.rotation, q);
        const double scale = std::sqrt(prior.weight);
        for (int k = 0; k < 4; ++k) {
            PriorRow row{PriorType::Rotation, prior.pose, 0, k, q[k], scale};
            std::copy_n(q, 4, row.reference_quaternion);
            row.columns[0] = columns(layout.pose[prior.pose], 0, 3);
            rows.push_back(row);
        }
        for (int k = 0; k < 3; ++k) {
            PriorRow row{PriorType::Center, prior.pose, 0, k, pose.center[k], scale};
            row.columns[0] = centers(prior.pose);
            rows.push_back(row);
        }
    }
    for (const auto& prior : problem.calibration_regularization) {
        if (prior.weight == 0) continue;
        const auto& group = layout.group[prior.calibration];
        for (int j = 0; j < group.width; ++j) {
            const int k = group.index[j];
            rows.push_back(intrinsic(prior.calibration, k,
                                     problem.calibrations[prior.calibration].values[k], prior.weight));
        }
    }
    return rows;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

void check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cuSolver operation failed");
}

struct Queue {
    cudaStream_t stream = nullptr;
    bool pool;
    bool work_finished = false;

    explicit Queue(const Options& options)
        : pool(options.allocation_mode == AllocationMode::CudaAsyncPool) {
        if (options.execution_mode == ExecutionMode::AsyncStream)
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~Queue() {
        if (!work_finished) cudaStreamSynchronize(stream);
        if (stream) cudaStreamDestroy(stream);
    }
};

template<class T>
class Buffer {
public:
    explicit Buffer(const Queue& queue, size_t size = 0) : queue(queue) { allocate(size); }
    ~Buffer() {
        if (!data) return;
        if (queue.pool) cudaFreeAsync(data, queue.stream);
        else cudaFree(data);
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void allocate(size_t size) {
        if (!size) return;
        if (queue.pool) check(cudaMallocAsync(&data, size * sizeof(T), queue.stream));
        else check(cudaMalloc(&data, size * sizeof(T)));
        count = size;
    }

    void upload(const std::vector<T>& source) {
        if (count) check(cudaMemcpyAsync(data, source.data(), count * sizeof(T),
                                         cudaMemcpyHostToDevice, queue.stream));
    }

    void download(std::vector<T>& target) const {
        if (count) check(cudaMemcpyAsync(target.data(), data, count * sizeof(T),
                                         cudaMemcpyDeviceToHost, queue.stream));
    }

    void swap(Buffer& other) {
        std::swap(data, other.data);
        std::swap(count, other.count);
    }

    size_t size() const { return count; }
    T* get() const { return data; }

private:
    const Queue& queue;
    T* data = nullptr;
    size_t count = 0;
};

template<class T> T* ptr(const Buffer<T>& buffer) { return buffer.get(); }

template<class... T>
size_t bufferBytes(const Buffer<T>&... buffers) { return (0 + ... + (sizeof(T) * buffers.size())); }

template<class T>
struct Pinned {
    T* data = nullptr;
    Pinned() { check(cudaMallocHost(&data, sizeof(T))); }
    ~Pinned() { cudaFreeHost(data); }
};

struct Blas {
    cublasHandle_t handle = nullptr;
    Blas() { check(cublasCreate(&handle)); }
    void bind(cudaStream_t stream) {
        check(cublasSetStream(handle, stream));
        check(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    }
    ~Blas() { cublasDestroy(handle); }
};

struct DenseSolver {
    cusolverDnHandle_t handle = nullptr;
    void create(cudaStream_t stream) {
        check(cusolverDnCreate(&handle));
        check(cusolverDnSetStream(handle, stream));
    }
    ~DenseSolver() { if (handle) cusolverDnDestroy(handle); }
};

int grid(int n) { return (n - 1) / kThreads + 1; }

// Column-major SoA. After observations are grouped by calibration and pose, a warp
// walking a camera tile reads a contiguous span of one column. Camera columns exist only
// for the leading observations with a free pose or intrinsic, packed per block slot.
template<class Real>
struct DeviceJacobian {
    Real* camera_x;
    Real* camera_y;
    Real* point_x;
    Real* point_y;
    int cameras, nobs;

    __device__ Real& cameraX(int obs, int col) const { return camera_x[size_t(col) * cameras + obs]; }
    __device__ Real& cameraY(int obs, int col) const { return camera_y[size_t(col) * cameras + obs]; }
    __device__ Real& pointX(int obs, int col) const { return point_x[size_t(col) * nobs + obs]; }
    __device__ Real& pointY(int obs, int col) const { return point_y[size_t(col) * nobs + obs]; }
    __device__ Real x(int obs, int col) const {
        return col < kCameraColumns ? cameraX(obs, col) : pointX(obs, col - kCameraColumns);
    }
    __device__ Real y(int obs, int col) const {
        return col < kCameraColumns ? cameraY(obs, col) : pointY(obs, col - kCameraColumns);
    }
};

__device__ void cross(const double* a, const double* b, double* out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

// Orthonormal basis of the plane orthogonal to center - anchor. Linearization and the
// update both derive it from the accepted poses, so they always agree.
__device__ void gaugeTangent(const double* anchor, const double* center, double (&e)[2][3]) {
    double u[3];
    for (int k = 0; k < 3; ++k) u[k] = center[k] - anchor[k];
    const double inv = rnorm3d(u[0], u[1], u[2]);
    for (double& v : u) v *= inv;
    const double ax = fabs(u[0]), ay = fabs(u[1]), az = fabs(u[2]);
    double axis[3]{};
    axis[ax <= ay ? (ax <= az ? 0 : 2) : (ay <= az ? 1 : 2)] = 1;
    cross(u, axis, e[0]);
    const double inv0 = rnorm3d(e[0][0], e[0][1], e[0][2]);
    for (double& v : e[0]) v *= inv0;
    cross(u, e[0], e[1]);
}

template<class Real>
__global__ void evaluate(Inputs b, double huber, bool algebraic, DeviceJacobian<Real> jacobian, Pixel<Real>* residual,
                         double* costs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.nobs) return;
    const auto o = b.observations[i];
    const auto& pose = b.poses[o.pose];
    const auto& point = b.points[o.point];
    const auto& calibration = b.calibrations[pose.calibration];
    double xyz[3];
    cameraPoint(pose, point.xyz, xyz);
    Projection projection;
    if (!project(calibration.values, xyz, projection, residual != nullptr, algebraic)) {
        costs[i] = CUDART_INF;
        return;
    }
    const double inv_scale = 1 / o.scale;
    const double x = (projection.pixel[0] - o.u) * inv_scale;
    const double y = (projection.pixel[1] - o.v) * inv_scale;
    const double squared = x * x + y * y;
    const bool robust = huber > 0 && squared > huber * huber;
    const double norm = robust ? sqrt(squared) : 0;
    costs[i] = robust ? huber * (norm - 0.5 * huber) : 0.5 * squared;
    if (!residual) return;
    const double weight = robust ? sqrt(huber / norm) : 1;
    residual[i] = {Real(weight * x), Real(weight * y)};
    JacobianT<Real> j;
    linearize(pose, xyz, projection, weight * inv_scale, j);
    const Layout& l = b.layout;
    if (i < l.camera_observations) {
        const int pose_column = l.observation_camera[i].x;
        if (pose_column >= 0) {
            for (int col = 0; col < 3; ++col) {
                jacobian.cameraX(i, col) = j.x[col];
                jacobian.cameraY(i, col) = j.y[col];
            }
            if (pose_column == l.gauge_column) {
                double e[2][3];
                gaugeTangent(b.poses[l.gauge_anchor].center, pose.center, e);
                for (int t = 0; t < 2; ++t) {
                    Real gx = 0, gy = 0;
                    for (int k = 0; k < 3; ++k) {
                        gx += j.x[3 + k] * Real(e[t][k]);
                        gy += j.y[3 + k] * Real(e[t][k]);
                    }
                    jacobian.cameraX(i, 3 + t) = gx;
                    jacobian.cameraY(i, 3 + t) = gy;
                }
            } else {
                for (int col = 3; col < 6; ++col) {
                    jacobian.cameraX(i, col) = j.x[col];
                    jacobian.cameraY(i, col) = j.y[col];
                }
            }
        }
        // Static source indices keep the Jacobian in registers.
        int col = 6;
#pragma unroll
        for (int k = 0; k < IntrinsicCount; ++k)
            if (!((calibration.fixed >> k) & 1)) {
                jacobian.cameraX(i, col) = j.x[6 + k];
                jacobian.cameraY(i, col) = j.y[6 + k];
                ++col;
            }
    }
    if (l.point[o.point] >= 0)
        for (int col = 0; col < 3; ++col) {
            jacobian.pointX(i, col) = j.x[kCameraColumns + col];
            jacobian.pointY(i, col) = j.y[kCameraColumns + col];
        }
}

template<int Width, class Real>
__device__ void applyCamera(const DeviceJacobian<Real>& jac, int obs, int first, const Real* step,
                            Pixel<Real>& out) {
#pragma unroll
    for (int col = 0; col < Width; ++col) {
        out.x += jac.cameraX(obs, first + col) * step[col];
        out.y += jac.cameraY(obs, first + col) * step[col];
    }
}

template<bool IncludePoints, class Real>
__global__ void forward(Inputs b, DeviceJacobian<Real> jac, const Real* x, Pixel<Real>* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.nobs) return;
    const Layout& l = b.layout;
    Pixel<Real> output{};
    if (i < l.camera_observations) {
        const ObservationColumns c = l.observation_camera[i];
        if (c.x >= 0) {
            if (c.x == l.gauge_column) applyCamera<kGaugeWidth>(jac, i, 0, x + c.x, output);
            else applyCamera<6>(jac, i, 0, x + c.x, output);
        }
        const int width = c.y & ((1 << kWidthBits) - 1);
        const Real* group = x + (c.y >> kWidthBits);
        // Fully free calibrations keep unconditional loads; widths are warp-uniform.
        if (width == IntrinsicCount) {
            applyCamera<IntrinsicCount>(jac, i, 6, group, output);
        } else {
            for (int col = 0; col < width; ++col) {
                output.x += jac.cameraX(i, 6 + col) * group[col];
                output.y += jac.cameraY(i, 6 + col) * group[col];
            }
        }
    }
    if constexpr (IncludePoints) {
        const int point = l.observation_point[i];
        if (point >= 0)
            for (int col = 0; col < 3; ++col) {
                output.x += jac.pointX(i, col) * x[point + col];
                output.y += jac.pointY(i, col) * x[point + col];
            }
    }
    y[i] = output;
}

template<class Real>
__global__ void transposeTile(const Tile* tiles, const Block* blocks, const int* adjacency,
                              DeviceJacobian<Real> jac, const Pixel<Real>* y, Real* partial) {
    const Tile t = tiles[blockIdx.x];
    const Block b = blocks[t.block];
    const int col = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (col >= b.width) return;
    const int k = b.first_column + col;
    Real sum = 0;
    for (int i = t.begin + lane; i < t.end; i += 32) {
        const int obs = adjacency[i];
        sum += jac.x(obs, k) * y[obs].x + jac.y(obs, k) * y[obs].y;
    }
    for (int stride = 16; stride > 0; stride /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, stride);
    if (lane == 0) partial[size_t(blockIdx.x) * kPartialStride + col] = sum;
}

template<class Real>
__global__ void reduceTiles(const Block* blocks, const Real* partial, Real* out) {
    const Block b = blocks[blockIdx.x];
    Real local[kPartialStride] = {};
    for (int t = threadIdx.x; t < b.tile_count; t += blockDim.x) {
        const Real* row = partial + (size_t(b.tile_begin) + t) * kPartialStride;
        for (int col = 0; col < b.width; ++col) local[col] += row[col];
    }
    __shared__ Real shared[kThreads * kPartialStride];
    for (int col = 0; col < b.width; ++col) shared[col * blockDim.x + threadIdx.x] = local[col];
    __syncthreads();
    if (threadIdx.x < b.width) {
        Real sum = 0;
        for (int i = 0; i < blockDim.x; ++i) sum += shared[threadIdx.x * blockDim.x + i];
        out[b.offset + threadIdx.x] = sum;
    }
}

__device__ int packed(int row, int col) { return row * (row + 1) / 2 + col; }

template<class Real>
__device__ void priorCenterJacobian(Inputs input, uint32_t pose, const PriorColumns& columns,
                                    const double (&gradient)[3], Real (&result)[3]) {
    if (columns.width == 0) return;
    if (int(pose) == input.layout.gauge_pose) {
        double e[2][3];
        gaugeTangent(input.poses[input.layout.gauge_anchor].center, input.poses[pose].center, e);
        for (int t = 0; t < 2; ++t)
            result[t] = Real(e[t][0] * gradient[0] + e[t][1] * gradient[1] + e[t][2] * gradient[2]);
    } else {
        for (int k = 0; k < 3; ++k) result[k] = Real(gradient[k]);
    }
}

template<class Real>
__global__ void evaluatePriors(Inputs input, const PriorRow* rows, int count, double* cost,
                               PriorJacobian<Real>* jacobian) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const PriorRow& row = rows[i];
    PriorJacobian<Real> j{};
    double value = 0;
    switch (row.type) {
    case PriorType::Intrinsic:
        value = input.calibrations[row.a].values[row.component];
        j.values[0][0] = Real(row.scale);
        break;
    case PriorType::CenterDistance: {
        const double* a = input.poses[row.a].center;
        const double* b = input.poses[row.b].center;
        double d[3]{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        value = norm3d(d[0], d[1], d[2]);
        if (jacobian && value > 0) {
            for (double& v : d) v *= row.scale / value;
            priorCenterJacobian(input, row.a, row.columns[0], d, j.values[0]);
            for (double& v : d) v = -v;
            priorCenterJacobian(input, row.b, row.columns[1], d, j.values[1]);
        }
        break;
    }
    case PriorType::Rotation: {
        double q[4], dot = 0;
        quaternionFromRotation(input.poses[row.a].rotation, q);
        for (int k = 0; k < 4; ++k) dot += q[k] * row.reference_quaternion[k];
        if (dot < 0)
            for (double& v : q) v = -v;
        value = q[row.component];
        if (jacobian) {
            // Derivative of exp(step / 2) * q for a left SO(3) perturbation.
            const double dq[4][3]{{q[3], q[2], -q[1]}, {-q[2], q[3], q[0]},
                                   {q[1], -q[0], q[3]}, {-q[0], -q[1], -q[2]}};
            for (int k = 0; k < 3; ++k) j.values[0][k] = Real(0.5 * row.scale * dq[row.component][k]);
        }
        break;
    }
    case PriorType::Center: {
        value = input.poses[row.a].center[row.component];
        if (jacobian) {
            double d[3]{};
            d[row.component] = row.scale;
            priorCenterJacobian(input, row.a, row.columns[0], d, j.values[0]);
        }
        break;
    }
    }
    j.residual = row.scale * (value - row.target);
    cost[i] = 0.5 * j.residual * j.residual;
    if (jacobian) jacobian[i] = j;
}

template<class Real>
__global__ void priorGram(const PriorRow* rows, const PriorJacobian<Real>* jacobian, int count,
                          double* gram) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    for (int b = 0; b < 2; ++b) {
        const auto& c = rows[i].columns[b];
        const auto& values = jacobian[i].values[b];
        for (int r = 0; r < c.width; ++r)
            for (int k = 0; k <= r; ++k)
                atomicAdd(gram + c.gram_offset + packed(c.first + r, c.first + k),
                          double(values[r]) * values[k]);
    }
}

template<class Real>
__global__ void addPriorNormal(const PriorRow* rows, const PriorJacobian<Real>* jacobian, int count,
                                const Real* step, Real* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto& row = rows[i];
    const auto& j = jacobian[i];
    Real value = step ? 0 : Real(j.residual);
    if (step) {
        for (int b = 0; b < 2; ++b)
            for (int k = 0; k < row.columns[b].width; ++k)
                value += j.values[b][k] * step[row.columns[b].offset + k];
    }
    for (int b = 0; b < 2; ++b)
        for (int k = 0; k < row.columns[b].width; ++k)
            atomicAdd(output + row.columns[b].offset + k, j.values[b][k] * value);
}

template<class Real>
__global__ void blockGramTile(const Tile* tiles, const Block* blocks, const int* adjacency,
                              DeviceJacobian<Real> jac, double* partial) {
    const Tile t = tiles[blockIdx.x];
    const Block b = blocks[t.block];
    const int entry = threadIdx.x;
    if (entry >= packed(b.width, 0)) return;
    int r = 0;
    while (packed(r + 1, 0) <= entry) ++r;
    const int a = b.first_column + r, c = b.first_column + entry - packed(r, 0);
    double sum = 0;
    for (int i = t.begin; i < t.end; ++i) {
        const int obs = adjacency[i];
        sum += double(jac.x(obs, a)) * jac.x(obs, c) + double(jac.y(obs, a)) * jac.y(obs, c);
    }
    partial[size_t(blockIdx.x) * kGramStride + entry] = sum;
}

__global__ void reduceGram(const Block* blocks, int nblocks, const double* partial, double* gram) {
    const int id = blockIdx.x;
    if (id >= nblocks) return;
    const Block b = blocks[id];
    const int npack = packed(b.width, 0);
    for (int entry = threadIdx.x; entry < npack; entry += blockDim.x) {
        double sum = 0;
        for (int t = 0; t < b.tile_count; ++t)
            sum += partial[(size_t(b.tile_begin) + t) * kGramStride + entry];
        gram[b.gram_offset + entry] = sum;
    }
}

template<class Real>
__global__ void factor(const Block* blocks, int nblocks, const double* gram, double lambda,
                       double* factors, Real* damping) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nblocks) return;
    const Block b = blocks[id];
    const double* g = gram + b.gram_offset;
    double* l = factors + b.gram_offset;
    for (int r = 0; r < b.width; ++r) {
        const double d = lambda * fmax(g[packed(r, r)], 1e-12);
        damping[b.offset + r] = d;
        for (int c = 0; c <= r; ++c) {
            double v = g[packed(r, c)];
            for (int k = 0; k < c; ++k) v -= l[packed(r, k)] * l[packed(c, k)];
            l[packed(r, c)] = r == c ? sqrt(v + d) : v / l[packed(c, c)];
        }
    }
}

template<class Real>
__global__ void precondition(const Block* blocks, int nblocks, const double* factors,
                             const Real* r, Real* z) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nblocks) return;
    const Block b = blocks[id];
    const double* l = factors + b.gram_offset;
    double a[IntrinsicCount];
    for (int i = 0; i < b.width; ++i) {
        double v = r[b.offset + i];
        for (int j = 0; j < i; ++j) v -= l[packed(i, j)] * a[j];
        a[i] = v / l[packed(i, i)];
    }
    for (int i = b.width - 1; i >= 0; --i) {
        double v = a[i];
        for (int j = i + 1; j < b.width; ++j) v -= l[packed(j, i)] * a[j];
        a[i] = v / l[packed(i, i)];
        z[b.offset + i] = a[i];
    }
}

__device__ void solvePointBlock(const double* l, double (&v)[3]) {
    v[0] /= l[0];
    v[1] = (v[1] - l[1] * v[0]) / l[2];
    v[2] = (v[2] - l[3] * v[0] - l[4] * v[1]) / l[5];
    v[2] /= l[5];
    v[1] = (v[1] - l[4] * v[2]) / l[2];
    v[0] = (v[0] - l[1] * v[1] - l[3] * v[2]) / l[0];
}

// Cost of one point's track; with h and g, also its 3x3 Gauss-Newton system.
__device__ double pointSystem(const Inputs& b, const int* edges, int begin, int end,
                              const double* xyz, double huber, bool algebraic, double* h, double* g) {
    double cost = 0;
    if (h) {
        for (int k = 0; k < kPointGram; ++k) h[k] = 0;
        for (int k = 0; k < 3; ++k) g[k] = 0;
    }
    for (int k = begin; k < end; ++k) {
        const Observation o = b.observations[edges[k]];
        const Pose& pose = b.poses[o.pose];
        double q[3];
        cameraPoint(pose, xyz, q);
        Projection projection;
        if (!project(b.calibrations[pose.calibration].values, q, projection, h != nullptr, algebraic))
            return CUDART_INF;
        const double inv_scale = 1 / o.scale;
        const double x = (projection.pixel[0] - o.u) * inv_scale;
        const double y = (projection.pixel[1] - o.v) * inv_scale;
        const double squared = x * x + y * y;
        const bool robust = huber > 0 && squared > huber * huber;
        const double norm = robust ? sqrt(squared) : 0;
        cost += robust ? huber * (norm - 0.5 * huber) : 0.5 * squared;
        if (!h) continue;
        const double weight = robust ? sqrt(huber / norm) : 1;
        const double s = weight * inv_scale;
        const double* dx = projection.xyz[0];
        const double* dy = projection.xyz[1];
        const double* r = pose.rotation;
        double jx[3], jy[3];
        for (int c = 0; c < 3; ++c) {
            jx[c] = s * (dx[0] * r[c] + dx[1] * r[3 + c] + dx[2] * r[6 + c]);
            jy[c] = s * (dy[0] * r[c] + dy[1] * r[3 + c] + dy[2] * r[6 + c]);
        }
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col <= row; ++col) h[packed(row, col)] += jx[row] * jx[col] + jy[row] * jy[col];
            g[row] += weight * (jx[row] * x + jy[row] * y);
        }
    }
    return cost;
}

__device__ bool factorPoint(const double* h, double lambda, double* l) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c <= r; ++c) {
            double v = h[packed(r, c)];
            for (int k = 0; k < c; ++k) v -= l[packed(r, k)] * l[packed(c, k)];
            if (r != c) {
                l[packed(r, c)] = v / l[packed(c, c)];
            } else {
                v += lambda * fmax(h[packed(r, r)], 1e-12);
                if (!(v > 0)) return false;
                l[packed(r, r)] = sqrt(v);
            }
        }
    return true;
}

// Independent LM per point with every camera held constant.
__global__ void refinePointTracks(Inputs b, const int* ids, const int* ranges, const int* edges, int n,
                                  double huber, bool algebraic, int max_steps, double damping, double tolerance,
                                  int* steps) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int begin = ranges[t], end = ranges[t + 1];
    Point& point = b.points[ids[t]];
    double xyz[3]{point.xyz[0], point.xyz[1], point.xyz[2]}, h[kPointGram], g[3];
    double cost = pointSystem(b, edges, begin, end, xyz, huber, algebraic, h, g);
    int accepted = 0, attempted = 0;
    while (isfinite(cost) && cost > 0 && attempted < max_steps &&
           g[0] * g[0] + g[1] * g[1] + g[2] * g[2] > 1e-24) {
        ++attempted;
        double l[kPointGram], trial[3], trial_cost = CUDART_INF;
        if (factorPoint(h, damping, l)) {
            double v[3]{-g[0], -g[1], -g[2]};
            solvePointBlock(l, v);
            for (int k = 0; k < 3; ++k) trial[k] = xyz[k] + v[k];
            trial_cost = pointSystem(b, edges, begin, end, trial, huber, algebraic, nullptr, nullptr);
        }
        if (trial_cost < cost) {
            const double relative = 1 - trial_cost / cost;
            for (int k = 0; k < 3; ++k) xyz[k] = trial[k];
            ++accepted;
            damping = fmax(1e-12, damping / 3);
            if (relative <= tolerance) break;
            cost = pointSystem(b, edges, begin, end, xyz, huber, algebraic, h, g);
        } else if (damping >= 1e12) {
            break;
        } else {
            damping = fmin(1e12, damping * 10);
        }
    }
    for (int k = 0; k < 3; ++k) point.xyz[k] = xyz[k];
    atomicMax(steps, accepted);
    atomicMax(steps + 1, attempted);
}

// World similarity (rotation theta, translation tau, log-scale sigma) as a pose step:
// rotation -R theta, center theta x C + tau + sigma C. Fixed and gauge poses stay put.
__global__ void sim3Basis(const Pose* poses, const CameraSlot* camera, double* basis, int nposes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nposes) return;
    double* b = basis + size_t(i) * 42;
    for (int k = 0; k < 42; ++k) b[k] = 0;
    if (camera[i].pose_width != 6) return;
    const double* c = poses[i].center;
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) b[7 * r + k] = -poses[i].rotation[3 * r + k];
        b[7 * (r + 3) + 3 + r] = 1;
        b[7 * (r + 3) + 6] = c[r];
    }
    b[7 * 3 + 1] = c[2];
    b[7 * 3 + 2] = -c[1];
    b[7 * 4 + 0] = -c[2];
    b[7 * 4 + 2] = c[0];
    b[7 * 5 + 0] = c[1];
    b[7 * 5 + 1] = -c[0];
}

template<class Real>
__global__ void coarseRunData(Inputs b, const CoarseRun* runs, const int* edges,
                              DeviceJacobian<Real> jac, const double* basis, double damping,
                              int nruns, double* point_jacobian, double* diagonal) {
    const int ri = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nruns) return;
    const CoarseRun run = runs[ri];
    double* g = point_jacobian + size_t(ri) * 21;
    double* h = diagonal + size_t(ri) * 28;
    for (int i = 0; i < 21; ++i) g[i] = 0;
    for (int i = 0; i < 28; ++i) h[i] = 0;
    for (int k = run.begin; k < run.end; ++k) {
        const int oi = edges[k];
        const Observation o = b.observations[oi];
        if (oi >= b.layout.camera_observations || b.layout.camera[o.pose].pose_width != 6) continue;
        const double* p = basis + size_t(o.pose) * 42;
        double jx[6], jy[6], px[3], py[3];
        for (int row = 0; row < 6; ++row) {
            jx[row] = jac.x(oi, row);
            jy[row] = jac.y(oi, row);
        }
        for (int col = 0; col < 3; ++col) {
            px[col] = jac.pointX(oi, col);
            py[col] = jac.pointY(oi, col);
        }
        double d[14]{};
        for (int col = 0; col < 7; ++col)
            for (int row = 0; row < 6; ++row) {
                d[col] += jx[row] * p[7 * row + col];
                d[7 + col] += jy[row] * p[7 * row + col];
            }
        for (int col = 0; col < 7; ++col)
            for (int kpoint = 0; kpoint < 3; ++kpoint)
                g[kpoint * 7 + col] += px[kpoint] * d[col] + py[kpoint] * d[7 + col];
        for (int row = 0; row < 7; ++row)
            for (int col = 0; col <= row; ++col) {
                const int packed = row * (row + 1) / 2 + col;
                h[packed] += d[row] * d[col] + d[7 + row] * d[7 + col];
            }
        for (int row = 0; row < 6; ++row) {
            const double hd = jx[row] * jx[row] + jy[row] * jy[row];
            for (int a = 0; a < 7; ++a)
                for (int c = 0; c <= a; ++c)
                    h[a * (a + 1) / 2 + c] += damping * hd * p[7 * row + a] * p[7 * row + c];
        }
    }
}

__global__ void coarseDiagonal(const CoarseRun* runs, int nruns, const double* diagonal,
                               int ncoarse, double* matrix) {
    const int ri = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nruns) return;
    const CoarseRun run = runs[ri];
    const double* h = diagonal + size_t(ri) * 28;
    for (int row = 0; row < 7; ++row)
        for (int col = 0; col <= row; ++col) {
            const int r = run.cluster * 7 + row, c = run.cluster * 7 + col;
            atomicAdd(matrix + size_t(r) + size_t(c) * ncoarse,
                      h[row * (row + 1) / 2 + col]);
        }
}

__global__ void coarseSolveRuns(const CoarseRun* runs, int nruns, const double* point_factors,
                                const double* point_jacobian, double* solved_jacobian) {
    const int ri = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nruns) return;
    const CoarseRun run = runs[ri];
    const double* l = point_factors + size_t(run.point) * kPointGram;
    const double* g = point_jacobian + size_t(ri) * 21;
    double* solved = solved_jacobian + size_t(ri) * 21;
    for (int col = 0; col < 7; ++col) {
        double x[3]{g[col], g[7 + col], g[14 + col]};
        solvePointBlock(l, x);
        for (int row = 0; row < 3; ++row) solved[row * 7 + col] = x[row];
    }
}

__global__ void coarseEliminate(const int* pairs, int npairs, const CoarseRun* runs,
                                const double* point_jacobian, const double* solved_jacobian,
                                int ncoarse, double* matrix) {
    const int pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= npairs) return;
    const int u = pairs[2 * pi], v = pairs[2 * pi + 1];
    const CoarseRun a = runs[u], b = runs[v];
    const double* gu = point_jacobian + size_t(u) * 21;
    const double* gv = point_jacobian + size_t(v) * 21;
    bool zero_u = true, zero_v = true;
    for (int k = 0; k < 21; ++k) {
        zero_u = zero_u && gu[k] == 0;
        zero_v = zero_v && gv[k] == 0;
    }
    if (zero_u || zero_v) return;
    const double* solved = solved_jacobian + size_t(v) * 21;
    for (int row = 0; row < 7; ++row)
        for (int col = 0; col < 7; ++col) {
            const int r = a.cluster * 7 + row, c = b.cluster * 7 + col;
            if (r < c) continue;
            double value = 0;
            for (int k = 0; k < 3; ++k) value += gu[k * 7 + row] * solved[k * 7 + col];
            atomicAdd(matrix + size_t(r) + size_t(c) * ncoarse, -value);
        }
}

__global__ void regularizeCoarse(int n, double* matrix) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) matrix[size_t(i) * n + i] += fmax(fabs(matrix[size_t(i) * n + i]), 1.0) * 1e-6;
}

template<class Real>
__global__ void coarseRestrict(const double* basis, const CameraSlot* camera, int nposes,
                               int cluster_size, int nclusters, const Real* residual, double* coarse) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const int cluster = q / 7, col = q % 7;
    if (cluster >= nclusters) return;
    double sum = 0;
    const int end = min(nposes, (cluster + 1) * cluster_size);
    for (int i = cluster * cluster_size; i < end; ++i) {
        const CameraSlot s = camera[i];
        if (s.pose_width != 6) continue;
        const double* p = basis + size_t(i) * 42;
        for (int row = 0; row < 6; ++row) sum += p[7 * row + col] * residual[s.pose + row];
    }
    coarse[q] = sum;
}

template<class Real>
__global__ void coarseProlong(const double* basis, const CameraSlot* camera, int nposes,
                              int cluster_size, const double* coarse, Real* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nposes) return;
    const CameraSlot s = camera[i];
    if (s.pose_width != 6) return;
    const int offset = s.pose;
    const double* p = basis + size_t(i) * 42;
    const double* y = coarse + size_t(i / cluster_size) * 7;
    for (int row = 0; row < 6; ++row) {
        double sum = 0;
        for (int col = 0; col < 7; ++col) sum += p[7 * row + col] * y[col];
        output[offset + row] += Real(sum);
    }
}

template<class Real>
struct PackedPointJacobian {
    const int* points;
    const int* group_start;
    const uint8_t* degree;
    const int* observations;
    Real* values;
    int count;

    __device__ Real x(int slot, int col) const { return values[size_t(col) * count + slot]; }
    __device__ Real y(int slot, int col) const { return values[size_t(3 + col) * count + slot]; }
};

template<class Real>
__global__ void packPointJacobian(DeviceJacobian<Real> jac, PackedPointJacobian<Real> packed) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= packed.count) return;
    const int obs = packed.observations[slot];
    if (obs < 0) return;
#pragma unroll
    for (int col = 0; col < 3; ++col) {
        packed.values[size_t(col) * packed.count + slot] = jac.pointX(obs, col);
        packed.values[size_t(3 + col) * packed.count + slot] = jac.pointY(obs, col);
    }
}

// Each thread owns a point's observations, so the forward transform can alias its input.
template<bool BackSubstitute, bool Packed, class Real>
__global__ void eliminatePoints(int npoints, const int* ranges, const int* edges,
                                DeviceJacobian<Real> jac, PackedPointJacobian<Real> packed,
                                const double* point_factors,
                                const Pixel<Real>* input, const Pixel<Real>* residual,
                                Pixel<Real>* output, Real* point_step) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= npoints) return;
    int point = row, begin, end;
    constexpr int stride = Packed ? kPointPackWidth : 1;
    if constexpr (Packed) {
        point = packed.points[row];
        begin = packed.group_start[row / kPointPackWidth] + row % kPointPackWidth;
        end = begin + stride * packed.degree[row];
        edges = packed.observations;
    } else {
        begin = ranges[point];
        end = ranges[point + 1];
    }
    double v[3]{};
    for (int i = begin; i < end; i += stride) {
        const int obs = edges[i];
        Pixel<Real> u = input[obs];
        if constexpr (BackSubstitute) {
            u.x += residual[obs].x;
            u.y += residual[obs].y;
        }
        for (int c = 0; c < 3; ++c) {
            const Real jx = Packed ? packed.x(i, c) : jac.pointX(obs, c);
            const Real jy = Packed ? packed.y(i, c) : jac.pointY(obs, c);
            v[c] += double(jx) * u.x + double(jy) * u.y;
        }
    }
    solvePointBlock(point_factors + size_t(point) * kPointGram, v);
    if constexpr (BackSubstitute) {
        for (int c = 0; c < 3; ++c) point_step[3 * point + c] = -v[c];
    } else {
        for (int i = begin; i < end; i += stride) {
            const int obs = edges[i];
            Pixel<Real> u = input[obs];
            for (int c = 0; c < 3; ++c) {
                const Real jx = Packed ? packed.x(i, c) : jac.pointX(obs, c);
                const Real jy = Packed ? packed.y(i, c) : jac.pointY(obs, c);
                u.x -= jx * v[c];
                u.y -= jy * v[c];
            }
            output[obs] = u;
        }
    }
}

template<class Real>
struct Cg {
    Real rho, next_rho, residual2, denominator, target, alpha, beta;
    int done, iterations, invalid_gradient, small_gradient;
};

template<class Real>
__global__ void cgInit(Cg<Real>* state, double tolerance) {
    state->iterations = 0;
    state->target = state->residual2 * tolerance * tolerance;
    state->invalid_gradient = !isfinite(state->residual2);
    state->small_gradient = state->residual2 <= Real(1e-24);
    state->done = state->invalid_gradient || state->small_gradient ||
        !isfinite(state->rho) || state->rho <= 0;
}

template<class Real>
__global__ void cgAlpha(Cg<Real>* state) {
    if (state->done) return;
    if (!(state->denominator > 0) || !isfinite(state->denominator)) {
        state->done = 1;
    } else {
        state->alpha = state->rho / state->denominator;
        if (!isfinite(state->alpha)) state->done = 1;
        else ++state->iterations;
    }
}

template<class Real>
__global__ void cgBeta(Cg<Real>* state) {
    if (state->done) return;
    if (!(state->residual2 > state->target) || !(state->next_rho > 0) ||
        !isfinite(state->residual2) || !isfinite(state->next_rho)) {
        state->done = 1;
    } else {
        state->beta = state->next_rho / state->rho;
        state->rho = state->next_rho;
        if (!isfinite(state->beta)) state->done = 1;
    }
}

template<class Real>
__global__ void addDiagonal(int n, const Real* damping, const Real* x, Real* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += damping[i] * x[i];
}

template<class Real>
__global__ void cgUpdate(int n, const Cg<Real>* state, const Real* p, const Real* ap,
                         Real* delta, Real* r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || state->done) return;
    delta[i] += state->alpha * p[i];
    r[i] -= state->alpha * ap[i];
}

template<class Real>
__global__ void cgDirection(int n, const Cg<Real>* state, const Real* z, Real* p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !state->done) p[i] = z[i] + state->beta * p[i];
}

template<class Real>
__global__ void activateBounds(Inputs state, const CalibrationBounds* bounds, Real* rhs,
                               uint8_t* active) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= state.layout.groups) return;
    const GroupSlot& g = state.layout.group[i];
    for (int j = 0; j < g.width; ++j) {
        const int k = g.index[j], col = g.offset + j;
        const double x = state.calibrations[i].values[k];
        const double lower = bounds[i].lower[k], upper = bounds[i].upper[k];
        const bool blocked = lower == upper || (x <= lower && rhs[col] < 0) ||
                             (x >= upper && rhs[col] > 0);
        active[col] = blocked;
        if (blocked) rhs[col] = 0;
    }
}

template<class Real>
__global__ void zeroActiveBounds(const GroupSlot* groups, int count, const uint8_t* active,
                                 Real* vector) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const GroupSlot& g = groups[i];
    for (int j = 0; j < g.width; ++j)
        if (active[g.offset + j]) vector[g.offset + j] = 0;
}

__device__ double boundedValue(double x, const CalibrationBounds& bounds, int k) {
    return isfinite(x) ? fmin(bounds.upper[k], fmax(bounds.lower[k], x)) : x;
}

template<class Real>
__global__ void projectCalibrationStep(Inputs state, const CalibrationBounds* bounds, Real* delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= state.layout.groups) return;
    const GroupSlot& g = state.layout.group[i];
    for (int j = 0; j < g.width; ++j) {
        const int k = g.index[j], col = g.offset + j;
        const double x = state.calibrations[i].values[k];
        const double trial = x + delta[col];
        const double clipped = boundedValue(trial, bounds[i], k);
        if (clipped != trial) delta[col] = Real(clipped - x);
    }
}

template<class Real>
__global__ void trialParameters(Inputs accepted, Inputs trial, int npoints, const Real* delta,
                                const CalibrationBounds* bounds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Layout& l = accepted.layout;
    if (i < l.poses) {
        Pose pose = accepted.poses[i];
        const int offset = l.camera[i].pose;
        if (offset >= 0) {
            double step[6];
            for (int j = 0; j < 3; ++j) step[j] = delta[offset + j];
            if (i == l.gauge_pose) {
                const double* anchor = accepted.poses[l.gauge_anchor].center;
                double e[2][3];
                gaugeTangent(anchor, pose.center, e);
                for (int j = 0; j < 3; ++j)
                    step[3 + j] = delta[offset + 3] * e[0][j] + delta[offset + 4] * e[1][j];
                pose = updatePose(pose, step);
                double v[3];
                for (int j = 0; j < 3; ++j) v[j] = pose.center[j] - anchor[j];
                const double scale = l.gauge_distance * rnorm3d(v[0], v[1], v[2]);
                for (int j = 0; j < 3; ++j) pose.center[j] = anchor[j] + scale * v[j];
            } else {
                for (int j = 3; j < 6; ++j) step[j] = delta[offset + j];
                pose = updatePose(pose, step);
            }
        }
        trial.poses[i] = pose;
    }
    if (i < l.groups) {
        Calibration c = accepted.calibrations[i];
        const GroupSlot& g = l.group[i];
        for (int j = 0; j < g.width; ++j) {
            const int k = g.index[j];
            double x = c.values[k] + delta[g.offset + j];
            if (bounds) x = boundedValue(x, bounds[i], k);
            c.values[k] = x;
        }
        trial.calibrations[i] = c;
    }
    if (i < npoints) {
        Point p = accepted.points[i];
        const int offset = l.point[i];
        if (offset >= 0) for (int j = 0; j < 3; ++j) p.xyz[j] += delta[offset + j];
        trial.points[i] = p;
    }
}

struct State {
    Buffer<Pose> poses;
    Buffer<Calibration> calibrations;
    Buffer<Point> points;

    State(const Queue& queue, const Problem& p)
        : poses(queue, p.poses.size()), calibrations(queue, p.calibrations.size()),
          points(queue, p.points.size()) {}
    void upload(const Problem& p) {
        poses.upload(p.poses);
        calibrations.upload(p.calibrations);
        points.upload(p.points);
    }
    void swap(State& other) {
        poses.swap(other.poses);
        calibrations.swap(other.calibrations);
        points.swap(other.points);
    }
    Inputs view(const Observation* obs, Layout b, int n) {
        return {ptr(poses), ptr(calibrations), ptr(points), obs, b, n};
    }
};

void validate(const Problem& p, const Options& o) {
    const auto n = 6ull * p.poses.size() + 9ull * p.calibrations.size() + 3ull * p.points.size();
    if (n > INT_MAX || 6ull * p.poses.size() + 9ull * p.calibrations.size() > kMaxCameraColumns ||
        p.observations.size() > (INT_MAX - kTileSize) / 3 || p.observations.empty())
        throw std::invalid_argument("empty problem or too many BA observations or parameters");
    if (o.max_steps < 1 || o.max_cg_iterations < 1 || !(o.initial_damping >= 1e-12) ||
        !std::isfinite(o.initial_damping) || !(o.cg_tolerance > 0 && o.cg_tolerance < 1) ||
        !(o.relative_cost_tolerance >= 0 && o.relative_cost_tolerance < 1) || !std::isfinite(o.huber_pixels))
        throw std::invalid_argument("invalid BA solver options");
    if ((o.execution_mode != ExecutionMode::DefaultStream && o.execution_mode != ExecutionMode::AsyncStream) ||
        (o.allocation_mode != AllocationMode::Synchronous && o.allocation_mode != AllocationMode::CudaAsyncPool))
        throw std::invalid_argument("invalid CUDA execution options");
    if ((o.cg_control != CgControl::HostBatches && o.cg_control != CgControl::DeviceGraph) ||
        (o.cg_control == CgControl::DeviceGraph && o.execution_mode != ExecutionMode::AsyncStream))
        throw std::invalid_argument("CUDA Graph PCG requires a nonblocking CUDA stream");
#if CUDART_VERSION < 12040
    if (o.cg_control == CgControl::DeviceGraph)
        throw std::invalid_argument("CUDA Graph PCG requires CUDA Toolkit 12.4 or later");
#endif
    if (o.coarse_correction != CoarseCorrection::Disabled &&
        ((o.coarse_correction != CoarseCorrection::SpirulaSim3 &&
          o.coarse_correction != CoarseCorrection::SpirulaSim3Always) ||
         o.linear_solver != LinearSolver::SchurPCG))
        throw std::invalid_argument("Spirula coarse correction requires Schur PCG");
    for (const auto& camera : p.poses)
        if (camera.calibration >= p.calibrations.size()) throw std::invalid_argument("invalid calibration index");
    for (const auto& obs : p.observations)
        if (obs.pose >= p.poses.size() || obs.point >= p.points.size() ||
            !std::isfinite(obs.u) || !std::isfinite(obs.v) || !(obs.scale > 0) || !std::isfinite(obs.scale))
            throw std::invalid_argument("invalid BA observation");
    if (!p.calibration_bounds.empty() && p.calibration_bounds.size() != p.calibrations.size())
        throw std::invalid_argument("expected one bounds box per calibration");
    for (size_t i = 0; i < p.calibration_bounds.size(); ++i) {
        const auto& c = p.calibrations[i];
        const auto& bounds = p.calibration_bounds[i];
        for (unsigned k = 0; k < IntrinsicCount; ++k) {
            if ((c.fixed >> k) & 1) continue;
            if (!std::isfinite(c.values[k]) ||
                !(c.values[k] >= bounds.lower[k] && c.values[k] <= bounds.upper[k]))
                throw std::invalid_argument("initial free calibration parameter is outside its bounds");
        }
    }
    auto validWeight = [](double w) { return std::isfinite(w) && w >= 0; };
    for (const auto& prior : p.focal_priors)
        if (prior.calibration >= p.calibrations.size() || !std::isfinite(prior.target) ||
            !validWeight(prior.weight))
            throw std::invalid_argument("invalid focal prior");
    for (const auto& prior : p.center_distance_priors)
        if (prior.first_pose >= p.poses.size() || prior.second_pose >= p.poses.size() ||
            prior.first_pose == prior.second_pose || !(prior.target > 0) ||
            !std::isfinite(prior.target) || !validWeight(prior.weight))
            throw std::invalid_argument("invalid center distance prior");
    for (const auto& prior : p.pose_regularization)
        if (prior.pose >= p.poses.size() || !validWeight(prior.weight))
            throw std::invalid_argument("invalid pose regularization");
    for (const auto& prior : p.calibration_regularization)
        if (prior.calibration >= p.calibrations.size() || !validWeight(prior.weight))
            throw std::invalid_argument("invalid calibration regularization");
    const uint64_t max_prior_rows = p.focal_priors.size() + p.center_distance_priors.size() +
        7ull * p.pose_regularization.size() + IntrinsicCount * uint64_t(p.calibration_regularization.size());
    if (max_prior_rows + p.observations.size() > INT_MAX - kThreads)
        throw std::invalid_argument("too many BA residuals");
    const ScaleGauge& g = p.scale_gauge;
    if (g.pose != -1 || g.anchor != -1) {
        const int64_t nposes = int64_t(p.poses.size());
        if (g.pose < 0 || g.anchor < 0 || g.pose >= nposes || g.anchor >= nposes || g.pose == g.anchor ||
            !p.poses[g.anchor].fixed || p.poses[g.pose].fixed)
            throw std::invalid_argument("scale gauge needs a fixed anchor pose and a different free pose");
        double d2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double d = p.poses[g.pose].center[k] - p.poses[g.anchor].center[k];
            d2 += d * d;
        }
        if (!(d2 > 0) || !std::isfinite(d2))
            throw std::invalid_argument("scale gauge poses must have distinct finite centers");
    }
}

double fixedCameraPriorCost(const Problem& problem) {
    double cost = 0;
    for (const auto& prior : problem.focal_priors) {
        if (prior.weight == 0) continue;
        const double d = problem.calibrations[prior.calibration].values[Fx] - prior.target;
        cost += 0.5 * prior.weight * d * d;
    }
    for (const auto& prior : problem.center_distance_priors) {
        if (prior.weight == 0) continue;
        const auto& a = problem.poses[prior.first_pose].center;
        const auto& b = problem.poses[prior.second_pose].center;
        const double distance = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
        const double d = (distance - prior.target) / prior.target;
        cost += 0.5 * prior.weight * d * d;
    }
    return cost;
}

double gaugeDistance(const Problem& p) {
    const ScaleGauge& g = p.scale_gauge;
    if (g.pose < 0) return 0;
    double d2 = 0;
    for (int k = 0; k < 3; ++k) {
        const double d = p.poses[g.pose].center[k] - p.poses[g.anchor].center[k];
        d2 += d * d;
    }
    return std::sqrt(d2);
}

template<class Real>
void clear(Buffer<Real>& b, cudaStream_t stream) {
    if (b.size()) check(cudaMemsetAsync(ptr(b), 0, sizeof(Real) * b.size(), stream));
}

template<class Real>
cublasStatus_t blasDot(cublasHandle_t h, int n, const Real* a, const Real* b, Real* out) {
    if constexpr (std::is_same_v<Real, float>) return cublasSdot(h, n, a, 1, b, 1, out);
    else return cublasDdot(h, n, a, 1, b, 1, out);
}

template<class Real>
cublasStatus_t blasCopy(cublasHandle_t h, int n, const Real* from, Real* to) {
    if constexpr (std::is_same_v<Real, float>) return cublasScopy(h, n, from, 1, to, 1);
    else return cublasDcopy(h, n, from, 1, to, 1);
}

template<class Real>
struct Progress {
    double cost;
    Real step_norm2;
    int invalid_gradient, small_gradient, iterations, done;
};

template<class Real>
__global__ void initializeRhs(int n, const Real* source, Real* r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = -source[i];
}

template<class Real>
__global__ void reportCg(const Cg<Real>* cg, Progress<Real>* result) {
    result->iterations = cg->iterations;
    result->done = cg->done;
    result->invalid_gradient = cg->invalid_gradient;
    result->small_gradient = cg->small_gradient;
}

#if CUDART_VERSION >= 12040
template<class Real>
__global__ void cgContinue(cudaGraphConditionalHandle condition, const Cg<Real>* cg, int limit) {
    cudaGraphSetConditional(condition, !cg->done && cg->iterations < limit);
}

struct CgGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;

    ~CgGraph() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }

    template<class Real, class Iteration>
    void build(cudaStream_t stream, Cg<Real>* cg, int limit, Iteration iteration) {
        check(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle condition;
        check(cudaGraphConditionalHandleCreate(&condition, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams node_params{};
        node_params.type = cudaGraphNodeTypeConditional;
        node_params.conditional.handle = condition;
        node_params.conditional.type = cudaGraphCondTypeWhile;
        node_params.conditional.size = 1;
        cudaGraphNode_t loop;
        check(cudaGraphAddNode(&loop, graph, nullptr, 0, &node_params));
        const auto body = node_params.conditional.phGraph_out[0];
        check(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        try {
            iteration();
            cgContinue<<<1, 1, 0, stream>>>(condition, cg, limit);
        } catch (...) {
            cudaGraph_t ignored;
            cudaStreamEndCapture(stream, &ignored);
            throw;
        }
        cudaGraph_t captured;
        check(cudaStreamEndCapture(stream, &captured));
        check(cudaGraphInstantiate(&executable, graph, 0));
    }
};
#endif

void refinePoints(Problem& problem, const Options& opt, Summary& summary) {
    summary.point_refinement = true;
    const int nobs = int(problem.observations.size()), npoints = int(problem.points.size());
    std::vector<int> begin(npoints + 1), all(nobs);
    for (const auto& o : problem.observations) ++begin[o.point + 1];
    for (int i = 0; i < npoints; ++i) begin[i + 1] += begin[i];
    auto cursor = begin;
    for (int i = 0; i < nobs; ++i) all[cursor[problem.observations[i].point]++] = i;
    std::vector<int> ids, ranges{0}, edges;
    edges.reserve(nobs);
    for (int i = 0; i < npoints; ++i) {
        if (problem.points[i].fixed || begin[i] == begin[i + 1]) continue;
        ids.push_back(i);
        edges.insert(edges.end(), all.begin() + begin[i], all.begin() + begin[i + 1]);
        ranges.push_back(int(edges.size()));
    }

    Queue queue(opt);
    const auto stream = queue.stream;
    State s(queue, problem);
    Buffer<Observation> obs(queue, nobs);
    Buffer<int> point_ids(queue, ids.size()), point_ranges(queue, ranges.size()),
        point_edges(queue, edges.size()), steps(queue, 2);
    Buffer<double> cost(queue, nobs), total(queue, 1);
    s.upload(problem);
    obs.upload(problem.observations);
    point_ids.upload(ids);
    point_ranges.upload(ranges);
    point_edges.upload(edges);
    clear(steps, stream);
    summary.host_to_device_bytes = bufferBytes(s.poses, s.calibrations, s.points, obs, point_ids,
                                               point_ranges, point_edges);
    summary.device_buffer_bytes = summary.host_to_device_bytes + bufferBytes(steps, cost, total);
    Blas blas;
    blas.bind(stream);
    auto read = [&](void* dest, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(dest, src, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        summary.device_to_host_bytes += bytes;
        ++summary.host_checkpoints;
    };
    const Inputs input = s.view(ptr(obs), Layout{}, nobs);
    const double prior_cost = fixedCameraPriorCost(problem);
    auto totalCost = [&] {
        evaluate<double><<<grid(nobs), kThreads, 0, stream>>>(
            input, opt.huber_pixels, opt.algebraic_projection, {}, nullptr, ptr(cost));
        check(cublasDasum(blas.handle, nobs, ptr(cost), 1, ptr(total)));
        double value = 0;
        read(&value, ptr(total), sizeof(value));
        return value + prior_cost;
    };
    summary.initial_cost = totalCost();
    if (!std::isfinite(summary.initial_cost)) throw std::runtime_error("invalid initial reprojection");
    if (!ids.empty())
        refinePointTracks<<<grid(int(ids.size())), kThreads, 0, stream>>>(
            input, ptr(point_ids), ptr(point_ranges), ptr(point_edges), int(ids.size()),
            opt.huber_pixels, opt.algebraic_projection, opt.max_steps, opt.initial_damping,
            opt.relative_cost_tolerance, ptr(steps));
    summary.final_cost = totalCost();
    int counts[2]{};
    read(counts, ptr(steps), sizeof(counts));
    summary.accepted_steps = counts[0];
    summary.attempted_steps = counts[1];
    std::vector<Point> points(npoints);
    s.points.download(points);
    summary.device_to_host_bytes += bufferBytes(s.points);
    check(cudaStreamSynchronize(stream));
    queue.work_finished = true;
    problem.points.swap(points);
}

template<class Key>
void countingSort(const std::vector<Observation>& in, std::vector<Observation>& out, size_t buckets, Key key) {
    std::vector<size_t> start(buckets + 1);
    for (const Observation& o : in) ++start[key(o) + 1];
    for (size_t i = 1; i < start.size(); ++i) start[i] += start[i - 1];
    for (const Observation& o : in) out[start[key(o)]++] = o;
}

template<class Real>
void solve(Problem& problem, const Options& opt, const HostLayout& host_layout, Summary& summary) {
    {
        // Observations touching a free pose or intrinsic come first so camera Jacobians
        // cover only them. Within that, grouping by calibration and pose makes each camera
        // tile a contiguous span. The original order is restored before returning.
        struct RestoreObservations {
            Problem& problem;
            std::vector<Observation> original;
            // Two stable counting sorts, by point and then by pose rank, keep this O(n).
            RestoreObservations(Problem& p, const HostLayout& layout) : problem(p), original(p.observations) {
                const auto& poses = problem.poses;
                std::vector<uint32_t> order(poses.size()), rank(poses.size());
                for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
                auto inactive = [&](uint32_t i) {
                    return layout.pose[i] < 0 && layout.group[poses[i].calibration].width == 0;
                };
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    const bool ia = inactive(a), ib = inactive(b);
                    if (ia != ib) return ib;
                    if (poses[a].calibration != poses[b].calibration)
                        return poses[a].calibration < poses[b].calibration;
                    return a < b;
                });
                for (uint32_t r = 0; r < order.size(); ++r) rank[order[r]] = r;
                std::vector<Observation> by_point(original.size());
                countingSort(original, by_point, problem.points.size(), [](const Observation& o) { return o.point; });
                countingSort(by_point, problem.observations, poses.size(),
                             [&](const Observation& o) { return rank[o.pose]; });
            }
            ~RestoreObservations() { problem.observations.swap(original); }
        } restore_observations(problem, host_layout);

        const int nposes = int(problem.poses.size()), ngroups = int(problem.calibrations.size());
        const int all_points = int(problem.points.size()), nobs = int(problem.observations.size());
        const int npts = host_layout.free_points;
        const int n = host_layout.columns;
        const bool schur = opt.linear_solver == LinearSolver::SchurPCG;
        const int nsolve = schur ? host_layout.camera_columns : n;
        const int ncam = int(std::count_if(problem.observations.begin(), problem.observations.end(),
            [&](const Observation& o) { return host_layout.activeCamera(problem, o); }));
        int coarse_cluster_size = 0, coarse_clusters = 0, coarse_dim = 0;
        if (opt.coarse_correction != CoarseCorrection::Disabled) {
            coarse_cluster_size = 2;
            while (7 * ((nposes + coarse_cluster_size - 1) / coarse_cluster_size) > 256)
                coarse_cluster_size *= 2;
            coarse_clusters = (nposes + coarse_cluster_size - 1) / coarse_cluster_size;
            if (coarse_clusters < 4)
                throw std::invalid_argument("problem is too small for Spirula coarse correction");
            coarse_dim = 7 * coarse_clusters;
        }
        Problem solved;
        std::optional<Adjacency> host_adjacency;
        Pinned<Progress<Real>> host_progress;
        Queue queue(opt);
        const auto stream = queue.stream;
        State a(queue, problem);
        Buffer<Observation> obs(queue, nobs);
        std::vector<ObservationColumns> camera_columns(ncam);
        std::vector<int> point_columns(schur ? 0 : nobs);
        for (int i = 0; i < ncam; ++i) {
            const CameraSlot& s = host_layout.camera[problem.observations[i].pose];
            camera_columns[i] = {s.pose, s.group_width ? s.group << kWidthBits | s.group_width : 0};
        }
        for (size_t i = 0; i < point_columns.size(); ++i)
            point_columns[i] = host_layout.point[problem.observations[i].point];
        Buffer<CameraSlot> camera_slots(queue, nposes);
        Buffer<int> point_slots(queue, all_points);
        Buffer<GroupSlot> group_slots(queue, ngroups);
        Buffer<ObservationColumns> observation_camera(queue, camera_columns.size());
        Buffer<int> observation_point(queue, point_columns.size());
        Buffer<CalibrationBounds> bounds(queue, problem.calibration_bounds.size());
        Buffer<uint8_t> active_bounds(queue, bounds.size() ? host_layout.camera_columns : 0);
        a.upload(problem);
        obs.upload(problem.observations);
        camera_slots.upload(host_layout.camera);
        point_slots.upload(host_layout.point);
        group_slots.upload(host_layout.group);
        observation_camera.upload(camera_columns);
        observation_point.upload(point_columns);
        bounds.upload(problem.calibration_bounds);
        summary.host_to_device_bytes = bufferBytes(a.poses, a.calibrations, a.points, obs, camera_slots,
            point_slots, group_slots, observation_camera, observation_point, bounds);
        const int gauge = problem.scale_gauge.pose;
        const Layout layout{ptr(camera_slots), ptr(group_slots), ptr(point_slots), ptr(observation_camera),
                            ptr(observation_point), nposes, ngroups, ncam, gauge, problem.scale_gauge.anchor,
                            gauge >= 0 ? host_layout.pose[gauge] : -1, gaugeDistance(problem)};
        Adjacency& adjacency = host_adjacency.emplace(problem, host_layout);
        const int nb = int(adjacency.blocks.size()), nt = int(adjacency.tiles.size());
        const int cg_blocks = schur ? adjacency.camera_blocks : nb;
        const int cg_tiles = schur ? adjacency.camera_tiles : nt;
        const int update = std::max({nposes, ngroups, all_points});
        State b(queue, problem);
        Buffer<Block> blocks(queue, nb);
        Buffer<Tile> tiles(queue, nt);
        Buffer<int> edges(queue, adjacency.observations.size());
        Buffer<int> point_ranges(queue, schur ? adjacency.point_ranges.size() : 0);
        blocks.upload(adjacency.blocks);
        tiles.upload(adjacency.tiles);
        edges.upload(adjacency.observations);
        if (schur) point_ranges.upload(adjacency.point_ranges);
        summary.host_to_device_bytes += bufferBytes(blocks, tiles, edges, point_ranges);
        Buffer<CoarseRun> coarse_runs(queue);
        Buffer<int> coarse_edges(queue), coarse_pairs(queue);
        Buffer<Real> camera_x(queue, size_t(ncam) * kCameraColumns);
        Buffer<Real> camera_y(queue, size_t(ncam) * kCameraColumns);
        Buffer<Real> point_x(queue, npts ? size_t(nobs) * 3 : 0);
        Buffer<Real> point_y(queue, npts ? size_t(nobs) * 3 : 0);
        Buffer<Real> tile_partial(queue, size_t(cg_tiles) * kPartialStride);
        Buffer<double> gram_partial(queue, size_t(nt) * kGramStride);
        const DeviceJacobian<Real> jac{ptr(camera_x), ptr(camera_y), ptr(point_x), ptr(point_y), ncam, nobs};
        Buffer<Pixel<Real>> resid(queue, nobs), jv(queue, nobs);
        const auto prior_rows = cameraPriors(problem, host_layout, adjacency);
        const int npriors = int(prior_rows.size());
        Buffer<PriorRow> priors(queue, npriors);
        Buffer<PriorJacobian<Real>> prior_jac(queue, npriors);
        priors.upload(prior_rows);
        summary.host_to_device_bytes += bufferBytes(priors);
        Buffer<double> cost(queue, nobs + npriors), gram(queue, adjacency.gram_size), lower(queue, gram.size());
        Buffer<Real> damp(queue, n);
        Buffer<Real> gradient(queue, schur ? 0 : n), x(queue, n), r(queue, nsolve);
        Buffer<Real> z(queue, nsolve), p(queue, nsolve), ap(queue, nsolve);
        Buffer<Cg<Real>> cg(queue, 1);
        Buffer<Progress<Real>> progress(queue, 1);
        Buffer<double> coarse_basis(queue), coarse_g(queue), coarse_wg(queue), coarse_h(queue),
            coarse_matrix(queue), coarse_rhs(queue), coarse_work(queue);
        Buffer<int> coarse_info(queue);
        DenseSolver dense_solver;
        Buffer<char> graph_workspace(queue);
#if CUDART_VERSION >= 12040
        CgGraph cg_graph;
        if (opt.cg_control == CgControl::DeviceGraph) graph_workspace.allocate(4 * 1024 * 1024);
#endif
        std::optional<PointPack> point_pack;
        if (schur && npts >= 65536 && nobs >= 512 * 1024)
            point_pack.emplace(adjacency);
        size_t free_bytes = 0, total_bytes = 0;
        if (point_pack && !point_pack->observations.empty()) {
            const size_t bytes = point_pack->observations.size() * (sizeof(int) + 6 * sizeof(Real)) +
                point_pack->points.size() * (sizeof(int) + sizeof(uint8_t)) +
                point_pack->group_start.size() * sizeof(int);
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || bytes > free_bytes / 2)
                point_pack.reset();
        }
        const bool use_point_pack = point_pack && !point_pack->observations.empty();
        Buffer<int> packed_points(queue, use_point_pack ? point_pack->points.size() : 0);
        Buffer<int> packed_starts(queue, use_point_pack ? point_pack->group_start.size() : 0);
        Buffer<int> packed_observations(queue, use_point_pack ? point_pack->observations.size() : 0);
        Buffer<uint8_t> packed_degrees(queue, use_point_pack ? point_pack->degrees.size() : 0);
        Buffer<Real> packed_jacobian(queue, 6 * packed_observations.size());
        if (use_point_pack) {
            packed_points.upload(point_pack->points);
            packed_starts.upload(point_pack->group_start);
            packed_observations.upload(point_pack->observations);
            packed_degrees.upload(point_pack->degrees);
            summary.host_to_device_bytes += bufferBytes(packed_points, packed_starts,
                                                        packed_observations, packed_degrees);
        }
        const PackedPointJacobian<Real> packed{ptr(packed_points), ptr(packed_starts),
            ptr(packed_degrees), ptr(packed_observations), ptr(packed_jacobian),
            int(packed_observations.size())};
        int coarse_lwork = 0;
        auto updateBufferSummary = [&] {
            summary.device_buffer_bytes = bufferBytes(a.poses, a.calibrations, a.points,
            b.poses, b.calibrations, b.points, obs, camera_slots, point_slots, group_slots,
            observation_camera, observation_point, bounds, active_bounds, priors, prior_jac,
            blocks, tiles, edges, point_ranges, packed_points, packed_starts, packed_degrees,
            packed_observations, packed_jacobian,
            camera_x, camera_y, point_x, point_y, tile_partial, gram_partial,
            resid, jv, cost, gram, lower, damp, gradient, x, r, z, p, ap, cg, coarse_runs,
            coarse_edges, coarse_pairs, coarse_basis, coarse_g, coarse_wg, coarse_h, coarse_matrix,
            coarse_rhs, coarse_info, coarse_work, progress, graph_workspace);
        };
        bool coarse_initialized = false;
        updateBufferSummary();
        Blas blas;
        blas.bind(stream);
        if (graph_workspace.size())
            check(cublasSetWorkspace(blas.handle, ptr(graph_workspace), graph_workspace.size()));
        auto wait = [&] {
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            ++summary.host_checkpoints;
        };
        auto read = [&](auto* dest, const auto* src, size_t bytes) {
            check(cudaMemcpyAsync(dest, src, bytes, cudaMemcpyDeviceToHost, stream));
            summary.device_to_host_bytes += bytes;
            wait();
        };
        auto* result = ptr(progress);
        auto* host = host_progress.data;
        auto accumulateCost = [&] {
            check(cublasDasum(blas.handle, nobs + npriors, ptr(cost), 1, &result->cost));
        };
        auto dot = [&](Buffer<Real>& x1, Buffer<Real>& x2, Real* out) {
            check(blasDot(blas.handle, nsolve, ptr(x1), ptr(x2), out));
        };
        auto adjoint = [&](Buffer<Pixel<Real>>& v, Buffer<Real>& y) {
            if (cg_tiles)
                transposeTile<<<cg_tiles, IntrinsicCount * 32, 0, stream>>>(ptr(tiles), ptr(blocks), ptr(edges),
                                                                            jac, ptr(v), ptr(tile_partial));
            reduceTiles<<<cg_blocks, kThreads, 0, stream>>>(ptr(blocks), ptr(tile_partial), ptr(y));
        };
        auto view = [&](State& state) { return state.view(ptr(obs), layout, nobs); };
        auto evaluateState = [&](State& state, bool linearize) {
            evaluate<Real><<<grid(nobs), kThreads, 0, stream>>>(
                view(state), opt.huber_pixels, opt.algebraic_projection,
                linearize ? jac : DeviceJacobian<Real>{}, linearize ? ptr(resid) : nullptr, ptr(cost));
            if (npriors)
                evaluatePriors<Real><<<grid(npriors), kThreads, 0, stream>>>(
                    view(state), ptr(priors), npriors, ptr(cost) + nobs, linearize ? ptr(prior_jac) : nullptr);
        };
        auto addPriors = [&](const Real* direction, Buffer<Real>& out) {
            if (npriors)
                addPriorNormal<<<grid(npriors), kThreads, 0, stream>>>(
                    ptr(priors), ptr(prior_jac), npriors, direction, ptr(out));
        };
        auto applyBoundMask = [&](Buffer<Real>& vector) {
            if (bounds.size())
                zeroActiveBounds<<<grid(ngroups), kThreads, 0, stream>>>(
                    ptr(group_slots), ngroups, ptr(active_bounds), ptr(vector));
        };
        // The linear operator only uses each pose's immutable calibration index.
        const Inputs linear_input = view(a);
        auto eliminate = [&](auto back_substitute, const Pixel<Real>* input,
                             const Pixel<Real>* residual, Pixel<Real>* output, Real* step) {
            constexpr bool back = decltype(back_substitute)::value;
            const double* factors = ptr(lower) + adjacency.point_gram_offset;
            if (use_point_pack)
                eliminatePoints<back, true><<<grid(npts), kThreads, 0, stream>>>(
                    npts, ptr(point_ranges), ptr(edges), jac, packed, factors,
                    input, residual, output, step);
            else
                eliminatePoints<back, false><<<grid(npts), kThreads, 0, stream>>>(
                    npts, ptr(point_ranges), ptr(edges), jac, packed, factors,
                    input, residual, output, step);
        };
        // Observations of fixed points pass through elimination unchanged.
        auto projectPoints = [&](Buffer<Pixel<Real>>& y) {
            if (&y != &jv && npts < all_points)
                check(cudaMemcpyAsync(ptr(jv), ptr(y), sizeof(Pixel<Real>) * nobs,
                                      cudaMemcpyDeviceToDevice, stream));
            eliminate(std::false_type{}, ptr(y), nullptr, ptr(jv), nullptr);
        };
        auto backSubstitute = [&] {
            forward<false><<<grid(nobs), kThreads, 0, stream>>>(view(a), jac, ptr(x), ptr(jv));
            eliminate(std::true_type{}, ptr(jv), ptr(resid), nullptr, ptr(x) + nsolve);
        };
        auto coarseApply = [&](Buffer<Real>& residual) {
            coarseRestrict<<<grid(coarse_dim), kThreads, 0, stream>>>(ptr(coarse_basis), ptr(camera_slots),
                nposes, coarse_cluster_size, coarse_clusters, ptr(residual), ptr(coarse_rhs));
            check(cusolverDnDpotrs(dense_solver.handle, CUBLAS_FILL_MODE_LOWER, coarse_dim, 1,
                                    ptr(coarse_matrix), coarse_dim, ptr(coarse_rhs), coarse_dim,
                                    ptr(coarse_info)));
            coarseProlong<<<grid(nposes), kThreads, 0, stream>>>(ptr(coarse_basis), ptr(camera_slots),
                nposes, coarse_cluster_size, ptr(coarse_rhs), ptr(z));
        };
        evaluateState(a, false);
        accumulateCost();
        read(&host->cost, &result->cost, sizeof(host->cost));
        summary.initial_cost = summary.final_cost = host->cost;
        if (!std::isfinite(summary.initial_cost)) throw std::runtime_error("invalid initial reprojection");

        double damping = opt.initial_damping;
        bool relinearize = true;
        bool stationary = summary.initial_cost == 0;
        bool coarse_have = false, coarse_active = false;
        int coarse_age = 0;
        double coarse_lambda = 0, last_cg_iterations = 0;
        for (int step = 0; step < opt.max_steps && summary.final_cost > 0; ++step) {
            ++summary.attempted_steps;
            if (relinearize) {
                evaluateState(a, true);
                if (use_point_pack)
                    packPointJacobian<<<grid(packed.count), kThreads, 0, stream>>>(jac, packed);
                if (!schur) {
                    adjoint(resid, gradient);
                    addPriors(nullptr, gradient);
                }
                if (nt) blockGramTile<<<nt, 64, 0, stream>>>(ptr(tiles), ptr(blocks), ptr(edges), jac, ptr(gram_partial));
                reduceGram<<<nb, 64, 0, stream>>>(ptr(blocks), nb, ptr(gram_partial), ptr(gram));
                if (npriors)
                    priorGram<<<grid(npriors), kThreads, 0, stream>>>(
                        ptr(priors), ptr(prior_jac), npriors, ptr(gram));
                relinearize = false;
            }
            factor<<<grid(nb), kThreads, 0, stream>>>(ptr(blocks), nb, ptr(gram), damping, ptr(lower), ptr(damp));
            coarse_active = coarse_dim &&
                (opt.coarse_correction == CoarseCorrection::SpirulaSim3Always ||
                 last_cg_iterations > 12);
            const bool coarse_build = coarse_active && (!coarse_have || coarse_age >= 2 ||
                std::fabs(std::log(damping / coarse_lambda)) > std::log(10.0));
            if (coarse_build) {
                if (!coarse_initialized) {
                    for (;;) {
                        adjacency.buildCoarse(problem, coarse_cluster_size);
                        if (adjacency.coarse_pairs.size() / 2 <= 2ull * nobs) break;
                        coarse_cluster_size *= 2;
                        coarse_clusters = (nposes + coarse_cluster_size - 1) / coarse_cluster_size;
                        if (coarse_clusters < 4)
                            throw std::invalid_argument("coarse pair table exceeds the memory bound");
                        coarse_dim = 7 * coarse_clusters;
                    }
                    dense_solver.create(stream);
                    coarse_info.allocate(1);
                    coarse_runs.allocate(adjacency.coarse_runs.size());
                    coarse_edges.allocate(adjacency.coarse_observations.size());
                    coarse_pairs.allocate(adjacency.coarse_pairs.size());
                    coarse_runs.upload(adjacency.coarse_runs);
                    coarse_edges.upload(adjacency.coarse_observations);
                    coarse_pairs.upload(adjacency.coarse_pairs);
                    summary.host_to_device_bytes += bufferBytes(coarse_runs, coarse_edges, coarse_pairs);
                    coarse_basis.allocate(42ull * nposes);
                    coarse_g.allocate(21ull * adjacency.coarse_runs.size());
                    coarse_wg.allocate(21ull * adjacency.coarse_runs.size());
                    coarse_h.allocate(28ull * adjacency.coarse_runs.size());
                    coarse_matrix.allocate(size_t(coarse_dim) * coarse_dim);
                    coarse_rhs.allocate(coarse_dim);
                    check(cusolverDnDpotrf_bufferSize(dense_solver.handle, CUBLAS_FILL_MODE_LOWER,
                                                       coarse_dim, ptr(coarse_matrix), coarse_dim,
                                                       &coarse_lwork));
                    coarse_work.allocate(coarse_lwork);
                    coarse_initialized = true;
                    updateBufferSummary();
                }
                sim3Basis<<<grid(nposes), kThreads, 0, stream>>>(ptr(a.poses), ptr(camera_slots),
                                                                  ptr(coarse_basis), nposes);
                clear(coarse_matrix, stream);
                coarseRunData<<<grid(int(coarse_runs.size())), kThreads, 0, stream>>>(
                    view(a), ptr(coarse_runs), ptr(coarse_edges), jac, ptr(coarse_basis), damping,
                    int(coarse_runs.size()), ptr(coarse_g), ptr(coarse_h));
                coarseSolveRuns<<<grid(int(coarse_runs.size())), kThreads, 0, stream>>>(
                    ptr(coarse_runs), int(coarse_runs.size()),
                    ptr(lower) + adjacency.point_gram_offset, ptr(coarse_g), ptr(coarse_wg));
                coarseDiagonal<<<grid(int(coarse_runs.size())), kThreads, 0, stream>>>(
                    ptr(coarse_runs), int(coarse_runs.size()), ptr(coarse_h), coarse_dim,
                    ptr(coarse_matrix));
                coarseEliminate<<<grid(int(coarse_pairs.size() / 2)), kThreads, 0, stream>>>(
                    ptr(coarse_pairs), int(coarse_pairs.size() / 2), ptr(coarse_runs),
                    ptr(coarse_g), ptr(coarse_wg), coarse_dim, ptr(coarse_matrix));
                regularizeCoarse<<<grid(coarse_dim), kThreads, 0, stream>>>(coarse_dim, ptr(coarse_matrix));
                check(cusolverDnDpotrf(dense_solver.handle, CUBLAS_FILL_MODE_LOWER, coarse_dim,
                                        ptr(coarse_matrix), coarse_dim, ptr(coarse_work), coarse_lwork,
                                        ptr(coarse_info)));
                int info = 0;
                read(&info, ptr(coarse_info), sizeof(info));
                if (info != 0)
                    throw std::runtime_error("Spirula coarse factorization failed at pivot " +
                                             std::to_string(info));
                coarse_have = true;
                coarse_age = 0;
                coarse_lambda = damping;
                ++summary.coarse_builds;
            } else if (coarse_active) {
                ++coarse_age;
            }
            if (schur) {
                projectPoints(resid);
                adjoint(jv, r);
                addPriors(nullptr, r);
            }
            initializeRhs<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, schur ? ptr(r) : ptr(gradient), ptr(r));
            if (bounds.size())
                activateBounds<<<grid(ngroups), kThreads, 0, stream>>>(
                    view(a), ptr(bounds), ptr(r), ptr(active_bounds));
            clear(x, stream);
            precondition<<<grid(cg_blocks), kThreads, 0, stream>>>(ptr(blocks), cg_blocks, ptr(lower), ptr(r), ptr(z));
            if (coarse_active) {
                coarseApply(r);
                ++summary.coarse_applications;
            }
            applyBoundMask(z);
            check(blasCopy(blas.handle, nsolve, ptr(z), ptr(p)));
            auto* cg_state = ptr(cg);
            dot(r, z, &cg_state->rho);
            dot(r, r, &cg_state->residual2);
            cgInit<<<1, 1, 0, stream>>>(cg_state, opt.cg_tolerance);
            auto cg_iteration = [&] {
                if (schur) {
                    forward<false><<<grid(nobs), kThreads, 0, stream>>>(linear_input, jac, ptr(p), ptr(jv));
                    projectPoints(jv);
                } else {
                    forward<true><<<grid(nobs), kThreads, 0, stream>>>(linear_input, jac, ptr(p), ptr(jv));
                }
                adjoint(jv, ap);
                addPriors(ptr(p), ap);
                addDiagonal<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, ptr(damp), ptr(p), ptr(ap));
                applyBoundMask(ap);
                dot(p, ap, &cg_state->denominator);
                cgAlpha<<<1, 1, 0, stream>>>(cg_state);
                cgUpdate<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, cg_state, ptr(p), ptr(ap), ptr(x), ptr(r));
                precondition<<<grid(cg_blocks), kThreads, 0, stream>>>(ptr(blocks), cg_blocks, ptr(lower), ptr(r), ptr(z));
                if (coarse_active) {
                    coarseApply(r);
                    ++summary.coarse_applications;
                }
                applyBoundMask(z);
                dot(r, r, &cg_state->residual2);
                dot(r, z, &cg_state->next_rho);
                cgBeta<<<1, 1, 0, stream>>>(cg_state);
                cgDirection<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, cg_state, ptr(z), ptr(p));
            };
#if CUDART_VERSION >= 12040
            if (opt.cg_control == CgControl::DeviceGraph && !coarse_active) {
                if (!cg_graph.executable)
                    cg_graph.build(stream, cg_state, opt.max_cg_iterations, cg_iteration);
                check(cudaGraphLaunch(cg_graph.executable, stream));
                ++summary.cg_graph_launches;
            } else
#endif
            {
                for (int iter = 0; iter < opt.max_cg_iterations; ++iter) {
                    cg_iteration();
                    if ((iter + 1) % 8 == 0 && iter + 1 < opt.max_cg_iterations) {
                        constexpr size_t offset = offsetof(Cg<Real>, done);
                        read(&host->done, reinterpret_cast<const char*>(cg_state) + offset, sizeof(host->done));
                        if (host->done) break;
                    }
                }
            }
            // Recover the point step for the camera step that will actually be applied.
            if (bounds.size())
                projectCalibrationStep<<<grid(ngroups), kThreads, 0, stream>>>(
                    view(a), ptr(bounds), ptr(x));
            if (schur) backSubstitute();

            trialParameters<<<grid(update), kThreads, 0, stream>>>(
                view(a), view(b), all_points, ptr(x), ptr(bounds));
            evaluateState(b, false);
            accumulateCost();
            check(blasDot(blas.handle, n, ptr(x), ptr(x), &result->step_norm2));
            reportCg<<<1, 1, 0, stream>>>(cg_state, result);
            read(host, result, sizeof(*host));
            if (host->invalid_gradient) throw std::runtime_error("non-finite reprojection gradient");
            summary.cg_iterations += host->iterations;
            last_cg_iterations = host->iterations;
            if (host->small_gradient && host->step_norm2 <= Real(1e-24)) {
                stationary = true;
                break;
            }
            const double trial = host->cost;
            if (std::isfinite(trial) && trial < summary.final_cost) {
                const double relative = 1 - trial / summary.final_cost;
                a.swap(b);
                summary.final_cost = trial;
                ++summary.accepted_steps;
                damping = std::max(1e-12, damping / 3);
                relinearize = true;
                if (relative <= opt.relative_cost_tolerance) break;
            } else if (damping >= 1e12) {
                if (summary.accepted_steps == 0) throw std::runtime_error("LM did not find a descent step");
                break;
            } else {
                damping = std::min(1e12, damping * 10);
            }
        }
        if (!stationary && summary.accepted_steps == 0)
            throw std::runtime_error("LM did not find a descent step");
        solved.poses.resize(problem.poses.size());
        solved.calibrations.resize(problem.calibrations.size());
        solved.points.resize(problem.points.size());
        a.poses.download(solved.poses);
        a.calibrations.download(solved.calibrations);
        a.points.download(solved.points);
        summary.device_to_host_bytes += bufferBytes(a.poses, a.calibrations, a.points);
        wait();
        queue.work_finished = true;
        problem.poses.swap(solved.poses);
        problem.calibrations.swap(solved.calibrations);
        problem.points.swap(solved.points);
    }
}

} // namespace

bool solveCuda(Problem& problem, const Options& opt, Summary& summary) {
    summary = {};
    try {
        validate(problem, opt);
        const HostLayout layout(problem);
        if (layout.camera_columns == 0) {
            refinePoints(problem, opt, summary);
            return true;
        }
        switch (opt.linear_precision) {
        case LinearPrecision::Float32: solve<float>(problem, opt, layout, summary); return true;
        case LinearPrecision::Float64: solve<double>(problem, opt, layout, summary); return true;
        }
        throw std::invalid_argument("invalid linear precision");
    } catch (const std::exception& e) {
        summary.error = e.what();
        return false;
    }
}

bool refinePointsCuda(Problem& problem, const Options& opt, Summary& summary) {
    summary = {};
    try {
        validate(problem, opt);
        refinePoints(problem, opt, summary);
        return true;
    } catch (const std::exception& e) {
        summary.error = e.what();
        return false;
    }
}

} // namespace cba
