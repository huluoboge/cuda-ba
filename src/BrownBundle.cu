// SPDX-License-Identifier: MIT
#include "BrownProjection.h"

#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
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

struct Block {
    int offset, width, first_column, tile_begin, tile_count;
    size_t gram_offset;
};
struct Tile { int block, begin, end; };
template<class Real> struct Pixel { Real x, y; };
struct CoarseRun { int point, cluster, begin, end; };

struct Layout {
    int poses, groups;
    __host__ __device__ int group(int i) const { return 6 * poses + IntrinsicCount * i; }
    __host__ __device__ int point(int i) const { return group(groups) + 3 * i; }
};

struct Inputs {
    Pose* poses;
    Calibration* calibrations;
    Point* points;
    const Observation* observations;
    Layout layout;
    int nobs;
};

struct Adjacency {
    std::vector<Block> blocks;
    std::vector<Tile> tiles;
    std::vector<int> observations, point_ranges;
    std::vector<CoarseRun> coarse_runs;
    std::vector<int> coarse_observations, coarse_pairs;
    int camera_tiles = 0;
    size_t gram_size = 0, point_gram_offset = 0;

    Adjacency(const Problem& p, Layout layout) {
        const int nposes = layout.poses, ngroups = layout.groups;
        std::vector<int> offsets(nposes + ngroups + p.points.size() + 1);
        auto blockIds = [&](const Observation& o) {
            struct BlockIds { int pose, group, point; };
            return BlockIds{int(o.pose), nposes + int(p.poses[o.pose].calibration),
                            nposes + ngroups + int(o.point)};
        };
        for (const auto& o : p.observations) {
            const auto b = blockIds(o);
            ++offsets[b.pose + 1];
            ++offsets[b.group + 1];
            ++offsets[b.point + 1];
        }
        for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];
        observations.resize(offsets.back());
        auto cursor = offsets;
        for (int i = 0; i < int(p.observations.size()); ++i) {
            const auto b = blockIds(p.observations[i]);
            observations[cursor[b.pose]++] = i;
            observations[cursor[b.group]++] = i;
            observations[cursor[b.point]++] = i;
        }
        blocks.reserve(offsets.size() - 1);
        auto addBlock = [&](int offset, int width, int first_column) {
            blocks.push_back({offset, width, first_column, 0, 0, gram_size});
            gram_size += triangularSize(width);
        };
        for (int i = 0; i < nposes; ++i) addBlock(6 * i, 6, 0);
        for (int i = 0; i < ngroups; ++i) addBlock(layout.group(i), IntrinsicCount, 6);
        point_gram_offset = gram_size;
        for (int i = 0; i < int(p.points.size()); ++i) addBlock(layout.point(i), 3, 15);
        const int camera_blocks = nposes + ngroups;
        point_ranges.assign(offsets.begin() + camera_blocks, offsets.end());
        for (int i = 0; i < int(blocks.size()); ++i) {
            if (i == camera_blocks) camera_tiles = int(tiles.size());
            blocks[i].tile_begin = int(tiles.size());
            for (int j = offsets[i]; j < offsets[i + 1]; j += kTileSize)
                tiles.push_back({i, j, std::min(j + kTileSize, offsets[i + 1])});
            blocks[i].tile_count = int(tiles.size()) - blocks[i].tile_begin;
        }
    }

    void buildCoarse(const Problem& p, int cluster_size) {
        coarse_runs.clear();
        coarse_observations.clear();
        coarse_pairs.clear();
        for (int point = 0; point < int(p.points.size()); ++point) {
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
        for (int point = 0; point < int(p.points.size()); ++point) {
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

constexpr int kCameraColumns = 6 + IntrinsicCount;

// Column-major SoA. After observations are grouped by calibration and pose, a warp
// walking a camera tile reads a contiguous span of one column.
template<class Real>
struct DeviceJacobian {
    Real* camera_x;
    Real* camera_y;
    Real* point_x;
    Real* point_y;
    int nobs;

    __device__ Real& cameraX(int obs, int col) const { return camera_x[size_t(col) * nobs + obs]; }
    __device__ Real& cameraY(int obs, int col) const { return camera_y[size_t(col) * nobs + obs]; }
    __device__ Real& pointX(int obs, int col) const { return point_x[size_t(col) * nobs + obs]; }
    __device__ Real& pointY(int obs, int col) const { return point_y[size_t(col) * nobs + obs]; }
    __device__ Real x(int obs, int col) const {
        return col < kCameraColumns ? cameraX(obs, col) : pointX(obs, col - kCameraColumns);
    }
    __device__ Real y(int obs, int col) const {
        return col < kCameraColumns ? cameraY(obs, col) : pointY(obs, col - kCameraColumns);
    }
};

template<class Real>
__global__ void evaluate(Inputs b, double huber, DeviceJacobian<Real> jacobian, Pixel<Real>* residual,
                         double* costs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.nobs) return;
    const auto o = b.observations[i];
    const auto& pose = b.poses[o.pose];
    const auto& point = b.points[o.point];
    const auto& calibration = b.calibrations[pose.calibration];
    double rotated[3], xyz[3];
    for (int j = 0; j < 3; ++j) {
        rotated[j] = 0;
        for (int k = 0; k < 3; ++k) rotated[j] += pose.rotation[3 * j + k] * point.xyz[k];
        xyz[j] = rotated[j] + pose.translation[j];
    }
    Projection projection;
    if (!project(calibration.values, xyz, projection, jacobian.camera_x != nullptr)) {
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
    if (!jacobian.camera_x) return;
    const double weight = robust ? sqrt(huber / norm) : 1;
    residual[i] = {Real(weight * x), Real(weight * y)};
    JacobianT<Real> j;
    linearize(pose, point, calibration, rotated, projection, weight * inv_scale, j);
    for (int col = 0; col < kCameraColumns; ++col) {
        jacobian.cameraX(i, col) = j.x[col];
        jacobian.cameraY(i, col) = j.y[col];
    }
    for (int col = 0; col < 3; ++col) {
        jacobian.pointX(i, col) = j.x[kCameraColumns + col];
        jacobian.pointY(i, col) = j.y[kCameraColumns + col];
    }
}

template<bool IncludePoints, class Real>
__global__ void forward(Inputs b, DeviceJacobian<Real> jac, const Real* x, Pixel<Real>* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.nobs) return;
    const auto o = b.observations[i];
    const Real* pose_step = x + 6 * o.pose;
    const Real* group_step = x + b.layout.group(b.poses[o.pose].calibration);
    Pixel<Real> output{};
    for (int col = 0; col < 6; ++col) {
        output.x += jac.cameraX(i, col) * pose_step[col];
        output.y += jac.cameraY(i, col) * pose_step[col];
    }
    for (int col = 0; col < IntrinsicCount; ++col) {
        output.x += jac.cameraX(i, 6 + col) * group_step[col];
        output.y += jac.cameraY(i, 6 + col) * group_step[col];
    }
    if constexpr (IncludePoints) {
        const Real* point_step = x + b.layout.point(o.point);
        for (int col = 0; col < 3; ++col) {
            output.x += jac.pointX(i, col) * point_step[col];
            output.y += jac.pointY(i, col) * point_step[col];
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

__global__ void sim3Basis(const Pose* poses, double* basis, int nposes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nposes) return;
    double* b = basis + size_t(i) * 42;
    for (int k = 0; k < 42; ++k) b[k] = 0;
    if (poses[i].fixed) return;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            b[7 * r + c] = -poses[i].rotation[3 * r + c];
            b[7 * (r + 3) + c + 3] = -poses[i].rotation[3 * r + c];
        }
        b[7 * (r + 3) + 6] = poses[i].translation[r];
    }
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
__global__ void coarseRestrict(const double* basis, int nposes, int cluster_size,
                               int nclusters, const Real* residual, double* coarse) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const int cluster = q / 7, col = q % 7;
    if (cluster >= nclusters) return;
    double sum = 0;
    const int end = min(nposes, (cluster + 1) * cluster_size);
    for (int i = cluster * cluster_size; i < end; ++i) {
        const double* p = basis + size_t(i) * 42;
        for (int row = 0; row < 6; ++row) sum += p[7 * row + col] * residual[6 * i + row];
    }
    coarse[q] = sum;
}

template<class Real>
__global__ void coarseProlong(const double* basis, int nposes, int cluster_size,
                              const double* coarse, Real* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nposes) return;
    const double* p = basis + size_t(i) * 42;
    const double* y = coarse + size_t(i / cluster_size) * 7;
    for (int row = 0; row < 6; ++row) {
        double sum = 0;
        for (int col = 0; col < 7; ++col) sum += p[7 * row + col] * y[col];
        output[6 * i + row] += Real(sum);
    }
}

// Each thread owns a point's observations, so the forward transform can alias its input.
template<bool BackSubstitute, class Real>
__global__ void eliminatePoints(int npoints, const int* ranges, const int* edges,
                                DeviceJacobian<Real> jac, const double* point_factors,
                                const Pixel<Real>* input, const Pixel<Real>* residual,
                                Pixel<Real>* output, Real* point_step) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= npoints) return;
    double v[3]{};
    for (int i = ranges[point]; i < ranges[point + 1]; ++i) {
        const int obs = edges[i];
        Pixel<Real> u = input[obs];
        if constexpr (BackSubstitute) {
            u.x += residual[obs].x;
            u.y += residual[obs].y;
        }
        for (int c = 0; c < 3; ++c)
            v[c] += double(jac.pointX(obs, c)) * u.x + double(jac.pointY(obs, c)) * u.y;
    }
    solvePointBlock(point_factors + size_t(point) * kPointGram, v);
    if constexpr (BackSubstitute) {
        for (int c = 0; c < 3; ++c) point_step[3 * point + c] = -v[c];
    } else {
        for (int i = ranges[point]; i < ranges[point + 1]; ++i) {
            const int obs = edges[i];
            Pixel<Real> u = input[obs];
            for (int c = 0; c < 3; ++c) {
                u.x -= jac.pointX(obs, c) * v[c];
                u.y -= jac.pointY(obs, c) * v[c];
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
__global__ void trialParameters(Inputs accepted, Inputs trial, int npoints, const Real* delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < accepted.layout.poses) {
        double step[6];
        for (int j = 0; j < 6; ++j) step[j] = delta[6 * i + j];
        trial.poses[i] = updatePose(accepted.poses[i], step);
    }
    if (i < accepted.layout.groups) {
        Calibration c = accepted.calibrations[i];
        for (unsigned j = 0; j < IntrinsicCount; ++j)
            if (!((c.fixed >> j) & 1)) c.values[j] += delta[accepted.layout.group(i) + j];
        trial.calibrations[i] = c;
    }
    if (i < npoints) {
        Point p = accepted.points[i];
        if (!p.fixed) for (int j = 0; j < 3; ++j) p.xyz[j] += delta[accepted.layout.point(i) + j];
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
    if (n > INT_MAX || p.observations.size() > (INT_MAX - kTileSize) / 3 || p.observations.empty())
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

template<class Real>
bool solve(Problem& problem, const Options& opt, Summary& summary) {
    summary = {};
    try {
        validate(problem, opt);

        // Group observations by shared calibration, then pose, so each camera tile is a
        // contiguous observation span. The original order is restored before returning.
        struct RestoreObservations {
            Problem& problem;
            std::vector<Observation> original;
            explicit RestoreObservations(Problem& p) : problem(p), original(p.observations) {
                auto& observations = problem.observations;
                std::stable_sort(observations.begin(), observations.end(),
                                 [&](const Observation& a, const Observation& b) {
                                     const uint32_t ca = problem.poses[a.pose].calibration;
                                     const uint32_t cb = problem.poses[b.pose].calibration;
                                     if (ca != cb) return ca < cb;
                                     if (a.pose != b.pose) return a.pose < b.pose;
                                     return a.point < b.point;
                                 });
            }
            ~RestoreObservations() { problem.observations.swap(original); }
        } restore_observations(problem);

        const Layout layout{int(problem.poses.size()), int(problem.calibrations.size())};
        const int npts = int(problem.points.size()), nobs = int(problem.observations.size());
        const int n = layout.point(npts);
        const bool schur = opt.linear_solver == LinearSolver::SchurPCG;
        const int nsolve = schur ? layout.point(0) : n;
        const int solve_blocks = schur ? layout.poses + layout.groups : 0;
        int coarse_cluster_size = 0, coarse_clusters = 0, coarse_dim = 0;
        if (opt.coarse_correction != CoarseCorrection::Disabled) {
            coarse_cluster_size = 2;
            while (7 * ((layout.poses + coarse_cluster_size - 1) / coarse_cluster_size) > 256)
                coarse_cluster_size *= 2;
            coarse_clusters = (layout.poses + coarse_cluster_size - 1) / coarse_cluster_size;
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
        a.upload(problem);
        obs.upload(problem.observations);
        summary.host_to_device_bytes = bufferBytes(a.poses, a.calibrations, a.points, obs);
        Adjacency& adjacency = host_adjacency.emplace(problem, layout);
        const int nb = int(adjacency.blocks.size()), nt = int(adjacency.tiles.size());
        const int cg_blocks = schur ? solve_blocks : nb;
        const int cg_tiles = schur ? adjacency.camera_tiles : nt;
        const int update = std::max({layout.poses, layout.groups, npts});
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
        Buffer<Real> camera_x(queue, size_t(nobs) * kCameraColumns);
        Buffer<Real> camera_y(queue, size_t(nobs) * kCameraColumns);
        Buffer<Real> point_x(queue, size_t(nobs) * 3);
        Buffer<Real> point_y(queue, size_t(nobs) * 3);
        Buffer<Real> tile_partial(queue, size_t(cg_tiles) * kPartialStride);
        Buffer<double> gram_partial(queue, size_t(nt) * kGramStride);
        const DeviceJacobian<Real> jac{ptr(camera_x), ptr(camera_y), ptr(point_x), ptr(point_y), nobs};
        Buffer<Pixel<Real>> resid(queue, nobs), jv(queue, nobs);
        Buffer<double> cost(queue, nobs), gram(queue, adjacency.gram_size), lower(queue, gram.size());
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
        int coarse_lwork = 0;
        auto updateBufferSummary = [&] {
            summary.device_buffer_bytes = bufferBytes(a.poses, a.calibrations, a.points,
            b.poses, b.calibrations, b.points, obs, blocks, tiles, edges, point_ranges,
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
            check(cublasDasum(blas.handle, nobs, ptr(cost), 1, &result->cost));
        };
        auto dot = [&](Buffer<Real>& x1, Buffer<Real>& x2, Real* out) {
            check(blasDot(blas.handle, nsolve, ptr(x1), ptr(x2), out));
        };
        auto adjoint = [&](Buffer<Pixel<Real>>& v, Buffer<Real>& y) {
            transposeTile<<<cg_tiles, IntrinsicCount * 32, 0, stream>>>(ptr(tiles), ptr(blocks), ptr(edges),
                                                                        jac, ptr(v), ptr(tile_partial));
            reduceTiles<<<cg_blocks, kThreads, 0, stream>>>(ptr(blocks), ptr(tile_partial), ptr(y));
        };
        auto view = [&](State& state) { return state.view(ptr(obs), layout, nobs); };
        // The linear operator only uses each pose's immutable calibration index.
        const Inputs linear_input = view(a);
        auto projectPoints = [&](Buffer<Pixel<Real>>& y) {
            eliminatePoints<false, Real><<<grid(npts), kThreads, 0, stream>>>(
                npts, ptr(point_ranges), ptr(edges), jac, ptr(lower) + adjacency.point_gram_offset,
                ptr(y), nullptr, ptr(jv), nullptr);
        };
        auto backSubstitute = [&] {
            forward<false><<<grid(nobs), kThreads, 0, stream>>>(view(a), jac, ptr(x), ptr(jv));
            eliminatePoints<true, Real><<<grid(npts), kThreads, 0, stream>>>(
                npts, ptr(point_ranges), ptr(edges), jac, ptr(lower) + adjacency.point_gram_offset,
                ptr(jv), ptr(resid), nullptr, ptr(x) + nsolve);
        };
        auto coarseApply = [&](Buffer<Real>& residual) {
            coarseRestrict<<<grid(coarse_dim), kThreads, 0, stream>>>(ptr(coarse_basis), layout.poses,
                coarse_cluster_size, coarse_clusters, ptr(residual), ptr(coarse_rhs));
            check(cusolverDnDpotrs(dense_solver.handle, CUBLAS_FILL_MODE_LOWER, coarse_dim, 1,
                                    ptr(coarse_matrix), coarse_dim, ptr(coarse_rhs), coarse_dim,
                                    ptr(coarse_info)));
            coarseProlong<<<grid(layout.poses), kThreads, 0, stream>>>(ptr(coarse_basis), layout.poses,
                coarse_cluster_size, ptr(coarse_rhs), ptr(z));
        };
        evaluate<Real><<<grid(nobs), kThreads, 0, stream>>>(view(a), opt.huber_pixels, {}, nullptr, ptr(cost));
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
                evaluate<Real><<<grid(nobs), kThreads, 0, stream>>>(view(a), opt.huber_pixels, jac, ptr(resid), ptr(cost));
                if (!schur) adjoint(resid, gradient);
                blockGramTile<<<nt, 64, 0, stream>>>(ptr(tiles), ptr(blocks), ptr(edges), jac, ptr(gram_partial));
                reduceGram<<<nb, 64, 0, stream>>>(ptr(blocks), nb, ptr(gram_partial), ptr(gram));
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
                        coarse_clusters = (layout.poses + coarse_cluster_size - 1) / coarse_cluster_size;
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
                    coarse_basis.allocate(42ull * layout.poses);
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
                sim3Basis<<<grid(layout.poses), kThreads, 0, stream>>>(ptr(a.poses), ptr(coarse_basis), layout.poses);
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
            }
            initializeRhs<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, schur ? ptr(r) : ptr(gradient), ptr(r));
            clear(x, stream);
            precondition<<<grid(cg_blocks), kThreads, 0, stream>>>(ptr(blocks), cg_blocks, ptr(lower), ptr(r), ptr(z));
            if (coarse_active) {
                coarseApply(r);
                ++summary.coarse_applications;
            }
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
                addDiagonal<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, ptr(damp), ptr(p), ptr(ap));
                dot(p, ap, &cg_state->denominator);
                cgAlpha<<<1, 1, 0, stream>>>(cg_state);
                cgUpdate<<<grid(nsolve), kThreads, 0, stream>>>(nsolve, cg_state, ptr(p), ptr(ap), ptr(x), ptr(r));
                precondition<<<grid(cg_blocks), kThreads, 0, stream>>>(ptr(blocks), cg_blocks, ptr(lower), ptr(r), ptr(z));
                if (coarse_active) {
                    coarseApply(r);
                    ++summary.coarse_applications;
                }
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
            if (schur) backSubstitute();

            trialParameters<<<grid(update), kThreads, 0, stream>>>(view(a), view(b), npts, ptr(x));
            evaluate<Real><<<grid(nobs), kThreads, 0, stream>>>(view(b), opt.huber_pixels, {}, nullptr, ptr(cost));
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
        return true;
    } catch (const std::exception& e) {
        summary.error = e.what();
        return false;
    }
}

} // namespace

bool solveCuda(Problem& problem, const Options& opt, Summary& summary) {
    switch (opt.linear_precision) {
    case LinearPrecision::Float32: return solve<float>(problem, opt, summary);
    case LinearPrecision::Float64: return solve<double>(problem, opt, summary);
    }
    summary = {};
    summary.error = "invalid linear precision";
    return false;
}

} // namespace cba
