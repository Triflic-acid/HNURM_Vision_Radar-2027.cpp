#include "hnurm_radar/lidar_gpu.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int kBlock = 256;

// 3x4 行主序矩阵，按值传入 kernel（48 字节，走参数空间，不占显存）
struct Mat34 {
    float m[12];
};

struct GridParams {
    int nx, ny, nz;
    float ox, oy, oz;
    float cell;
    float thr2;
};

__device__ __forceinline__ void applyMat34(const Mat34& T,
                                           float x, float y, float z,
                                           float& ox, float& oy, float& oz) {
    ox = T.m[0] * x + T.m[1] * y + T.m[2]  * z + T.m[3];
    oy = T.m[4] * x + T.m[5] * y + T.m[6]  * z + T.m[7];
    oz = T.m[8] * x + T.m[9] * y + T.m[10] * z + T.m[11];
}

// ===== 区域判定：常量与 lidar.cpp 旧实现一字不差 =====
__device__ __forceinline__ bool isDartRegionD(float x, float y, float z) {
    return (x > 28.0f - 0.5889f - 0.1885f && x < 28.0f - 0.5889f) &&
           (y > 3.925f && y < 4.525f) &&
           (z > 2.4722f - 0.859f + 0.1f && z < 2.4722f);
}

__device__ __forceinline__ bool isFlyBlueD(float x, float y, float z) {
    return (x > 13.5f && x < 27.0f) &&
           (y > 0.5f && y < 4.5f) &&
           (z > 1.7f && z < 3.5f);
}

__device__ __forceinline__ bool isFlyRedD(float x, float y, float z) {
    return (x > 2.0f && x < 14.5f) &&
           (y > 10.5f && y < 14.3f) &&
           (z > 1.7f && z < 3.5f);
}

// 场内判定：为 true 表示"不在场内主区"（与原 main_cond 语义一致）
__device__ __forceinline__ bool isMainCondD(float x, float y, float z) {
    constexpr float kInvSqrt2 = 0.70710678f;
    constexpr float kA = 2.9f * kInvSqrt2;   // 2.0506097
    constexpr float kB = 0.9f * kInvSqrt2;   // 0.6363961
    return (x < 3.0f) || (x > 28.0f) || (y < 0.0f) || (y > 15.0f) ||
           (z < 0.0f) || (z > 1.4f) ||
           ((y > 0.0f) && (y < 5.0f) && (x > 25.0f)) ||
           ((21.5f - kA) < (x + y) && (x + y) < (21.5f + kA) &&
            (-6.5f - kB) < (y - x) && (y - x) < (-6.5f + kB));
}

// 体素邻域内最近地图点的平方距离。
// 前提 cell >= threshold：此时任一距离 <= threshold 的地图点必落在 3x3x3 邻格内，
// 故本函数对"最小距离是否 > threshold"的判定与 1-NN 完全等价。

__device__ __forceinline__ float nearestMapDist2(
    const float* __restrict__ map_xyz,
    const int*   __restrict__ cell_head,
    const int*   __restrict__ next_idx,
    const GridParams& gp,
    float px, float py, float pz) {

    if (gp.nx <= 0 || gp.ny <= 0 || gp.nz <= 0) return 1e30f;

    const int ix = static_cast<int>(floorf((px - gp.ox) / gp.cell));
    const int iy = static_cast<int>(floorf((py - gp.oy) / gp.cell));
    const int iz = static_cast<int>(floorf((pz - gp.oz) / gp.cell));

    const int x0 = (ix - 1 < 0) ? 0 : (ix - 1);
    const int y0 = (iy - 1 < 0) ? 0 : (iy - 1);
    const int z0 = (iz - 1 < 0) ? 0 : (iz - 1);
    const int x1 = (ix + 1 > gp.nx - 1) ? (gp.nx - 1) : (ix + 1);
    const int y1 = (iy + 1 > gp.ny - 1) ? (gp.ny - 1) : (iy + 1);
    const int z1 = (iz + 1 > gp.nz - 1) ? (gp.nz - 1) : (iz + 1);

    // 查询点离网格超过 1 格时区间为空 → 返回 1e30f；
    // 此时最近地图点距离必然 > cell >= threshold，判定结果仍正确。
    float best = 1e30f;
    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            const int row = (z * gp.ny + y) * gp.nx;
            for (int x = x0; x <= x1; ++x) {
                for (int idx = cell_head[row + x]; idx >= 0; idx = next_idx[idx]) {
                    const float dx = map_xyz[3 * idx + 0] - px;
                    const float dy = map_xyz[3 * idx + 1] - py;
                    const float dz = map_xyz[3 * idx + 2] - pz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best) best = d2;
                }
            }
        }
    }
    return best;
}

// ===== 融合 kernel =====
// counts: [0]filtered [1]dynamic [2]other [3]dart [4]fly_blue [5]fly_red
__global__ void fused_lidar_kernel(
    const float* __restrict__ in_xyz,
    int n,
    Mat34 T_l2m,
    Mat34 T_m2l,
    const float* __restrict__ map_xyz,
    const int*   __restrict__ cell_head,
    const int*   __restrict__ next_idx,
    GridParams gp,
    float min_d2,
    float max_d2,
    float* __restrict__ out_filtered,
    float* __restrict__ out_dynamic,
    float* __restrict__ out_other,
    int*   __restrict__ counts,
    int filter_only) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float lx = in_xyz[3 * i + 0];
    const float ly = in_xyz[3 * i + 1];
    const float lz = in_xyz[3 * i + 2];

    // ---- 1) 距离过滤（正向判断，NaN 会被丢弃，与旧 CPU 版一致）----
    const float d2 = lx * lx + ly * ly + lz * lz;
    if (!(d2 > min_d2 && d2 < max_d2)) return;

    const int kf = atomicAdd(&counts[0], 1);
    out_filtered[3 * kf + 0] = lx;
    out_filtered[3 * kf + 1] = ly;
    out_filtered[3 * kf + 2] = lz;

    // TF 未就绪（或背景网格未就绪）时只要距离过滤结果，不碰 map 系相关计算
    if (filter_only) return;

    // ---- 2) 变换到 map 系（仅用于判定）----
    float mx, my, mz;
    applyMat34(T_l2m, lx, ly, lz, mx, my, mz);

    // ---- 3) 分区 ----
    const bool is_dart = isDartRegionD(mx, my, mz);
    const bool is_blue = isFlyBlueD(mx, my, mz);
    const bool is_red  = isFlyRedD(mx, my, mz);

    if (isMainCondD(mx, my, mz)) {
        if (is_dart || is_blue || is_red) {
            if (is_dart) atomicAdd(&counts[3], 1);
            if (is_blue) atomicAdd(&counts[4], 1);
            if (is_red)  atomicAdd(&counts[5], 1);

            float ox, oy, oz;
            applyMat34(T_m2l, mx, my, mz, ox, oy, oz);   // 转回 lidar 系（与旧版逐位对齐）
            const int ko = atomicAdd(&counts[2], 1);
            out_other[3 * ko + 0] = ox;
            out_other[3 * ko + 1] = oy;
            out_other[3 * ko + 2] = oz;
        }
        return;
    }

    // ---- 4) 背景减除 ----
    if (nearestMapDist2(map_xyz, cell_head, next_idx, gp, mx, my, mz) > gp.thr2) {
        float ox, oy, oz;
        applyMat34(T_m2l, mx, my, mz, ox, oy, oz);       // 转回 lidar 系（与旧版逐位对齐）
        const int kd = atomicAdd(&counts[1], 1);
        out_dynamic[3 * kd + 0] = ox;
        out_dynamic[3 * kd + 1] = oy;
        out_dynamic[3 * kd + 2] = oz;
    }
}

// ---------- 邻域枚举（CSR）：与 CPU regionQuery 同序、同浮点判据 ----------
__global__ void neighbor_count_kernel(const float* __restrict__ xyz, int n, float eps,
                                      int* __restrict__ cnt) {
    const int i = blockIdx.x * kBlock + threadIdx.x;
    if (i >= n) return;
    const float xi = xyz[3 * i + 0], yi = xyz[3 * i + 1], zi = xyz[3 * i + 2];
    int c = 0;
    for (int j = 0; j < n; ++j) {
        const float dx = xyz[3 * j + 0] - xi;
        const float dy = xyz[3 * j + 1] - yi;
        const float dz = xyz[3 * j + 2] - zi;
        if (sqrtf(dx * dx + dy * dy + dz * dz) <= eps) ++c;   // 与 std::sqrt 同精度
    }
    cnt[i] = c;
}

__global__ void neighbor_fill_kernel(const float* __restrict__ xyz, int n, float eps,
                                     const int* __restrict__ offsets, int* __restrict__ csr) {
    const int i = blockIdx.x * kBlock + threadIdx.x;
    if (i >= n) return;
    const float xi = xyz[3 * i + 0], yi = xyz[3 * i + 1], zi = xyz[3 * i + 2];
    int w = offsets[i];
    for (int j = 0; j < n; ++j) {
        const float dx = xyz[3 * j + 0] - xi;
        const float dy = xyz[3 * j + 1] - yi;
        const float dz = xyz[3 * j + 2] - zi;
        if (sqrtf(dx * dx + dy * dy + dz * dz) <= eps) csr[w++] = j;   // 升序写入
    }
}

inline void setErr(std::string& dst, const char* what, cudaError_t e) {
    char buf[320];
    std::snprintf(buf, sizeof(buf), "%s: %s", what, cudaGetErrorString(e));
    dst = buf;
}

}  // namespace

// ======================= Pipeline::Impl =======================
struct lidar_gpu::Pipeline::Impl {
    cudaStream_t stream = nullptr;

    // 背景网格（一次性）
    float* d_map_xyz   = nullptr;
    int*   d_cell_head = nullptr;
    int*   d_next_idx  = nullptr;
    GridParams gp{};
    bool grid_ready = false;

    // 帧缓冲（按需扩容，设备端）
    std::size_t cap = 0;
    float* d_in           = nullptr;
    float* d_out_filtered = nullptr;
    float* d_out_dynamic  = nullptr;
    float* d_out_other    = nullptr;
    int*   d_counts       = nullptr;

    // 帧缓冲（固定页主机端，避免隐式同步）
    float* h_in           = nullptr;
    float* h_out_filtered = nullptr;
    float* h_out_dynamic  = nullptr;
    float* h_out_other    = nullptr;
    int    h_counts[6]    = {0, 0, 0, 0, 0, 0};

    std::string err;

    void releaseFrameBuffers() {
        if (d_in)           { cudaFree(d_in);           d_in = nullptr; }
        if (d_out_filtered) { cudaFree(d_out_filtered); d_out_filtered = nullptr; }
        if (d_out_dynamic)  { cudaFree(d_out_dynamic);  d_out_dynamic = nullptr; }
        if (d_out_other)    { cudaFree(d_out_other);    d_out_other = nullptr; }
        if (h_in)           { cudaFreeHost(h_in);           h_in = nullptr; }
        if (h_out_filtered) { cudaFreeHost(h_out_filtered); h_out_filtered = nullptr; }
        if (h_out_dynamic)  { cudaFreeHost(h_out_dynamic);  h_out_dynamic = nullptr; }
        if (h_out_other)    { cudaFreeHost(h_out_other);    h_out_other = nullptr; }
        cap = 0;
    }

    void releaseGrid() {
        if (d_map_xyz)   { cudaFree(d_map_xyz);   d_map_xyz = nullptr; }
        if (d_cell_head) { cudaFree(d_cell_head); d_cell_head = nullptr; }
        if (d_next_idx)  { cudaFree(d_next_idx);  d_next_idx = nullptr; }
        grid_ready = false;
    }

    bool ensureCapacity(std::size_t n) {
        if (n <= cap) return true;
        releaseFrameBuffers();

        const std::size_t new_cap = (n < 4096) ? 4096 : n;
        const std::size_t bytes   = new_cap * 3 * sizeof(float);

        cudaError_t e = cudaSuccess;
        auto fail = [&](const char* what) {
            setErr(err, what, e);
            releaseFrameBuffers();
            return false;
        };

        if ((e = cudaMalloc(&d_in, bytes))           != cudaSuccess) return fail("cudaMalloc(d_in)");
        if ((e = cudaMalloc(&d_out_filtered, bytes)) != cudaSuccess) return fail("cudaMalloc(d_out_filtered)");
        if ((e = cudaMalloc(&d_out_dynamic, bytes))  != cudaSuccess) return fail("cudaMalloc(d_out_dynamic)");
        if ((e = cudaMalloc(&d_out_other, bytes))    != cudaSuccess) return fail("cudaMalloc(d_out_other)");
        if (cudaMallocHost(reinterpret_cast<void**>(&h_in), bytes)           != cudaSuccess) { e = cudaGetLastError(); return fail("cudaMallocHost(h_in)"); }
        if (cudaMallocHost(reinterpret_cast<void**>(&h_out_filtered), bytes) != cudaSuccess) { e = cudaGetLastError(); return fail("cudaMallocHost(h_out_filtered)"); }
        if (cudaMallocHost(reinterpret_cast<void**>(&h_out_dynamic), bytes)  != cudaSuccess) { e = cudaGetLastError(); return fail("cudaMallocHost(h_out_dynamic)"); }
        if (cudaMallocHost(reinterpret_cast<void**>(&h_out_other), bytes)    != cudaSuccess) { e = cudaGetLastError(); return fail("cudaMallocHost(h_out_other)"); }

        cap = new_cap;
        return true;
    }

    // 邻域表缓冲（按 n 扩容）
    std::size_t nb_cap = 0;
    float* d_nb_xyz = nullptr;
    int*   d_nb_cnt = nullptr;
    int*   d_nb_off = nullptr;
    std::size_t nb_csr_cap = 0;
    int*   d_nb_csr = nullptr;

    void releaseNeighborBuffers() {
        if (d_nb_xyz) { cudaFree(d_nb_xyz); d_nb_xyz = nullptr; }
        if (d_nb_cnt) { cudaFree(d_nb_cnt); d_nb_cnt = nullptr; }
        if (d_nb_off) { cudaFree(d_nb_off); d_nb_off = nullptr; }
        nb_cap = 0;
        if (d_nb_csr) { cudaFree(d_nb_csr); d_nb_csr = nullptr; }
        nb_csr_cap = 0;
    }

    bool ensureNeighborCapacity(std::size_t n) {
        if (n <= nb_cap) return true;
        if (d_nb_xyz) { cudaFree(d_nb_xyz); d_nb_xyz = nullptr; }
        if (d_nb_cnt) { cudaFree(d_nb_cnt); d_nb_cnt = nullptr; }
        if (d_nb_off) { cudaFree(d_nb_off); d_nb_off = nullptr; }
        nb_cap = 0;
        cudaError_t e = cudaSuccess;
        if ((e = cudaMalloc(&d_nb_xyz, n * 3 * sizeof(float))) != cudaSuccess) { setErr(err, "cudaMalloc(nb_xyz)", e); return false; }
        if ((e = cudaMalloc(&d_nb_cnt, n * sizeof(int))) != cudaSuccess) { setErr(err, "cudaMalloc(nb_cnt)", e); return false; }
        if ((e = cudaMalloc(&d_nb_off, (n + 1) * sizeof(int))) != cudaSuccess) { setErr(err, "cudaMalloc(nb_off)", e); return false; }
        nb_cap = n;
        return true;
    }

    bool ensureCsrCapacity(std::size_t entries) {
        if (entries <= nb_csr_cap) return true;
        if (d_nb_csr) { cudaFree(d_nb_csr); d_nb_csr = nullptr; }
        nb_csr_cap = 0;
        cudaError_t e = cudaMalloc(&d_nb_csr, entries * sizeof(int));
        if (e != cudaSuccess) { setErr(err, "cudaMalloc(nb_csr)", e); return false; }
        nb_csr_cap = entries;
        return true;
    }

    ~Impl() {
        releaseFrameBuffers();
        releaseGrid();
        releaseNeighborBuffers();
        if (d_counts) cudaFree(d_counts);
        if (stream)   cudaStreamDestroy(stream);
    }
};

// ======================= Pipeline =======================
lidar_gpu::Pipeline::Pipeline() : impl_(new Impl()) {
    cudaError_t e = cudaStreamCreate(&impl_->stream);
    if (e != cudaSuccess) { setErr(impl_->err, "cudaStreamCreate", e); return; }
    e = cudaMalloc(reinterpret_cast<void**>(&impl_->d_counts), 6 * sizeof(int));
    if (e != cudaSuccess) setErr(impl_->err, "cudaMalloc(d_counts)", e);
}

lidar_gpu::Pipeline::~Pipeline() = default;

bool lidar_gpu::Pipeline::ready() const { return impl_->grid_ready; }

const char* lidar_gpu::Pipeline::lastError() const { return impl_->err.c_str(); }

bool lidar_gpu::Pipeline::buildBackgroundGrid(const float* xyz, std::size_t n, float threshold) {
    Impl& s = *impl_;
    s.releaseGrid();

    if (xyz == nullptr || n == 0) { s.err = "背景地图为空"; return false; }
    if (!(threshold > 0.0f))      { s.err = "background_threshold 必须 > 0"; return false; }

    float mn[3] = {xyz[0], xyz[1], xyz[2]};
    float mx[3] = {xyz[0], xyz[1], xyz[2]};
    for (std::size_t i = 1; i < n; ++i) {
        for (int a = 0; a < 3; ++a) {
            const float v = xyz[3 * i + a];
            if (v < mn[a]) mn[a] = v;
            if (v > mx[a]) mx[a] = v;
        }
    }

    GridParams gp{};
    gp.cell = threshold;                 // 必须 >= threshold，保证 27 邻域不漏判
    gp.thr2 = threshold * threshold;
    gp.ox = mn[0]; gp.oy = mn[1]; gp.oz = mn[2];
    gp.nx = static_cast<int>(std::floor((mx[0] - mn[0]) / gp.cell)) + 1;
    gp.ny = static_cast<int>(std::floor((mx[1] - mn[1]) / gp.cell)) + 1;
    gp.nz = static_cast<int>(std::floor((mx[2] - mn[2]) / gp.cell)) + 1;

    const std::size_t cells = static_cast<std::size_t>(gp.nx) *
                              static_cast<std::size_t>(gp.ny) *
                              static_cast<std::size_t>(gp.nz);
    if (cells == 0 || cells > (static_cast<std::size_t>(1) << 25)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "体素网格过大: %dx%dx%d (%zu 格)",
                      gp.nx, gp.ny, gp.nz, cells);
        s.err = buf;
        return false;
    }

    std::vector<int> head(cells, -1);
    std::vector<int> next(n, -1);
    for (std::size_t i = 0; i < n; ++i) {
        const int cx = static_cast<int>(std::floor((xyz[3 * i + 0] - gp.ox) / gp.cell));
        const int cy = static_cast<int>(std::floor((xyz[3 * i + 1] - gp.oy) / gp.cell));
        const int cz = static_cast<int>(std::floor((xyz[3 * i + 2] - gp.oz) / gp.cell));
        const std::size_t c = (static_cast<std::size_t>(cz) * gp.ny + cy) * gp.nx + cx;
        next[i] = head[c];
        head[c] = static_cast<int>(i);
    }

    cudaError_t e = cudaSuccess;
    if ((e = cudaMalloc(reinterpret_cast<void**>(&s.d_map_xyz), n * 3 * sizeof(float))) != cudaSuccess) {
        setErr(s.err, "cudaMalloc(map_xyz)", e); return false;
    }
    if ((e = cudaMemcpy(s.d_map_xyz, xyz, n * 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpy(map_xyz)", e); s.releaseGrid(); return false;
    }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&s.d_cell_head), cells * sizeof(int))) != cudaSuccess) {
        setErr(s.err, "cudaMalloc(cell_head)", e); s.releaseGrid(); return false;
    }
    if ((e = cudaMemcpy(s.d_cell_head, head.data(), cells * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpy(cell_head)", e); s.releaseGrid(); return false;
    }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&s.d_next_idx), n * sizeof(int))) != cudaSuccess) {
        setErr(s.err, "cudaMalloc(next_idx)", e); s.releaseGrid(); return false;
    }
    if ((e = cudaMemcpy(s.d_next_idx, next.data(), n * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpy(next_idx)", e); s.releaseGrid(); return false;
    }

    s.gp = gp;
    s.grid_ready = true;
    return true;
}

bool lidar_gpu::Pipeline::process(const float* xyz, std::size_t n,
                                  const float T_lidar2map_rowmajor[12],
                                  const float T_map2lidar_rowmajor[12],
                                  float min_distance, float max_distance,
                                  FrameResult& out,
                                  bool filter_only) {
    Impl& s = *impl_;
    out.clear();

    // 背景网格未就绪时自动降级为"只做距离过滤"，保证 lidar_pcds 始终有数据
    if (!s.grid_ready) filter_only = true;
    if (s.stream == nullptr || s.d_counts == nullptr) { s.err = "CUDA 资源未就绪"; return false; }
    if (n == 0) return true;
    if (xyz == nullptr) { s.err = "输入点云为空指针"; return false; }
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3)) {
        s.err = "单帧点数超出 int 索引范围";
        return false;
    }
    if (!(min_distance > 0.0f) || !(max_distance > min_distance)) {
        s.err = "距离过滤区间非法";
        return false;
    }
    if (!s.ensureCapacity(n)) return false;

    const int ni = static_cast<int>(n);
    const std::size_t bytes = n * 3 * sizeof(float);
    std::memcpy(s.h_in, xyz, bytes);

    Mat34 T_l2m{};
    Mat34 T_m2l{};
    std::memcpy(T_l2m.m, T_lidar2map_rowmajor, sizeof(T_l2m.m));
    std::memcpy(T_m2l.m, T_map2lidar_rowmajor, sizeof(T_m2l.m));

    cudaError_t e = cudaSuccess;
    if ((e = cudaMemcpyAsync(s.d_in, s.h_in, bytes, cudaMemcpyHostToDevice, s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpyAsync(H2D)", e); return false;
    }
    if ((e = cudaMemsetAsync(s.d_counts, 0, 6 * sizeof(int), s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaMemsetAsync(counts)", e); return false;
    }

    const int grid_dim = (ni + kBlock - 1) / kBlock;
    fused_lidar_kernel<<<grid_dim, kBlock, 0, s.stream>>>(
        s.d_in, ni, T_l2m, T_m2l,
        s.d_map_xyz, s.d_cell_head, s.d_next_idx, s.gp,
        min_distance * min_distance, max_distance * max_distance,
        s.d_out_filtered, s.d_out_dynamic, s.d_out_other, s.d_counts,
        filter_only ? 1 : 0);
    if ((e = cudaGetLastError()) != cudaSuccess) {
        setErr(s.err, "fused_lidar_kernel launch", e); return false;
    }

    // 一次同步拿全部结果：counts 与三个输出都排在 kernel 之后
    if ((e = cudaMemcpyAsync(s.h_counts, s.d_counts, 6 * sizeof(int),
                             cudaMemcpyDeviceToHost, s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpyAsync(counts D2H)", e); return false;
    }
    if ((e = cudaMemcpyAsync(s.h_out_filtered, s.d_out_filtered, bytes,
                             cudaMemcpyDeviceToHost, s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpyAsync(filtered D2H)", e); return false;
    }
    if ((e = cudaMemcpyAsync(s.h_out_dynamic, s.d_out_dynamic, bytes,
                             cudaMemcpyDeviceToHost, s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpyAsync(dynamic D2H)", e); return false;
    }
    if ((e = cudaMemcpyAsync(s.h_out_other, s.d_out_other, bytes,
                             cudaMemcpyDeviceToHost, s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaMemcpyAsync(other D2H)", e); return false;
    }
    if ((e = cudaStreamSynchronize(s.stream)) != cudaSuccess) {
        setErr(s.err, "cudaStreamSynchronize", e);
        if (e == cudaErrorIllegalAddress || e == cudaErrorLaunchFailure) {
            s.grid_ready = false;   // 上下文已损坏，后续帧不再尝试
        }
        return false;
    }

    const int nf = s.h_counts[0];
    const int nd = s.h_counts[1];
    const int no = s.h_counts[2];
    if (nf < 0 || nd < 0 || no < 0 ||
        static_cast<std::size_t>(nf) > n ||
        static_cast<std::size_t>(nd) > n ||
        static_cast<std::size_t>(no) > n) {
        s.err = "kernel 计数值越界";
        return false;
    }

    out.filtered.assign(s.h_out_filtered, s.h_out_filtered + 3 * static_cast<std::size_t>(nf));
    out.dynamic.assign (s.h_out_dynamic,  s.h_out_dynamic  + 3 * static_cast<std::size_t>(nd));
    out.other.assign   (s.h_out_other,    s.h_out_other    + 3 * static_cast<std::size_t>(no));
    out.dart_points     = s.h_counts[3];
    out.fly_blue_points = s.h_counts[4];
    out.fly_red_points  = s.h_counts[5];
    return true;
}

// ======================= 邻域表（CSR）=======================
bool lidar_gpu::Pipeline::buildNeighbors(const float* xyz, std::size_t n, float eps,
                                         std::vector<int>& offsets, std::vector<int>& csr) {
    Impl& s = *impl_;
    offsets.assign(n + 1, 0);
    csr.clear();
    if (n == 0) return true;
    if (xyz == nullptr)       { s.err = "邻域表输入为空指针"; return false; }
    if (!(eps > 0.0f))        { s.err = "eps 必须 > 0"; return false; }
    if (s.stream == nullptr)  { s.err = "CUDA 资源未就绪"; return false; }
    if (!s.ensureNeighborCapacity(n)) return false;

    const int ni = static_cast<int>(n);
    const int grid = (ni + kBlock - 1) / kBlock;
    cudaError_t e = cudaSuccess;

    if ((e = cudaMemcpyAsync(s.d_nb_xyz, xyz, n * 3 * sizeof(float),
                             cudaMemcpyHostToDevice, s.stream)) != cudaSuccess) {
        setErr(s.err, "copy(nb_xyz)", e); return false;
    }

    neighbor_count_kernel<<<grid, kBlock, 0, s.stream>>>(s.d_nb_xyz, ni, eps, s.d_nb_cnt);
    if ((e = cudaGetLastError()) != cudaSuccess) { setErr(s.err, "neighbor_count launch", e); return false; }

    std::vector<int> cnt(n);
    if ((e = cudaMemcpyAsync(cnt.data(), s.d_nb_cnt, n * sizeof(int),
                             cudaMemcpyDeviceToHost, s.stream)) != cudaSuccess) {
        setErr(s.err, "copy(nb_cnt)", e); return false;
    }
    if ((e = cudaStreamSynchronize(s.stream)) != cudaSuccess) { setErr(s.err, "sync(nb_cnt)", e); return false; }

    // 前缀和（n 只有几百，纯 CPU 循环）
    for (std::size_t i = 0; i < n; ++i) offsets[i + 1] = offsets[i] + cnt[i];
    const std::size_t entries = static_cast<std::size_t>(offsets[n]);

    if (!s.ensureCsrCapacity(entries)) return false;
    if ((e = cudaMemcpyAsync(s.d_nb_off, offsets.data(), (n + 1) * sizeof(int),
                             cudaMemcpyHostToDevice, s.stream)) != cudaSuccess) {
        setErr(s.err, "copy(nb_off)", e); return false;
    }

    neighbor_fill_kernel<<<grid, kBlock, 0, s.stream>>>(s.d_nb_xyz, ni, eps, s.d_nb_off, s.d_nb_csr);
    if ((e = cudaGetLastError()) != cudaSuccess) { setErr(s.err, "neighbor_fill launch", e); return false; }

    csr.resize(entries);
    if (entries > 0) {
        if ((e = cudaMemcpyAsync(csr.data(), s.d_nb_csr, entries * sizeof(int),
                                 cudaMemcpyDeviceToHost, s.stream)) != cudaSuccess) {
            setErr(s.err, "copy(nb_csr)", e); return false;
        }
        if ((e = cudaStreamSynchronize(s.stream)) != cudaSuccess) { setErr(s.err, "sync(nb_csr)", e); return false; }
    }
    return true;
}
