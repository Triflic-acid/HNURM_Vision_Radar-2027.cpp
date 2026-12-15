//神秘gpu优化 
#ifndef HNURM_RADAR_LIDAR_GPU_HPP_
#define HNURM_RADAR_LIDAR_GPU_HPP_

#include <cstddef>
#include <memory>
#include <vector>

namespace lidar_gpu {

// 单帧处理结果。所有点均为 lidar 系坐标，xyz 交错存放（3 个 float / 点）。
struct FrameResult {
    std::vector<float> filtered;   // 距离过滤后的全部点（供 lidar_pcds / registration）
    std::vector<float> dynamic;    // 场内 && 非背景
    std::vector<float> other;      // 无人机区 / 飞镖区 无人机没用了后面在说
    int dart_points = 0;
    int fly_blue_points = 0;
    int fly_red_points = 0;

    void clear() {
        filtered.clear();
        dynamic.clear();
        other.clear();
        dart_points = 0;
        fly_blue_points = 0;
        fly_red_points = 0;
    }
};

// 聚类输出：质心（xyz 交错，lidar 系）+ 每簇点数
struct ClusterResult {
    std::vector<float> centers;
    std::vector<int>   sizes;
    void clear() { centers.clear(); sizes.clear(); }
};

// 一次 kernel 完成：距离过滤 → TF(map 系) → 主区/其他区分区 → 体素背景减除
//
// 线程模型：非线程安全，设计为由 lidar 订阅回调单线程串行调用。
// 坐标系：
//   - 输入点为 lidar 系
//   - 分区判定与背景减除在 map 系进行（静态地图为 map 系）
//   - 输出点回到 lidar 系（与旧 CPU 实现保持一致，便于逐点比对）
class Pipeline {
public:
    Pipeline();
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // 用静态背景地图构建 GPU 体素邻域网格。
    //   xyz       : 交错 xyz，长度 3*n
    //   threshold : 背景减除阈值(m)；网格边长取该值，保证 3x3x3 邻域不漏判
    // 返回 false 时 lastError() 给出原因，且此后 process() 会拒绝运行。
    bool buildBackgroundGrid(const float* xyz, std::size_t n, float threshold);

    // 处理一帧。
    //   xyz                      : 本帧 lidar 系点，交错 xyz，长度 3*n
    //   T_lidar2map_rowmajor     : lidar→map 的 3x4 行主序矩阵（12 个 float）
    //   T_map2lidar_rowmajor     : map→lidar 的 3x4 行主序矩阵（12 个 float）
    //   min_distance/max_distance: 距离过滤区间（米），与原逻辑同义
    //   filter_only              : true 时只做距离过滤（只写 filtered），跳过分区与背景减除。
    //                              用于 TF 尚未就绪的启动阶段：此时仍必须把原始点云喂给
    //                              lidar_pcds，否则 registration 拿不到点云、算不出 map→livox，
    //                              会形成启动死锁（背景网格未就绪时内部同样降级到此模式）。
    bool process(const float* xyz, std::size_t n,
                 const float T_lidar2map_rowmajor[12],
                 const float T_map2lidar_rowmajor[12],
                 float min_distance, float max_distance,
                 FrameResult& out,
                 bool filter_only = false);

    // 背景网格是否就绪（构建成功）
    bool ready() const;

    // GPU 建 eps 邻域表（CSR）。只做最贵的邻域枚举，聚类决策由调用方用原实现 BFS 完成，
    // 因此结果与 CPU 版逐位一致（regionQuery 返回的升序下标与 CSR 同序）。
    //   xyz     : 交错 xyz，长度 3*n（lidar 系即可，刚体变换不改变邻域关系）
    //   eps     : 邻域半径(m)
    //   offsets : 输出，长度 n+1，[offsets[i], offsets[i+1]) 为点 i 的邻居区间
    //   csr     : 输出，长度 offsets[n]，元素为升序邻居下标
    bool buildNeighbors(const float* xyz, std::size_t n, float eps,
                        std::vector<int>& offsets, std::vector<int>& csr);

    const char* lastError() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lidar_gpu

#endif  // HNURM_RADAR_LIDAR_GPU_HPP_
