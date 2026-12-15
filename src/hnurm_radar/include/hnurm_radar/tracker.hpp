#ifndef TRACKER_HPP_
#define TRACKER_HPP_

#include <opencv2/core.hpp>
#include <unordered_map>
#include <vector>

// ============================================================
// 图像域车框追踪器（单类）：图像域恒速 Kalman 预测 + IoU 匈牙利匹配（SORT 式）
//   职责仅限：给连续帧中的同一个车框分配稳定的 track_id。
//   运动模型只在图像像素域用于关联，场坐标与 EKF 仍在 radar 侧。
// ============================================================
class ObjectTracker {
public:
    ObjectTracker(float iou_thr = 0.3f, int max_lost = 30, int min_hits = 3);

    // 输入本帧全部车框（原图像素坐标），返回与之等长的 track_id 数组：
    //   ids[j] = 该车框对应的稳定 ID
    //   ids[j] = -1 表示轨迹尚未确认（命中帧数 < min_hits）或本帧新建
    std::vector<int> update(const std::vector<cv::Rect>& rects);

    // 返回轨迹累计命中帧数（用于同帧同身份去重时优先保留稳定轨迹），不存在返回 0
    int trackHits(int id) const;

private:
    // 7 维恒速 Kalman：状态 [cx, cy, s, r, vx, vy, vs]（s=面积, r=宽高比）
    struct KalmanFilter {
        void init(const cv::Rect& rect);
        cv::Rect predict();                 // 推进一步，返回预测框
        void update(const cv::Rect& rect);  // 用检测框观测更新
        cv::Rect box() const;               // 当前状态对应的框

    private:
        cv::Mat x_;  // 7x1 状态
        cv::Mat P_;  // 7x7 协方差
    };

    struct Track {
        int id = -1;
        KalmanFilter kf;
        int hits = 0;    // 累计命中帧数
        int lost = 0;    // 连续未匹配帧数
    };

    static float iou(const cv::Rect& a, const cv::Rect& b);

    float iou_thr_;
    int max_lost_;
    int min_hits_;
    int next_id_ = 0;
    std::unordered_map<int, Track> tracks_;
};

#endif // TRACKER_HPP_
