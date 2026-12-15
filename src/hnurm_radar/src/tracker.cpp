#include "hnurm_radar/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
//经典sort追踪 参数待调

namespace {

constexpr int kStateDim = 7;  // [cx, cy, s, r, vx, vy, vs]
constexpr int kMeasDim = 4;   // [cx, cy, s, r]

// SORT 标准参数（sort.py）：过程噪声 Q、观测噪声 R、初始协方差 P。
cv::Mat transitionMatrix() {
    cv::Mat F = cv::Mat::eye(kStateDim, kStateDim, CV_32F);
    F.at<float>(0, 4) = 1.0f;  // cx += vx
    F.at<float>(1, 5) = 1.0f;  // cy += vy
    F.at<float>(2, 6) = 1.0f;  // s  += vs
    return F;
}

cv::Mat measurementMatrix() {
    cv::Mat H = cv::Mat::zeros(kMeasDim, kStateDim, CV_32F);
    for (int i = 0; i < kMeasDim; ++i) H.at<float>(i, i) = 1.0f;
    return H;
}

cv::Mat processNoise() {
    cv::Mat Q = cv::Mat::eye(kStateDim, kStateDim, CV_32F);
    for (int i = 4; i < kStateDim; ++i) Q.at<float>(i, i) *= 0.01f;
    Q.at<float>(6, 6) *= 0.01f;  // vs 噪声再缩小一次
    return Q;
}

cv::Mat measurementNoise() {
    cv::Mat R = cv::Mat::eye(kMeasDim, kMeasDim, CV_32F);
    R.at<float>(2, 2) *= 10.0f;
    R.at<float>(3, 3) *= 10.0f;
    return R;
}

cv::Mat rectToMeasurement(const cv::Rect& r) {
    const float w = static_cast<float>(std::max(r.width, 1));
    const float h = static_cast<float>(std::max(r.height, 1));
    cv::Mat z(kMeasDim, 1, CV_32F);
    z.at<float>(0, 0) = r.x + w / 2.0f;
    z.at<float>(1, 0) = r.y + h / 2.0f;
    z.at<float>(2, 0) = w * h;
    z.at<float>(3, 0) = w / h;
    return z;
}

// 最小代价二分图匹配（匈牙利 / Kuhn-Munkres，方阵）。
// 返回 row -> col；cost 为 n x n，不允许的配对应给很大的代价。
std::vector<int> hungarian(const std::vector<std::vector<double>>& cost) {
    const int n = static_cast<int>(cost.size());
    if (n == 0) return {};

    const double kInf = std::numeric_limits<double>::max() / 4.0;
    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n + 1, kInf);
        std::vector<char> used(n + 1, false);
        do {
            used[j0] = true;
            const int i0 = p[j0];
            int j1 = 0;
            double delta = kInf;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                const double cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> assignment(n, -1);
    for (int j = 1; j <= n; ++j)
        if (p[j] > 0) assignment[p[j] - 1] = j - 1;
    return assignment;
}

}  // namespace

// ============================================================
// KalmanFilter —— 图像域恒速 Kalman（SORT 的 7 维状态）
// ============================================================
void ObjectTracker::KalmanFilter::init(const cv::Rect& rect) {
    x_ = cv::Mat::zeros(kStateDim, 1, CV_32F);
    rectToMeasurement(rect).copyTo(x_.rowRange(0, kMeasDim));
    P_ = cv::Mat::eye(kStateDim, kStateDim, CV_32F) * 10.0f;
    for (int i = 4; i < kStateDim; ++i) P_.at<float>(i, i) *= 1000.0f;
}

cv::Rect ObjectTracker::KalmanFilter::predict() {
    const cv::Mat F = transitionMatrix();
    x_ = F * x_;
    P_ = F * P_ * F.t() + processNoise();
    return box();
}

void ObjectTracker::KalmanFilter::update(const cv::Rect& rect) {
    const cv::Mat H = measurementMatrix();
    const cv::Mat z = rectToMeasurement(rect);
    const cv::Mat y = z - H * x_;
    const cv::Mat S = H * P_ * H.t() + measurementNoise();
    const cv::Mat PHt = P_ * H.t();

    // K = P H^T S^{-1}；用 S K^T = (P H^T)^T 求解，避免显式求逆
    cv::Mat Kt;
    if (!cv::solve(S, PHt.t(), Kt, cv::DECOMP_CHOLESKY))
        cv::solve(S, PHt.t(), Kt, cv::DECOMP_LU);
    const cv::Mat K = Kt.t();

    x_ = x_ + K * y;
    const cv::Mat I = cv::Mat::eye(kStateDim, kStateDim, CV_32F);
    P_ = (I - K * H) * P_;
    P_ = 0.5f * (P_ + P_.t());  // 抑制浮点误差导致的非对称
}

cv::Rect ObjectTracker::KalmanFilter::box() const {
    const float cx = x_.at<float>(0);
    const float cy = x_.at<float>(1);
    const float s = std::max(x_.at<float>(2), 1.0f);  // 防止 sqrt 负数 / NaN
    const float r = std::max(x_.at<float>(3), 1e-2f);
    const float w = std::sqrt(s * r);
    const float h = s / w;
    return cv::Rect(cvRound(cx - w / 2.0f), cvRound(cy - h / 2.0f),
                    std::max(1, cvRound(w)), std::max(1, cvRound(h)));
}

// ============================================================
// ObjectTracker —— 图像域车框追踪（SORT：Kalman 预测 + IoU 匈牙利匹配）
// ============================================================
ObjectTracker::ObjectTracker(float iou_thr, int max_lost, int min_hits)
    : iou_thr_(iou_thr), max_lost_(max_lost), min_hits_(min_hits) {}

int ObjectTracker::trackHits(int id) const {
    const auto it = tracks_.find(id);
    return it == tracks_.end() ? 0 : it->second.hits;
}

float ObjectTracker::iou(const cv::Rect& a, const cv::Rect& b) {
    cv::Rect inter = a & b;
    float ia = static_cast<float>(inter.area());
    if (ia <= 0.0f) return 0.0f;
    return ia / (static_cast<float>(a.area() + b.area()) - ia);
}

std::vector<int> ObjectTracker::update(const std::vector<cv::Rect>& rects) {
    std::vector<int> ids(rects.size(), -1);

    // 活跃轨迹（含此前丢失的，给它们一次重新关联的机会）
    std::vector<int> alive_ids;
    alive_ids.reserve(tracks_.size());
    for (const auto& [id, tr] : tracks_)
        if (tr.lost < max_lost_) alive_ids.push_back(id);

    // SORT 第 1 步：所有活跃轨迹先用恒速模型预测本帧位置
    std::vector<cv::Rect> pred_boxes(alive_ids.size());
    for (size_t i = 0; i < alive_ids.size(); ++i)
        pred_boxes[i] = tracks_[alive_ids[i]].kf.predict();

    const size_t n_t = alive_ids.size();
    const size_t n_d = rects.size();

    // SORT 第 2 步：IOU 匈牙利匹配（全局最优，不再贪心）
    // 代价 = 1 - IoU；IoU <= iou_thr_ 的配对用大代价禁止
    const double kForbidden = 1e6;
    std::vector<int> tr_match(n_t, -1);   // 轨迹下标 -> 检测下标
    std::vector<int> det_match(n_d, -1);  // 检测下标 -> 轨迹下标
    if (n_t > 0 && n_d > 0) {
        const size_t n = std::max(n_t, n_d);
        std::vector<std::vector<double>> cost(n, std::vector<double>(n, kForbidden));
        for (size_t i = 0; i < n_t; ++i) {
            for (size_t j = 0; j < n_d; ++j) {
                const float v = iou(pred_boxes[i], rects[j]);
                if (v > iou_thr_) cost[i][j] = 1.0 - static_cast<double>(v);
            }
        }
        const std::vector<int> assign = hungarian(cost);
        for (size_t i = 0; i < n_t; ++i) {
            const int j = assign[i];
            if (j >= 0 && j < static_cast<int>(n_d) && cost[i][j] < kForbidden) {
                tr_match[i] = j;
                det_match[j] = static_cast<int>(i);
            }
        }
    }

    // SORT 第 3 步：匹配上的轨迹用检测框做 Kalman 更新
    for (size_t i = 0; i < n_t; ++i) {
        Track& tr = tracks_[alive_ids[i]];
        const int j = tr_match[i];
        if (j >= 0) {
            tr.kf.update(rects[j]);
            tr.hits++;
            tr.lost = 0;
            ids[j] = (tr.hits >= min_hits_) ? tr.id : -1;
        } else {
            tr.lost++;  // 未匹配：保留预测后的状态，等待后续帧重新关联
        }
    }

    // 未匹配检测 → 新建轨迹（hits 从 1 起，本帧不给 ID）
    for (size_t j = 0; j < n_d; ++j) {
        if (det_match[j] >= 0) continue;
        int id = next_id_++;
        Track tr;
        tr.id = id;
        tr.kf.init(rects[j]);
        tr.hits = 1;
        tr.lost = 0;
        tracks_.emplace(id, std::move(tr));
    }

    // 清理长期丢失的轨迹
    for (auto it = tracks_.begin(); it != tracks_.end(); ) {
        if (it->second.lost >= max_lost_) it = tracks_.erase(it);
        else ++it;
    }

    return ids;
}
