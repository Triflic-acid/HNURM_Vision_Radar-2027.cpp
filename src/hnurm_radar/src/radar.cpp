#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <detect_result/msg/robots.hpp>
#include <detect_result/msg/detect_result.hpp>
#include <detect_result/msg/location.hpp>
#include <detect_result/msg/locations.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <yaml-cpp/yaml.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <deque>
#include <chrono>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <mutex>

using namespace std::chrono_literals;

// ==================== DBSCAN 聚类 ====================
class DBSCANCluster {
public:
    DBSCANCluster(float eps, int min_samples) : eps_(eps), min_samples_(min_samples) {}
    std::vector<std::vector<Eigen::Vector3f>> cluster(const pcl::PointCloud<pcl::PointXYZ>& cloud) {
        if (cloud.empty()) return {};
        int n = cloud.size();
        std::vector<int> labels(n, -1);
        int cid = 0;
        for (int i = 0; i < n; ++i) {
            if (labels[i] != -1) continue;
            auto nb = regionQuery(cloud, i);
            if ((int)nb.size() < min_samples_) { labels[i] = -2; continue; }
            labels[i] = cid;
            std::vector<int> seed(nb.begin(), nb.end());
            for (size_t j = 0; j < seed.size(); ++j) {
                int q = seed[j];
                if (labels[q] == -2) labels[q] = cid;
                if (labels[q] != -1) continue;
                labels[q] = cid;
                auto qn = regionQuery(cloud, q);
                if ((int)qn.size() >= min_samples_)
                    for (int nb2 : qn) if (labels[nb2] == -1 || labels[nb2] == -2) seed.push_back(nb2);
            }
            cid++;
        }
        std::vector<std::vector<Eigen::Vector3f>> clusters(cid);
        for (int i = 0; i < n; ++i)
            if (labels[i] >= 0) clusters[labels[i]].emplace_back(cloud[i].x, cloud[i].y, cloud[i].z);
        return clusters;
    }
private:
    float eps_;
    int min_samples_;
    std::vector<int> regionQuery(const pcl::PointCloud<pcl::PointXYZ>& cloud, int idx) {
        std::vector<int> nb;
        const auto& pt = cloud[idx];
        for (size_t i = 0; i < cloud.size(); ++i) {
            float dx = cloud[i].x - pt.x, dy = cloud[i].y - pt.y, dz = cloud[i].z - pt.z;
            if (std::sqrt(dx*dx+dy*dy+dz*dz) <= eps_) nb.push_back(i);
        }
        return nb;
    }
};

// ==================== Kalman_filter_plus 对齐 T-DT ====================
struct KalmanFilterPlus {
    cv::KalmanFilter KF;
    float            last_time = 0;
    std::chrono::steady_clock::time_point timer;
    float            delete_time = 2.0;       // T-DT: 超时阈值
    pcl::PointXY     predict_point;
    struct HistoryPoint {
        double stamp;  // 雷达消息时间戳（秒）
        double recv;   // radar 收到该帧的本地时间（秒），用于图像时间戳缺失时回退
        pcl::PointXY pt;
    };
    std::deque<HistoryPoint> history;      // T-DT: 雷达点时间序列
    std::deque<std::pair<int,int>> detect_history;             // T-DT: (color, number)
    static constexpr int MAX_HISTORY = 20;
    float  detect_r = 1;
    float  car_max_speed = 2.5;
    float  dt_ = 0.1f;
    float  sigma_q_x = 50.0f, sigma_q_y = 50.0f;
    float  sigma_r_x = 0.1f, sigma_r_y = 0.1f;
    bool   has_updated = false;
    int    hits = 1;

    static double recv_sec() {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    KalmanFilterPlus(const pcl::PointXY& input, double stamp)
        : last_time(0), delete_time(2.0f), detect_r(1.0f), car_max_speed(2.5f)
        , dt_(0.1f), sigma_q_x(50.0f), sigma_q_y(50.0f), sigma_r_x(0.1f), sigma_r_y(0.1f)
    {
        predict_point = input;
        timer = std::chrono::steady_clock::now();
        KF.init(4, 2, 0, CV_32F);
        cv::Mat state(4, 1, CV_32F);
        state.at<float>(0) = input.x;
        state.at<float>(1) = 0.0f;
        state.at<float>(2) = input.y;
        state.at<float>(3) = 0.0f;
        KF.statePost = state;
        KF.measurementMatrix = (cv::Mat_<float>(2,4) <<
            1, 0, 0, 0,
            0, 0, 1, 0);
        rebuildMatrices(dt_);          // F / Q 由 dt 生成
        KF.measurementNoiseCov = (cv::Mat_<float>(2,2) << sigma_r_x, 0, 0, sigma_r_y);
        cv::setIdentity(KF.errorCovPost, cv::Scalar::all(1));
        // 新 KF 在构造后、下一次 predict 前可能被同一帧的另一个簇再次 correct；
        // correct() 使用的是 statePre/errorCovPre，必须先把初始先验设为有效值。
        KF.statePre = KF.statePost;
        KF.errorCovPre = KF.errorCovPost;
        has_updated = true;
        history.push_back({stamp, recv_sec(), input});  // T-DT: 使用雷达消息时间戳初始化 history
    }

    // 距上次 predict 的真实秒数（double，不做毫秒取整）
    double get_time() const {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now() - timer).count();
    }

    // 按真实 dt 重建状态转移矩阵 F 与过程噪声协方差 Q。
    // 原来这两个矩阵在构造时按 dt=0.1 固化，predict 却按真实时间推进，
    // 导致预测位移系统性偏差 v*(dt_真实-dt_固化)。
    //
    void rebuildMatrices(float dt) {
        KF.transitionMatrix = (cv::Mat_<float>(4,4) <<
            1, dt, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, dt,
            0, 0, 0, 1);
        KF.processNoiseCov = (cv::Mat_<float>(4,4) <<
            sigma_q_x * dt*dt*dt / 3.0f, sigma_q_x * dt*dt / 2.0f, 0, 0,
            sigma_q_x * dt*dt / 2.0f,    sigma_q_x * dt,            0, 0,
            0, 0, sigma_q_y * dt*dt*dt / 3.0f, sigma_q_y * dt*dt / 2.0f,
            0, 0, sigma_q_y * dt*dt / 2.0f,    sigma_q_y * dt);
    }

    // T-DT: predict
    void update_predict_point() {
        const auto now_tp = std::chrono::steady_clock::now();
        double dt_real = std::chrono::duration<double>(now_tp - timer).count();
        timer = now_tp;

        // 钳制：新建轨迹的首帧间隔、或点云卡顿都会给出异常 dt
        if (!(dt_real > 0.0)) dt_real = static_cast<double>(dt_);
        const double dt_raw = dt_real;
        dt_real = std::clamp(dt_real, 0.02, 0.5);
        dt_ = static_cast<float>(dt_real);

        rebuildMatrices(dt_);          // ← 关键：F / Q 每帧按真实 dt 重建
        auto result = KF.predict();
        last_time += static_cast<float>(dt_raw);  // T-DT: 超时按真实 dt 累加
        predict_point.x = result.at<float>(0);
        predict_point.y = result.at<float>(2);
    }

    bool match(const pcl::PointXY& input) {
        float dx = predict_point.x - input.x;
        float dy = predict_point.y - input.y;
        // T-DT: car_max_speed * dt_ + detect_r
        return std::sqrt(dx*dx + dy*dy) < car_max_speed * dt_ + detect_r;
    }

    // T-DT: KF.correct + 记录雷达点 (绝对时间戳，对齐 T-DT)
    void update(const pcl::PointXY& input, double stamp) {
        cv::Mat meas(2, 1, CV_32F);
        meas.at<float>(0) = input.x;
        meas.at<float>(1) = input.y;
        KF.correct(meas);
        predict_point.x = KF.statePost.at<float>(0);
        predict_point.y = KF.statePost.at<float>(2);
        has_updated = true;
        last_time = 0;
        hits++;
        history.push_back({stamp, recv_sec(), input});
        if (history.size() > MAX_HISTORY) history.pop_front();
    }

    // T-DT 时间匹配: 找 history 中绝对时间最近的点
    //还有小问题 可能导致 身份固化
    void cameraMatch(double stamp, float field_x, float field_y, int color, int number) {
        if (history.empty()) return;
        const double TIME_THRESHOLD = 1.0;
        bool use_source = (stamp > 0.0);
        if (use_source) {
            bool any_source = false;
            for (const auto& h : history) {
                if (h.stamp > 0.0) { any_source = true; break; }
            }
            if (!any_source) use_source = false;
        }
        const double target = use_source ? stamp : recv_sec();
        double best_differ = 1e9;
        pcl::PointXY best_point = history.front().pt;
        for (const auto& h : history) {
            const double t = use_source ? h.stamp : h.recv;
            const double differ = std::abs(t - target);
            if (differ < best_differ) { best_differ = differ; best_point = h.pt; }
        }
        if (best_differ > TIME_THRESHOLD) return;
        float dx = best_point.x - field_x;
        float dy = best_point.y - field_y;
        if (std::sqrt(dx*dx + dy*dy) < detect_r) {
            detect_history.push_back({color, number});
            if (detect_history.size() > MAX_HISTORY)
                detect_history.pop_front();
        }
    }

    int getColor() const {
        if (detect_history.empty()) return 1;
        int red = 0, blue = 0;
        for (auto& [c, n] : detect_history) {
            if (c == 0) blue++;
            else if (c == 2) red++;
        }
        if (red > blue) return 2;
        if (blue > red) return 0;
        auto& [last_c, last_n] = detect_history.back();
        return (last_c == 2) ? 2 : 0;
    }

    int getNumber() const {
        int color = getColor();
        std::map<int, int> num_map;
        for (auto& [c, n] : detect_history) {
            if (c == color) num_map[n]++;
        }
        int best_num = 0, best_cnt = 0;
        for (auto& [n, cnt] : num_map) {
            if (cnt > best_cnt) { best_cnt = cnt; best_num = n; }
        }
        return best_num;
    }
};

// ==================== 主体 Radar 节点 ====================
// 完全对齐 T-DT kalman_filter.cpp
class RadarNode : public rclcpp::Node {
public:
    RadarNode() : Node("RadarNode") {
        RCLCPP_INFO(get_logger(), "RadarNode 启动...");
        auto main_cfg = YAML::LoadFile("configs/main_config.yaml");
        auto det_cfg = YAML::LoadFile("configs/detector_config.yaml");
        std::string mode = main_cfg["camera"]["mode"].as<std::string>("hik");
        my_color_ = main_cfg["global"]["my_color"].as<std::string>("Red");
        debug_publish_all_ = main_cfg["global"]["debug_coordinate_publish"].as<bool>(false);
        labels_ = det_cfg["params"]["labels"].as<std::vector<std::string>>();
        if (mode == "rosbag") {
            lidar_frame_ = main_cfg["camera"]["tf_source_frame"].as<std::string>("livox_frame");
        } else {
            lidar_frame_ = "livox";
        }

        auto converter_file = (mode == "rosbag")
            ? "configs/converter_config_rosbag.yaml"
            : "configs/converter_config.yaml";
        auto converter_cfg = YAML::LoadFile(converter_file);
        auto ext = converter_cfg["calib"]["extrinsic"];
        auto Rd = ext["R"]["data"].as<std::vector<double>>();
        auto Td = ext["T"]["data"].as<std::vector<double>>();
        int rr = ext["R"]["rows"].as<int>(), rc = ext["R"]["cols"].as<int>();
        Eigen::Matrix3d Rm;
        for (int i = 0; i < rr && i < 3; ++i)
            for (int j = 0; j < rc && j < 3; ++j) Rm(i,j) = Rd[i*rc+j];
        Eigen::Vector3d tv(Td[0], Td[1], Td[2]);
        ext_mat_.setIdentity();
        ext_mat_.topLeftCorner<3,3>() = Rm;
        ext_mat_.topRightCorner<3,1>() = tv;
        ext_inv_ = ext_mat_.inverse();

        auto fc = det_cfg["filter"];
        kf_delete_time_ = fc["max_inactive_time"].as<float>(3.0f);
        kf_max_speed_   = fc["max_velocity"].as<float>(2.5f);
        kf_detect_r_    = fc["jump_threshold"].as<float>(1.0f);
        // 地面聚类已迁到 lidar 节点（lidar_clusters），radar 不再持有地面 DBSCAN

        tf_buf_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_lis_ = std::make_shared<tf2_ros::TransformListener>(*tf_buf_);
        rclcpp::QoS qos(rclcpp::KeepLast(3), rmw_qos_profile_sensor_data);
        rclcpp::QoS qr(rclcpp::KeepLast(10)); qr.reliable();

        // 簇质心由 lidar 节点产出（GPU 邻域表 + 原 BFS），map 系，intensity=点数
        sub_pcd_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "lidar_clusters", qr, std::bind(&RadarNode::clusterCb, this, std::placeholders::_1));
        sub_det_ = create_subscription<detect_result::msg::Robots>(
            "detect_result", qos, std::bind(&RadarNode::detectCb, this, std::placeholders::_1));
        sub_other_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "livox/lidar_other", qr, std::bind(&RadarNode::otherCb, this, std::placeholders::_1));
        cluster_air_ = std::make_unique<DBSCANCluster>(kf_air_dbscan_eps_, kf_air_dbscan_min_);
        pub_loc_ = create_publisher<detect_result::msg::Locations>("location", qr);
        if (mode == "rosbag") {
            auto t = main_cfg["camera"]["compressed_image_topic"].as<std::string>("/compressed_image");
            sub_comp_ = create_subscription<sensor_msgs::msg::CompressedImage>(
                t, qos, [this](const sensor_msgs::msg::CompressedImage::SharedPtr msg) { (void)msg; });
        }
        tmr_tf_ = create_wall_timer(1s, std::bind(&RadarNode::onTf, this));
        tmr_stats_ = create_wall_timer(5s, std::bind(&RadarNode::printStats, this));
        RCLCPP_INFO(get_logger(), "RadarNode OK. color=%s labels=%zu", my_color_.c_str(), labels_.size());
    }

private:
    std::string my_color_, lidar_frame_ = "livox_frame";
    bool debug_publish_all_;
    std::vector<std::string> labels_;
    Eigen::Matrix4d ext_mat_, ext_inv_, r2f_, r2f_inv_;
    float kf_delete_time_ = 1.5f;
    float kf_max_speed_   = 2.5f;
    float kf_detect_r_    = 1.0f;

    std::vector<KalmanFilterPlus> KFs_;
    std::mutex kf_mutex_;  // 保护 KFs_，detectCb 和 pcdCb 可能并发访问
    std::vector<std::pair<std::chrono::steady_clock::time_point, detect_result::msg::Location>> last_known_locs_;

    // 视觉缓存：时间戳对齐用
    struct DetectFrame {
        std::chrono::steady_clock::time_point stamp;
        detect_result::msg::Robots::SharedPtr msg;
    };
    std::deque<DetectFrame> detect_cache_;
    std::mutex detect_cache_mutex_;  // T-DT: vector<Kalman_filter_plus> KFs

    // ---- 无人机检测 ----
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_other_;
    std::unique_ptr<DBSCANCluster> cluster_air_;
    std::vector<KalmanFilterPlus> KFs_air_;
    std::mutex kf_air_mutex_;
    static constexpr float kf_air_max_speed_  = 10.0f;
    static constexpr float kf_air_delete_time_ = 3.0f;
    static constexpr float kf_air_detect_r_    = 1.5f;
    static constexpr float kf_air_dbscan_eps_  = 0.3f;
    static constexpr int   kf_air_dbscan_min_  = 5;
    std::unordered_map<KalmanFilterPlus*, char> air_color_cache_;  // per-KF 迟滞颜色

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcd_;
    rclcpp::Subscription<detect_result::msg::Robots>::SharedPtr sub_det_;
    rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_comp_;
    rclcpp::Publisher<detect_result::msg::Locations>::SharedPtr pub_loc_;
    rclcpp::TimerBase::SharedPtr tmr_tf_;
    std::shared_ptr<tf2_ros::Buffer> tf_buf_;
    std::shared_ptr<tf2_ros::TransformListener> tf_lis_;

    // 统计
    rclcpp::TimerBase::SharedPtr tmr_stats_;
    int stat_pcd_frames_ = 0;
    int stat_detect_frames_ = 0;

    std::pair<int,int> parseLabel(const std::string& lab) const {
        if (lab.size() < 2) return {1, -1};
        char prefix = lab[0];
        std::string num_part = lab.substr(1);
        int number = -1;
        for (int i = 0; i < (int)labels_.size(); ++i) {
            if (labels_[i] == num_part) { number = i; break; }
        }
        int color = 1;             // unknown
        if (prefix == 'B') color = 0;      // Blue
        else if (prefix == 'R') color = 2; // Red
        return {color, number};
    }

    int labelToCarId(const std::string& lab) const {
        if (lab.size() < 2) return 0;
        char prefix = lab[0];
        std::string num_part = lab.substr(1);
        int num = 0;
        if (num_part == "S" || num_part == "s") num = 7;
        else if (num_part == "Q" || num_part == "q") num = 5;
        else { try { num = std::stoi(num_part); } catch(...) { return 0; } }
        if (num < 1 || num > 7) return 0;
        // 红方1-7 蓝101-107（与 Python 版一致）
        if (prefix == 'R') {
            return num;          // 红车 1-7
        } else if (prefix == 'B') {
            return 100 + num;    // 蓝车 101-107
        } else if (prefix == 'D') {
            return (my_color_ == "Red") ? 100 + num : num;
        }
        return 0;
    }

    // T-DT: detect_callback — 对每个 KF 做 camera_match
    void detectCb(const detect_result::msg::Robots::SharedPtr msg) {
        stat_detect_frames_++;
        // 立即用 detect 结果对每个 KF 做 cameraMatch
        std::lock_guard<std::mutex> lock(kf_mutex_);
        const double stamp = rclcpp::Time(msg->header.stamp).seconds();
        for (auto& d : msg->detect_results) {
            if (d.label.size() < 2) continue;
            auto [color, number] = parseLabel(d.label);
            if (color == 1 || number < 0) continue;
            for (auto& kf : KFs_) {
                kf.cameraMatch(stamp, d.field_x, d.field_y, color, number);
            }
        }
        // 同时缓存最近 detect 结果，给 pcdCb 做时间对齐参考
        {
            std::lock_guard<std::mutex> lock(detect_cache_mutex_);
            detect_cache_.emplace_back(DetectFrame{std::chrono::steady_clock::now(), msg});
            if (detect_cache_.size() > 5) detect_cache_.pop_front();
        }
    }

    void onTf() {
        try {
            auto tf = tf_buf_->lookupTransform("map", lidar_frame_,
                tf2::TimePointZero, tf2::durationFromSec(0.1));
            r2f_ = tf2::transformToEigen(tf).matrix();
            r2f_inv_ = r2f_.inverse();
        } catch(...) {
            r2f_.setIdentity();
            r2f_inv_.setIdentity();
        }
    }

    void printStats() {
        int vis_cnt = 0, lidar_cnt = 0, fusion_cnt = 0, published_cnt = 0;
        std::lock_guard<std::mutex> lock(kf_mutex_);
        for (auto& kf : KFs_) {
            if (!kf.detect_history.empty()) vis_cnt++;
            if (kf.has_updated) lidar_cnt++;
            if (!kf.detect_history.empty() && kf.has_updated) fusion_cnt++;
            // 与发布逻辑完全一致
            if (!kf.detect_history.empty()) {
                int color  = kf.getColor();
                int number = kf.getNumber();
                if (color == 0 || color == 2) {
                    if (number >= 0 && number < (int)labels_.size()) {
                        std::string label = (color == 0 ? "B" : "R") + labels_[number];
                        int cid = labelToCarId(label);
                        if (cid != 0) {
                            bool enemy = false, my7 = false;
                            if (my_color_ == "Red") {
                                enemy = (cid >= 100);
                                my7   = (cid == 7);
                            } else {
                                enemy = (cid < 100 && cid > 0);
                                my7   = (cid == 107);
                            }
                            if (debug_publish_all_ || enemy || my7) published_cnt++;
                        }
                    }
                }
            }
        }
        RCLCPP_INFO(get_logger(),
            "[轨迹统计] KF:%zu  视觉:%d  点云:%d  融合:%d  发布:%d  pcd帧:%d  detect帧:%d",
            KFs_.size(), vis_cnt, lidar_cnt, fusion_cnt, published_cnt,
            stat_pcd_frames_, stat_detect_frames_);
        stat_pcd_frames_ = 0;
        stat_detect_frames_ = 0;
    }

    // 将无人机 KF 追加到 Locations 消息
    //新赛季没用了 后面在删除
    void appendAirLocations(detect_result::msg::Locations& lm) {
        std::lock_guard<std::mutex> lock(kf_air_mutex_);
        for (auto& kf : KFs_air_) {
            if (kf.hits < 3) continue;
            float x = kf.predict_point.x;
            float y = kf.predict_point.y;
            // 过滤漂出场外的杂点 KF
            if (x < -2.0f || x > 30.0f || y < -2.0f || y > 17.0f) continue;
            detect_result::msg::Location loc;
            loc.x  = std::clamp(x, -2.0f, 30.0f);
            loc.y  = std::clamp(y, -2.0f, 17.0f);
            loc.z  = 2.0f;
            // per-KF 迟滞: x<13.5→Red, x>14.5→Blue, 中间保持
            char& c = air_color_cache_[&kf];
            if (x < 13.5f)       c = 'R';
            else if (x > 14.5f)  c = 'B';
            else if (!c)         c = (x < 14.0f) ? 'R' : 'B';  // 首次进入死区
            if (c == 'R') { loc.id = 6;   loc.label = "Red";  }
            else          { loc.id = 106; loc.label = "Blue"; }
            lm.locs.push_back(loc);
        }
    }

    // T-DT: callback — 点云主处理，严格对齐每一行
    // 聚类结果回调：lidar 已给出 map 系簇质心，radar 只做 EKF（不再做聚类）
    void clusterCb(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
        stat_pcd_frames_++;
        const double stamp = rclcpp::Time(msg->header.stamp).seconds();
        // 清空 detect 缓存（detectCb 已经做了 cameraMatch）
        {
            std::lock_guard<std::mutex> lock(detect_cache_mutex_);
            if (!detect_cache_.empty()) {
                // 保留最近一帧作为参考
                while (detect_cache_.size() > 1) detect_cache_.pop_front();
            }
        }
        std::vector<pcl::PointXY> points;
        points.reserve(static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height));
        sensor_msgs::PointCloud2ConstIterator<float> it_x(*msg, "x");
        sensor_msgs::PointCloud2ConstIterator<float> it_y(*msg, "y");
        for (; it_x != it_x.end(); ++it_x, ++it_y) {
            pcl::PointXY pt;
            pt.x = *it_x;      // 已是 map 系
            pt.y = *it_y;
            points.push_back(pt);
        }
        // ===== 单次加锁：predict → match(可选) → cleanup → publish =====
        // 即使无雷达聚类点，仍需 predict + cleanup + publish
        auto lm = std::make_unique<detect_result::msg::Locations>();
        {
            std::lock_guard<std::mutex> lock(kf_mutex_);

            // Step 1: 始终对所有 KF 做 predict
            for (auto& kf : KFs_) {
                kf.update_predict_point();
                kf.has_updated = false;
            }

            // Step 2: 仅当有雷达聚类点时做 match + update（T-DT：逐点匹配，多点可更新同一 KF）
            if (!points.empty()) {
                for (const auto& pt : points) {
                    std::vector<int> match_indices;
                    for (int i = 0; i < (int)KFs_.size(); ++i) {
                        if (KFs_[i].match(pt)) match_indices.push_back(i);
                    }
                    if (match_indices.empty()) {
                        KalmanFilterPlus kf(pt, stamp);
                        kf.delete_time   = kf_delete_time_;
                        kf.car_max_speed = kf_max_speed_;
                        kf.detect_r      = kf_detect_r_;
                        KFs_.push_back(kf);
                    } else {
                        int best_i = match_indices[0];
                        float best_d = std::hypot(KFs_[best_i].predict_point.x - pt.x,
                                                  KFs_[best_i].predict_point.y - pt.y);
                        for (size_t j = 1; j < match_indices.size(); ++j) {
                            float d = std::hypot(KFs_[match_indices[j]].predict_point.x - pt.x,
                                                 KFs_[match_indices[j]].predict_point.y - pt.y);
                            if (d < best_d) { best_d = d; best_i = match_indices[j]; }
                        }
                        KFs_[best_i].update(pt, stamp);
                    }
                }
            }

            // Step 3: 清理超时 KF，删除前记录最后坐标
            for (int i = (int)KFs_.size() - 1; i >= 0; --i) {
                if (KFs_[i].last_time > KFs_[i].delete_time) {
                    if (!KFs_[i].detect_history.empty()) {
                        int c = KFs_[i].getColor();
                        int n = KFs_[i].getNumber();
                        if ((c == 0 || c == 2) && n >= 0 && n < (int)labels_.size()) {
                            detect_result::msg::Location loc;
                            loc.x = std::clamp(KFs_[i].predict_point.x, -2.0f, 30.0f);
                            loc.y = std::clamp(KFs_[i].predict_point.y, -2.0f, 17.0f);
                            loc.z = 0.0f;
                            std::string lbl = (c == 0 ? "B" : "R") + labels_[n];
                            loc.id = -labelToCarId(lbl);  // 负原id标记最后已知
                            loc.label = (c == 2) ? "Red" : "Blue";
                            last_known_locs_.push_back({std::chrono::steady_clock::now(), loc});
                        }
                    }
                    KFs_.erase(KFs_.begin() + i);
                }
            }
            // 清理超过 10 秒的最后已知位置
            auto now = std::chrono::steady_clock::now();
            last_known_locs_.erase(
                std::remove_if(last_known_locs_.begin(), last_known_locs_.end(),
                    [&](auto& p) { return std::chrono::duration<double>(now - p.first).count() > 10.0; }),
                last_known_locs_.end());

            // Step 4: 与 T-DT 一致，同 cid 的多个 KF 按 KF 顺序后写覆盖
            std::map<int, const KalmanFilterPlus*> best_per_cid;
            for (auto& kf : KFs_) {
                if (kf.detect_history.empty()) continue;
                int color  = kf.getColor();
                int number = kf.getNumber();
                if (number < 0 || number >= (int)labels_.size()) continue;
                std::string label;
                if (color == 0)      label = "B" + labels_[number];
                else if (color == 2) label = "R" + labels_[number];
                else continue;
                int cid = labelToCarId(label);
                if (cid == 0) continue;
                bool enemy = false, my7 = false;
                if (my_color_ == "Red") {
                    enemy = (cid >= 100);
                    my7   = (cid == 7);
                } else {
                    enemy = (cid < 100 && cid > 0);
                    my7   = (cid == 107);
                }
                if (!(debug_publish_all_ || enemy || my7)) continue;
                best_per_cid[cid] = &kf;
            }
            for (auto& [cid, kf] : best_per_cid) {
                detect_result::msg::Location loc;
                loc.x  = std::clamp(kf->predict_point.x, -2.0f, 30.0f);
                loc.y  = std::clamp(kf->predict_point.y, -2.0f, 17.0f);
                loc.z  = 0.0f;
                loc.id = cid;
                loc.label = (kf->getColor() == 2) ? "Red" : "Blue";
                lm->locs.push_back(loc);
            }
            // 追加已消失 KF 的最后已知位置（跳过已被 live KF 覆盖的 id）
            for (auto& [t, loc] : last_known_locs_) {
                if (best_per_cid.find(-loc.id) != best_per_cid.end()) continue;
                lm->locs.push_back(loc);
            }
        }  // 单次锁结束
        appendAirLocations(*lm);
        if (!lm->locs.empty()) pub_loc_->publish(std::move(lm));
    }

    // ---- 无人机回调：聚类 → KF 跟踪 → 发布 ----
    void otherCb(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
        const double stamp = rclcpp::Time(msg->header.stamp).seconds();
        pcl::PointCloud<pcl::PointXYZ> cloud;
        pcl::fromROSMsg(*msg, cloud);
        if (cloud.empty()) return;

        // DBSCAN 聚类
        auto clus = cluster_air_->cluster(cloud);
        std::vector<pcl::PointXY> points;
        for (auto& pts : clus) {
            if (pts.empty()) continue;
            Eigen::Vector3f center(0, 0, 0);
            for (auto& p : pts) center += p;
            center /= pts.size();
            Eigen::Vector4d h(center(0), center(1), center(2), 1);
            auto w = r2f_ * h;
            pcl::PointXY pt;
            pt.x = w(0); pt.y = w(1);
            // 过滤场外杂点（margin ±2m）
            if (pt.x < -2.0f || pt.x > 30.0f || pt.y < -2.0f || pt.y > 17.0f) continue;
            points.push_back(pt);
        }
        if (points.empty()) return;

        // 更新无人机 KF
        {
            std::lock_guard<std::mutex> lock(kf_air_mutex_);

            for (auto& kf : KFs_air_) {
                kf.update_predict_point();
                kf.has_updated = false;
            }
            for (auto& pt : points) {
                std::vector<int> match_indices;
                for (int i = 0; i < (int)KFs_air_.size(); ++i) {
                    if (KFs_air_[i].match(pt)) match_indices.push_back(i);
                }
                if (match_indices.empty()) {
                    KalmanFilterPlus kf(pt, stamp);
                    kf.delete_time   = kf_air_delete_time_;
                    kf.car_max_speed = kf_air_max_speed_;
                    kf.detect_r      = kf_air_detect_r_;
                    KFs_air_.push_back(kf);
                } else {
                    int best_i = match_indices[0];
                    float best_d = std::hypot(KFs_air_[best_i].predict_point.x - pt.x,
                                              KFs_air_[best_i].predict_point.y - pt.y);
                    for (size_t j = 1; j < match_indices.size(); ++j) {
                        float d = std::hypot(KFs_air_[match_indices[j]].predict_point.x - pt.x,
                                             KFs_air_[match_indices[j]].predict_point.y - pt.y);
                        if (d < best_d) { best_d = d; best_i = match_indices[j]; }
                    }
                    KFs_air_[best_i].update(pt, stamp);
                }
            }
            for (int i = (int)KFs_air_.size() - 1; i >= 0; --i) {
                if (KFs_air_[i].last_time > KFs_air_[i].delete_time) {
                    air_color_cache_.erase(&KFs_air_[i]);
                    KFs_air_.erase(KFs_air_.begin() + i);
                }
            }
        }

    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<RadarNode>());
    rclcpp::shutdown();
    return 0;
}
