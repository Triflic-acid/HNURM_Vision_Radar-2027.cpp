#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <detect_result/msg/location.hpp>
#include <detect_result/msg/locations.hpp>
#include <cv_bridge/cv_bridge.h>
#include <yaml-cpp/yaml.h>
#include <opencv2/opencv.hpp>
#include <mutex>
#include <thread>
#include <chrono>

using namespace std::chrono_literals;

class DisplayPanel : public rclcpp::Node {
public:
    DisplayPanel() : Node("display_panel") {
        RCLCPP_INFO(get_logger(), "Display Panel Node is running");

        auto main_cfg = YAML::LoadFile("configs/main_config.yaml");
        auto scene_name = main_cfg["global"]["scene"].as<std::string>("competition");
        auto scenes = main_cfg["scenes"];
        auto scene = scenes[scene_name];

        field_w_ = scene["field_width"].as<float>(28.0f);
        field_h_ = scene["field_height"].as<float>(15.0f);
        map_px_w_ = static_cast<int>(field_w_ * 100);
        map_px_h_ = static_cast<int>(field_h_ * 100);

        std::string std_map_rel = scene["std_map"].as<std::string>("source/maps/competition_2026/std_map.png");
        std::string map_path;
        if (std_map_rel[0] == '/') {
            map_path = std_map_rel;
        } else {
            std::string root = "/home/mm/HNURM_Vision_Radar_2027/HNURM_Vision_Radar-2027.cpp";
            map_path = root + "/" + std_map_rel;
        }

        map_img_ = cv::imread(map_path);
        if (map_img_.empty()) {
            RCLCPP_WARN(get_logger(), "无法加载地图: %s，使用空白图", map_path.c_str());
            map_img_ = cv::Mat(map_px_h_, map_px_w_, CV_8UC3, cv::Scalar(240, 240, 240));
        } else {
            cv::resize(map_img_, map_img_, cv::Size(map_px_w_, map_px_h_));
        }

        rclcpp::QoS qos(rclcpp::KeepLast(10));
        qos.reliable();

        sub_location_ = create_subscription<detect_result::msg::Locations>(
            "location", qos,
            std::bind(&DisplayPanel::locationCb, this, std::placeholders::_1));
        sub_sentry_ = create_subscription<detect_result::msg::Locations>(
            "sentry_targets", qos,
            std::bind(&DisplayPanel::sentryCb, this, std::placeholders::_1));
        // AI 模型 NAV (ai_decision 输出, 与规则 NAV 对比显示)
        sub_ai_nav_ = create_subscription<detect_result::msg::Locations>(
            "ai_nav", qos,
            std::bind(&DisplayPanel::aiNavCb, this, std::placeholders::_1));

        rclcpp::QoS pub_qos(rclcpp::KeepLast(1));
        pub_qos.reliable();
        pub_map_view_ = create_publisher<sensor_msgs::msg::Image>("/map_view", pub_qos);

        cv::namedWindow("map", cv::WINDOW_NORMAL);
        cv::resizeWindow("map", 800, 471);

        display_thread_ = std::thread(&DisplayPanel::displayLoop, this);
    }

    ~DisplayPanel() {
        running_ = false;
        if (display_thread_.joinable()) display_thread_.join();
        cv::destroyAllWindows();
    }

private:
    void locationCb(const detect_result::msg::Locations::SharedPtr msg) {
        std::lock_guard<std::mutex> l(mtx_);
        latest_locs_ = *msg;
    }
    void sentryCb(const detect_result::msg::Locations::SharedPtr msg) {
        std::lock_guard<std::mutex> l(sentry_mtx_);
        sentry_locs_ = *msg;
    }
    void aiNavCb(const detect_result::msg::Locations::SharedPtr msg) {
        std::lock_guard<std::mutex> l(ai_nav_mtx_);
        ai_nav_locs_ = *msg;
    }

    void drawRobotMarker(cv::Mat& img, int xx, int yy, const cv::Scalar& color, bool is_air, float z) {
        if (is_air) {
            cv::Scalar air_color(0, 255, 0);
            std::vector<cv::Point> pts = {
                {xx, yy - 50}, {xx + 50, yy}, {xx, yy + 50}, {xx - 50, yy}
            };
            cv::polylines(img, pts, true, air_color, 3);
            cv::circle(img, cv::Point(xx, yy), 5, air_color, -1);
            char buf[64];
            snprintf(buf, sizeof(buf), "h=%.1fm", z);
            cv::putText(img, buf, cv::Point(xx + 55, yy + 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
        } else {
            cv::circle(img, cv::Point(xx, yy), 60, color, 4);
        }
    }

    void displayLoop() {
        int pub_counter = 0;
        const int PUB_EVERY_N = 5;

        while (rclcpp::ok() && running_) {
            detect_result::msg::Locations locs_copy, sentry_copy, ai_nav_copy;
            {
                std::lock_guard<std::mutex> l(mtx_);
                locs_copy = latest_locs_;
            }
            {
                std::lock_guard<std::mutex> l(sentry_mtx_);
                sentry_copy = sentry_locs_;
            }
            {
                std::lock_guard<std::mutex> l(ai_nav_mtx_);
                ai_nav_copy = ai_nav_locs_;
            }

            cv::Mat show_map = map_img_.clone();

            for (const auto& loc : locs_copy.locs) {
                float x = loc.x;
                float y = loc.y;
                float z = loc.z;
                bool is_last_known = (loc.id < 0);

                int xx = static_cast<int>(x * 100);
                int yy = map_px_h_ - static_cast<int>(y * 100);

                bool is_air = (loc.id == 6 || loc.id == 106 ||
                              (loc.id >= 600 && loc.id < 700) ||
                              (loc.id >= 1600 && loc.id < 1700));
                std::string air_suffix = is_air ? " UAV" : "";

                cv::Scalar color;
                if (is_last_known) {
                    color = cv::Scalar(128, 128, 128);  // 灰色：已消失
                } else if (loc.label == "Red") {
                    color = cv::Scalar(0, 0, 255);
                } else if (loc.label == "Blue") {
                    color = cv::Scalar(255, 0, 0);
                } else {
                    color = cv::Scalar(128, 128, 128);
                }

                char label_text[64];
                if (is_last_known) {
                    snprintf(label_text, sizeof(label_text), "%d", -loc.id);
                } else if (loc.label == "Red" || loc.label == "Blue") {
                    snprintf(label_text, sizeof(label_text), "%d%s", loc.id, air_suffix.c_str());
                } else {
                    snprintf(label_text, sizeof(label_text), "null");
                }

                char coord_text[32];
                snprintf(coord_text, sizeof(coord_text), "%.1f,%.1f", x, y);

                cv::putText(show_map, label_text, cv::Point(xx - 15, yy + 10),
                            cv::FONT_HERSHEY_SIMPLEX, 2, color, 4);
                if (!is_last_known) {
                    cv::putText(show_map, coord_text, cv::Point(xx, yy - 60),
                                cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 4);
                }

                if (is_last_known) {
                    // 虚线圆 + X 标记：已消失
                    cv::circle(show_map, cv::Point(xx, yy), 50, color, 2);
                    cv::line(show_map, cv::Point(xx - 30, yy - 30), cv::Point(xx + 30, yy + 30), color, 3);
                    cv::line(show_map, cv::Point(xx + 30, yy - 30), cv::Point(xx - 30, yy + 30), color, 3);
                } else if (loc.label == "Red" || loc.label == "Blue") {
                    drawRobotMarker(show_map, xx, yy, color, is_air, z);
                } else {
                    cv::circle(show_map, cv::Point(xx, yy), 60, color, 4);
                }
            }

            // ---- 哨兵决策标记 ----
            // 先找哨兵位置 + PATH 点
            int sentry_px = map_px_w_ / 2, sentry_py = map_px_h_ / 2;
            int atk_px = -1, atk_py = -1;
            std::vector<cv::Point> path_pts;
            for (const auto& loc : sentry_copy.locs) {
                if (loc.label == "SENTRY") {
                    sentry_px = static_cast<int>(loc.x * 100);
                    sentry_py = map_px_h_ - static_cast<int>(loc.y * 100);
                } else if (loc.label == "ATTACK") {
                    atk_px = static_cast<int>(loc.x * 100);
                    atk_py = map_px_h_ - static_cast<int>(loc.y * 100);
                } else if (loc.label == "PATH") {
                    path_pts.push_back({static_cast<int>(loc.x * 100),
                                        map_px_h_ - static_cast<int>(loc.y * 100)});
                }
            }
            // 画路径线: 哨兵 → PATH → 攻击目标
            if (!path_pts.empty()) {
                path_pts.insert(path_pts.begin(), cv::Point(sentry_px, sentry_py));
                if (atk_px >= 0) path_pts.push_back(cv::Point(atk_px, atk_py));
                for (size_t pi = 1; pi < path_pts.size(); ++pi)
                    cv::line(show_map, path_pts[pi-1], path_pts[pi], cv::Scalar(255, 100, 0), 3);
            }
            for (const auto& loc : sentry_copy.locs) {
                float x = loc.x, y = loc.y;
                int xx = static_cast<int>(x * 100);
                int yy = map_px_h_ - static_cast<int>(y * 100);

                // ---- 警戒方向箭头 ----
                if (loc.label == "ALERT") {
                    cv::Scalar yellow(0, 255, 255);
                    cv::arrowedLine(show_map, cv::Point(sentry_px, sentry_py),
                                    cv::Point(xx, yy), yellow, 3);
                // ---- 哨兵位置 ----
                } else if (loc.label == "SENTRY") {
                    cv::Scalar white(255, 255, 255);
                    cv::circle(show_map, cv::Point(xx, yy), 15, white, -1);
                    cv::putText(show_map, "S", cv::Point(xx - 8, yy + 8),
                                cv::FONT_HERSHEY_SIMPLEX, 0.6, white, 2);
                // ---- 模式标签 (id=902) ----
                } else if (loc.id == 902) {
                    cv::Scalar c = (loc.label == "DEF") ? cv::Scalar(0, 255, 255)
                                                         : cv::Scalar(0, 0, 255);
                    cv::putText(show_map, loc.label, cv::Point(xx - 20, yy),
                                cv::FONT_HERSHEY_SIMPLEX, 1.2, c, 3);
                // ---- NAV 导航点 (id=801 或 label=NAV) ----
                } else if (loc.id == 801 || loc.label == "NAV") {
                    cv::Scalar green(0, 255, 0);
                    std::vector<cv::Point> diamond = {
                        {xx, yy - 25}, {xx + 25, yy}, {xx, yy + 25}, {xx - 25, yy}
                    };
                    cv::polylines(show_map, diamond, true, green, 3);
                    if (loc.id == 801) {
                        cv::putText(show_map, loc.label, cv::Point(xx + 20, yy),
                                    cv::FONT_HERSHEY_SIMPLEX, 0.7, green, 2);
                    }
                }
            }
            // ---- AI 模型 NAV (ai_decision, 橙色菱形对比) ----
            for (const auto& loc : ai_nav_copy.locs) {
                float x = loc.x, y = loc.y;
                int xx = static_cast<int>(x * 100);
                int yy = map_px_h_ - static_cast<int>(y * 100);
                cv::Scalar orange(0, 165, 255);
                std::vector<cv::Point> diamond = {
                    {xx, yy - 30}, {xx + 30, yy}, {xx, yy + 30}, {xx - 30, yy}
                };
                cv::polylines(show_map, diamond, true, orange, 3);
                cv::putText(show_map, "AI-NAV", cv::Point(xx + 25, yy),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, orange, 2);
            }

            cv::imshow("map", show_map);
            cv::waitKey(16);

            pub_counter++;
            if (pub_counter >= PUB_EVERY_N) {
                pub_counter = 0;
                try {
                    cv::Mat small;
                    cv::resize(show_map, small, cv::Size(show_map.cols / 2, show_map.rows / 2));
                    auto img_msg = cv_bridge::CvImage(
                        std_msgs::msg::Header(), "bgr8", small).toImageMsg();
                    img_msg->header.stamp = this->now();
                    img_msg->header.frame_id = "map";
                    pub_map_view_->publish(*img_msg);
                } catch (const std::exception& e) {
                    RCLCPP_WARN_THROTTLE(get_logger(), *this->get_clock(), 5000,
                                         "发布小地图失败: %s", e.what());
                }
            }

            std::this_thread::sleep_for(66ms);  // ~15fps
        }
    }

    // ---------- 成员变量 ----------
    float field_w_, field_h_;
    int map_px_w_, map_px_h_;
    cv::Mat map_img_;

    detect_result::msg::Locations latest_locs_;
    detect_result::msg::Locations sentry_locs_;
    detect_result::msg::Locations ai_nav_locs_;
    std::mutex mtx_;
    std::mutex sentry_mtx_;
    std::mutex ai_nav_mtx_;

    rclcpp::Subscription<detect_result::msg::Locations>::SharedPtr sub_location_;
    rclcpp::Subscription<detect_result::msg::Locations>::SharedPtr sub_sentry_;
    rclcpp::Subscription<detect_result::msg::Locations>::SharedPtr sub_ai_nav_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_map_view_;

    std::thread display_thread_;
    bool running_ = true;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<DisplayPanel>();
    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
    exec.add_node(node);
    exec.spin();
    rclcpp::shutdown();
    return 0;
}
