#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <cv_bridge/cv_bridge.h>
#include <detect_result/msg/robots.hpp>
#include <detect_result/msg/detect_result.hpp>

#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>
#include <nlohmann/json.hpp>

#include <thread>
#include <mutex>
#include <deque>
#include <unordered_map>
#include <map>
#include <condition_variable>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <cstring>
#include <cmath>
#include <atomic>

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include "hnurm_radar/infer.hpp"
#include "hnurm_radar/HomographyTransformer.hpp"
#include "hnurm_radar/tracker.hpp"

using namespace std::chrono_literals;

class DetectorNode : public rclcpp::Node {
    struct DisplayTask {
        cv::Mat frame;
        std::vector<InferArmor> armors;
        std::vector<std::pair<float, float>> coords;
        std::vector<InferDart> darts;   // stage_dart 飞镖闸门检测结果
    };
    struct FrameItem {
        cv::Mat frame;
        rclcpp::Time stamp;  // 图像帧时间戳（来自输入消息 header）
    };

public:
    DetectorNode() : Node("detector") {
        RCLCPP_INFO(get_logger(), "CWD: %s", std::filesystem::current_path().string().c_str());

        YAML::Node det_cfg = YAML::LoadFile("configs/detector_config.yaml");
        YAML::Node main_cfg = YAML::LoadFile("configs/main_config.yaml");

        my_color_ = main_cfg["global"]["my_color"].as<std::string>("Red");
        camera_mode_ = main_cfg["camera"]["mode"].as<std::string>("hik");

        std::string stage1_path = det_cfg["path"]["stage_one_path"].as<std::string>();
        std::string stage2_path = det_cfg["path"]["stage_two_path"].as<std::string>();
        std::string stage3_path = det_cfg["path"]["stage_three_path"].as<std::string>();
        std::string stage_dart_path = det_cfg["path"]["stage_dart_path"].as<std::string>();
        
        conf_car_   = det_cfg["params"]["stage_one_conf"].as<float>();
        conf_armor_ = det_cfg["params"]["stage_two_conf"].as<float>();
        labels_ = det_cfg["params"]["labels"].as<std::vector<std::string>>();
        conf_dart_ = det_cfg["params"]["stage_dart_conf"].as<float>();
        dart_labels_ = det_cfg["params"]["stage_dart_labels"].as<std::vector<std::string>>();

        // 初始化推理引擎
        infer_engine_ = std::make_unique<InferEngine>(stage1_path, stage2_path, stage3_path,
                                                      stage_dart_path,
                                                      conf_car_, conf_armor_, labels_,
                                                      conf_dart_, dart_labels_);

        // 透视变换
        std::string calib_json = "configs/perspective_calib.json";
        std::string mask_img_path = "source/maps/competition_2026/pfa_map_mask_2025.jpg";
        homography_ = std::make_shared<HomographyTransformer>(calib_json, mask_img_path);
    obj_tracker_ = std::make_unique<ObjectTracker>(0.3f, 30, 3);

        // 小地图
        std::string scene = main_cfg["global"]["scene"].as<std::string>("competition");
        std::string minimap_rel = main_cfg["scenes"][scene]["pfa_map"].as<std::string>();
        if (!minimap_rel.empty()) {
            minimap_img_ = cv::imread(minimap_rel);
            if (minimap_img_.empty()) {
                RCLCPP_WARN(get_logger(), "小地图加载失败: %s", minimap_rel.c_str());
            } else {
                cv::namedWindow("MiniMap", cv::WINDOW_NORMAL);
                cv::resizeWindow("MiniMap", 800, 471);
            }
        }

        cv::namedWindow("Detector", cv::WINDOW_NORMAL);
        cv::resizeWindow("Detector", 1280, 720);

        rclcpp::QoS qos(rclcpp::KeepLast(3), rmw_qos_profile_sensor_data);

        if (camera_mode_ == "hik") {
            init_hik_shared_memory();
            hik_thread_ = std::thread(&DetectorNode::hik_worker, this);
        } else {
            if (camera_mode_ == "rosbag") {
                std::string topic = main_cfg["camera"]["compressed_image_topic"].as<std::string>("/compressed_image");
                sub_compressed_ = create_subscription<sensor_msgs::msg::CompressedImage>(
                    topic, qos, std::bind(&DetectorNode::compressed_callback, this, std::placeholders::_1));
            } else {
                sub_image_ = create_subscription<sensor_msgs::msg::Image>(
                    "image", qos, std::bind(&DetectorNode::image_callback, this, std::placeholders::_1));
            }
            for (int i = 0; i < 1; ++i) {
                decode_threads_.emplace_back(&DetectorNode::decode_worker, this);
            }
        }

        pub_result_ = create_publisher<detect_result::msg::Robots>("detect_result", qos);
        pub_view_   = create_publisher<sensor_msgs::msg::Image>("detect_view", qos);

        timer_ = create_wall_timer(5s, std::bind(&DetectorNode::print_stats, this));

        process_thread_ = std::thread(&DetectorNode::process_loop, this);
        display_thread_ = std::thread(&DetectorNode::display_loop, this);
    }

    ~DetectorNode() {
        stop_hik_ = true;
        if (hik_thread_.joinable()) hik_thread_.join();
        release_hik_shared_memory();

        stop_decode_ = true;
        decode_cv_.notify_all();
        for (auto& t : decode_threads_) if (t.joinable()) t.join();

        stop_process_ = true;
        process_cv_.notify_all();
        if (process_thread_.joinable()) process_thread_.join();

        stop_display_ = true;
        display_cv_.notify_all();
        if (display_thread_.joinable()) display_thread_.join();
    }

private:
    // ---------- Hik 共享内存 ----------
    void init_hik_shared_memory() {
        const char* shm_name = "/hik_camera";
        int fd = shm_open(shm_name, O_RDONLY, 0666);
        if (fd < 0) {
            RCLCPP_ERROR(get_logger(), "shm_open failed: %s", strerror(errno));
            return;
        }
        size_t header_size = sizeof(int32_t)*2 + sizeof(uint32_t) + sizeof(int64_t);
        void* p = mmap(nullptr, header_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            RCLCPP_ERROR(get_logger(), "mmap header failed");
            return;
        }
        int w = *reinterpret_cast<int32_t*>((uint8_t*)p);
        int h = *reinterpret_cast<int32_t*>((uint8_t*)p + 4);
        munmap(p, header_size);

        if (w <= 0 || h <= 0) {
            RCLCPP_ERROR(get_logger(), "Invalid shared memory size: %dx%d", w, h);
            return;
        }

        uint32_t encoding_len = 4;  // "bgr8"
        shm_size_ = header_size + sizeof(uint32_t) + encoding_len + w * h * 3;

        fd = shm_open(shm_name, O_RDONLY, 0666);
        shm_ptr_ = mmap(nullptr, shm_size_, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (shm_ptr_ == MAP_FAILED) {
            RCLCPP_ERROR(get_logger(), "mmap full failed");
            shm_ptr_ = nullptr;
            return;
        }

        hik_img_width_ = w;
        hik_img_height_ = h;
        last_frame_index_ = 0xFFFFFFFF;
        RCLCPP_INFO(get_logger(), "Hik shared memory ready: %dx%d", w, h);
    }

    void release_hik_shared_memory() {
        if (shm_ptr_ && shm_ptr_ != MAP_FAILED) {
            munmap(shm_ptr_, shm_size_);
            shm_ptr_ = nullptr;
        }
    }

    void hik_worker() {
        while (rclcpp::ok() && !stop_hik_) {
            if (!shm_ptr_) {
                std::this_thread::sleep_for(10ms);
                continue;
            }
            auto* header = static_cast<uint8_t*>(shm_ptr_);
            uint32_t frame_idx = *reinterpret_cast<uint32_t*>(header + 8);
            if (frame_idx != last_frame_index_) {
                last_frame_index_ = frame_idx;
                auto t_read_start = std::chrono::steady_clock::now();

                size_t header_sz = sizeof(int32_t)*2 + sizeof(uint32_t) + sizeof(int64_t);
                size_t enc_sz = sizeof(uint32_t) + 4;
                uint8_t* img_data = header + header_sz + enc_sz;
                cv::Mat img(hik_img_height_, hik_img_width_, CV_8UC3, img_data);
                if (!img.empty()) {
                    cv::Mat cloned = img.clone();
                    auto t_read_end = std::chrono::steady_clock::now();
                    double read_ms = std::chrono::duration<double, std::milli>(t_read_end - t_read_start).count();

                    {
                        std::lock_guard<std::mutex> lock(process_mutex_);
                        process_queue_.push_back(FrameItem{std::move(cloned), this->now()});
                    }
                    process_cv_.notify_one();

                    hik_read_time_ += read_ms;
                    hik_read_count_++;
                }
            }
            std::this_thread::sleep_for(1ms);
        }
    }

    
    // ---------- 回调函数（非 hik 模式）----------
    void compressed_callback(const sensor_msgs::msg::CompressedImage::SharedPtr msg) {
        {
            std::lock_guard<std::mutex> lock(decode_mutex_);
            decode_queue_.push_back(msg);
        }
        decode_cv_.notify_one();
    }

    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
        cv::Mat frame = cv_bridge::toCvCopy(msg, "bgr8")->image;
        if (!frame.empty()) {
            std::lock_guard<std::mutex> lock(process_mutex_);
            process_queue_.push_back(FrameItem{std::move(frame), rclcpp::Time(msg->header.stamp)});
            process_cv_.notify_one();
        }
    }

    // ---------- 解码工作线程 ----------
    void decode_worker() {
        while (rclcpp::ok() && !stop_decode_) {
            std::unique_lock<std::mutex> lock(decode_mutex_);
            decode_cv_.wait(lock, [this] { return !decode_queue_.empty() || stop_decode_; });
            if (stop_decode_) break;
            auto msg = std::move(decode_queue_.front());
            decode_queue_.pop_front();
            lock.unlock();

            const rclcpp::Time stamp(msg->header.stamp);
            cv::Mat frame = cv::imdecode(cv::Mat(msg->data), cv::IMREAD_COLOR);
            if (!frame.empty()) {
                std::lock_guard<std::mutex> plock(process_mutex_);
                process_queue_.push_back(FrameItem{std::move(frame), stamp});
                process_cv_.notify_one();
            }
        }
    }

    // ---------- 主处理线程 ----------
    void process_loop() {
        while (rclcpp::ok() && !stop_process_) {
            FrameItem item;
            {
                std::unique_lock<std::mutex> lock(process_mutex_);
                // 先检查队列是否有帧
                if (process_queue_.empty()) {
                    // 没有帧就释放锁等 notify，但设 2ms 超时防止死等
                    process_cv_.wait_for(lock, 2ms);
                }
                if (process_queue_.empty()) {
                    continue;
                }
                // 取最新帧，丢弃积压的旧帧
                item = std::move(process_queue_.back());
                process_queue_.clear();
            }
            process_frame(item.frame, item.stamp);
        }
    }

    // ---------- 核心处理 ----------
    void process_frame(cv::Mat frame, const rclcpp::Time& stamp) {
        auto t_total = std::chrono::steady_clock::now();

        // 调用推理引擎
        auto armors = infer_engine_->infer(frame);

        // 获取车辆框(原图坐标)用于绘制
        const auto& car_boxes = infer_engine_->getLastCarBoxes();

        // ===== stage_dart 飞镖闸门：主状态取置信度最高的框 =====
        const auto& darts = infer_engine_->getLastDarts();
        int dart_state_cls = -1;
        {
            float best_dart_conf = 0.0f;
            for (const auto& d : darts) {
                if (d.conf > best_dart_conf) {
                    best_dart_conf = d.conf;
                    dart_state_cls = d.class_id;
                }
            }
        }
        stage_dart_ = (dart_state_cls >= 0 && dart_state_cls < (int)dart_labels_.size())
                          ? dart_labels_[dart_state_cls] : "none";
        dart_state_cls_.store(dart_state_cls);
        
        // 原图绘制: 字号/线宽按分辨率缩放(1280 基准)
        float draw_scale = static_cast<float>(frame.cols) / 1280.0f;
        int box_thick = std::max(1, static_cast<int>(2 * draw_scale));

        // 绘制车辆框(直接原图)
        for (const auto& box : car_boxes) {
            cv::rectangle(frame, box, cv::Scalar(255, 0, 0), box_thick);
        }

        // 计算场地坐标并绘制装甲板框
        std::vector<std::pair<float, float>> coords;
        for (auto& ar : armors) {
            // 场地坐标
            auto field_xy = homography_->pixelToField(ar.car_bottom_x, ar.car_bottom_y, my_color_);
            if (field_xy.first >= 0) {
                ar.field_x = field_xy.first;
                ar.field_y = field_xy.second;
                ar.valid_field = true;
                coords.emplace_back(field_xy.first, field_xy.second);
            }

            // 在原图上绘制装甲板框(字号线宽随分辨率缩放)
            cv::rectangle(frame, ar.abs_rect, cv::Scalar(0, 255, 0), box_thick);
            cv::putText(frame, ar.label, cv::Point(ar.abs_rect.x, ar.abs_rect.y - 8 * draw_scale),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5f * draw_scale, cv::Scalar(0, 255, 0),
                        std::max(1, static_cast<int>(draw_scale)));
        }

        // ===== 帧间追踪：图像域 Kalman 预测 + IoU 匈牙利匹配 → 稳定 track_id =====
        // 场坐标与 EKF 在 radar 侧，这里只在图像域用运动模型辅助关联
        std::vector<int> car_track_ids = obj_tracker_->update(car_boxes);

        // 按 car_index 取该车 track_id（装甲板→车的归属只发生在 infer 的 ROI 枚举里）
        for (auto& ar : armors) {
            ar.track_id = (ar.car_index >= 0 && ar.car_index < static_cast<int>(car_track_ids.size()))
                              ? car_track_ids[ar.car_index]
                              : -1;
        }

        // T-DT方式：按 track_id 分组，每辆车按 Stage2 装甲检测置信度选代表装甲
        std::map<int, const InferArmor*> best_armor_per_car;
        for (const auto& ar : armors) {
            if (ar.label.size() < 2) continue;
            std::string num_part = ar.label.substr(1);
            int digit_idx = -1;
            for (int i = 0; i < (int)labels_.size(); ++i) {
                if (labels_[i] == num_part) { digit_idx = i; break; }
            }
            if (digit_idx < 0 || ar.track_id < 0) continue;
            auto it = best_armor_per_car.find(ar.track_id);
            if (it == best_armor_per_car.end() ||
                ar.armor_conf > it->second->armor_conf) {
                best_armor_per_car[ar.track_id] = &ar;
            }
        }

        // 颜色+数字判定：逐帧观察 → 时序多数投票，消除突变
        detect_result::msg::Robots robots_msg;
        robots_msg.header.stamp = stamp;
        // 清理消失的 track 历史：连续 miss >= 5 帧才删除
        for (auto it = track_histories_.begin(); it != track_histories_.end(); ) {
            if (best_armor_per_car.find(it->first) == best_armor_per_car.end()) {
                it->second.markMissed();
                if (it->second.missed >= 5)
                    it = track_histories_.erase(it);
                else ++it;
            } else ++it;
        }
        // 同帧同身份只保留一个位置（对齐 T-DT 一帧一身份）：
        // 重复时优先保留 tracker 命中次数更多的轨迹，其次保留 armor_conf 更高者。
        struct Candidate {
            int tid;
            const InferArmor* ar;
            std::string label;
            bool is_dead;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(best_armor_per_car.size());
        std::map<std::string, size_t> best_index;

        for (auto& [tid, ar] : best_armor_per_car) {
            cv::Rect safe_rect = ar->abs_rect & cv::Rect(0, 0, frame.cols, frame.rows);
            if (safe_rect.width <= 0 || safe_rect.height <= 0) continue;
            // 旧方案：BGR 通道均值差分定色（已停用，保留备查）
            // cv::Mat armor_roi = frame(safe_rect);
            // std::vector<cv::Mat> channels;
            // cv::split(armor_roi, channels);
            // cv::Mat blueMinusRed = channels[0] - channels[2];
            // cv::Mat redMinusBlue = channels[2] - channels[0];
            // double avgBMR = cv::mean(blueMinusRed)[0];
            // double avgRMB = cv::mean(redMinusBlue)[0];
            // char per_frame_color = (avgBMR > avgRMB) ? 'B' : 'R';

            // 身份直接用模型输出：Stage2 颜色(D/R/B) + Stage3 数字
            char per_frame_color = ar->label[0];
            std::string per_frame_digit = (ar->label.size() >= 2) ? ar->label.substr(1) : "";

            // 写入时序历史
            auto& hist = track_histories_[tid];
            hist.add(per_frame_color, per_frame_digit);

            // 用多数投票取稳定值
            char stable_color = hist.stableColor();
            std::string stable_digit = hist.stableDigit();
            // 最高置信装甲板本帧为 D → 死亡；有历史存活颜色则恢复 R/B，否则传 Dn
            bool is_dead = (per_frame_color == 'D');
            char out_color = stable_color;
            if (is_dead && out_color == 0) out_color = 'D';  // 无历史颜色：传 Dn 给下游
            std::string final_label = std::string(1, out_color) + stable_digit;

            const size_t idx = candidates.size();
            candidates.push_back(Candidate{tid, ar, final_label, is_dead});
            auto hit = best_index.find(final_label);
            if (hit == best_index.end()) {
                best_index.emplace(final_label, idx);
            } else {
                const Candidate& old = candidates[hit->second];
                const int new_hits = obj_tracker_->trackHits(tid);
                const int old_hits = obj_tracker_->trackHits(old.tid);
                bool better = false;
                if (new_hits != old_hits) {
                    better = new_hits > old_hits;
                } else if (ar->armor_conf != old.ar->armor_conf) {
                    better = ar->armor_conf > old.ar->armor_conf;
                } else {
                    better = tid < old.tid;
                }
                if (better) hit->second = idx;
            }
        }

        for (size_t idx = 0; idx < candidates.size(); ++idx) {
            const Candidate& cand = candidates[idx];
            const auto hit = best_index.find(cand.label);
            if (hit == best_index.end() || hit->second != idx) continue;
            const InferArmor* ar = cand.ar;
            detect_result::msg::DetectResult dr;
            dr.xyxy_box = {ar->abs_rect.x, ar->abs_rect.y,
                           ar->abs_rect.x + ar->abs_rect.width,
                           ar->abs_rect.y + ar->abs_rect.height};
            dr.label = cand.label;
            dr.is_dead = cand.is_dead;
            dr.field_x = ar->field_x;
            dr.field_y = ar->field_y;
            robots_msg.detect_results.push_back(dr);
        }
        robots_msg_count_ += robots_msg.detect_results.size();
        pub_result_->publish(robots_msg);

        // 显示任务
        DisplayTask task;
        task.frame = frame.clone();
        task.armors = armors;
        task.coords = coords;
        task.darts = darts;
        {
            std::lock_guard<std::mutex> lock(display_mutex_);
            if (display_queue_.size() < 3) {
                display_queue_.push_back(std::move(task));
            }
        }
        display_cv_.notify_one();

        // 细粒度统计累加
        auto t_processed = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t_processed - t_total).count();

        car_pre_time_  += infer_engine_->getLastCarPreprocessTime();
        car_inf_time_  += infer_engine_->getLastCarInferTime();
        car_post_time_ += infer_engine_->getLastCarPostprocessTime();
        armor_pre_time_  += infer_engine_->getLastArmorPreprocessTime();
        armor_post_time_ += infer_engine_->getLastArmorPostprocessTime();
        digit_time_ += infer_engine_->getLastDigitTotalTime();
        dart_time_ += infer_engine_->getLastDartTotalTime();
        frame_time_ += total_ms;
        frame_count_++;
    }

    // ---------- stage_dart 绘制（在显示线程调用） ----------
    static cv::Scalar dartStateColor(int cls) {
        switch (cls) {
            case 0:  return cv::Scalar(0, 0, 255);      // gate_closed  → 红
            case 1:  return cv::Scalar(0, 165, 255);    // gate_partial → 橙
            case 2:  return cv::Scalar(0, 255, 0);      // gate_open    → 绿
            default: return cv::Scalar(255, 255, 0);    // 未知/其它    → 青
        }
    }

    // 在原图上画闸门框 + 状态标签（风格与装甲板框一致：只画框和标签，不额外加居中文字）
    static void drawDartOverlay(cv::Mat& img, const std::vector<InferDart>& darts) {
        if (img.empty()) return;
        const float s = static_cast<float>(img.cols) / 1280.0f;
        const int thick = std::max(1, static_cast<int>(2 * s));
        const double font = 0.5 * s;

        for (const auto& d : darts) {
            const cv::Scalar color = dartStateColor(d.class_id);
            cv::rectangle(img, d.abs_rect, color, thick);

            const std::string text = cv::format("%s %.2f", d.label.c_str(), d.conf);
            int base = 0;
            const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font, thick, &base);
            // 右边越界就往左收，贴顶就改画到框内
            const int tx = std::clamp(d.abs_rect.x, 0, std::max(0, img.cols - ts.width - 2));
            int ty = d.abs_rect.y - static_cast<int>(6 * s);
            if (ty < ts.height + 2) ty = d.abs_rect.y + ts.height + static_cast<int>(6 * s);
            ty = std::clamp(ty, ts.height + 2, std::max(ts.height + 2, img.rows - 2));
            const cv::Point org(tx, ty);
            cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, font, cv::Scalar(0, 0, 0), thick + 2);
            cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, font, color, thick);
        }
    }

    // ---------- 显示线程 ----------
    void display_loop() {
        while (rclcpp::ok() && !stop_display_) {
            std::unique_lock<std::mutex> lock(display_mutex_);
            display_cv_.wait(lock, [this] { return !display_queue_.empty() || stop_display_; });
            if (stop_display_) break;
            DisplayTask task = std::move(display_queue_.front());
            display_queue_.pop_front();
            lock.unlock();

            // stage_dart：在显示线程绘制，绘制发生在 resize/发布之前 → Web UI(detect_view) 同步可见
            drawDartOverlay(task.frame, task.darts);

            cv::Mat disp;
            double scale = std::min(1280.0 / task.frame.cols, 720.0 / task.frame.rows);
            cv::resize(task.frame, disp, cv::Size(task.frame.cols * scale, task.frame.rows * scale));

            static auto last_show = std::chrono::steady_clock::now();
            auto now_show = std::chrono::steady_clock::now();
            double fps = 1.0e3 / std::chrono::duration<double, std::milli>(now_show - last_show).count();
            last_show = now_show;
            cv::putText(disp, cv::format("FPS: %.1f", fps), cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);

            pub_view_->publish(*cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", task.frame).toImageMsg());
            cv::imshow("Detector", disp);
            cv::waitKey(1);

            if (!minimap_img_.empty()) {
                cv::Mat minimap = minimap_img_.clone();
                for (size_t i = 0; i < task.coords.size(); ++i) {
                    float fx = task.coords[i].first, fy = task.coords[i].second;
                    int map_xx = static_cast<int>(std::round(fx * 100));
                    int map_yy = static_cast<int>(std::round(1500 - fy * 100));
                    map_xx = std::clamp(map_xx, 0, 2800);
                    map_yy = std::clamp(map_yy, 0, 1500);
                    cv::Scalar color = (task.armors[i].label[0] == 'R') ? cv::Scalar(0, 0, 255) : cv::Scalar(250, 100, 0);
                    cv::circle(minimap, cv::Point(map_xx, map_yy), 40, color, 3);
                    cv::putText(minimap, task.armors[i].label, cv::Point(map_xx - 15, map_yy - 20),
                                cv::FONT_HERSHEY_SIMPLEX, 0.8, color, 2);
                }
                cv::imshow("MiniMap", minimap);
                cv::waitKey(1);
            }
        }
    }

    void print_stats() {
        if (frame_count_ == 0) return;
        RCLCPP_INFO(get_logger(),
            "[Detect统计] 过去5秒处理帧数:%d  平均FPS:%.1f  detect_result发布数:%d",
            frame_count_, frame_count_ / 5.0, (int)robots_msg_count_);
        double avg_car_pre  = car_pre_time_  / frame_count_;
        double avg_car_inf  = car_inf_time_  / frame_count_;
        double avg_car_post = car_post_time_ / frame_count_;
        double avg_armor_pre  = armor_pre_time_  / frame_count_;
        double avg_armor_post = armor_post_time_ / frame_count_;
        double avg_digit = digit_time_ / frame_count_;
        double avg_dart  = dart_time_ / frame_count_;
        double avg_frame = frame_time_ / frame_count_;

        const int dart_cls = dart_state_cls_.load();
        const char* dart_state = (dart_cls >= 0 && dart_cls < (int)dart_labels_.size())
                                    ? dart_labels_[dart_cls].c_str() : "none";

        RCLCPP_INFO(get_logger(),
            "===== 过去5秒性能统计 (帧数: %d, FPS: %.1f) =====", frame_count_, frame_count_/5.0);
        RCLCPP_INFO(get_logger(),
            "  [Stage1 整车]  预处理:%5.1fms | 推理:%5.1fms | 后处理:%5.1fms | 合计:%5.1fms",
            avg_car_pre, avg_car_inf, avg_car_post, avg_car_pre+avg_car_inf+avg_car_post);
        RCLCPP_INFO(get_logger(),
            "  [Stage2 装甲]  预处理+推理:%5.1fms | 后处理(坐标):%5.1fms",
            avg_armor_pre, avg_armor_post);
        RCLCPP_INFO(get_logger(),
            "  [Stage3 数字]  总耗时:%5.1fms", avg_digit);
        RCLCPP_INFO(get_logger(),
            "  [StageD 闸门]  预处理+推理+后处理:%5.1fms | 当前状态:%s", avg_dart, dart_state);
        RCLCPP_INFO(get_logger(),
            "  [总循环]       %.1fms", avg_frame);

        if (camera_mode_ == "hik" && hik_read_count_ > 0) {
            RCLCPP_INFO(get_logger(),
                "  [Hik共享内存] 读取平均: %.2fms (帧数 %d)",
                hik_read_time_ / hik_read_count_, hik_read_count_);
        }

        // 重置计数器
        frame_count_ = 0;
        robots_msg_count_ = 0;
        car_pre_time_ = car_inf_time_ = car_post_time_ = 0.0;
        armor_pre_time_ = armor_post_time_ = digit_time_ = 0.0;
        dart_time_ = 0.0;
        frame_time_ = 0.0;
        hik_read_time_ = 0.0;
        hik_read_count_ = 0;
    }

    // 成员变量
    std::string my_color_, camera_mode_;
    float conf_car_, conf_armor_;
    std::vector<std::string> labels_;
    float conf_dart_;
    std::vector<std::string> dart_labels_;
    std::string stage_dart_;              // 处理线程内：本帧闸门状态标签
    std::atomic<int> dart_state_cls_{-1};  // 统计线程上报：本帧闸门状态类别（-1 = 无检测）
    std::unique_ptr<InferEngine> infer_engine_;
    std::unique_ptr<ObjectTracker> obj_tracker_;
    std::shared_ptr<HomographyTransformer> homography_;
    cv::Mat minimap_img_;

    // 时序颜色/数字过滤：消除逐帧突变
    struct TrackHistory {
        std::deque<char> colors;
        std::deque<std::string> digits;
        int missed = 0;  // 连续未出现帧数，>=5 才清理
        char last_alive_color = 0;  // 最近一次 R/B；D 帧不覆盖，用于恢复颜色
        static constexpr size_t MAX_HISTORY = 3;  // 3 帧投票
        void add(char c, const std::string& d) {
            colors.push_back(c);
            digits.push_back(d);
            if (c == 'R' || c == 'B') last_alive_color = c;
            if (colors.size() > MAX_HISTORY) { colors.pop_front(); digits.pop_front(); }
            missed = 0;
        }
        void markMissed() { missed++; }
        char stableColor() const {
            int r = 0, b = 0;
            for (char c : colors) { if (c == 'R') r++; else if (c == 'B') b++; }
            if (r > b) return 'R';
            if (b > r) return 'B';
            return last_alive_color;  // 平票或窗口内全 D：回退到最近存活颜色（可能为 0）
        }
        std::string stableDigit() const {
            std::map<std::string, int> cnt;
            for (auto& d : digits) cnt[d]++;
            std::string best; int bc = 0;
            for (auto& [d, c] : cnt) if (c > bc) { bc = c; best = d; }
            return best;
        }
    };
    std::unordered_map<int, TrackHistory> track_histories_;

    rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_compressed_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;
    rclcpp::Publisher<detect_result::msg::Robots>::SharedPtr pub_result_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_view_;
    rclcpp::TimerBase::SharedPtr timer_;

    // 解码队列
    std::deque<sensor_msgs::msg::CompressedImage::SharedPtr> decode_queue_;
    std::mutex decode_mutex_;
    std::condition_variable decode_cv_;
    std::vector<std::thread> decode_threads_;
    bool stop_decode_ = false;

    // 处理队列
    std::deque<FrameItem> process_queue_;
    std::mutex process_mutex_;
    std::condition_variable process_cv_;
    std::thread process_thread_;
    bool stop_process_ = false;

    // 显示队列
    std::deque<DisplayTask> display_queue_;
    std::mutex display_mutex_;
    std::condition_variable display_cv_;
    std::thread display_thread_;
    bool stop_display_ = false;

    // Hik 共享内存
    void* shm_ptr_ = nullptr;
    size_t shm_size_ = 0;
    int hik_img_width_ = 0, hik_img_height_ = 0;
    uint32_t last_frame_index_ = 0;
    std::thread hik_thread_;
    bool stop_hik_ = false;

    // 细粒度统计累加器
    int frame_count_ = 0;
    int robots_msg_count_ = 0;
    double car_pre_time_ = 0.0, car_inf_time_ = 0.0, car_post_time_ = 0.0;
    double armor_pre_time_ = 0.0, armor_post_time_ = 0.0, digit_time_ = 0.0;
    double dart_time_ = 0.0;
    double frame_time_ = 0.0;
    double hik_read_time_ = 0.0;
    int hik_read_count_ = 0;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DetectorNode>());
    rclcpp::shutdown();
    return 0;
}
