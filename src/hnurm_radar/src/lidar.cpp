#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>

#include <chrono>
#include <cstring>
#include <cmath>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hnurm_radar/lidar_gpu.hpp"

class PcdQueue {

    private:
        mutable std::mutex mtx_;
        size_t max_size_;
        std::deque<pcl::PointCloud<pcl::PointXYZ>> queue_;
        pcl::PointCloud<pcl::PointXYZ> all_;
        void rebuild(){
            all_.clear();
            for(const auto & pc:queue_) all_ +=pc;
        }
    public:
        explicit PcdQueue(size_t max_size=10):max_size_(max_size){}
        void add(pcl::PointCloud<pcl::PointXYZ> cloud)
        {
            std::lock_guard<std::mutex>lock(mtx_);
            queue_.push_back(std::move(cloud));
            if(queue_.size()>max_size_)queue_.pop_front();
            rebuild();
        }

        pcl::PointCloud<pcl::PointXYZ> getAll() const{
            std::lock_guard<std::mutex>lock (mtx_);
            return all_;
        }
};

class DynamicCloudNode : public rclcpp::Node {

    private:
    //
    std::string lidar_frame_, map_frame_, lidar_topic_name_;
    //
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_lidar_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_pcds_, pub_targets_, pub_other_, pub_bg_debug_;
    //
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    //
    std::thread pub_thread_;
    //
    pcl::PointCloud<pcl::PointXYZ>::Ptr map_cloud_;
    //
    PcdQueue pcd_queue_;
    std::deque<pcl::PointCloud<pcl::PointXYZ>> accumulated_clouds_;
    std::deque<pcl::PointCloud<pcl::PointXYZ>> other_accumulated_clouds_;
    std::mutex accum_mutex_;
    //
    double min_distance_, max_distance_;
    int accumulate_time_;
    double background_threshold_;
    //
    lidar_gpu::Pipeline gpu_;
    lidar_gpu::FrameResult gpu_res_;
    std::vector<float> in_xyz_;
    //
    double cluster_eps_ = 0.15;
    int    cluster_min_samples_ = 7;
    std::vector<float> cluster_xyz_;            // 累积动态点的交错 xyz
    std::vector<int>   nbr_offsets_, nbr_csr_;  // GPU 邻域表
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_clusters_;

    //fun
    void loadMap(const std::string& path,float leaf_size){
        map_cloud_.reset(new pcl::PointCloud<pcl::PointXYZ>());
        if(pcl::io::loadPCDFile<pcl::PointXYZ>(path,*map_cloud_)==-1){
            RCLCPP_ERROR(this->get_logger(),"FAiled to load map%s",path.c_str());
            return;
        }
        pcl::VoxelGrid<pcl::PointXYZ> vg;
        vg.setInputCloud(map_cloud_);
        vg.setLeafSize(leaf_size,leaf_size,leaf_size);
        pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>());
        vg.filter(*filtered);
        map_cloud_=filtered;
    }

    // 把 regionQuery 换成 CSR 查表。
    static void clusterOnCsr(const std::vector<float>& xyz,
                             const std::vector<int>& offsets,
                             const std::vector<int>& csr,
                             int min_samples,
                             std::vector<float>& centers,
                             std::vector<int>& sizes) {
        centers.clear();
        sizes.clear();
        const int n = static_cast<int>(xyz.size() / 3);
        if (n == 0) return;

        auto regionQuery = [&](int idx) {
            return std::vector<int>(csr.begin() + offsets[idx], csr.begin() + offsets[idx + 1]);
        };

        std::vector<int> labels(n, -1);
        int cid = 0;
        for (int i = 0; i < n; ++i) {
            if (labels[i] != -1) continue;
            auto nb = regionQuery(i);
            if ((int)nb.size() < min_samples) { labels[i] = -2; continue; }
            labels[i] = cid;
            std::vector<int> seed(nb.begin(), nb.end());
            for (size_t j = 0; j < seed.size(); ++j) {
                int q = seed[j];
                if (labels[q] == -2) labels[q] = cid;
                if (labels[q] != -1) continue;
                labels[q] = cid;
                auto qn = regionQuery(q);
                if ((int)qn.size() >= min_samples)
                    for (int nb2 : qn) if (labels[nb2] == -1 || labels[nb2] == -2) seed.push_back(nb2);
            }
            cid++;
        }

        // 3D 均值质心（radar.cpp:479-481 原样），簇顺序 = 簇号顺序
        std::vector<float> sum(3 * static_cast<size_t>(cid), 0.0f);
        std::vector<int>   cnt(static_cast<size_t>(cid), 0);
        for (int i = 0; i < n; ++i) {
            if (labels[i] < 0) continue;
            sum[3 * labels[i] + 0] += xyz[3 * i + 0];
            sum[3 * labels[i] + 1] += xyz[3 * i + 1];
            sum[3 * labels[i] + 2] += xyz[3 * i + 2];
            cnt[labels[i]]++;
        }
        for (int c = 0; c < cid; ++c) {
            if (cnt[c] == 0) continue;
            const float inv = 1.0f / static_cast<float>(cnt[c]);
            centers.push_back(sum[3 * c + 0] * inv);
            centers.push_back(sum[3 * c + 1] * inv);
            centers.push_back(sum[3 * c + 2] * inv);
            sizes.push_back(cnt[c]);
        }
    }

    // 交错 xyz → PCL 点云
    static pcl::PointCloud<pcl::PointXYZ> toPclCloud(const std::vector<float>& xyz) {
        pcl::PointCloud<pcl::PointXYZ> cloud;
        const size_t count = xyz.size() / 3;
        cloud.points.resize(count);
        for (size_t i = 0; i < count; ++i) {
            cloud.points[i].x = xyz[3 * i + 0];
            cloud.points[i].y = xyz[3 * i + 1];
            cloud.points[i].z = xyz[3 * i + 2];
        }
        cloud.width  = static_cast<uint32_t>(count);
        cloud.height = 1;
        cloud.is_dense = true;
        return cloud;
    }

    // Eigen 4x4（列主序）→ 3x4 行主序
    static void toRowMajor34(const Eigen::Matrix4f& M, float out[12]) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                out[r * 4 + c] = M(r, c);
    }

    template <typename PointT>
    sensor_msgs::msg::PointCloud2::SharedPtr packCloud(const pcl::PointCloud<PointT>&cloud,const std::string& frame_id)
    {
        auto msg = std ::make_shared<sensor_msgs::msg::PointCloud2>();
        pcl::toROSMsg(cloud,*msg);
        msg->header.frame_id=frame_id;
        msg->header.stamp =this->now();
        return msg;
    }
    void publishRawLoop(){
        // 10Hz：与点云输入同频。lidar_pcds 的消费者只有 registration
        rclcpp::Rate rate(10);
        while(rclcpp::ok()){
            auto all_pc = pcd_queue_.getAll();
            if(!all_pc.empty()){
                pub_pcds_->publish(*packCloud(all_pc,lidar_frame_));
            }
            rate.sleep();
        }
    }

    // 无人机区/飞镖区计数由 GPU kernel 统计（原实现是遍历 map 系点云） 已经没用了呢
    void detectAndLog(int dart_cnt, int fly_blue_cnt, int fly_red_cnt){
        if (dart_cnt > 5)     RCLCPP_WARN(this->get_logger(), "发现飞镖！点数: %d", dart_cnt);
        if (fly_blue_cnt > 40) RCLCPP_WARN(this->get_logger(), "蓝方无人机区域检测到目标！点数: %d", fly_blue_cnt);
        if (fly_red_cnt  > 40) RCLCPP_WARN(this->get_logger(), "红方无人机区域检测到目标！点数: %d", fly_red_cnt);
    }

    void callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg){
        auto t_start=std::chrono::steady_clock::now();

        // ---- 1) TF（分区判定与背景减除都在 map 系）----
        // 注意：TF 拿不到时不能直接丢弃本帧 —— registration 依赖 lidar_pcds 才能算出
        // map→livox，若这里不喂点云就会形成启动死锁。因此降级为"只做距离过滤"。
        bool tf_ok = false;
        geometry_msgs::msg::TransformStamped transform;
        try{
            transform=tf_buffer_->lookupTransform(map_frame_,msg->header.frame_id,tf2::TimePointZero,tf2::durationFromSec(0.1));
            tf_ok = true;
        }catch(const tf2::TransformException&ex)
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                 "TF error（仅发布原始点云，无法做分区/背景减除）：%s",ex.what());
        }

        float T_l2m[12], T_m2l[12];
        if (tf_ok) {
            const Eigen::Affine3d T_lidar2map_d = tf2::transformToEigen(transform);
            const Eigen::Affine3d T_map2lidar_d = T_lidar2map_d.inverse();
            toRowMajor34(T_lidar2map_d.cast<float>().matrix(), T_l2m);
            toRowMajor34(T_map2lidar_d.cast<float>().matrix(), T_m2l);
        } else {
            static const float kIdentity34[12] = {1,0,0,0, 0,1,0,0, 0,0,1,0};
            std::memcpy(T_l2m, kIdentity34, sizeof(T_l2m));
            std::memcpy(T_m2l, kIdentity34, sizeof(T_m2l));
        }

        // ---- 2) ROS 点云 → 交错 float（纯解码，无几何计算）----
        const size_t n = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
        in_xyz_.clear();
        in_xyz_.reserve(n * 3);
        sensor_msgs::PointCloud2ConstIterator<float> it_x(*msg, "x");
        sensor_msgs::PointCloud2ConstIterator<float> it_y(*msg, "y");
        sensor_msgs::PointCloud2ConstIterator<float> it_z(*msg, "z");
        for (; it_x != it_x.end(); ++it_x, ++it_y, ++it_z) {
            in_xyz_.push_back(*it_x);
            in_xyz_.push_back(*it_y);
            in_xyz_.push_back(*it_z);
        }

        // ---- 3) 一次 kernel：距离过滤 + TF + 分区 + 背景减除 ----
        // full=false 时只产出 filtered，保证 lidar_pcds 在启动阶段照常发布
        const bool full = tf_ok && gpu_.ready();
        if(!gpu_.process(in_xyz_.data(), n, T_l2m, T_m2l,
                         static_cast<float>(min_distance_), static_cast<float>(max_distance_),
                         gpu_res_, !full)){
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                 "lidar GPU 处理失败: %s", gpu_.lastError());
            return;
        }

        if (!gpu_res_.filtered.empty()) {
            pcd_queue_.add(toPclCloud(gpu_res_.filtered));
        }
        if (!full) return;   // 无 TF / 无背景网格：本帧到此为止

        // ---- 4) 3 帧累积（与原实现一致）----
        {
            std::lock_guard<std::mutex>lock(accum_mutex_);
            if (!gpu_res_.dynamic.empty()) {
                accumulated_clouds_.push_back(toPclCloud(gpu_res_.dynamic));
                if (accumulated_clouds_.size() > static_cast<size_t>(accumulate_time_))
                    accumulated_clouds_.pop_front();
            }
            if (!gpu_res_.other.empty()) {
                other_accumulated_clouds_.push_back(toPclCloud(gpu_res_.other));
                if (other_accumulated_clouds_.size() > static_cast<size_t>(accumulate_time_))
                    other_accumulated_clouds_.pop_front();
            }
        }
        pcl::PointCloud<pcl::PointXYZ> acc_dynamic, acc_other;
        {
            std::lock_guard<std::mutex> lock(accum_mutex_);
            for (const auto& c : accumulated_clouds_)       acc_dynamic += c;
            for (const auto& c : other_accumulated_clouds_) acc_other += c;
        }

        if (!acc_dynamic.empty()) pub_targets_->publish(*packCloud(acc_dynamic, lidar_frame_));
        if (!acc_other.empty())   pub_other_->publish(*packCloud(acc_other, lidar_frame_));

        // ---- 5) 聚类：GPU 建邻域表 + 原实现 BFS（逐位等价），质心转 map 系发布 ----
        //有点小问题 后面在优化
        if (!acc_dynamic.empty()) {
            cluster_xyz_.resize(acc_dynamic.size() * 3);
            for (size_t i = 0; i < acc_dynamic.size(); ++i) {
                cluster_xyz_[3 * i + 0] = acc_dynamic[i].x;
                cluster_xyz_[3 * i + 1] = acc_dynamic[i].y;
                cluster_xyz_[3 * i + 2] = acc_dynamic[i].z;
            }

            if (!gpu_.buildNeighbors(cluster_xyz_.data(), acc_dynamic.size(),
                                     static_cast<float>(cluster_eps_), nbr_offsets_, nbr_csr_)) {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                     "邻域表构建失败: %s", gpu_.lastError());
            } else {
                std::vector<float> centers;
                std::vector<int>   sizes;
                clusterOnCsr(cluster_xyz_, nbr_offsets_, nbr_csr_, cluster_min_samples_, centers, sizes);

                pcl::PointCloud<pcl::PointXYZI> clusters_out;
                clusters_out.reserve(sizes.size());
                for (size_t k = 0; k < sizes.size(); ++k) {
                    const float lx = centers[3 * k + 0];
                    const float ly = centers[3 * k + 1];
                    const float lz = centers[3 * k + 2];
                    pcl::PointXYZI pt;
                    pt.x = T_l2m[0] * lx + T_l2m[1] * ly + T_l2m[2]  * lz + T_l2m[3];
                    pt.y = T_l2m[4] * lx + T_l2m[5] * ly + T_l2m[6]  * lz + T_l2m[7];
                    pt.z = T_l2m[8] * lx + T_l2m[9] * ly + T_l2m[10] * lz + T_l2m[11];
                    pt.intensity = static_cast<float>(sizes[k]);   // 簇点数
                    clusters_out.push_back(pt);
                }
                // 用源点云时间戳，而不是处理/发布时间，供 radar 与视觉帧时间对齐
                auto clusters_msg = packCloud(clusters_out, map_frame_);
                clusters_msg->header.stamp = msg->header.stamp;
                pub_clusters_->publish(*clusters_msg);
            }
        }

        detectAndLog(gpu_res_.dart_points, gpu_res_.fly_blue_points, gpu_res_.fly_red_points);

        if (pub_bg_debug_->get_subscription_count() > 0) {
            pub_bg_debug_->publish(*packCloud(*map_cloud_, map_frame_));
        }

        auto t_end = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        RCLCPP_DEBUG(this->get_logger(), "Callback time: %.2f ms", dt);

    }
    public:
    //
    DynamicCloudNode():Node("dynamic_cloud_node"),pcd_queue_(10)
    {
        std::string config_path="configs/main_config.yaml";
        YAML::Node cfg=YAML::LoadFile(config_path);
        auto lidar_cfg=cfg["lidar"];
        min_distance_=lidar_cfg["min_distance"].as<double>();
        max_distance_=lidar_cfg["max_distance"].as<double>();
        lidar_topic_name_=lidar_cfg["lidar_topic_name"].as<std::string>();
        cluster_eps_         = lidar_cfg["cluster_eps"].as<double>(0.15);
        cluster_min_samples_ = lidar_cfg["cluster_min_samples"].as<int>(7);
        auto camera_cfg=cfg["camera"];
        std::string camera_mode=camera_cfg["mode"].as<std::string>();
        if (camera_mode == "rosbag") {
            lidar_frame_ = camera_cfg["tf_source_frame"].as<std::string>("livox_frame");
            map_frame_    = camera_cfg["tf_target_frame"].as<std::string>("map");
        } else {
            lidar_frame_ = "livox_frame";
            map_frame_   = "map";
        }
        accumulate_time_     = 3;
        background_threshold_ = lidar_cfg["background_threshold"].as<double>(0.20);
        std::string map_path = "/home/syh/rm_lidar_2027/HNURM-radar-2026/data/pointclouds/background/RM2025.pcd";
        loadMap(map_path, 0.1f);
        RCLCPP_INFO(this->get_logger(), "Static map loaded: %zu points", map_cloud_->size());

        // ---- GPU 背景网格：加载地图后一次性构建 ----
        if (!map_cloud_->empty()) {
            std::vector<float> map_xyz(map_cloud_->size() * 3);
            for (size_t i = 0; i < map_cloud_->size(); ++i) {
                map_xyz[3 * i + 0] = (*map_cloud_)[i].x;
                map_xyz[3 * i + 1] = (*map_cloud_)[i].y;
                map_xyz[3 * i + 2] = (*map_cloud_)[i].z;
            }
            if (gpu_.buildBackgroundGrid(map_xyz.data(), map_cloud_->size(),
                                         static_cast<float>(background_threshold_))) {
                RCLCPP_INFO(this->get_logger(), "GPU 背景网格就绪: %zu 点, cell=%.3fm",
                            map_cloud_->size(), background_threshold_);
            } else {
                RCLCPP_ERROR(this->get_logger(), "GPU 背景网格构建失败: %s（点云将不会被处理）",
                             gpu_.lastError());
            }
        } else {
            RCLCPP_ERROR(this->get_logger(), "静态地图为空，跳过 GPU 背景网格构建");
        }

        tf_buffer_   = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

         rclcpp::QoS qos(10);
        qos.reliable();

        // 给显示用的话题单独用 best effort：
        // rviz / web_ui 渲染慢，reliable 会让 publish() 在本节点单线程 executor 里阻塞，
        // 进而拖住点云回调、丢掉输入帧。功能链路（registration / radar）仍用 reliable。
        rclcpp::QoS disp_qos(5);
        disp_qos.best_effort();

        sub_lidar_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar_topic_name_, qos,
            std::bind(&DynamicCloudNode::callback, this, std::placeholders::_1));

        pub_pcds_    = this->create_publisher<sensor_msgs::msg::PointCloud2>("lidar_pcds", qos);
        pub_targets_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("target_pointcloud", disp_qos);
        pub_other_   = this->create_publisher<sensor_msgs::msg::PointCloud2>("livox/lidar_other", qos);
        pub_clusters_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("lidar_clusters", qos);
        pub_bg_debug_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("background_map_debug", disp_qos);

        pub_thread_ = std::thread(&DynamicCloudNode::publishRawLoop, this);
    }
    ~DynamicCloudNode() {
        if (pub_thread_.joinable()) pub_thread_.join();
    }
};


int main(int argc,char**argv){
    rclcpp::init(argc,argv);
    auto node = std::make_shared<DynamicCloudNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
