#pragma once
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <opencv2/core.hpp>
#include <vector>
#include <string>
#include "hnurm_radar/tensorrt_inference.hpp"

struct InferArmor {
    cv::Rect abs_rect;          // 原图绝对坐标
    std::string label;
    float conf;                 // Stage3 数字分类置信度
    float armor_conf = 0.0f;    // Stage2 装甲检测置信度
    int car_index = -1;         // 所属车辆在 getLastCarBoxes() 中的下标（infer.cu 填充）
                                // 装甲板→车的归属由 Stage1 ROI 枚举确定，下游不再几何反推
    int track_id = -1;          // 追踪器分配的帧间ID（由 DetectorNode 按 car_index 查表填充）
    float field_x = 0.0f;
    float field_y = 0.0f;
    bool valid_field = false;
    float car_bottom_x = 0.0f;  // 车辆底部中心在原图上的x
    float car_bottom_y = 0.0f;  // 车辆底部中心在原图上的y
};

// stage_dart：飞镖闸门状态检测结果（YOLO11 detect，内嵌 NMS，独立分支，与装甲板链路无关）
struct InferDart {
    cv::Rect abs_rect;          // 原图绝对坐标
    std::string label;          // 闸门状态标签（默认 gate_closed / gate_partial / gate_open）
    int class_id = -1;          // 类别索引（默认 0=closed, 1=partial, 2=open）
    float conf = 0.0f;
};

class InferEngine {
public:
    InferEngine(const std::string& stage1_path,
                const std::string& stage2_path,
                const std::string& stage3_path,
                const std::string& stage_dart_path,
                float conf_car, float conf_armor,
                const std::vector<std::string>& labels,
                float conf_dart,
                const std::vector<std::string>& dart_labels);
    ~InferEngine();

    std::vector<InferArmor> infer(const cv::Mat& frame);

    // 获取最近一次推理的车辆框（1280x1280坐标）
    const std::vector<cv::Rect>& getLastCarBoxes() const { return car_boxes_; }
    const std::vector<std::pair<float,float>>& getLastCarBottomPts() const { return car_bottom_pts_; }
    // 获取最近一次推理的飞镖闸门框（原图坐标，按置信度降序）
    const std::vector<InferDart>& getLastDarts() const { return dart_dets_; }

    // ========= 细粒度耗时接口 =========
    float getLastCarPreprocessTime()    const { return last_car_preprocess_time_; }
    float getLastCarInferTime()         const { return last_car_infer_time_; }
    float getLastCarPostprocessTime()   const { return last_car_postprocess_time_; }
    float getLastArmorPreprocessTime()  const { return last_armor_preprocess_time_; }
    float getLastArmorInferTime()       const { return last_armor_infer_time_; }
    float getLastArmorPostprocessTime() const { return last_armor_postprocess_time_; }
    float getLastDigitTotalTime()       const { return last_digit_total_time_; }
    float getLastDartTotalTime()        const { return last_dart_total_time_; }

    InferEngine(const InferEngine&) = delete;
    InferEngine& operator=(const InferEngine&) = delete;

private:
    // stage_dart 单帧推理：整帧 letterbox → TRT → 解析 [1,N,6] → dart_dets_
    void runDartStage(const cv::Mat& frame);

    nvinfer1::IRuntime* runtime_;
    EngineInfo engine_car_;
    EngineInfo engine_armor_;
    EngineInfo engine_digit_;
    EngineInfo engine_dart_;

    cudaStream_t stream_;
    uint8_t *d_scratch_car_;
    uint8_t *d_scratch_armor_;
    uint8_t *d_scratch_digit_;
    uint8_t *d_scratch_dart_;
    size_t scratch_cap_ = 0;

    float conf_car_;
    float conf_armor_;
    float conf_dart_;
    std::vector<std::string> labels_;
    std::vector<std::string> dart_labels_;

    // 临时缓存
    std::vector<cv::Rect> car_boxes_;
    std::vector<std::pair<float,float>> car_bottom_pts_;
    std::vector<std::vector<float>> armor_host_buffers_;
    std::vector<InferDart> dart_dets_;

    // ========= 细粒度耗时记录（毫秒） =========
    float last_car_preprocess_time_    = 0.0f;
    float last_car_infer_time_         = 0.0f;
    float last_car_postprocess_time_   = 0.0f;
    float last_armor_preprocess_time_  = 0.0f;
    float last_armor_infer_time_       = 0.0f;
    float last_armor_postprocess_time_ = 0.0f;
    float last_digit_total_time_       = 0.0f;
    float last_dart_total_time_        = 0.0f;
};

