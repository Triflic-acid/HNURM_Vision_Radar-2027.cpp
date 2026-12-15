# HNURM Radar 2027

湖南大学 RoboMaster 2027 雷达站项目（C++ 实现）。

激光雷达 + 单目相机 → 4 阶段 TensorRT 视觉推理（车 / 装甲 / 数字 / 飞镖闸门）→ GPU 点云处理与聚类 → KF 融合定位 → 小地图显示 / 裁判系统通信 / Web 调试台。

---

## 架构

```text
                 ┌── detect_result（带图像时间戳）──┐
相机 / rosbag ──→ detect                              │
                 4 阶段 TRT + SORT 车辆追踪             │
                                                       ▼
Livox HAP ──→ lidar ──lidar_clusters（map 系质心）──→ radar ──location──→ display_panel
              │ GPU：距离过滤 / TF / 分区 / 背景减除 / 聚类   │ KF 融合 + 身份确认   ├─→ judge_messager
              ├──livox/lidar_other────────────────────→（无人机 KF）                  └─→ radar_web_ui
              ├──lidar_pcds（10Hz）──→ registration ──TF map→livox_frame──→ lidar / radar
              └──target_pointcloud / background_map_debug ──→ 显示 / 调试
```

> 当前 CMake 已停用 `sentry_decision`、`ai_decision`、`detect_dart_test`，源码不在仓库中（见下文“停用节点”）。

## 节点

| 节点 | 功能 |
|------|------|
| `detect` | 4 阶段 TRT（1280² 整车 → 192² 装甲 → 196² 数字，另有 640² 飞镖闸门）+ SORT 车辆追踪 + 3 帧身份投票；发布 `detect_result`、`detect_view` |
| `lidar` | GPU 点云管线：距离过滤、TF、场地分区、背景体素减除、GPU 邻域表 + BFS 聚类；发布 `lidar_pcds`、`lidar_clusters`、`target_pointcloud`、`livox/lidar_other` |
| `radar` | 订阅 `lidar_clusters` + `detect_result`，KF 融合，发布 `location` |
| `display_panel` | 场地小地图 + `location` / `sentry_targets` / `ai_nav` 绘制，发布 `/map_view` |
| `judge_messager` | 裁判系统串口通信（0x0305 坐标；0x0301 给哨兵 / 双倍易伤） |
| `hik_camera_node` | 海康 MVS 驱动 + 共享内存 `/hik_camera` |
| `registration` | Quatro + small_gicp 配准，发布 TF `map→livox_frame` |
| `radar_web_ui` | 调试 Web UI（`web_ui_node`，默认端口 8766） |
| `livox_ros_driver2` | Livox HAP 驱动 |

### 停用节点

- `sentry_decision`：攻防判定 / 威胁评估 / 哨兵决策输出，已从 CMake 移除，源码仅保留在本地 `tmp/`。
- `ai_decision`：哨兵模型推理，已从 CMake 移除，源码仅保留在本地 `tmp/`。
- `detect_dart_test`：飞镖闸门检测的离线测试节点，已从 CMake 移除，源码仅保留在本地 `tmp/`。

> `bringup.sh` 仍包含 `sentry_decision`、`ai_decision` 的启动命令；在干净构建环境下运行会出现找不到节点的提示。

## 硬件

| 设备 | 型号 |
|------|------|
| 激光雷达 | Livox HAP |
| 相机 | Hikvision CH-120-10UC |
| GPU | RTX 5060+ (CC 12.0) |

## 软件

`Ubuntu 22.04` `ROS2 Humble` `CUDA + TensorRT 10.x` `OpenCV 4` `PCL 1.12` `Eigen3` `yaml-cpp` `nlohmann-json` `Livox-SDK2` `small_gicp + Quatro + TEASER++` `海康 MVS SDK`

---

## 快速开始

```bash
# 编译
cd RM_radar_Cpp_2027
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | sed 's|/opt/MVS/lib/64:||g')
export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH
colcon build && source install/setup.bash

# 启动（bringup.sh 中仍含已停用节点，按需手动去掉）
bash bringup.sh

# 或手动:
ros2 launch livox_ros_driver2 rviz_HAP_launch.py
ros2 run hnurm_radar detect
ros2 run hnurm_radar lidar
ros2 launch registration registration.launch.py
ros2 run hnurm_radar radar
ros2 run hnurm_radar display_panel
ros2 run hnurm_radar judge_messager
ros2 run radar_web_ui web_ui_node --port 8766 --config configs/main_config.yaml
```

## 配置

- `configs/main_config.yaml`：颜色 / 场景 / 相机模式 / 雷达参数 / 配准初值等。
- `configs/detector_config.yaml`：4 阶段模型路径、置信度阈值、数字标签、`stage_dart` 参数、`filter` 参数。

常用字段：

```yaml
# configs/main_config.yaml
global:
  my_color: "Blue"
  scene: "competition"
  debug_coordinate_publish: true   # 调试用；比赛必须设为 false

lidar:
  background_threshold: 0.26      # 背景减除阈值（GPU 网格 cell 边长）
  cluster_eps: 0.25               # 聚类邻域半径 (m)
  cluster_min_samples: 5          # 核心点邻居数（含自身）

# configs/detector_config.yaml
path:
  stage_dart_path: "model/TensorRT/dart_best.engine"
params:
  stage_dart_conf: 0.40
  stage_dart_labels: ["gate_closed","gate_partial","gate_open"]
filter:
  max_velocity: 2.5               # radar KF 匹配速度上限
  max_inactive_time: 1.5          # radar KF 超时清理时间
```

---

## 检测原理

### 视觉：4 阶段 TensorRT

```text
Stage1: 1280² 整车 YOLO（内嵌 NMS，输出 [N,6]） → 裁剪 192² ROI
Stage2: 192² 装甲板 YOLO（cls: 0=D, 1=R, 2=B）   → armor_conf
Stage3: 196² 数字分类                            → labels_ = [1,2,3,4,S]
StageD: 640² 飞镖闸门 YOLO11n（内嵌 NMS，[1,300,6]）→ gate_closed / gate_partial / gate_open
```

- **车辆追踪**：SORT 式图像域 Kalman（状态 `[cx,cy,s,r,vx,vy,vs]`）+ IoU 匈牙利匹配；`min_hits=3`、`max_lost=30`、`iou_thr=0.3`，未确认轨迹的 track_id 返回 -1。
- **装甲归属**：Stage2 在 Stage1 每辆车 ROI 内枚举，`InferArmor.car_index` 直接对应车框，track_id 按该下标回填，不再用几何关系反推。
- **身份**：每辆车取 `armor_conf` 最高的装甲；对同一 track 的颜色 + 数字做 3 帧多数投票；miss ≥ 5 帧才清历史。
- **死亡状态**：当帧代表装甲颜色为 `D` 时 `is_dead=true`；输出颜色沿用最近存活色，无历史颜色时 `label` 为 `D+数字`。
- **同帧去重**：同一帧出现相同 `label` 时，优先保留 tracker 命中次数更多的轨迹，其次 `armor_conf` 高者，最后 track_id 小者。
- **消息输出**：`detect_result`（`Robots.header.stamp` = 输入图像时间戳）。当前实际填充 `xyxy_box`、`label`、`is_dead`、`field_x/field_y`；`xywh_box`、`confidence`、`track_id` 暂未填充。
- **场地坐标**：`HomographyTransformer::pixelToField` 用 `configs/perspective_calib.json` 做单应变换（掩码路径当前硬编码）。

### 飞镖闸门检测（stage_dart）

- 独立第 4 阶段：整帧输入 640×640，YOLO11n 模型内嵌 NMS，输出 `[1,300,6]`（`x1,y1,x2,y2,conf,cls`），预处理为 BGR 直通 + letterbox，阈值 `stage_dart_conf`。
- 类别：`0=gate_closed`、`1=gate_partial`、`2=gate_open`，显示名由 `stage_dart_labels` 配置。
- 当前帧取置信度最高的闸门框作为状态：绘制在 `detect_view`（closed 红 / partial 橙 / open 绿），并每 5 秒在统计日志打印 `[StageD 闸门]` 耗时与当前状态。
- **当前只做显示与日志，未发布到 ROS 话题**；`detect_result` / `location` 中不包含闸门状态。

### 激光雷达（GPU 管线）

```text
原始点云 → 距离过滤(1~40m) + TF(map) + 分区 + 背景体素减除
  ├─ filtered（距离过滤后全部点）→ lidar_pcds（10Hz 重发缓存，registration 使用）
  ├─ 场内动态点 3 帧累积 → target_pointcloud（best effort，显示 / 调试）
  ├─ 无人机区 / 飞镖区点 3 帧累积 → livox/lidar_other（radar 无人机 KF）
  └─ 场内动态点累积 → GPU eps 邻域表 + CPU BFS（eps=0.25, min=5）
        → lidar_clusters（map 系质心，intensity=簇点数，stamp=源点云时间戳）
```

- 静态背景地图在启动时一次性构建 GPU 体素网格（cell = `background_threshold`）；背景地图路径仍为硬编码，见 `docs/PROJECT_ANALYSIS.md`。
- TF 不可用时降级为“仅距离过滤并照常发布 `lidar_pcds`”，避免 registration 拿不到点云而无法启动。
- 分区：`main`（场地内、z<1.4、排除停机坪斜线区）→ 背景减除；`other`（无人机区 / 飞镖区）单独累积。
- QoS：`lidar_pcds`、`lidar_clusters`、`livox/lidar_other` 为 reliable；`target_pointcloud`、`background_map_debug` 为 best effort。

### KF 融合（radar）

```text
clusterCb (lidar_clusters):
  predict：按真实 dt 重建 F/Q（dt 钳制 0.02~0.5s）
  match  ：car_max_speed*dt + detect_r → 最近邻 update；无匹配则新建 KF
  清理   ：last_time > max_inactive_time → 保存 last_known(-cid, 10s)
  发布   ：debug 全量 / 仅敌军 + 己方哨兵；同 cid 后写覆盖；坐标钳位
  追加   ：无人机 KF（hits ≥ 3）

detectCb (detect_result):
  用 Robots.header.stamp 对齐 KF 历史点（时间窗 1s + 空间半径）
  getColor：颜色多数投票（D 不投）；getNumber：选中颜色的数字多数票

otherCb (livox/lidar_other):
  DBSCAN(0.3/5) → 无人机 KF（仅维护，不再发布 location）
```

- 颜色 / 数字 / 位置写入 `Locations`（`location`），红方 id 1~7、蓝方 101~107；`debug_coordinate_publish=false` 时仅发布敌军 + 己方哨兵。
- 无人机颜色迟滞：x<13.5 → Red(6)，x>14.5 → Blue(106)，死区保持。

### 停用节点说明

`sentry_decision`（攻防判定、威胁评估、`sentry_targets`）与 `ai_decision`（`ai_nav`）当前均被 CMake 停用，`display_panel` 仍保留对 `sentry_targets` / `ai_nav` 的订阅，但当前无发布者。`sentry_decision` 的历史实现说明见 `docs/PROJECT_ANALYSIS.md`。

---

## 话题

| 话题 | 发布 → 订阅 | 说明 |
|------|------------|------|
| `/livox/lidar` | livox 驱动 → lidar | 原始点云 |
| `lidar_pcds` | lidar → registration | 距离过滤后的点云（10Hz 重发缓存，配准用） |
| `lidar_clusters` | lidar → radar | 地面动态点聚类质心，map 系，intensity=簇点数 |
| `target_pointcloud` | lidar → Web UI / rviz | 3 帧累积的场内动态点云（显示用） |
| `livox/lidar_other` | lidar → radar（和 Web UI 统计） | 无人机区 / 飞镖区点云 |
| `detect_result` | detect → radar / Web UI | 视觉检测结果（`Robots`，带图像时间戳） |
| `detect_view` | detect → Web UI | 叠加框的检测图像 |
| `location` | radar → display_panel / judge_messager / Web UI | 融合位置（车辆 + last_known + 无人机 KF） |
| `sentry_targets` | （sentry_decision 停用，无发布者）→ display_panel / Web UI | 哨兵决策标记 |
| `ai_nav` | （ai_decision 停用，无发布者）→ display_panel / Web UI | AI 导航点 |
| `/map_view` | display_panel → Web UI / rviz | 小地图画面 |
| `background_map_debug` | lidar → rviz | 背景地图调试 |
| `/global_pcd_map` | registration → rviz | 配准全局地图 |
| `image_raw` | hik_camera_node → 外部 | 相机原图（hik 模式） |
| `/compressed_image` | rosbag → detect | rosbag 模式图像输入（话题名可配） |

## QoS

| 话题 | 发布端 | 订阅端 |
|------|--------|--------|
| `detect_result` | detect：sensor_data（best effort, depth 3） | radar：sensor_data；Web UI：reliable(5)（与发布端不匹配，见 `docs/PROJECT_ANALYSIS.md`） |
| `detect_view` | detect：sensor_data（best effort, depth 3） | Web UI：reliable(2)（与发布端不匹配，见 `docs/PROJECT_ANALYSIS.md`） |
| `lidar_clusters` | lidar：reliable(10) | radar：reliable(10) |
| `lidar_pcds` | lidar：reliable(10) | registration：SensorDataQoS（best effort） |
| `livox/lidar_other` | lidar：reliable(10) | radar：reliable(10)；Web UI：best_effort(5) |
| `target_pointcloud` / `background_map_debug` | lidar：best_effort(5) | Web UI：best_effort(5)；rviz 按默认 |
| `location` | radar：reliable(10) | display_panel：reliable(10)；judge_messager：best_effort(5)；Web UI：reliable(10) |

---

## 项目结构

```text
RM_radar_Cpp_2027/
├── bringup.sh
├── README.md
├── configs/
├── docs/
│   └── PROJECT_ANALYSIS.md       # 系统分析 + 已知问题
├── model/{ONNX,TensorRT}/
├── source/{maps,pointclouds}/
├── src/
│   ├── hnurm_radar/src/
│   │   ├── detect.cpp            # 视觉检测（4 阶段调度、SORT、消息发布）
│   │   ├── infer.cu              # CUDA/TensorRT 推理（含 stage_dart）
│   │   ├── tracker.cpp           # SORT 式车辆追踪
│   │   ├── lidar.cpp             # 点云处理调度 + 聚类发布
│   │   ├── lidar_gpu.cu          # GPU 距离过滤 / TF / 分区 / 背景减除 / 邻域表
│   │   ├── radar.cpp             # KF 融合 + 无人机 KF
│   │   ├── display_panel.cpp     # 小地图可视化
│   │   ├── judge_messager.cpp    # 裁判系统串口通信
│   │   ├── hik_camera_node.cpp   # 相机驱动
│   │   └── HomographyTransformer.cpp
│   ├── registration/             # ICP 配准
│   ├── detect_result/            # 自定义消息
│   ├── radar_web_ui/             # 调试 Web UI
│   ├── livox_ros_driver2/        # Livox 驱动
│   └── Livox-SDK2/ Quatro/
└── log/
```

## 参考

- [T-DT 2025 Radar](https://github.com/T-DT-Algorithm-2024/T-DT-2024-Radar)
- [HNURM Radar 2026](../HNURM-radar-2026/)

## License

MIT
