
# RM_radar_Cpp_2027 系统分析报告

> 初版：2026-08-03；最近更新：2026-12-15
> 依据：当前工作树源码 / configs / CMake / 消息定义（工作树 HEAD：`dbba1e0`，对应 2026-12-15 的改动）
> 符号约定：🔴 高 | 🟡 中 | 🟢 低 | ✅ 已核对源码 | 📋 源码推断，未运行实测

---

## 一、项目概述

湖南大学 RoboMaster 2027 雷达站（C++ / ROS2 Humble）：激光雷达 + 单目相机 → 4 阶段 TensorRT 视觉推理（车 / 装甲 / 数字 / 飞镖闸门）→ GPU 点云处理与聚类 → KF 融合定位（`location`）→ 小地图显示、裁判系统串口上报、调试 Web UI。

- 硬件：Livox HAP（激光雷达）、Hikvision CH-120-10UC（3072×2048 BayerRG8）、RTX 5060+（CC 12.0）
- 软件栈：ROS2 Humble / CUDA + TensorRT 10.x / OpenCV 4 / PCL 1.12 / small_gicp + Quatro + TEASER++ / Livox-SDK2 / MVS SDK
- 前身：HNURM-radar-2026（Python）；设计对齐：T-DT 2025 Radar

### 当前节点（以 CMake 为准）

| 节点 | 文件 | 状态 / 职责 |
|------|------|------------|
| `detect` | `detect.cpp` + `infer.cu` + `tracker.cpp` | 4 阶段 TensorRT + SORT 车辆追踪 + 3 帧身份投票；发布 `detect_result` / `detect_view` |
| `lidar` | `lidar.cpp` + `lidar_gpu.cu` | GPU 距离过滤 / TF / 分区 / 背景减除；聚类并发布 `lidar_pcds`、`lidar_clusters` 等 |
| `radar` | `radar.cpp` | 地面车辆 KF 融合（订阅 `lidar_clusters` + `detect_result`），无人机 KF；发布 `location` |
| `hik_camera_node` | `hik_camera_node.cpp` | 海康 MVS 驱动 + 共享内存 `/hik_camera` |
| `display_panel` | `display_panel.cpp` | 场地小地图 + 订阅 `location` / `sentry_targets` / `ai_nav`；发布 `/map_view` |
| `judge_messager` | `judge_messager.cpp` | 串口通信（0x0305 坐标 + 0x0301 双倍易伤） |
| `registration_node` | `registration/` | Quatro + small_gicp 配准，发布 TF `map→livox_frame` |
| `web_ui_node` | `radar_web_ui/` | 调试 Web UI（端口 8766），含地图 / 解析波 / 运行状态三页 |
| `livox_ros_driver2_node` | `livox_ros_driver2/` | Livox HAP 驱动 |
| `detect_dart_test` | — | **已停用**（CMake 注释，源码不在仓库，本地 `tmp/` 有副本） |
| `sentry_decision` | — | **已停用**（CMake 注释，源码不在仓库，本地 `tmp/` 有副本） |
| `ai_decision` | — | **已停用**（CMake 注释，源码不在仓库，本地 `tmp/` 有副本） |

### 关键设计约定（当前代码）

1. **坐标系**：PCD 地图 = 裁判系统坐标系（红方补给站原点，X 朝蓝 28m，Y 朝红方停机坪 15m）。`configs/main_config.yaml:1-17`
2. **ID 约定**：R1-R7 → 1-7；B1-B7 → 101-107；`debug_coordinate_publish=true` 时全量发布，**比赛必须 false**（仅敌军 + 己方哨兵 7/107）。
3. **身份来源**：`detect` 直接使用 Stage2 模型颜色（0=D / 1=R / 2=B）+ Stage3 数字，不再使用 BGR 通道均值差分定色。颜色 / 数字做 3 帧多数投票；当帧代表装甲为 `D` 时置 `is_dead=true`，输出颜色回退最近存活色，无历史颜色时 `label` 为 `D+数字`。
4. **点云 / 聚类**：`lidar` 在 GPU 上完成距离过滤、TF→map、分区与背景减除，再对 3 帧累积的场内动态点做聚类，发布 map 系簇质心 `lidar_clusters`；`radar` 不再做地面 DBSCAN，只消费 `lidar_clusters` 做 KF。无人机通道仍在 `radar` 内用 `livox/lidar_other` 做 DBSCAN。
5. **时间对齐**：`detect` 在 `Robots.header.stamp` 填入图像时间戳；`lidar_clusters.header.stamp` 取源点云时间戳；`radar::cameraMatch` 优先用消息时间戳，轨迹历史无源时间戳时回退本地接收时间。
6. **last_known 轨迹**：KF 超时删除前保存最后已知位置（负 id），10s 有效；live KF 覆盖同 id 时跳过。
7. **本仓库保留文档**：`README.md` 与本文；其余历史分析 / 计划文档已从仓库移除（本地保留）。

---

## 二、架构与数据流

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

### 话题与 QoS 矩阵（2026-12-15）

| 话题 | 发布端 | 订阅端 | QoS |
|------|--------|--------|-----|
| `/livox/lidar` | livox 驱动 | lidar | lidar 订阅 reliable(10) |
| `lidar_pcds` | lidar（10Hz 重发缓存） | registration | 发布 reliable(10)；订阅 SensorDataQoS（best effort） |
| `lidar_clusters` | lidar | radar | reliable(10) |
| `target_pointcloud` | lidar | radar_web_ui / rviz | 发布 best_effort(5)；Web UI best_effort(5) |
| `background_map_debug` | lidar | rviz / 调试 | best_effort(5) |
| `livox/lidar_other` | lidar | radar、radar_web_ui | 发布 reliable(10)；radar reliable(10)，Web UI best_effort(5) |
| `detect_result` | detect | radar、radar_web_ui | 发布 sensor_data（best effort, depth 3）；radar sensor_data；Web UI reliable(5)（见 4.1） |
| `detect_view` | detect | radar_web_ui | 发布 sensor_data（best effort, depth 3）；Web UI reliable(2)（见 4.1） |
| `location` | radar | display_panel、judge_messager、radar_web_ui | 发布 reliable(10)；display_panel reliable(10)，judge best_effort(5)，Web UI reliable(10) |
| `sentry_targets` | （sentry_decision 停用，当前无发布者） | display_panel、radar_web_ui | reliable |
| `ai_nav` | （ai_decision 停用，当前无发布者） | display_panel、radar_web_ui | reliable |
| `/map_view` | display_panel | radar_web_ui / rviz | reliable(1) |
| `/global_pcd_map` | registration（0.5Hz） | rviz | reliable |
| `image_raw` | hik_camera_node | 外部查看 | reliable |
| `/compressed_image` | rosbag | detect（rosbag 模式） | sensor_data |
| `/initialpose` | 外部标定工具 | registration | 默认 |

### 消息接口

- `DetectResult.msg`：`xyxy_box`、`xywh_box`、`track_id`、`label`、`confidence`、`is_dead`、`field_x/y/z`。`label` 语义为 `R1`/`B3`，死亡且无历史颜色时为 `D1`。
- `Robots.msg`：新增 `std_msgs/Header header`（detect 填图像时间戳，供 radar 时间对齐）+ `DetectResult[] detect_results`。
- `Locations.msg` / `Location.msg`：`Location` 含 `x/y/z`、`id`、`label`（`"Red"` / `"Blue"`）。
- **detect 当前只填充 `xyxy_box`、`label`、`is_dead`、`field_x/field_y`**；`xywh_box`、`confidence`、`track_id` 未填充（详见 4.1）。

---

## 三、模块级分析

### 3.1 detect（`detect.cpp` 722 行 + `infer.cu` 401 行 + `tracker.cpp` 250 行）

**流水线**：多线程四段式 —— 采集（hik 共享内存轮询 / rosbag 解码线程 / else 分支订阅 `image`）→ 处理（单线程，取最新帧丢弃积压）→ 显示 → 发布。

```text
原图
 ├─ Stage1 1280² 整车 YOLO → N 个车框
 │    └─ 每车 ROI 裁剪 → Stage2 192² 装甲板 YOLO → 每车 M 块装甲
 │         └─ 每装甲 expand×1.1 → Stage3 196² 数字分类 → labels = [1,2,3,4,S]
 ├─ StageD 640² 飞镖闸门 YOLO11n（整帧，独立分支）
 └─ 车辆框 → ObjectTracker（SORT：7 维 Kalman + IoU 匈牙利）→ track_id
      装甲板通过 InferArmor.car_index 直接归属到车，再回填 track_id
      每车按 armor_conf 取代表装甲 → 3 帧多数投票 → detect_result
      pixelToField(单应变换) → field_x/y
```

**关键事实**：

- 配置来自 `configs/detector_config.yaml`（模型路径、各阶段阈值、数字标签、`stage_dart_*`）；`main_config.yaml` 提供 `my_color`、`camera.mode`、最小地图路径等。配置文件按相对路径加载，依赖项目根目录为 CWD。
- **stage_dart（飞镖闸门检测）**：`InferEngine::runDartStage` 用 640×640 整帧 letterbox + BGR 直通预处理，模型内嵌 NMS，输出 `[1,300,6]`（x1,y1,x2,y2,conf,cls）；按 `stage_dart_conf` 过滤并按模型坐标系反 letterbox；类别默认 `gate_closed` / `gate_partial` / `gate_open`。`detect.cpp` 取置信度最高框作为当前帧闸门状态，绘制到 `detect_view`（closed 红 / partial 橙 / open 绿），并在 5s 统计日志打印 `[StageD 闸门]` 耗时与状态。**状态当前不进入任何消息 / 话题**。
- 阶段顺序：Stage1 → StageD → Stage2/3。StageD 与装甲链路无数据依赖。
- 追踪器：`ObjectTracker(0.3f, 30, 3)`；状态 `[cx,cy,s,r,vx,vy,vs]`；IoU 阈值 0.3 的匈牙利匹配；`hits < min_hits` 时返回 -1；`trackHits(id)` 供同帧同身份去重。
- 身份历史：`TrackHistory` 窗口 3 帧；同帧同 `label` 只发一个（优先命中次数 → `armor_conf` → track id）；`missed >= 5` 清理。
- 消息字段：`Robots.header.stamp = 输入图像时间戳`；只填 `xyxy_box`、`label`、`is_dead`、`field_x/field_y`。
- 统计：每 5s 日志打印 FPS、Stage1/2/3/D 耗时、StageD 当前状态、`detect_result` 数量。
- 显示：`detect_view` 发布原图上叠加检测框后的图像；本机还开 OpenCV 窗口（Detector、MiniMap）。
- 配置中 `stage_three_conf`、`tracker_path`、`params.life_time`、`filter.process_noise/measurement_noise`、`is_record/record_fps` 未被消费（见 4.1）。

### 3.2 lidar（`lidar.cpp` 427 行 + `lidar_gpu.cu` 583 行）

```text
原始点云（lidar 系）
 → GPU：距离过滤(1~40m) + TF→map + 分区 + 背景体素减除
     ├─ filtered（距离过滤后的全部点，lidar 系）→ lidar_pcds（10Hz 重发缓存）
     ├─ 场内动态点（lidar 系）3 帧累积 → target_pointcloud（best effort）
     ├─ 无人机区 / 飞镖区点 3 帧累积 → livox/lidar_other
     └─ 场内动态点累积 → GPU eps 邻域表 + CPU BFS 聚类
           → 质心 × T_lidar2map → lidar_clusters（map 系，intensity=簇点数）
```

**关键事实**：

- GPU 背景网格由静态地图一次性构建（cell = `background_threshold`）；地图从硬编码路径加载（见 4.1）。
- TF 获取失败时降级为 `filter_only=true`：只做距离过滤并照常发布 `lidar_pcds`，避免 registration 无法获得点云、反过来又无法产生 TF 的启动死锁。
- 分区与旧 CPU 实现一致（`isMainCondD` / 无人机区 / 飞镖区）；GPU kernel 同时统计飞镖区 / 蓝方无人机区 / 红方无人机区点数，`detectAndLog` 只打印告警日志（无人机区 >40 点、飞镖区 >5 点）。
- 聚类：`lidar` 从 `main_config.yaml` 读取 `cluster_eps`（0.25）/ `cluster_min_samples`（5）；GPU 只做 eps 邻域表（CSR），聚类决策用原 BFS 在 CPU 完成；簇质心 3D 均值加 intensity=簇点数，按源点云时间戳发布。
- 发布频率：`publishRawLoop` 以 10Hz 重发最近缓存点云到 `lidar_pcds`；`target_pointcloud`、`livox/lidar_other` 在每帧回调里随 3 帧累积发布。
- QoS：功能链路 reliable；显示用 `target_pointcloud` / `background_map_debug` 为 best_effort(5)。
- 代码中保留作者备注“聚类有点小问题，后面再优化”，聚类精度 / 稳定性未做实测验证。

### 3.3 radar（`radar.cpp` 699 行）

```text
clusterCb (lidar_clusters，地图系质心):
  Step1 全部 KF predict（按真实 dt 重建 F/Q，dt 钳制 0.02~0.5s）
  Step2 逐质心匹配（car_max_speed*dt + detect_r）→ 最近邻 update / 无匹配新建 KF
  Step3 last_time > max_inactive_time 删除；有视觉身份的存 last_known(-cid, 10s)
  Step4 同 cid 后写覆盖；按 debug/敌军/己方哨兵过滤；位置钳位 [-2,30]×[-2,17]
  Step5 appendAirLocations（hits≥3 的无人机 KF）

detectCb (detect_result):
  用 Robots.header.stamp 对所有 KF 做 cameraMatch（时间窗 1s + 空间半径 detect_r）
  身份：getColor 颜色多数投票（D 不投）；getNumber 按当选颜色的数字票

otherCb (livox/lidar_other):
  DBSCAN(0.3/5) → 无人机 KF（max_speed=10、delete_time=3、detect_r=1.5）
  仅维护 KF，不再发布 location
```

**关键事实**：

- 配置：`filter.max_inactive_time`（1.5）、`filter.max_velocity`（2.5）、`filter.jump_threshold`（1.0）分别映射 `delete_time` / `car_max_speed` / `detect_r`；KF 噪声 `sigma_q=50`、`sigma_r=0.1` 仍硬编码。
- `parseLabel` 只识别 `B/R` 前缀，颜色其它值按 unknown 处理并在 `detectCb` 跳过；**`is_dead` 与 `D` 前缀当前不被 radar 使用**。
- `cameraMatch` 的 `TIME_THRESHOLD=1.0s`，源码注释提示“还有小问题，可能导致身份固化”。
- 源码中仍保留 `detect_cache_`（只写不读）和 rosbag 模式下空 lambda 的 `sub_comp_`（死代码）；`otherCb` 已不再发布地面 / 合并 `location`，`location` 只在 `clusterCb` 内发布。
- 无人机颜色迟滞缓存仍以 `KalmanFilterPlus*` 为 key（`air_color_cache_`），vector 扩容后指针可能失效。

### 3.4 display_panel（`display_panel.cpp` 310 行）

- 以约 15fps 绘制场地底图，叠加 `location`（车辆）、`sentry_targets`、`ai_nav`；发布 `/map_view`。
- 地图相对路径通过 `$HOME/rm_lidar_2027/RM_radar_Cpp_2027` 拼接（见 4.1）。
- `sentry_decision` / `ai_decision` 停用后，`sentry_targets`、`ai_nav` 订阅仍存在但当前无发布者。

### 3.5 judge_messager（`judge_messager.cpp` 248 行）

- 150ms 循环：订阅 `location`（best_effort）→ 映射到 12 个槽位（对方 6 车 + 己方 6 车，坐标单位 cm）→ 打包 0x0305（48B）写入串口；另发 0x0301 子内容 `0x0233`（敌方 24B 坐标给己方哨兵）与 0x0301 子内容 `0x0121`（双倍易伤，`times=1`）。
- 只写不读（无心跳 / 应答闭环）；`openSerial` 未真正使用 bps 参数（恒 B115200）；双倍易伤每 150ms 无条件发送，无去抖。

### 3.6 registration（`registration_node.cpp` 615 行）

- 订阅 `lidar_pcds`（launch 注入 `pointcloud_sub_topic: /lidar_pcds`，SensorDataQoS）；2s 定时器触发配准；10ms 定时器转发 TF `map→livox_frame`；发布 `/global_pcd_map`。
- 初始位姿可由 `main_config.yaml` 的 `initial_pose`（红 / 蓝）或 `/initialpose` 提供；配准使用 Quatro 引导 + small_gicp 迭代，含跳变防护与失败重置逻辑。
- 订阅回调和定时器回调对 `source_cloud_` 等成员的访问仍无互斥保护（沿用旧分析结论，未在本次复核）。

### 3.7 hik_camera_node（`hik_camera_node.cpp` 397 行）

- 海康 MVS 驱动：3072×2048 BayerRG8（60fps）→ BGR8 → 写共享内存 `/hik_camera`；可选发布 `image_raw`。
- 共享内存头布局在写端（hik）与读端（detect）各自硬编码；写入顺序（先数据后帧号）是唯一同步机制。

### 3.8 HomographyTransformer

- `pixelToField`：H_ground 透视 → 地图范围校验 → 掩码非黑点切换 H_highland → 归一化到 28×15。
- detect 当前固定使用 `configs/perspective_calib.json` 与 `data/maps/competition_2026/pfa_map_mask_2025.jpg`（不随 `scene` 切换）。

### 3.9 停用节点

- `sentry_decision`：0.5s 节流处理 `location` → 攻防判定 / 威胁评估 / 导航输出；依赖 `cost_map`（A* 未接线）、`sentry` 配置段（实际 main_config 不存在）等历史问题。当前 CMake 注释、源码不在仓库，相关问题随节点停用搁置。
- `ai_decision`：哨兵模型推理（sentry_v1/v2 引擎），输出 `ai_nav` 与显示标记；当前停用。`main_config.yaml` 的 `ai.*` 配置段保留。
- `detect_dart_test`：飞镖闸门检测的离线测试节点，已被 stage_dart 主链路取代并停用。

### 3.10 辅助资产

- 模型：活动模型在 `model/TensorRT/`（car / armor2_hku / digit5 / dart_best）与 `model/ONNX/`；CMake 安装整个 `model` 目录。`dart_best.engine` / `dart_best.onnx` 已入库，训练权重 `dart_best.pt` 保留在本地未入库。
- `bringup.sh`：一键启动脚本，仍包含已停用的 `sentry_decision` / `ai_decision`；`LD_LIBRARY_PATH` 硬编码 TensorRT 路径；`source install/setup.bash` 在 `cd` 到项目根目录之前执行。
- `scripts/`：标定 / 测试工具链（Python）。
- `source/`：地图与点云（`competition_2026` / `lab`）。
- 文档：仓库仅保留 `README.md` 与本文；其余历史文档（DART 方案、弹道拟合、KNOWN_ISSUES、IMPROVEMENT_PLAN、WEB_UI、WEBUI_LEARNING_GUIDE）已从仓库移除，本地保留。

---

## 四、问题与风险（2026-12-15 核对）

### 4.1 当前开放问题

| # | 问题 | 位置 | 级别 | 状态 |
|---|------|------|:----:|------|
| 1.1 | lidar 背景地图路径硬编码到另一项目，忽略 `lidar.background_map_path` | `src/hnurm_radar/src/lidar.cpp:367` | 🔴 | ✅ | 路径史山
| 1.2 | display_panel 地图路径按 `$HOME/rm_lidar_2027/RM_radar_Cpp_2027` 拼接 | `src/hnurm_radar/src/display_panel.cpp:34` | 🔴 | ✅ |
| 1.3 | `bringup.sh` 仍启动已停用的 `sentry_decision` / `ai_decision`；且 source install 在 cd 之前 | `bringup.sh:18-21,29-30` | 🟡 | ✅ |
| 1.4 | detect 配置 / 标定 / 掩码依赖相对路径与硬编码，不给 `scene` 切换 | `detect.cpp:54-55,78-79` | 🟡 | ✅ |
| 1.5 | detect 只填 `xyxy_box` / `label` / `is_dead` / `field_x/y`；`xywh_box`、`confidence`、`track_id` 未填；消息注释仍写 3 阶段 / ByteTrack | `detect.cpp:453-460`、`detect_result/msg/*.msg` | 🟡 | ✅ |
| 1.6 | stage_dart 闸门状态只绘制 + 日志，不发布 ROS 话题，后续无法消费 | `detect.cpp:301-315,590-605` | 🟡 | ✅ |
| 1.7 | radar 忽略 `D` 前缀与 `is_dead`（parseLabel unknown → 跳过） | `radar.cpp:364-376,404-410` | 🟡 | ✅ |
| 1.8 | cameraMatch 时间窗 1s；源码注释提示可能导致身份固化 | `radar.cpp:196-224` | 🟡 | ✅ |
| 1.9 | KF 噪声 Q/R 硬编码；`filter.process_noise/measurement_noise` 未被消费 | `radar.cpp:94-95`、`configs/detector_config.yaml` | 🟡 | ✅ |
| 1.10 | Web UI 以 reliable 订阅 `detect_result` / `detect_view`，而 detect 用 sensor_data（best effort）发布，按 ROS2 QoS 规则不匹配 | `web_ui_node.py:548-577`、`detect.cpp:99,118-119` | 🟡 | 📋 |
| 1.11 | detect MiniMap 用 `coords[i]` 配 `armors[i]`，无有效场地坐标的装甲会使后续标签错位 | `detect.cpp:559-568` | 🟡 | ✅ |
| 1.12 | registration 订阅回调与定时器回调对 `source_cloud_` 等无锁并发访问 | `registration/src/registration_node.cpp` | 🟡 | 📋（沿用旧结论） |
| 1.13 | infer.cu CUDA 调用无错误检查；`lidar_gpu` 内部有错误字符串检查但不覆盖全部调用 | `infer.cu` | 🟡 | ✅ |
| 1.14 | judge_messager 每 150ms 无条件发双倍易伤 0x0301、只写不读、bps 参数未生效 | `judge_messager.cpp` | 🟡 | ✅ |
| 1.15 | 无人机颜色缓存以 `KalmanFilterPlus*` 为 key，vector 扩容后失效 | `radar.cpp:349,485` | 🟢 | ✅ |
| 1.16 | CMake 中 `CUDA_ARCHITECTURES "120"` 对 detect / lidar 硬编码 | `src/hnurm_radar/CMakeLists.txt:93,137` | 🟢 | ✅ |
| 1.17 | `detector_config.yaml` 未消费字段：`stage_three_conf`、`tracker_path`、`life_time`、`filter.process_noise/measurement_noise`、`is_record/record_fps` | configs | 🟢 | ✅ |
| 1.18 | `main_config.yaml` 未消费字段：`lidar.height_threshold`、`publish_projected`、`voxel_size`、`background_map_path`；`camera.exposure_time/gain/video_source/test_image` 未被 hik / detect 使用 | configs | 🟢 | ✅ |
| 1.19 | `camera.mode` 的 `test` / `video` 分支未实现（非 hik / rosbag 一律订阅 `image`） | `detect.cpp:101-112` | 🟢 | ✅ |
| 1.20 | radar 死代码：`detect_cache_` 只写不读；rosbag 模式下 `sub_comp_` 为空 lambda 订阅 | `radar.cpp` | 🟢 | ✅ |
| 1.21 | lidar 聚类代码作者备注“有点小问题，后面再优化”，未做精度 / 实时性实测 | `lidar.cpp` / `lidar_gpu.cu` | 🟢 | 📋 |
| 1.22 | tracker 参数待调（作者备注），SORT 参数未做赛道调优 | `tracker.cpp` | 🟢 | 📋 |
| 1.23 | `display_panel` 保留 `sentry_targets` / `ai_nav` 订阅但无发布者 | `display_panel.cpp:52-58` | 🟢 | ✅ |

### 4.2 已解决 / 不再适用（相对 2026-08-03 初版）

- tracker 的 `SimpleKalmanFilter` 预测死代码 → 已重写为 SORT（7 维 Kalman + 匈牙利匹配），`predict` 每帧调用。
- 丢弃 Stage2 模型颜色、改用 BGR 差分 → 已改为直接使用模型颜色 `D/R/B`。
- `location` 由 `clusterCb` / `otherCb` 双路发布（~20Hz）→ `otherCb` 不再发布，仅 `clusterCb` 发布。
- DBSCAN 参数段缺失 → `cluster_eps` / `cluster_min_samples` 迁到 `main_config.yaml` 的 `lidar` 段，由 lidar 读取。
- lidar 背景减除阈值硬编码 0.20 → 改为读取 `lidar.background_threshold`。
- `radar_t.cpp` 损坏副本、`model/model/` 遗留目录、旧模型文件等清理项已在历史中处理。
- `sentry_decision` 相关（cost_map A* 未接线、display 标签不匹配、sentry 配置段缺失）随节点停用不再适用。

---

## 五、改进建议

**部署前必须处理**
1. 消除机器硬编码路径：lidar 背景地图（1.1）、display_panel 地图（1.2）、detect 标定 / 掩码（1.4）；把 `lidar.background_map_path` 真正接上。
2. 修正 `bringup.sh`：去掉已停用节点命令，调整 `source install/setup.bash` 与 `cd` 顺序（1.3）。
3. 发布前确认 `debug_coordinate_publish: false`。
4. 确认本机 GPU 架构与 `CUDA_ARCHITECTURES` 一致（1.16）。

**稳定性 / 接口**
5. Web UI 的 `detect_result` / `detect_view` 订阅改为与发布端一致的 best effort，或把 detect 发布端改为 reliable（1.10）。
6. detect_result 补填 `track_id` / `confidence` / `xywh_box` 或精简消息定义（1.5）。
7. 如需反导预警：把 stage_dart 闸门状态接入消息 / 话题，并让 radar 使用 `is_dead` / `D` 标签（1.6、1.7）。
8. registration 加锁（1.12）；infer.cu 加 CUDA 错误检查宏（1.13）。

**数据质量 / 整洁**
9. KF 噪声参数化（1.9）；cameraMatch 时间窗与身份固化问题（1.8）。
10. 清理未消费配置字段（1.17、1.18）、死代码（1.20）、MiniMap 索引错位（1.11）。
11. lidar 聚类与 tracker 参数按实测数据调优（1.21、1.22）。

---

## 六、2026-12-15 变更记录
两个月没提交了先把传统部分一块push了（）
- **stage_dart 飞镖闸门检测**：`InferEngine` 新增第 4 阶段（`model/TensorRT/dart_best.engine`，YOLO11n，内嵌 NMS），detect 取最高置信框作为 `gate_closed` / `gate_partial` / `gate_open` 状态，绘制到 `detect_view` 并打印耗时 / 状态日志。
- **视觉追踪 / 身份**：tracker 重写为 SORT（图像域 7 维 Kalman + IoU 匈牙利）；`armor_conf`、`car_index` 写入 `InferArmor`；颜色改用 Stage2 输出；身份历史 3 帧；新增 `is_dead` 与 `D+数字` 标签；同帧同 label 去重；帧队列携带图像时间戳。
- **消息接口**：`Robots.msg` 增加 `std_msgs/Header`；`DetectResult.msg` 增加 `bool is_dead` 且 `label` 语义更新；`detect_result` 增加 `std_msgs` 依赖。
- **lidar GPU 管线**：新增 `lidar_gpu.hpp` / `lidar_gpu.cu`；GPU 完成距离过滤 / TF / 分区 / 背景体素减除；聚类从 radar 迁入 lidar；新增 `lidar_clusters` 话题（map 系质心，intensity=簇点数，源点云时间戳）；TF 缺失时降级发布 `lidar_pcds`；`publishRawLoop` 100Hz→10Hz；显示话题改 best effort；`background_threshold` 改读配置并新增 `cluster_eps` / `cluster_min_samples`。
- **radar**：移除地面 DBSCAN，改订阅 `lidar_clusters`；KF 按真实 dt 每帧重建 F/Q（dt 钳制 0.02~0.5s）；history 记录源时间戳 / 接收时间，优先用源时间戳匹配；同 cid 去重改为后写覆盖；`otherCb` 不再发布 `location`。
- **Web UI**：`target_pointcloud`、`livox/lidar_other` 订阅改 best effort（`target_pointcloud` 发布端本身为 best effort，避免 QoS mismatch；`livox/lidar_other` 发布端 reliable，订阅端 best effort 兼容）。
- **节点清理**：CMake 停用 `detect_dart_test`、`sentry_decision`、`ai_decision`，源码删除（本地 `tmp/` 有副本）；install 列表同步收缩。
- **模型**：新增 `model/TensorRT/dart_best.engine` 与 `model/ONNX/dart_best.onnx`（`.pt` 未入库）。

---

## 附：文件清单（当前）

```text
RM_radar_Cpp_2027/
├── README.md / docs/PROJECT_ANALYSIS.md
├── bringup.sh / .gitignore
├── configs/            # main_config.yaml、detector_config.yaml、converter_config*.yaml、perspective_calib*.json 等
├── model/              # TensorRT/(car, armor2_hku, digit5, dart_best) ONNX/...
├── scripts/            # 标定 / 测试脚本
├── source/             # maps/{competition_2026,lab}、pointclouds/{background,registration}
├── src/
│   ├── hnurm_radar/    # detect / lidar / radar / hik_camera_node / display_panel / judge_messager
│   │   └── include/hnurm_radar/（infer、tracker、lidar_gpu、HomographyTransformer 等）
│   ├── registration/   # small_gicp + Quatro 配准
│   ├── detect_result/  # 自定义消息（Robots、DetectResult、Locations、Location 等）
│   ├── radar_web_ui/   # 调试 Web UI
│   └── livox_ros_driver2/ + Livox-SDK2/ + Quatro/
└── log/ build/ install/  # gitignored
```
