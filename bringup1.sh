#!/bin/bash
# bringup_rosbag.sh — Rosbag 回放模式一键启动脚本（视觉检测 + 雷达融合）
#
# 用法：
#   ./bringup1.sh /path/to/rosbag [播放倍速]
#
# 示例：
#   ./bringup1.sh /home/mm/bags/全明星赛第一局 1.0
#
# 前置条件：
#   1. configs/main_config.yaml 中 camera.mode 为 "rosbag"
#   2. bag 中包含 /livox/lidar 和 /compressed_image
#   3. colcon build 已完成并 source install/setup.bash
#   4. 已安装 gnome-terminal
#   5. TensorRT 已安装到 /opt/TensorRT-10.13.2.6

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -lt 1 ]; then
    echo "用法: $0 /path/to/rosbag [播放倍速]"
    exit 1
fi

BAG="$1"
RATE="${2:-1.0}"
TRT_ROOT="${TENSORRT_DIR:-/opt/TensorRT-10.13.2.6}"
TRT_LIB="$TRT_ROOT/lib"

if [ ! -e "$BAG" ]; then
    echo "错误: rosbag 路径不存在: $BAG"
    exit 1
fi
BAG="$(realpath "$BAG")"

if [ ! -f "$ROOT/install/setup.bash" ]; then
    echo "错误: 未找到 $ROOT/install/setup.bash，请先完成 colcon build"
    exit 1
fi

if [ ! -f "$TRT_ROOT/include/NvInfer.h" ] || [ ! -e "$TRT_LIB/libnvinfer.so" ]; then
    echo "错误: TensorRT 未正确安装: $TRT_ROOT"
    echo "请确认 include/NvInfer.h 和 lib/libnvinfer.so 存在"
    exit 1
fi

if ! command -v gnome-terminal >/dev/null 2>&1; then
    echo "错误: 未找到 gnome-terminal；请在有图形界面的终端运行"
    exit 1
fi

source /opt/ros/humble/setup.bash
cd "$ROOT"
source install/setup.bash

open_terminal() {
    local title="$1"
    local cmd="$2"

    gnome-terminal --title="$title" -- bash -c \
        "cd '$ROOT'; \
         source /opt/ros/humble/setup.bash; \
         source '$ROOT/install/setup.bash'; \
         export TENSORRT_DIR='$TRT_ROOT'; \
         export LD_LIBRARY_PATH='$TRT_LIB':\"\${LD_LIBRARY_PATH:-}\"; \
         $cmd; \
         exec bash"
}

# rosbag 模式下由 bag 提供 /livox/lidar 和 /compressed_image，
# 因此不要启动 livox_ros_driver2 和 hik_camera_node。
cmds=(
    "ros2 launch registration registration.launch.py"
    "ros2 run hnurm_radar lidar"
    "ros2 run hnurm_radar detect"
    "ros2 run hnurm_radar radar"
    "ros2 run hnurm_radar display_panel"
    "ros2 launch radar_web_ui web_ui.launch.py"
)

# 需要接裁判系统串口时才启用
if [ "${START_JUDGE:-0}" = "1" ]; then
    cmds+=("ros2 run hnurm_radar judge_messager")
fi

for cmd in "${cmds[@]}"; do
    echo "Current CMD : $cmd"
    title="$(echo "$cmd" | awk '{print $2 " " $3}')"
    open_terminal "$title" "$cmd"
    sleep 1
done

echo "Starting rosbag playback: $BAG"
open_terminal "ros2 bag play" "ros2 bag play \"$BAG\" --rate \"$RATE\" --topics /livox/lidar /compressed_image"

echo
echo "已启动所有节点，Web UI: http://<本机IP>:8766"
