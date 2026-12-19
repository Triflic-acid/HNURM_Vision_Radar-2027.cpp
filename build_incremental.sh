#!/usr/bin/env bash
# 增量编译脚本：复用已有 build/ 和 install/，不执行清理。
#
# 用法：
#   ./build_incremental.sh                         # 增量编译所有包
#   ./build_incremental.sh hnurm_radar             # 只编译指定包
#   ./build_incremental.sh hnurm_radar radar_web_ui
#
# 注意：
#   - 修改 detect_result 等消息包后，依赖包的编译文件需要同时重新生成；
#     不确定时不要传包名，直接全量增量编译。
#   - 修改 CMakeLists.txt、编译选项或切换编译器后，可能需要重新配置对应包。

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    sed -n '2,12p' "$0"
    exit 0
fi

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
    echo "错误: 未找到 /opt/ros/humble/setup.bash"
    exit 1
fi

source /opt/ros/humble/setup.bash

TRT_ROOT="${TENSORRT_DIR:-/opt/TensorRT-10.13.2.6}"
if [[ ! -f "$TRT_ROOT/include/NvInfer.h" || ! -e "$TRT_ROOT/lib/libnvinfer.so" ]]; then
    echo "错误: TensorRT SDK 不完整: $TRT_ROOT"
    echo "请确认存在 include/NvInfer.h 和 lib/libnvinfer.so"
    exit 1
fi

export TENSORRT_DIR="$TRT_ROOT"
export LD_LIBRARY_PATH="$TRT_ROOT/lib:${LD_LIBRARY_PATH:-}"

# Livox ROS 2 驱动上游不跟踪 package.xml，构建前按需生成。
LIVOX_DIR="$ROOT/src/livox_ros_driver2"
if [[ ! -f "$LIVOX_DIR/package.xml" ]]; then
    cp "$LIVOX_DIR/package_ROS2.xml" "$LIVOX_DIR/package.xml"
    echo "已生成: $LIVOX_DIR/package.xml"
fi

# 指定单包编译时，让已有的工作空间 install 作为依赖 overlay。
if [[ -f "$ROOT/install/setup.bash" ]]; then
    source "$ROOT/install/setup.bash"
fi

build_args=(--symlink-install)
if [[ $# -gt 0 ]]; then
    build_args+=(--packages-select "$@")
fi

echo "项目目录: $ROOT"
echo "TensorRT: $TENSORRT_DIR"
echo "编译参数: GCC/G++ 12, CUDA host g++-12, Release"
echo

colcon build \
    "${build_args[@]}" \
    --cmake-args \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=/usr/bin/gcc-12 \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12

echo
echo "增量编译完成。新终端请执行:"
echo "  source \"$ROOT/install/setup.bash\""
