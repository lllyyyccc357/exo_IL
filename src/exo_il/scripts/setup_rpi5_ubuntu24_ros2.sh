#!/usr/bin/env bash
set -euo pipefail

# Raspberry Pi 5 (Ubuntu 24.04 ARM64) bootstrap for exo_IL Milestone 2:
# - Installs ROS 2 Jazzy (ros-jazzy-ros-base, ros-jazzy-v4l2-camera)
# - Creates Python virtual environment with ONNX Runtime / NCNN / serial deps
# - Installs local rokid_rpi_bt and exo_il packages in editable mode
#
# Usage:
#   ./setup_rpi5_ubuntu24_ros2.sh [--dry-run] [--venv /opt/exo_il/venv]

DRY_RUN=0
VENV_DIR="${EXO_IL_VENV:-${HOME}/.venvs/exo_il}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXO_IL_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROKID_BT_ROOT="$(cd "${EXO_IL_ROOT}/../rokid_rpi_bt" && pwd)"

usage() {
  cat <<'EOF'
Usage: setup_rpi5_ubuntu24_ros2.sh [OPTIONS]

Options:
  --dry-run        Print commands without modifying the system
  --venv PATH      Target Python virtual environment path (default: ~/.venvs/exo_il)
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --venv)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --venv requires a path argument" >&2
        exit 2
      fi
      VENV_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${EUID}" -eq 0 ]]; then
  SUDO=()
  TARGET_USER="${SUDO_USER:-root}"
else
  SUDO=(sudo)
  TARGET_USER="${USER}"
fi

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

echo "[1/6] Installing Ubuntu 24.04 base utilities, BlueZ, and V4L2/serial tools"
run_cmd "${SUDO[@]}" apt-get update
run_cmd "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
  ca-certificates \
  curl \
  gnupg \
  lsb-release \
  software-properties-common \
  locales \
  build-essential \
  cmake \
  pkg-config \
  python3-venv \
  python3-pip \
  python3-dev \
  v4l-utils \
  bluez \
  bluetooth \
  libbluetooth-dev \
  dbus \
  libopus0

echo "[2/6] Configuring ROS 2 Jazzy apt repository"
ROS_KEYRING="/usr/share/keyrings/ros-archive-keyring.gpg"
ROS_LIST="/etc/apt/sources.list.d/ros2.list"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o ${ROS_KEYRING}"
  echo "[dry-run] write ${ROS_LIST} for jazzy ($(dpkg --print-architecture))"
else
  "${SUDO[@]}" curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o "${ROS_KEYRING}"
  UBUNTU_CODENAME="$(. /etc/os-release && printf '%s' "${UBUNTU_CODENAME:-noble}")"
  ARCH="$(dpkg --print-architecture)"
  printf 'deb [arch=%s signed-by=%s] http://packages.ros.org/ros2/ubuntu %s main\n' \
    "${ARCH}" "${ROS_KEYRING}" "${UBUNTU_CODENAME}" | "${SUDO[@]}" tee "${ROS_LIST}" >/dev/null
fi

echo "[3/6] Installing ROS 2 Jazzy base and V4L2 camera packages"
run_cmd "${SUDO[@]}" apt-get update
run_cmd "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
  ros-jazzy-ros-base \
  ros-jazzy-v4l2-camera \
  python3-colcon-common-extensions

echo "[4/6] Granting ${TARGET_USER} dialout, video, and bluetooth group access"
if id "${TARGET_USER}" >/dev/null 2>&1; then
  run_cmd "${SUDO[@]}" usermod -aG dialout,video,bluetooth "${TARGET_USER}"
fi

echo "[5/6] Creating Python venv at ${VENV_DIR} with ONNX Runtime and NCNN deps"
run_cmd python3 -m venv --system-site-packages "${VENV_DIR}"
run_cmd "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
run_cmd "${VENV_DIR}/bin/pip" install \
  numpy \
  pyserial \
  onnxruntime \
  ncnn

echo "[6/6] Installing local rokid_rpi_bt and exo_il packages"
if [[ -d "${ROKID_BT_ROOT}" ]]; then
  run_cmd "${VENV_DIR}/bin/pip" install --no-build-isolation -e "${ROKID_BT_ROOT}"
else
  echo "WARNING: rokid_rpi_bt directory not found at ${ROKID_BT_ROOT}; skipping" >&2
fi
run_cmd "${VENV_DIR}/bin/pip" install --no-build-isolation -e "${EXO_IL_ROOT}"

cat <<EOF

Setup complete.
Next steps on Raspberry Pi 5:
  1. Source ROS 2 Jazzy and the Python venv:
       source /opt/ros/jazzy/setup.bash
       source "${VENV_DIR}/bin/activate"
  2. Benchmark Rokid Glasses slow-loop throughput:
       python -m exo_il.adapters.rokid_bench --ble-mac <BLE_MAC> --frames 30
  3. Inspect RT core isolation (dry-run by default):
       "${SCRIPT_DIR}/configure_rpi5_rt_isolation.sh" --dry-run
EOF
