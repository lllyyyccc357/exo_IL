#!/usr/bin/env bash
set -euo pipefail
# Pi 4B Ubuntu Server 24.04 arm64. Preview is the default; --apply opts in.
APPLY=0
VENV_DIR="${EXO_IL_VENV:-${HOME}/.venvs/exo-capture}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) APPLY=0; shift ;;
    --apply) APPLY=1; shift ;;
    --venv)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo 'ERROR: --venv requires a path' >&2; exit 2
      fi
      VENV_DIR="$2"; shift 2 ;;
    -h|--help)
      echo 'Usage: setup_rpi4b_ubuntu24_ros2.sh [--dry-run (default)|--apply] [--venv PATH]'
      exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ "${APPLY}" -eq 1 ]]; then
  if [[ "${EUID}" -eq 0 ]]; then
    echo 'ERROR: run as the intended login user, not root; apt/group operations use sudo.' >&2
    exit 1
  fi
  . /etc/os-release
  if [[ "${ID:-}" != ubuntu || "${VERSION_ID:-}" != 24.04 || "$(uname -m)" != aarch64 ]]; then
    echo 'ERROR: --apply requires Ubuntu 24.04 arm64 on Raspberry Pi 4B.' >&2; exit 1
  fi
  if ! tr -d '\0' </proc/device-tree/model | grep -q 'Raspberry Pi 4 Model B'; then
    echo 'ERROR: --apply requires a Raspberry Pi 4 Model B.' >&2; exit 1
  fi
  for package in exo_il exo_hardware rokid_rpi_bt exo_hud exo_viz; do
    if [[ ! -f "${SRC_ROOT}/${package}/pyproject.toml" && ! -f "${SRC_ROOT}/${package}/setup.py" ]]; then
      echo "ERROR: missing editable package ${SRC_ROOT}/${package}; sync full src tree first." >&2
      exit 1
    fi
  done
fi
run() {
  if [[ "${APPLY}" -eq 0 ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}
echo 'Raspberry Pi 4B Ubuntu 24.04 arm64 ROS 2 Jazzy capture setup'
run sudo apt-get update
run sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y \
  ca-certificates curl gnupg software-properties-common locales
run sudo add-apt-repository -y universe
run sudo apt-get update
run sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential \
  pkg-config python3-venv python3-pip python3-dev python3-serial python3-numpy \
  can-utils iproute2 usbutils v4l-utils joystick bluez bluetooth libbluetooth-dev \
  dbus libdbus-1-dev libglib2.0-dev libopus0 ffmpeg libavcodec-dev libavformat-dev \
  libavdevice-dev libavutil-dev libswscale-dev libswresample-dev libx264-dev
run sudo locale-gen en_US.UTF-8
run sudo update-locale LANG=en_US.UTF-8
export LANG=en_US.UTF-8
ROS_KEYRING=/usr/share/keyrings/ros-archive-keyring.gpg
ROS_LIST=/etc/apt/sources.list.d/ros2.list
run sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o "${ROS_KEYRING}"
if [[ "${APPLY}" -eq 0 ]]; then
  echo "[dry-run] write ${ROS_LIST}: deb [arch=arm64 signed-by=${ROS_KEYRING}] https://packages.ros.org/ros2/ubuntu noble main"
else
  printf 'deb [arch=arm64 signed-by=%s] https://packages.ros.org/ros2/ubuntu noble main\n' "${ROS_KEYRING}" | sudo tee "${ROS_LIST}" >/dev/null
fi
run sudo apt-get update
run sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y \
  ros-jazzy-ros-base ros-jazzy-joy ros-jazzy-v4l2-camera python3-colcon-common-extensions
run sudo usermod -aG input,dialout,video,bluetooth "${USER}"
run python3 -m venv --system-site-packages "${VENV_DIR}"
run "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
run "${VENV_DIR}/bin/python" -m pip install numpy 'av>=12,<17' pyserial
for package in exo_il exo_hardware rokid_rpi_bt exo_hud exo_viz; do
  run "${VENV_DIR}/bin/python" -m pip install --no-build-isolation -e "${SRC_ROOT}/${package}"
done
run "${VENV_DIR}/bin/python" -c 'import av, numpy; codec = av.CodecContext.create("libx264", "w"); print("PyAV", av.__version__, "libx264 encoder OK")'
cat <<EOF
Preview/apply finished. Log out and reconnect to refresh groups after applying.
  source /opt/ros/jazzy/setup.bash
  source "${VENV_DIR}/bin/activate"
  python test/gamepad/rpi_gamepad_test.py discover
  python test/can/rpi_can_test.py inspect
RT preview: bash "${SCRIPT_DIR}/configure_rpi4b_rt_isolation.sh" --dry-run
The CAN inspect command prints board-specific setup guidance; setup does not enable a HAT.
EOF
