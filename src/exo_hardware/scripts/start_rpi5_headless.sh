#!/usr/bin/env bash
# Start independent ROS nodes; no build, installation or interface reset.
set -eo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
    printf 'Usage: %s [--check]\n' "$0" >&2
    exit 2
fi
package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-/usr/bin/python3}"
can_backend="${CAN_BACKEND:-socketcan}"
can_interface="${CAN_INTERFACE:-can0}"
can_port="${CAN_PORT:-/dev/mti670_can}"
imu_interface="${IMU_CAN_INTERFACE:-$can_interface}"
with_imu="${WITH_IMU:-false}"
with_mti="${WITH_MTI670:-false}"
with_recorder="${WITH_RECORDER:-true}"
dry_run="${DRY_RUN:-false}"
case "$can_backend" in socketcan|slcan) ;; *) echo 'Invalid CAN_BACKEND' >&2; exit 2;; esac
for flag in "$with_imu" "$with_mti" "$with_recorder" "$dry_run"; do
    case "$flag" in true|false) ;; *) echo 'Flags must be true or false' >&2; exit 2;; esac
done
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == --check ]]; then
    # Offline structural checks only: do not source arbitrary setup scripts,
    # open devices, create logs, launch processes or install anything.
    for script in "$package_root"/scripts/*.sh; do bash -n "$script"; done
    "$python_bin" -B -c 'import importlib; modules = ("motor.torque_driver", "gamepad.stick_to_torque", "gamepad.joy_axes_bridge", "gamepad.pitch_to_torque", "imu.exo_imu_node", "imu.mti670_can", "recorder.headless_recorder"); [importlib.import_module("exo_hardware." + name) for name in modules]'
    test -r "$package_root/config/torque_control.yaml"
    test -r "$package_root/config/imu.yaml"
    printf 'Offline checks passed; runtime requires ROS 2, joy and configured CAN.\n'
    exit 0
fi
ros_setup="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
if [[ ! -f "$ros_setup" ]]; then echo 'Set ROS_SETUP to a ROS 2 setup.bash' >&2; exit 1; fi
# shellcheck disable=SC1090
source "$ros_setup"
set -u
"$python_bin" -B -c 'import rclpy, sensor_msgs, std_msgs, std_srvs, geometry_msgs, rcl_interfaces'
joy_prefix="$(ros2 pkg prefix joy)"
[[ -x "$joy_prefix/lib/joy/joy_node" ]]
check_can() {
    [[ -d "/sys/class/net/$1" ]] && ip -o link show "$1" | grep -q '<[^>]*UP'
}
if [[ "$dry_run" == false ]]; then
    if [[ "$can_backend" == socketcan ]]; then
        check_can "$can_interface" || { echo 'Motor CAN interface must be up (1 Mbps)' >&2; exit 1; }
    else
        [[ -r "$can_port" && -w "$can_port" ]] || { echo 'CAN_PORT needs read/write access' >&2; exit 1; }
        "$python_bin" -B -c 'import serial'
    fi
fi
if [[ "$with_imu" == true || "$with_mti" == true ]]; then
    check_can "$imu_interface" || { echo 'IMU CAN interface must be up' >&2; exit 1; }
fi
if [[ "$with_mti" == true ]]; then command -v candump >/dev/null; fi
if pgrep -f '(^|/)(torque_driver)( |$)|python[^ ]* -m (rs01_driver|exo_hardware.motor).torque_driver' >/dev/null; then
    echo 'A motor driver is already running' >&2; exit 1
fi
# Retain the lock through shutdown to prevent competing instances.
exec 9>"${EXO_HARDWARE_LOCK_FILE:-/tmp/exo_hardware.lock}"
flock -n 9 || { echo 'Another headless stack holds the lock' >&2; exit 1; }
pids=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_node() {
    "$python_bin" -B -m "exo_hardware.$1" "${@:2}" &
    pids+=("$!")
}
"$joy_prefix/lib/joy/joy_node" --ros-args -p autorepeat_rate:=50.0 &
pids+=("$!")
start_node gamepad.stick_to_torque --ros-args --params-file "$package_root/config/torque_control.yaml"
start_node motor.torque_driver --ros-args --params-file "$package_root/config/torque_control.yaml" \
    -p "dry_run:=$dry_run" -p auto_enable:=false -p torque_limit_nm:=10.0 -p "backend:=$can_backend" \
    -p "can_interface:=$can_interface" -p "can_port:=$can_port"
if [[ "$with_imu" == true ]]; then
    start_node imu.exo_imu_node --ros-args --params-file "$package_root/config/imu.yaml" -p "can_interface:=$imu_interface"
fi
if [[ "$with_mti" == true ]]; then
    start_node imu.mti670_can --ros-args -p "can_interface:=$imu_interface"
fi
if [[ "$with_recorder" == true ]]; then
    start_node recorder.headless_recorder --ros-args -p "output_dir:=${RECORDINGS_DIR:-$HOME/exo_recordings}"
fi
printf 'Running; motors require /exo/motors/enable and fresh neutral input.\n'
# Any child exit shuts down the whole stack, including the motor driver.
wait -n "${pids[@]}"
