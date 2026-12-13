#!/usr/bin/env bash
set -euo pipefail

# Safe CPU core isolation and RT scheduling configuration for Raspberry Pi 4B (Cortex-A72, four cores).
#
# Architecture:
#   - CPU 0: OS housekeeping, IRQs (irqaffinity=0), Bluetooth/USB drivers
#   - CPU 1-2: 10 Hz slow vision/planning loop (taskset -c 1-2)
#   - CPU 3: Isolated 100 Hz fast control & CAN I/O loop
#            (isolcpus=3 nohz_full=3 rcu_nocbs=3, taskset -c 3, chrt -f 80)
#
# Safety:
#   Defaults to --dry-run so this script NEVER modifies /boot/firmware/cmdline.txt
#   or /etc/systemd/system/ without explicit --apply confirmation.
#   Conflicting kernel cmdline parameters cause an error unless --replace-conflicts
#   is explicitly passed.

APPLY=0
REPLACE_CONFLICTS=0
CMDLINE_FILE="/boot/firmware/cmdline.txt"
SYSTEMD_DIR="/etc/systemd/system"
EXO_USER="${SUDO_USER:-${USER:-ubuntu}}"
USER_EXPLICIT=0
VENV_DIR=""
VENV_EXPLICIT=0
ROS_SETUP="/opt/ros/jazzy/setup.bash"
FAST_CPU="3"
SLOW_CPUS="1-2"
IRQ_CPU="0"
FAST_RT_PRIO="80"

usage() {
  cat <<'EOF'
Usage: configure_rpi4b_rt_isolation.sh [OPTIONS]

Options:
  --dry-run            Preview changes without writing files (default)
  --apply              Apply cmdline isolation and install systemd unit templates
  --replace-conflicts  Authorize replacing conflicting kernel cmdline parameter values
  --cmdline PATH       Path to kernel cmdline.txt (default: /boot/firmware/cmdline.txt)
  --systemd-dir PATH   Destination for systemd unit templates (default: /etc/systemd/system)
  --user NAME          Service user (default: current user)
  --venv PATH          Python venv path for services (default: <user-home>/.venvs/exo-capture)
  --ros-setup PATH     ROS environment setup (default: /opt/ros/jazzy/setup.bash)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cmdline|--systemd-dir|--user|--venv|--ros-setup)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "ERROR: $1 requires a value" >&2
        exit 2
      fi
      ;;
  esac
  case "$1" in
    --dry-run)
      APPLY=0
      shift
      ;;
    --apply)
      APPLY=1
      shift
      ;;
    --replace-conflicts)
      REPLACE_CONFLICTS=1
      shift
      ;;
    --cmdline)
      CMDLINE_FILE="$2"
      shift 2
      ;;
    --systemd-dir)
      SYSTEMD_DIR="$2"
      shift 2
      ;;
    --user)
      EXO_USER="$2"
      USER_EXPLICIT=1
      shift 2
      ;;
    --venv)
      VENV_DIR="$2"
      VENV_EXPLICIT=1
      shift 2
      ;;
    --ros-setup)
      ROS_SETUP="$2"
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

# Reject unsupported control characters in user/venv paths
validate_no_control_chars() {
  local label="$1"
  local value="$2"
  if [[ -z "${value}" ]]; then
    echo "ERROR: ${label} must not be empty." >&2
    exit 2
  fi
  if [[ "${value}" == *$'\n'* || "${value}" == *$'\r'* || "${value}" == *$'\t'* ]]; then
    echo "ERROR: ${label} contains unsupported control characters." >&2
    exit 2
  fi
}

validate_no_control_chars "--user" "${EXO_USER}"
if [[ ! "${EXO_USER}" =~ ^[a-zA-Z_][a-zA-Z0-9_-]*[$]?$ ]]; then
  echo "ERROR: invalid service user" >&2
  exit 2
fi

# Compute default VENV_DIR AFTER parsing --user (explicit --venv takes precedence)
if [[ "${VENV_EXPLICIT}" -eq 0 ]]; then
  if [[ "${USER_EXPLICIT}" -eq 0 && -n "${EXO_IL_VENV:-}" ]]; then
    VENV_DIR="${EXO_IL_VENV}"
  else
    TARGET_HOME="$(getent passwd "${EXO_USER}" 2>/dev/null | cut -d: -f6 || true)"
    if [[ -z "${TARGET_HOME}" ]]; then
      TARGET_HOME="/home/${EXO_USER}"
    fi
    VENV_DIR="${TARGET_HOME}/.venvs/exo-capture"
  fi
fi

validate_no_control_chars "--venv" "${VENV_DIR}"

# This path is interpolated into bash: accept only plain absolute paths.
validate_no_control_chars "--ros-setup" "${ROS_SETUP}"
if [[ ! "${ROS_SETUP}" =~ ^/[a-zA-Z0-9_./-]+$ ]]; then
  echo "ERROR: --ros-setup must be an absolute path without whitespace or shell metacharacters." >&2
  exit 2
fi

# Escape and quote a path/argument for systemd ExecStart= syntax (systemd.syntax(7))
systemd_quote() {
  local raw="$1"
  local escaped="${raw//\\/\\\\}"
  escaped="${escaped//\"/\\\"}"
  escaped="${escaped//%/%%}"
  escaped="${escaped//\$/\$\$}"
  if [[ "${escaped}" =~ [[:space:]\"\'\;\$] ]]; then
    printf '"%s"' "${escaped}"
  else
    printf '%s' "${escaped}"
  fi
}

PYTHON_BIN="${VENV_DIR}/bin/python"
# Quote for bash first, then escape systemd variable/specifier expansion.
printf -v PYTHON_SHELL '%q' "${PYTHON_BIN}"
FAST_EXEC="$(systemd_quote "source \"${ROS_SETUP}\" && exec ${PYTHON_SHELL} -m exo_il.adapters.ros2_bridge --loop fast")"
SLOW_EXEC="$(systemd_quote "source \"${ROS_SETUP}\" && exec ${PYTHON_SHELL} -m exo_il.adapters.ros2_bridge --loop slow")"

if [[ "${EUID}" -eq 0 ]]; then
  SUDO=()
else
  SUDO=(sudo)
fi

KERNEL_ARGS=(
  "isolcpus=${FAST_CPU}"
  "nohz_full=${FAST_CPU}"
  "rcu_nocbs=${FAST_CPU}"
  "irqaffinity=${IRQ_CPU}"
)

render_fast_unit() {
  cat <<EOF
[Unit]
Description=exo_IL 100 Hz Fast Control & CAN I/O Loop (CPU ${FAST_CPU})
After=network.target

[Service]
Type=simple
User=${EXO_USER}
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/taskset -c ${FAST_CPU} /usr/bin/chrt -f ${FAST_RT_PRIO} /bin/bash -c ${FAST_EXEC}
CPUAffinity=${FAST_CPU}
CPUSchedulingPolicy=fifo
CPUSchedulingPriority=${FAST_RT_PRIO}
LimitRTPRIO=90
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=1

[Install]
WantedBy=multi-user.target
EOF
}

render_slow_unit() {
  cat <<EOF
[Unit]
Description=exo_IL 10 Hz Slow Vision & Planning Loop (CPU ${SLOW_CPUS})
After=network.target bluetooth.service

[Service]
Type=simple
User=${EXO_USER}
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/taskset -c ${SLOW_CPUS} /bin/bash -c ${SLOW_EXEC}
CPUAffinity=${SLOW_CPUS}
Nice=-5
Restart=on-failure
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
}

# Parse existing cmdline tokens, verify values against KERNEL_ARGS, and build updated cmdline.
# Populates global UPDATED_CMDLINE and CMDLINE_CONFLICTS.
CMDLINE_CONFLICTS=()
CMDLINE_ADDED=()
CMDLINE_REPLACED=()
UPDATED_CMDLINE=""

reconcile_cmdline() {
  local current="$1"
  local -a tokens=()
  if [[ -n "${current}" ]]; then
    read -r -a tokens <<< "${current}"
  fi

  local -A expected_map=()
  local arg key val
  for arg in "${KERNEL_ARGS[@]}"; do
    key="${arg%%=*}"
    val="${arg#*=}"
    expected_map["${key}"]="${val}"
  done

  local -A seen_key=()
  local -a out_tokens=()
  local tok tok_key tok_val
  for tok in "${tokens[@]}"; do
    if [[ "${tok}" == *=* ]]; then
      tok_key="${tok%%=*}"
      tok_val="${tok#*=}"
      if [[ -n "${expected_map[${tok_key}]+x}" ]]; then
        local exp_val="${expected_map[${tok_key}]}"
        if [[ "${tok_val}" != "${exp_val}" ]]; then
          CMDLINE_CONFLICTS+=("${tok_key}: current='${tok_val}', required='${exp_val}'")
          if [[ "${REPLACE_CONFLICTS}" -eq 1 ]]; then
            if [[ -z "${seen_key[${tok_key}]+x}" ]]; then
              out_tokens+=("${tok_key}=${exp_val}")
              seen_key["${tok_key}"]=1
              CMDLINE_REPLACED+=("${tok_key}=${tok_val} -> ${tok_key}=${exp_val}")
            fi
          else
            out_tokens+=("${tok}")
          fi
        else
          if [[ -z "${seen_key[${tok_key}]+x}" ]]; then
            out_tokens+=("${tok}")
            seen_key["${tok_key}"]=1
          fi
        fi
        continue
      fi
    fi
    out_tokens+=("${tok}")
  done

  for arg in "${KERNEL_ARGS[@]}"; do
    key="${arg%%=*}"
    if [[ -z "${seen_key[${key}]+x}" ]]; then
      out_tokens+=("${arg}")
      CMDLINE_ADDED+=("${arg}")
    fi
  done

  UPDATED_CMDLINE="${out_tokens[*]}"
}

echo "=== Raspberry Pi 4B (Cortex-A72, four cores) RT Core Isolation Plan ==="
echo "Mode:        $([[ "${APPLY}" -eq 1 ]] && echo "APPLY" || echo "DRY-RUN (no files modified)")"
echo "User:        ${EXO_USER}"
echo "Venv:        ${VENV_DIR}"
echo "ROS setup:   ${ROS_SETUP}"
echo "Cmdline:     ${CMDLINE_FILE}"
echo "Systemd dir: ${SYSTEMD_DIR}"
echo "Core map:    IRQ/OS=CPU${IRQ_CPU}, Slow(10Hz)=CPU${SLOW_CPUS}, Fast(100Hz)=CPU${FAST_CPU} (SCHED_FIFO prio ${FAST_RT_PRIO})"
echo ""

if [[ -f "${CMDLINE_FILE}" ]]; then
  CURRENT_CMDLINE="$(tr '\n' ' ' < "${CMDLINE_FILE}" | sed 's/[[:space:]]\+/ /g; s/^ //; s/ $//')"
else
  CURRENT_CMDLINE="console=serial0,115200 root=PARTUUID=example rootwait"
  echo "NOTE: ${CMDLINE_FILE} not found on this host; showing preview with placeholder cmdline."
fi

reconcile_cmdline "${CURRENT_CMDLINE}"

if [[ "${#CMDLINE_CONFLICTS[@]}" -gt 0 && "${REPLACE_CONFLICTS}" -eq 0 ]]; then
  echo "ERROR: conflicting kernel cmdline isolation parameters detected in ${CMDLINE_FILE}:" >&2
  for conflict in "${CMDLINE_CONFLICTS[@]}"; do
    echo "  - ${conflict}" >&2
  done
  echo "Current cmdline: ${CURRENT_CMDLINE}" >&2
  echo "Re-run with --replace-conflicts to authorize replacing these parameters." >&2
  exit 1
fi

echo "--- Current kernel cmdline ---"
echo "${CURRENT_CMDLINE}"
echo ""
echo "--- Proposed kernel cmdline ---"
echo "${UPDATED_CMDLINE}"
if [[ "${#CMDLINE_REPLACED[@]}" -gt 0 ]]; then
  echo "Replaced parameters: ${CMDLINE_REPLACED[*]}"
fi
if [[ "${#CMDLINE_ADDED[@]}" -gt 0 ]]; then
  echo "Added parameters:    ${CMDLINE_ADDED[*]}"
fi
echo ""
echo "--- Proposed ${SYSTEMD_DIR}/exo-il-fast.service ---"
render_fast_unit
echo ""
echo "--- Proposed ${SYSTEMD_DIR}/exo-il-slow.service ---"
render_slow_unit
echo ""

if [[ "${APPLY}" -eq 0 ]]; then
  echo "Dry-run complete. Re-run with --apply on the Raspberry Pi 4B (Cortex-A72, four cores) to write changes."
  exit 0
fi

if [[ ! -f "${CMDLINE_FILE}" ]]; then
  echo "ERROR: ${CMDLINE_FILE} does not exist; refusing to apply on non-RPi host." >&2
  exit 1
fi

BACKUP_PATH="${CMDLINE_FILE}.bak.$(date +%Y%m%d%H%M%S)"
echo "[1/3] Backing up ${CMDLINE_FILE} -> ${BACKUP_PATH}"
"${SUDO[@]}" cp "${CMDLINE_FILE}" "${BACKUP_PATH}"
printf '%s\n' "${UPDATED_CMDLINE}" | "${SUDO[@]}" tee "${CMDLINE_FILE}" >/dev/null

echo "[2/3] Writing systemd service templates to ${SYSTEMD_DIR}"
render_fast_unit | "${SUDO[@]}" tee "${SYSTEMD_DIR}/exo-il-fast.service" >/dev/null
render_slow_unit | "${SUDO[@]}" tee "${SYSTEMD_DIR}/exo-il-slow.service" >/dev/null
"${SUDO[@]}" systemctl daemon-reload

echo "[3/3] Setting CPU frequency governor to performance (if supported)"
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  if [[ -w "${gov}" ]]; then
    printf 'performance\n' | "${SUDO[@]}" tee "${gov}" >/dev/null || true
  fi
done

echo "RT isolation applied. Reboot Raspberry Pi 4B (Cortex-A72, four cores) for kernel cmdline parameters to take effect."
