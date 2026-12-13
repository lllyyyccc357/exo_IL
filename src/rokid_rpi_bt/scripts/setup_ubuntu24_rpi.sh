#!/usr/bin/env bash
set -euo pipefail

# Rokid Glasses Bluetooth prerequisites for Raspberry Pi OS / Ubuntu 24.04.
# Run this script on the Raspberry Pi, not on a workstation controlling it.

if [[ "${EUID}" -eq 0 ]]; then
  SUDO=()
  TARGET_USER="${SUDO_USER:-root}"
else
  SUDO=(sudo)
  TARGET_USER="${USER}"
fi

echo "[1/4] Installing Bluetooth and Python prerequisites"
"${SUDO[@]}" apt-get update
"${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
  bluez \
  bluetooth \
  libbluetooth-dev \
  python3-venv \
  python3-pip \
  dbus \
  libopus0

echo "[2/4] Enabling the BlueZ service"
"${SUDO[@]}" systemctl enable bluetooth.service
"${SUDO[@]}" systemctl restart bluetooth.service

echo "[3/4] Granting ${TARGET_USER} access to Bluetooth"
if id "${TARGET_USER}" >/dev/null 2>&1; then
  "${SUDO[@]}" usermod -aG bluetooth "${TARGET_USER}"
fi
if command -v rfkill >/dev/null 2>&1; then
  "${SUDO[@]}" rfkill unblock bluetooth || true
fi

echo "[4/4] Verifying the adapter"
if ! systemctl is-active --quiet bluetooth.service; then
  echo "ERROR: bluetooth.service is not active." >&2
  systemctl status bluetooth.service --no-pager || true
  exit 1
fi
bluetoothctl show || true

cat <<'EOF'

Setup complete. Sign out and back in (or reboot) so the bluetooth group applies.

Pair the glasses as a Classic Bluetooth device:
  bluetoothctl
  power on
  agent on
  default-agent
  scan on
  pair AA:BB:CC:DD:EE:FF
  trust AA:BB:CC:DD:EE:FF
  connect AA:BB:CC:DD:EE:FF
  scan off
  quit

If the glasses expose only a BLE advertising address initially, use:
  rokid-bt scan
  rokid-bt bootstrap <BLE_MAC> --save
  rokid-bt info --ble <BLE_MAC>

Useful diagnostics:
  systemctl status bluetooth.service
  journalctl -u bluetooth.service -b --no-pager
  bluetoothctl info AA:BB:CC:DD:EE:FF
  sdptool search --bdaddr AA:BB:CC:DD:EE:FF <SERVICE_UUID>
EOF

