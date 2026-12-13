#!/usr/bin/env bash
# Install portable group-based CANable2 permissions.
set -euo pipefail
package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rule_source="$package_root/udev/99-mti670-canable2.rules"
if [[ "${1:-}" == --check && $# -eq 1 ]]; then
    test -r "$rule_source"
    printf 'Rule available; no permissions or system files changed.\n'
    exit 0
fi
if [[ $# -gt 1 || "${1:-}" == --* ]]; then
    printf 'Usage: %s [--check|/dev/ttyACM0]\n' "$0" >&2
    exit 2
fi
port="${1:-/dev/ttyACM0}"
[[ -c "$port" ]] || { printf 'CAN serial device missing: %s\n' "$port" >&2; exit 1; }
sudo install -m 0644 "$rule_source" /etc/udev/rules.d/99-mti670-canable2.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --name-match="$(basename "$port")"
sudo chgrp dialout "$port"
sudo chmod 0660 "$port"
printf 'Installed /dev/mti670_can rule; the operator must belong to dialout.\n'
