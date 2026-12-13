#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
check=0
open_browser=0
host=127.0.0.1
port=8765
args=()
usage() {
  cat <<'EOF'
Usage: scripts/start_exo_console.sh [options]
  --check                 Syntax/import checks only; no network or server
  --host HOST             HTTP bind address (default 127.0.0.1)
  --port PORT             HTTP port (default 8765)
  --udp-port PORT         Telemetry UDP port (default 9870)
  --pi-host HOST          Pi hostname/IP (default lycraspi.local)
  --pi-user USER          SSH user (default lycraspi)
  --pi-ssh-key PATH        Optional SSH identity
  --pi-motor-type PROFILE ak10_9_servo, rs01, or ak10_9_mit
  --recordings-dir PATH   Local recording archive
  --demo                  Generate laptop demo telemetry
  --open                  Open browser explicitly via xdg-open
  -h, --help              Show help
Interpreter: EXO_PY, then conda exo-control, then python3.
EOF
}
while (($#)); do
  case "$1" in
    --check) check=1; shift ;;
    --open) open_browser=1; shift ;;
    --demo) args+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    --host|--port|--udp-port|--pi-host|--pi-user|--pi-ssh-key|--pi-motor-type|--recordings-dir)
      if (($# < 2)) || [[ "$2" == --* ]]; then echo "Missing value for $1" >&2; exit 2; fi
      case "$1" in --host) host="$2" ;; --port) port="$2" ;; esac
      args+=("$1" "$2"); shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
py="${EXO_PY:-}"
if [[ -z "$py" ]]; then
  for candidate in "${CONDA_PREFIX:-/nonexistent}/envs/exo-control/bin/python" "$HOME/miniconda3/envs/exo-control/bin/python" "$HOME/anaconda3/envs/exo-control/bin/python" "$HOME/miniforge3/envs/exo-control/bin/python"; do
    if [[ -x "$candidate" ]]; then py="$candidate"; break; fi
  done
  if [[ -z "$py" && "${CONDA_DEFAULT_ENV:-}" == exo-control && -x "${CONDA_PREFIX:-}/bin/python" ]]; then py="$CONDA_PREFIX/bin/python"; fi
  if [[ -z "$py" && -r "$HOME/.conda/environments.txt" ]]; then
    while IFS= read -r conda_env; do
      if [[ "$conda_env" == */exo-control && -x "$conda_env/bin/python" ]]; then py="$conda_env/bin/python"; break; fi
    done < "$HOME/.conda/environments.txt"
  fi
fi
py="${py:-python3}"
export PYTHONPATH="$ROOT/src/exo_viz:$ROOT/src/exo_hud${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if ((check)); then
  bash -n "$ROOT/scripts/start_exo_console.sh"
  "$py" - "$ROOT" "${args[@]}" <<'PY'
import ast
from pathlib import Path
import sys
for path in (Path(sys.argv[1]) / 'src/exo_viz/exo_viz').glob('*.py'):
    ast.parse(path.read_text(), filename=str(path))
from exo_viz import cli, server, pi_launcher
cli.parser().parse_args(['dashboard', *sys.argv[2:]])
print('EXO console syntax and imports OK (no server/network)')
PY
  exit 0
fi
if ((open_browser)); then
  browser_host="$host"
  [[ "$host" != 0.0.0.0 && "$host" != :: ]] || browser_host=127.0.0.1
  [[ "$browser_host" != *:* ]] || browser_host="[$browser_host]"
  (sleep 1; xdg-open "http://$browser_host:$port" >/dev/null 2>&1 || true) &
fi
exec "$py" -m exo_viz dashboard "${args[@]}"
