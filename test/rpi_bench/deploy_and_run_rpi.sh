#!/usr/bin/env bash
# Offline check: ./deploy_and_run_rpi.sh --check
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAPTOP_PYTHON="${LAPTOP_PYTHON:-/home/lyc/miniconda3/envs/exo-control/bin/python}"
host=lycraspi.local
user=lycraspi
ssh_key=~/.ssh/id_ed25519_rdk_x5
remote_repo='~/exo_il_rpi'
remote_python='~/yolo_bench/.venv/bin/python'
threads=1,4
iters=30
skip_export=0
skip_85m=0
check=0
usage() {
    echo 'Usage: deploy_and_run_rpi.sh [--host HOST] [--user USER] [--ssh-key PATH] [--remote-repo PATH] [--remote-python PATH] [--skip-export] [--skip-85m] [--threads 1,4] [--iters N] [--check]'
}
while (($#)); do
    case "$1" in
        --host|--user|--ssh-key|--remote-repo|--remote-python|--threads|--iters)
            (($# >= 2)) || { echo "Missing value: $1" >&2; exit 2; }
            case "$1" in
                --host) host=$2;; --user) user=$2;; --ssh-key) ssh_key=$2;;
                --remote-repo) remote_repo=$2;; --remote-python) remote_python=$2;;
                --threads) threads=$2;; --iters) iters=$2;;
            esac
            shift 2;;
        --skip-export) skip_export=1; shift;;
        --skip-85m) skip_85m=1; shift;;
        --check) check=1; shift;;
        --help|-h) usage; exit 0;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
    esac
done
[[ $threads =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ && $iters =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid threads/iters' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
if ((check)); then
    bash -n "$HERE/deploy_and_run_rpi.sh"
    "$LAPTOP_PYTHON" - "$HERE" <<'PY'
import ast
import importlib.util
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
sys.dont_write_bytecode = True
for name in ('export_onnx_models.py', 'bench_rpi_onnx.py', 'test_rpi_bench_unit.py'):
    path = root/name
    ast.parse(path.read_text(), filename=str(path))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
print('PASS: bash syntax and Python syntax/import checks (offline; no SSH/network)')
PY
    exit 0
fi
# Restrict remote shell tokens; spaces/metacharacters are rejected, not evaluated.
[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ && $user =~ ^[a-zA-Z0-9_][a-zA-Z0-9_-]*$ ]] || { echo 'Invalid SSH host/user' >&2; exit 2; }
for p in "$remote_repo" "$remote_python"; do
    [[ $p =~ ^(~/|/)[a-zA-Z0-9_./-]+$ && $p != *'/../'* && $p != */.. ]] || { echo 'Remote paths must be absolute or ~/ paths without shell metacharacters' >&2; exit 2; }
done
[[ -f $ssh_key ]] || { echo "Missing SSH key: $ssh_key" >&2; exit 2; }
command -v rsync >/dev/null
command -v ssh >/dev/null
if ((!skip_export)); then
    export_args=(--out-dir "$HERE/exported_onnx")
    if ((skip_85m)); then export_args+=(--skip-85m); fi
    "$LAPTOP_PYTHON" "$HERE/export_onnx_models.py" "${export_args[@]}"
fi
[[ -f $HERE/exported_onnx/manifest.json ]] || { echo 'Missing exported manifest' >&2; exit 2; }
# --skip-85m also works with --skip-export: stage only manifest-selected files.
stage=$(mktemp -d "$HERE/.deploy.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
"$LAPTOP_PYTHON" - "$HERE/exported_onnx" "$stage" "$skip_85m" <<'PY'
import json, pathlib, shutil, sys
source, stage = map(pathlib.Path, sys.argv[1:3])
m = json.loads((source/'manifest.json').read_text())
if sys.argv[3] == '1':
    m['models'] = [x for x in m['models'] if x['category'] != 'imudino']
for row in m['models']:
    name = row['filename']
    if pathlib.Path(name).name != name:
        raise ValueError('Unsafe manifest filename')
    shutil.copy2(source/name, stage/name)
(stage/'manifest.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')
PY
remote="$user@$host"
# Convert ~/ into explicit remote shell HOME expansion for SSH commands.
remote_base=${remote_repo/#\~\//\$HOME/}
remote_py=${remote_python/#\~\//\$HOME/}
remote_dir="$remote_base/test/rpi_bench"
ssh_opts=(-i "$ssh_key" -o BatchMode=yes -o ConnectTimeout=10)
printf -v rsync_ssh 'ssh -i %q -o BatchMode=yes -o ConnectTimeout=10' "$ssh_key"
ssh "${ssh_opts[@]}" "$remote" "mkdir -p \"$remote_dir/exported_onnx\" \"$remote_dir/output\""
# rsync interprets ~/ paths on the remote host; paths were validated above.
rsync -az -e "$rsync_ssh" "$HERE/bench_rpi_onnx.py" "$remote:$remote_repo/test/rpi_bench/"
rsync -az --delete -e "$rsync_ssh" "$stage/" "$remote:$remote_repo/test/rpi_bench/exported_onnx/"
# Remove only the two previous result files so a failed run cannot return stale results.
ssh "${ssh_opts[@]}" "$remote" "rm -f \"$remote_dir/output/rpi4b_results.json\" \"$remote_dir/output/RPI4B_REPORT.md\""
status=0
ssh "${ssh_opts[@]}" "$remote" "PYTHONDONTWRITEBYTECODE=1 \"$remote_py\" \"$remote_dir/bench_rpi_onnx.py\" --models-dir \"$remote_dir/exported_onnx\" --out-dir \"$remote_dir/output\" --threads $threads --iters $iters" || status=$?
mkdir -p "$HERE/output"
for result in rpi4b_results.json RPI4B_REPORT.md; do
    rsync -az -e "$rsync_ssh" "$remote:$remote_repo/test/rpi_bench/output/$result" "$HERE/output/"
done
exit "$status"
