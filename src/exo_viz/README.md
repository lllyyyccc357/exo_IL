# exo_viz · Pi 4B sensor dashboard

A read-only HTML5 dashboard for the Ubuntu 22.04 laptop. The Pi sends sensor
snapshots over LAN; **the laptop needs no ROS 2 Jazzy**. Python ≥3.10 and a
browser are sufficient. No mandatory third-party packages, GUI toolkits or CDN.

Run from the repository root:

```bash
export PYTHONPATH=src/exo_viz
python3 -m exo_viz dashboard --demo
# Open http://127.0.0.1:8765
```

Alternatively install with `python3 -m pip install -e src/exo_viz`, then run
`exo-viz dashboard --demo`. Installation adds no runtime dependencies.

## Live telemetry

On the **Ubuntu laptop**:

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --host 127.0.0.1 --port 8765 --udp-host 0.0.0.0 --udp-port 9870
```

On the **Pi 4B**, replace `192.168.1.20` with the laptop's LAN IPv4 address:

```bash
# Test transport first; no hardware or ROS needed.
PYTHONPATH=src/exo_viz python3 -m exo_viz stream \
  --source mock --target-host 192.168.1.20 --target-port 9870 --rate-hz 20

# Real devices directly, without ROS.
PYTHONPATH=src/exo_viz python3 -m exo_viz stream \
  --source raw --target-host 192.168.1.20 \
  --joystick /dev/input/js0 --can-iface can0 --camera /dev/video0 \
  --imu-ids 1 2 --motor-ids 1 2 --motor-signs -1 1

# Existing ROS 2 Jazzy publishers on the Pi.
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/exo_viz python3 -m exo_viz stream \
  --source ros2 --target-host 192.168.1.20
```

Allow inbound UDP 9870 on the laptop if its firewall is enabled. Linux device
permissions and a configured `can0` at the devices' bitrate are prerequisites.
Raw acquisition never transmits CAN commands, configures reporting or enables
motors: it receives feedback only if devices already transmit it. Verify actual
left/right IDs and axes. `--motor-signs LEFT RIGHT` defaults to `-1 1`,
matching the hardware feedback monitor and torque driver installation convention.
Each sign must be -1 or +1 and applies to raw position, velocity and torque.
ROS JointState values are already signed by their publisher. Restart raw streaming after reconnecting a device
that was absent/disconnected at startup. `--camera none` disables camera capture.

The raw source parses 8-byte Linux `js_event` records and Classic SocketCAN.
Built-in decoders match the repository's RS01 type 2/24 feedback: position
±12.57 rad, velocity ±44 rad/s, torque ±17 N·m, temperature 0.1°C. MI1 CANopen
and J1939 fields use the existing SI scaling. Acceleration/gyro must be within
30 ms; each leg locks to its first observed protocol. Quaternion orientation is
used when available; otherwise gravity-derived pitch/roll are estimates during
motion. CAN error frames are counted, not controller error-register values.
CAN FD is not decoded. Motor torque is an estimate, not a calibrated load sensor.

Missing devices/libraries produce diagnostics and invalid/stale channels while
other channels continue. Mock mode is explicitly marked MOCK and repeats a
12-second walk → stairs → revoke sequence. The default 20 Hz transport carries
held snapshots, not every 200 Hz raw IMU sample. Per-channel `hz` describes
observed sensor arrivals. The raw CAN FPS uses a rolling one-second window.

Optional OpenCV captures V4L2 MJPG 640×480 continuously; JPEG preview encoding
is capped to ~5 Hz at up to 320 pixels wide. Metrics refer to captured frames.
Joystick axes 0/1 and 2/3 and buttons 0/1/2 (Request/Revoke/E-Stop) are display
conventions to verify on the actual controller. An unchanged Linux joystick
remains connected while its fd is healthy because events arrive only on change.

### ROS inputs

| Topic | Message | Data |
| --- | --- | --- |
| `/exo/imu/left/data`, `/exo/imu/right/data` | `sensor_msgs/Imu` | Six axes, optional quaternion |
| `/exo/joint_states` | `sensor_msgs/JointState` | First two entries, ordered left/right |
| `/exo/motors/status` | `std_msgs/String` JSON | Driver state, optional nested `left`/`right` feedback |
| `/joy` | `sensor_msgs/Joy` | Axes, buttons, request/revoke/estop |
| `/camera/image_raw` | `sensor_msgs/Image` | Metrics, optional JPEG from rgb8/bgr8/mono8 |
| `/vision/stair_score` | `std_msgs/Float32` | HUD score |
| `/exo/hud` (optional) | `std_msgs/String` JSON | HUD fields below |

Only the Pi ROS adapter imports `rclpy`/messages. JPEG previews optionally use
numpy + OpenCV; metrics work without them. Motor status accepts passive monitor
`{read_only:true,motors:{left:{...},right:{...}}}` and active driver
`{enabled:bool,state:...,left:{...},right:{...}}` (also nested `motors`). Temperature,
fault, mode, freshness and explicit validity flags are preserved when supplied;
missing measurements remain unavailable. Driver states map to HUD states:
armed → ACTIVE, enabled → ACTIVE, fault → FAULT, estop → ESTOP, disabled → IDLE.
Status/enabled and temperature/fault validity expire after 500 ms without status.
CAN counters remain unavailable unless received from raw CAN. Incomplete JointState position/velocity/effort
arrays are marked invalid. Configure ROS Joy autorepeat; its connection ages
out after one second without a message.

### HTTP alternative and HUD mirror

UDP has no acknowledgement. For networks that block UDP, explicitly choose HTTP
instead; automatic UDP delivery-failure detection is not possible:

```bash
# Laptop: expose HTTP for Pi POST requests.
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard --host 0.0.0.0 \
  --allowed-host 192.168.1.20:8765
# Pi:
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --target-host 192.168.1.20 --http-url http://192.168.1.20:8765/api/ingest
```

`--also-hud-port 9871` sends a second UDP telemetry envelope to
`--also-hud-host` (default `127.0.0.1`, independently of `--target-host`). Thus a
Pi can stream the dashboard to the laptop while feeding a Pi-local Rokid HUD:

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --target-host 192.168.1.20 --also-hud-port 9871 --also-hud-host 127.0.0.1
```

Use `--also-hud-host 192.168.1.20` for a HUD running on the laptop instead.
The HUD envelope contains `seq`, `t_host_ns`, `source_host`, `mode`, `imu_left`,
`imu_right`, `motors`, `gamepad`, `camera` and nested `hud`; camera `jpeg_b64` is
always omitted. It is accepted by `ExoHudState.from_telemetry_packet()` without
requiring exo_hud on the sender.

This development server is for a trusted LAN: no authentication/TLS. HTTP Host
must match the configured bind host and actual port; loopback bindings permit
`127.0.0.1`, `localhost` and `[::1]` at that port. With wildcard bindings, add each
LAN/browser authority explicitly using repeatable `--allowed-host HOST:PORT`.
Origin and Referer, when present, must match an allowed Host. Embedders can pass
`allowed_hosts=["192.168.1.20:8765"]` to `DashboardServer`. Default HTTP binding
is loopback. Replay APIs are restricted to permitted roots.
Packets are capped at 60 KB by omitting oversized previews. Large UDP datagrams
can fragment on Wi-Fi; use HTTP or disable camera preview when needed.

## Offline replay and display

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --replay test/viz/sample_telemetry.jsonl
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --replay /absolute/path/to/recorded_trial
```

Replay starts paused. Press Play, scrub, or choose 0.25× / 0.5× / 1× / 2×.
The path box refers to paths **on the laptop running the server**, not a remote
browser's filesystem. `--replay-root /path/to/recordings` restricts loading to
that directory in addition to the recordings directory (repeat the option for
multiple roots); the default root is only `--recordings-dir`. Absolute paths, traversal and symlinks that
resolve outside permitted roots are rejected, including symlinked recording
members. Explicit CLI `--replay PATH` additionally permits PATH's resolved parent
so explicitly selected recordings outside the archive still open. Embedders use
`DashboardServer(..., replay_root=path_or_list_of_paths)`.
Return to live resumes UDP/HTTP ingest. During replay UDP
is ignored and HTTP ingest returns 409 to prevent mixed live/recorded streams.

The loader reads `samples.jsonl`, `metadata.json`, optional `imu_left.csv`,
`imu_right.csv`, `motors.csv`, `gamepad.csv`, `camera_timestamps.csv` in the
current exo_il format. It applies CSV values only when receipt time ≤ snapshot
time and at least as new as that snapshot's held value. CSV-only directories
also work. Missing channels stay invalid. This visualization reader does not
validate recording checksums; use the collector validator for data integrity.

Optional PyAV + Pillow enables `camera.mp4` preview, aligned by zero-based frame
index. Backward seeks reset decoding and scan from the beginning for exact
alignment, so large jumps can take time. Sensor replay and camera metrics work
without video libraries.

Charts render at ~30 FPS, retaining at most 600 samples (~30 seconds at 20 Hz,
~6 seconds at 100 Hz). Auto/fixed scales are selectable and invalid signals leave
gaps. Cards show bilateral acceleration, gyro, pitch, motor torque, position,
velocity, temperature/fault, sticks/buttons, camera and freshness. Freeze view
holds only the display; acquisition continues. Export window JSON downloads the
visible window, latest snapshot and diagnostics. Replay rates/freshness use
recorded time so pausing does not introduce artificial sensor staleness.

## Wire contract and API

`TelemetryPacket` is a dataclass with JSON round-trip and finite-value validation.
Top-level keys: `seq`, `t_host_ns`, `source_host`, `mode`, `imu_left`, `imu_right`,
`motors`, `gamepad`, `camera`, `hud`, `recording`. Missing channels default invalid; nested
extensions are preserved. JSON nesting is capped at 16 container levels and
nonfinite or out-of-float-range numbers are rejected. HUD alert levels normalize
to lowercase, including upstream WARN/CRITICAL. Timestamps are monotonic ns, not Unix time. Live
freshness uses local receipt age + sender channel age, so host clock origins
need not match. `TelemetryHistory` provides defensive copies, bounded history,
rate, maximum gap and per-channel freshness (500 ms default stale threshold).

| Method | Endpoint | Payload |
| --- | --- | --- |
| GET | `/` | Offline HTML/CSS/JS dashboard |
| GET | `/api/latest` | Latest packet or `null` |
| GET | `/api/history` | Rolling packet array, historical JPEGs omitted |
| GET | `/api/sensors/status` | Pi/dashboard live per-sensor readiness, freshness and errors; dashboard includes local channel snapshot |
| POST | `/api/sensors/refresh` | `{"sensor":"all"}` (default); targets: imu, imu_left, imu_right, motors, can, gamepad, camera, all. Pi reopens raw devices; dashboard proxies when configured, otherwise reports `controllable: false` with local freshness |
| GET | `/api/status` | Rate, gap, freshness, errors, replay state |
| GET | `/api/stream` | SSE `telemetry`: latest, intervening packets, status, generation, epoch |
| POST | `/api/ingest` | TelemetryPacket JSON → `{"accepted":true}` |
| POST | `/api/replay/load` | `{"path":"/local/trial-or-jsonl"}` |
| POST | `/api/replay/control` | action: play/pause/seek/live; optional seek_s and speed |

Invalid POSTs return 400; oversized bodies 413; untrusted Host/Origin/Referer or out-of-root replay paths 403. Maximum
POST body is 1 MB. SSE reconnects automatically and carries one latest JPEG,
not historical previews. Permanent JSONL archives are created only after recording is started.

## Verification

```bash
PYTHONPATH=src/exo_viz:src/exo_hud /home/lyc/miniconda3/envs/exo-control/bin/python \
  -m unittest discover -s test/viz -v
```

See [test/viz/README.md](../../test/viz/README.md) for fixture and validation scope.

## Recording control and archives

Start the Pi streamer with an optional control server and a persistent archive:

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --target-host 192.168.1.20 --also-hud-port 9871 \
  --recordings-dir ~/exo_recordings --control-port 9872 \
  --control-host 192.168.1.104 --control-allowed-hosts 192.168.1.104:9872
```

Gamepad button **7 (Xbox Start)** toggles recording on a rising edge, with a
0.5-second debounce. Holding the button never repeats. Use `--record-toggle-btn -1`
to disable it, or configure `--record-start-btn N` and `--record-stop-btn N`
(default disabled). If no archive path is supplied, gamepad recordings use
`~/exo_recordings`; nothing is created until a recording starts. Recording does
not stop sensor streaming or issue motor commands. Every telemetry/HUD mirror
packet includes `recording.active`, `trial_id`, `duration_s`, `frames` and a
one-shot `event` (`started`/`stopped`). Transitions also set HUD prompt text.
HTTP and gamepad control share one manager, including transition events.

On the laptop, connect the recording controls to the Pi:

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --remote-control-url http://192.168.1.104:9872 --recordings-dir ./exo_recordings
```

Without `--remote-control-url`, Start/Stop records incoming telemetry locally
(including `--demo`) in `./exo_recordings`. Starting local recording returns the
view to live mode. Stop local recording before loading replay. The **Recording
Control & Archive** card shows recording status and a scrollable list of local
and Pi trials, with replay, confirmed deletion and refresh. Remote replay is
downloaded as JSONL into a managed temporary directory outside the archive
(up to 256 MiB), then opened by the existing graphical replay controller.

Sessions use `<trial_id>/telemetry.jsonl` and, on stop, `metadata.json` with
scenario, UTC start/stop times, duration, frame count, motor type and completion
status. JSONL omits camera JPEG payloads while preserving frame metadata.
IDs allow only ASCII letters, digits, `.`, `_`, `-`; `..`, separators and
symlinked archive members are rejected. Existing names get numeric suffixes.
Active recordings cannot be deleted. Flat `.jsonl` archives are also supported.

| Method | Endpoint | Available on / body |
| --- | --- | --- |
| GET | `/api/record/status` | Pi and dashboard; dashboard includes target and remote URL |
| POST | `/api/record/start` | Pi and dashboard; `{ "trial_id": "walk_01", "scenario": "stairs" }` (fields optional) |
| POST | `/api/record/stop` | Pi and dashboard; `{}` |
| GET | `/api/recordings` | Pi and dashboard; dashboard rows include `source: local/remote` |
| GET | `/api/recordings/<id>/jsonl` | Pi; download JSONL |
| DELETE | `/api/recordings/<id>` | Pi; delete inactive recording |
| POST | `/api/recordings/load` | Dashboard; `{ "id": "walk_01", "source": "remote" }` |
| POST | `/api/recordings/delete` | Dashboard; `{ "id": "walk_01", "source": "local" }` |

All dashboard and Pi control endpoints enforce strict Host/Origin/Referer checks. Both control
servers cap POST bodies at 1 MB; active-session conflicts return 409. Pi control
defaults to `127.0.0.1:9872` when enabled. For LAN access, explicitly set
`--control-host` and repeat `--control-allowed-hosts HOST:PORT` for additional
authorized authorities. LAN deployments require a trusted network (no authentication/TLS).

## RS01 and AK10-9 telemetry

Existing RS01 extended feedback decoding and installation signs are preserved.
Raw source options:

```bash
# CubeMars AK10-9 V3.0 KV60, servo feedback
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --motor-type ak10_9_servo --ak-kt-output 1.68 --motor-signs -1 1
# MIT feedback: verified standard wire mode only
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --motor-type ak10_9_mit --ak-mit-id-mode standard --motor-signs -1 1
```

`--motor-type` defaults to `rs01`. Servo feedback accepts extended `0x2900 | id`,
converts position from 0.1 degrees, speed from 10 ERPM using 21 pole pairs and
9:1 gearing, and current from 0.01 A to output torque using `--ak-kt-output`
(default 1.68 Nm/A). Temperature is signed int8 and error is uint8.
MIT accepts 6/8-byte `id,p16,v12,t12[,temp,err]` feedback with ranges ±12.5 rad,
±50 rad/s, ±65 Nm, on standard IDs equal to zero or the payload motor ID.
Extended MIT mode is rejected pending a verified Unified V3 codec.
Use `--ak-mit-p-max`, `--ak-mit-v-max`, and `--ak-mit-t-max` to match driver
configuration. Eight-byte temperature is `temp_raw - 40` °C; configure the offset
with `--ak-mit-temp-offset`.
Six-byte MIT feedback marks temperature/fault unavailable. Both AK modes apply
left/right signs to position, velocity and torque, and publish the motor type
badge. These adapters only decode feedback; configure motor mode separately.
Old telemetry packets default to `motor_type: rs01` and inactive recording.

Recording button edges are queued when raw joystick or ROS Joy input arrives.
Recording transitions carry monotonic `event_seq` and `event_trial_id`; up to 256
pending transitions are retained and acknowledged only after a successful send.
If that bound is exceeded, sequence gaps identify dropped old transitions.
Recording notifications preserve emergency and warning HUD prompts.


### Camera ON / OFF and lean recordings

The **Camera preview** header has **Start Camera / Stop Camera** controls when
`--remote-control-url` connects the laptop to the Pi controller. OFF clears the
preview immediately. In raw mode it releases `cv2.VideoCapture` (`/dev/video0`);
ON reopens the device on the capture thread. Camera and recording controls are
independent: stop recording to stop saving data; stop camera to release the device.
Start the Pi with `--camera-off` to leave the camera closed until requested:

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --camera /dev/video0 --camera-off --control-port 9872 \
  --control-host 0.0.0.0 --control-allowed-hosts 192.168.1.104:9872
```

Both Pi and dashboard expose `GET /api/camera/status`,
`POST /api/camera/start`, and `POST /api/camera/stop` (POST body `{}`).
Status includes `enabled`, `device`, and `available`; enabled means requested ON,
while available indicates an open capture device. Pi recording status also includes
`camera_enabled`. The dashboard reports `controllable: false` without a remote
controller. All camera routes enforce the existing Host/Origin/Referer allowlist.
Old packets without `camera.enabled` default to true. `--camera none` cannot be
turned on. Mock control gates synthetic metrics; ROS control gates image processing
in this subscriber, not the separate ROS camera publisher/device owner.

Recording writes compact UTF-8 JSONL with only the envelope and active data:
valid IMUs/motor sides, connected gamepad, nonzero CAN metrics, meaningful HUD,
and lightweight camera metrics only for enabled cameras with frame IDs above zero.
JPEGs, invalid channel stubs, default HUD text, and per-packet recording status are
omitted. Session metadata remains in `metadata.json`; missing channels reload with
schema defaults. Stopping a zero-frame session removes its trial directory and
returns `discarded_empty: true`.

Remote replay downloads are automatically deleted when another replay loads,
on return to live, or on dashboard close. Failed loads clean their temporary files
and preserve the current replay. Downloads never appear in the local archive.

Sensor refresh uses the same Host/Origin/Referer allowlist as other control APIs.
Unknown targets return HTTP 400. CAN refresh only opens a receive socket and never
sends frames; binding success does not imply fresh IMU/motor data. Camera refresh
respects OFF. ROS refresh reports topic freshness without reopening hardware.


## Ubuntu → Raspberry Pi 4B 控制中心（统一入口）

在仓库根目录执行：

```bash
./scripts/start_exo_console.sh --check
./scripts/start_exo_console.sh --open
# 无硬件预览：
./scripts/start_exo_console.sh --demo --port 8765
# 显式选择 Python / Pi：
EXO_PY=/path/to/python ./scripts/start_exo_console.sh \
  --pi-host lycraspi.local --pi-user lycraspi \
  --pi-ssh-key ~/.ssh/id_ed25519 --pi-motor-type ak10_9_servo
```

浏览器访问 `http://127.0.0.1:8765`。脚本优先使用 `EXO_PY`，其次本机
conda `exo-control` 环境，最后 `python3`，自动设置源码 `PYTHONPATH`。
`--check` 只解析 Python/Bash 语法、导入模块并检查 CLI 参数，不启动服务、
不建立网络连接、不写入字节码；`--open` 才调用 `xdg-open`。
`--help` 列出 `--host`、`--port`、`--udp-port`、`--recordings-dir` 等选项。
也可安装 `src/exo_viz` 后运行 `exo-console [dashboard 参数]`，或运行
`python -m exo_viz dashboard` / `exo-viz dashboard`。

页面顶部 **Raspberry Pi 4B Remote Control Center** 提供 Pi Host、SSH User、
Motor Profile、Start Camera、Start Rokid HUD，以及折叠的路径/IP/蓝牙高级设置。
先点击 **Test SSH**，再点击 **Start Pi 4B**。开始后相机、录制归档与传感器刷新
自动指向 Pi 的 HTTP 控制服务。HUD 可以独立启停；页面每两秒刷新状态及最后
40 行日志。Running 表示 SSH 子进程仍在运行，设备是否就绪请看遥测和日志。

默认 Pi 配置：

| 配置 | 默认值 |
| --- | --- |
| SSH | `lycraspi@lycraspi.local` |
| 仓库 | `~/exo_il_rpi` |
| Stream Python | `~/yolo_bench/.venv/bin/python` |
| HUD Python / Rokid 仓库 | `~/rokid_rpi_bt/.venv/bin/python` / `~/rokid_rpi_bt` |
| 电机反馈协议 | `ak10_9_servo`（可选 `rs01` / `ak10_9_mit`） |
| 遥测 / HTTP 控制 / HUD UDP | `9870` / `9872` / `9871` |
| Pi 录制目录 | `~/exo_recordings` |

Pi 上须已有对应源码、Python 环境及传感器/蓝牙依赖，SSH 公钥登录须配置好。
SSH 使用 BatchMode，不弹密码框；首次主机密钥通过 accept-new 写入 known_hosts，
已变更密钥会拒绝连接。默认用到 Pi 的出站 UDP 路由推断笔记本 IP；多网卡或
VPN 环境可填写 Laptop IP，或 CLI `--laptop-host`。CLI 还提供 `--pi-host`、
`--pi-user`、`--pi-ssh-key`、`--pi-repo`、`--pi-python`、`--pi-motor-type`。
IPv6 Pi 地址使用带方括号的 HTTP URL；IPv6 遥测接收需通过 dashboard CLI
设置 `--udp-host ::`，并使用可达的 IPv6 `--laptop-host`。

仅启动只读 `exo_viz stream` 与可选 `exo_hud run`，不使能电机、不启动
`torque_driver`。远程控制端口面向可信局域网开放，保持笔记本 HTTP 默认回环绑定。
停止/关闭控制中心会终止本地 SSH 子进程，并有界尝试远程 `pkill -f`
`[e]xo_viz stream` / `[e]xo_hud run`。该兜底会停止同一 Pi 用户下匹配的其他
stream/HUD 实例，因此同一 Pi 用户请仅运行一个控制中心。Pi 断电时远程清理
可能失败，可查看日志；每次 SSH 清理超时为 5 秒。

API（均执行与现有控制接口一致的 Host / Origin / Referer 检查）：

| 方法 | 路径 | 请求 |
| --- | --- | --- |
| GET | `/api/pi/status` | 状态、配置、PID、启动时间、错误、日志 |
| POST | `/api/pi/probe` | 配置覆盖 JSON，5 秒 SSH 探测 |
| POST | `/api/pi/start` | 配置覆盖 JSON，启动只读遥测，可同时启动 HUD |
| POST | `/api/pi/stop` | `{}`，停止遥测和 HUD，清除远程控制目标 |
| POST | `/api/pi/hud/start` | 配置覆盖 JSON，独立启动 HUD |
| POST | `/api/pi/hud/stop` | `{}`，独立停止 HUD |

覆盖字段使用 `PiLaunchConfig` 的 snake_case 字段名，例如
`{"pi_host":"lycraspi.local","camera_off":true,"start_hud":true}`。
未知字段/非法值返回 400，重复启动返回 409，不可信来源返回 403。
SSH 参数通过 argv 传递，远程参数逐项引用，仅受限路径允许 `~/` 展开。
