# Exoskeleton HUD · Rokid + Ubuntu

Zero-pip-dependency, read-only display package for Python 3.10+. It does not issue
motor/control commands. `ACTIVE` preserves the controller contract; `ASSIST`,
`CONFIRM` and `ESTOP` are additional display labels. Torque uses Nm, angles use
rad (motor) or degrees (IMU), timestamps are nonnegative int64 nanoseconds.

From the repository root:

```bash
export PYTHONPATH=src/exo_hud:src/rokid_rpi_bt
python3 -m exo_hud --display ubuntu --source mock
python3 -m exo_hud --display both --source mock --once
python3 -m exo_hud --display terminal --plain --source file --file test/hud/sample_hud_sequence.jsonl
python3 -m exo_hud send-prompt --display both --title '准备 / Prepare' --text '左腿先行 / Left lead' --tts
```

Alternatively install `python3 -m pip install -e src/exo_hud` in your environment
for the `exo-hud` console entry. Ubuntu/terminal/web modes do not import the
Bluetooth package. Tkinter is standard-library Python but some Ubuntu Python
installations require the OS `python3-tk` package. When Tk or the display is
unavailable, Ubuntu mode automatically renders terminal output instead.

## Rokid Glasses_5557

Defaults are Classic MAC `AC:86:D1:54:A4:A9`, service UUID
`6f09b1e1-446d-4fa7-b0f1-1e7e122f6c2d`, `--transport socket --channel 3`,
as recorded in `docs/HANDOFF_20261212.md`. Pair/trust first using the Bluetooth
package README. Override `--mac`, `--uuid`, `--transport`, `--channel`, or pass
`--ble BLE_MAC` for bootstrap (the subsequent connection is still RFCOMM).

```bash
python3 -m exo_hud --display rokid --source mock --once
python3 -m exo_hud --display rokid --source udp --rokid-mode toast
python3 -m exo_hud send-prompt --display rokid --alert-level CRITICAL --text '急停，请检查设备' --tts
```

`custom_view` opens once per connection; only changed text properties are sent
with a default minimum 0.5 s update interval. A background worker retries the
latest held state after throttling and reconnects with backoff without blocking
Tk/terminal/UDP. CustomView errors switch that connection to toast mode; a new
connection retries CustomView. Critical alerts bypass view throttling and send
one toast per changed prompt. `speak_tts=true` requests speech on a prompt/state
change; critical alerts also request speech. No repeated toast/TTS for identical
prompts. `RokidHudDisplay(play_tts=False)` disables speech. Health counters are
available in `display.stats`. SDK command completion is not proof that a person
saw the image; a real glasses check is still needed.

### Official CustomView structure

Verified against local official sources under
`third_party/rokid_sdk_docs/samples/CxrlSample/CxrlSample/app/src/main/java/com/rokid/cxr/sample/model/`:

- `CONSTANT.kt`: compact **single-line JSON**, `LinearLayout` with vertical
  orientation, root/child IDs inside `props`, dimensions `match_parent` /
  `wrap_content` (numeric dimensions need `dp`), text sizes in `sp`, ARGB green
  `#FF00FF00` text on black `#FF000000`. No icon resources needed.
- `CustomViewJsonValidator.kt`: full view is an object; supported types are
  LinearLayout, RelativeLayout, TextView, ImageView; IDs match `[a-zA-Z0-9_]+`.
  Incremental updates are a nonempty array with action `update`, ID and props.
- `selfView/UpdateViewJson.kt`: `[{"action":"update","id":"tv_prompt","props":{"text":"..."}}]`.
  Update ID is at the item root, unlike full-view node ID. Only changed fields.

Our stable IDs are `tv_header`, `tv_state`, `tv_prompt`, `tv_sensors`, `tv_safety`.
All payloads use `ensure_ascii=False, separators=(",", ":")`; newlines in prompt
text are JSON escaped. This is schema verification, not new hardware validation.

## Pi → Ubuntu UDP / browser

On the laptop:

```bash
python3 -m exo_hud --display ubuntu --source udp --host 0.0.0.0 --port 9870
# SSH/server: terminal plus browser mirror, bound to localhost
python3 -m exo_hud --display terminal --plain --source udp --web
# On your laptop, forward the server mirror:
ssh -L 8765:127.0.0.1:8765 USER@PI_ADDRESS
```

Open `http://127.0.0.1:8765`; `/state` or `/state.json` returns JSON containing
`state` and formatted `lines`. `--web-host` and `--web-port` customize binding.
The mirror and UDP are intended for a trusted network; no authentication layer.
UDP has no sender and no motor command path in this package. The Pi sender can
use `socket.sendto(json.dumps(state.to_dict()).encode(), (LAPTOP_IP, 9870))`.

Accepted UDP schemas: flat `ExoHudState`, envelopes `state/telemetry/data`, or
`exo_viz.TelemetryPacket` (HUD fields under `hud`; acquisition `mode='live'` is
not a gate state). The adapter maps both IMUs, nested motors, camera and gamepad
fields and conservatively keeps motor enable false when not explicitly reported.
Missing fields retain defaults; invalid values drop the packet and log a warning.
Queue capacity is one, so the latest packet wins. Two seconds of source silence
shows a stale-data warning and invalidates health indicators. Receive freshness
uses the local clock rather than comparing timestamps across machines.

## ROS 2

```bash
# Source your ROS 2 installation/workspace first, using its compatible Python.
python3 -m exo_hud --display ubuntu --source ros2 --joy-buttons 0 1 2
```

Subscriptions: `/exo/imu/left/data`, `/exo/imu/right/data` (`sensor_msgs/Imu`),
`/exo/joint_states` (`JointState`), `/exo/motors/status` (`std_msgs/String` JSON),
`/joy` (`Joy`), `/vision/stair_score` (`Float32`). Sensor topics use sensor-data
QoS. Joint names containing left/right take priority, otherwise index 0/1.
Pitch comes from orientation; unavailable orientation is marked invalid. Motor
JSON accepts flat HUD or nested motors fields, plus the existing torque driver
(`armed`, `enabled_requested`, `feedback_fresh`, `dry_run`) and passive feedback
monitor (`motors.left/right.fresh/fault`) status formats. Joy mapping is request/revoke/
estop, default buttons 0/1/2, configurable and only used for display. Mode in this
source is a **derived indication**, not controller authorization. IMU, motor and
joy health expires after 2 s; ROS does not synthesize camera FPS or battery data.
Use UDP controller telemetry when authoritative gate state/prompts are available.

See [test instructions](../../test/hud/README.md) for fixtures and verification.
