# Visualizer tests and fixture

Production code is in `src/exo_viz/`. `sample_telemetry.jsonl` is a **synthetic**
241-frame, 12-second recording at 20 Hz: bilateral IMU and RS01 signals,
gamepad sticks/buttons, CAN traffic, camera metrics and walk/stair/revoke HUD
prompts. It contains no real camera images, subject data or hardware measurements.

Run from the repository root with system Python 3.10+ or conda:

```bash
# No ROS, hardware or third-party Python packages needed
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard --demo
# Browser: http://127.0.0.1:8765

# Replay fixture; press Play in the browser
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --replay test/viz/sample_telemetry.jsonl

# Replay a collected directory
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --replay /absolute/path/to/trial
```

For live data, run on the **Ubuntu laptop**:

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard --udp-port 9870
```

On the **Pi 4B**, replace the laptop IP:

```bash
# Confirm transport with mock data first
PYTHONPATH=src/exo_viz python3 -m exo_viz stream \
  --source mock --target-host 192.168.1.20 --rate-hz 20

# Hardware without ROS; configure can0 and device permissions first
PYTHONPATH=src/exo_viz python3 -m exo_viz stream \
  --source raw --target-host 192.168.1.20 \
  --joystick /dev/input/js0 --can-iface can0 --camera /dev/video0 \
  --imu-ids 1 2 --motor-ids 1 2 --motor-signs -1 1

# Existing Pi ROS 2 Jazzy sensor publishers
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/exo_viz python3 -m exo_viz stream \
  --source ros2 --target-host 192.168.1.20
```

Allow inbound UDP 9870 on the laptop where applicable. HTTP defaults to loopback
for the local laptop browser. To stream via HTTP instead, start the dashboard
with `--host 0.0.0.0 --allowed-host 192.168.1.20:8765` and add Pi streamer option
`--http-url http://192.168.1.20:8765/api/ingest`. Optional
`--also-hud-port 9871` sends an exo_hud-compatible full telemetry envelope
without camera JPEG data. `--also-hud-host` defaults to `127.0.0.1` independently
of the main laptop target; set it to the laptop IP for a laptop-hosted HUD.
Raw `--motor-signs LEFT RIGHT` defaults to `-1 1` and signs position, velocity
and torque identically to the hardware feedback monitor.

Replay API paths must resolve inside `--replay-root` (repeatable, default cwd).
Traversal and symlinks escaping the root are rejected. Explicit `--replay PATH`
also permits its resolved parent directory. HTTP Host is checked against the
bind authority/port and explicitly configured `--allowed-host HOST:PORT` values;
Origin and Referer must match the allowed request Host.

The laptop needs no ROS Jazzy. Raw camera capture optionally uses OpenCV; ROS
previews use numpy/OpenCV. File-video preview uses PyAV/Pillow. Metrics and
sensor replay work without these libraries. Raw CAN is receive-only.

## Tests

```bash
PYTHONPATH=src/exo_viz:src/exo_hud /home/lyc/miniconda3/envs/exo-control/bin/python \
  -m unittest discover -s test/viz -v
```

Coverage: schema round-trip/validation, defensive ring buffer, rates and
freshness, mock states, joystick binary frames, MI1 CANopen/J1939 SI conversion,
RS01 feedback/fault/mode, CAN assembly, missing devices, temporary exo_il trials,
causal CSV merge, metadata, missing channels, CSV-only input and replay controls.
Regression tests cover huge numeric/deep JSON rejection followed by valid ingest,
UDP listener recovery, spoofed Host plus matching Origin, replay traversal and
escaping symlinks, HUD envelope compatibility/independent destination, raw motor
signs, both ROS motor status schemas and expiry, and uppercase alert levels.

Real network tests bind HTTP/UDP to loopback **ephemeral port 0**. They exercise
UDP → HTTP, POST ingest, HTTP transport, HTML, invalid packets, HUD mirroring,
preview size bounds, SSE, replay endpoints and ingest isolation. They need
permission to create sockets. Complementary in-memory tests exercise the actual
HTTP parser/handlers without sockets; these do not replace network tests.
No test opens a real camera, sends CAN commands or needs ROS.

When a runner denies sockets, real-network tests fail with
`PermissionError: [Errno 1] Operation not permitted`; they are deliberately not
silently skipped. In-memory tests also exercise UDP listener recovery, emitted
HUD datagrams (validated by exo_hud when available), and actual HTTP handlers.
Run the complete command outside the sandbox to verify socket integration.
JavaScript can be checked by extracting the `<script>` body from
`exo_viz.static_ui.HTML` and running `node --check` on the resulting file.

Package/API documentation: [src/exo_viz/README.md](../../src/exo_viz/README.md).

## Recording and dual-motor regression coverage

`RecordingTests` covers sessions, collision suffixes, metadata, JPEG stripping,
flat JSONL archives, list/read/delete, active-delete refusal, invalid IDs,
symlink escape (including nested telemetry links), concurrent toggles, button 7
rising edges/debounce, explicit start/stop buttons, disabled controls, and one-shot
recording events in HUD mirror datagrams. Schema tests retain all P0 numeric,
depth and nonfinite checks and verify backwards-compatible recording defaults.
`DualMotorTests` covers AK10-9 servo SI conversions and MIT 6/8-byte feedback in
both ID modes with both left/right sign configurations. Existing RS01 tests remain.

`RecordingHttpTests` executes actual dashboard and Pi HTTP handlers in memory:
start/status/stop/list/download/replay/delete, active conflicts, 1 MB limit,
traversal/symlink rejection, hostile Host/Origin rejection, and mocked `urlopen`
remote proxy/cache behavior. `RecordingSocketTests` retains a real loopback
Pi → dashboard recording/archive/replay/delete flow for unrestricted runners.

To explicitly run all tests that do not require sockets in a restricted runner:

```bash
PYTHONPATH=src/exo_viz:src/exo_hud:test/viz /home/lyc/miniconda3/envs/exo-control/bin/python - <<'PY'
import unittest
import test_exo_viz_unit as tests
suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
selected = unittest.TestSuite()
for group in suite:
    for test in group:
        if type(test).__name__ in ('ServerTests', 'RecordingSocketTests'):
            continue
        if test._testMethodName in ('test_sender_udp_and_hud_mirror', 'test_sender_oversized_preview_is_removed'):
            continue
        selected.addTest(test)
result = unittest.TextTestRunner(verbosity=2).run(selected)
raise SystemExit(not result.wasSuccessful())
PY
```
