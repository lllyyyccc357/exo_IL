# HUD fixtures and tests

Main code lives in `src/exo_hud/`; all fixture data and tests live here.
`sample_hud_sequence.jsonl` contains 8 complete snapshots: idle → stairs detected
→ left prepare → confirm → assist → handheld revoke → recover → estop/fault.
The simulated 3.2 Nm torque is display test data, never an actuation command.

Run from the repository root:

```bash
PYTHONPATH=src/exo_hud:src/rokid_rpi_bt python3 -m unittest discover -s test/hud -v
PYTHONPATH=src/exo_hud:src/rokid_rpi_bt /home/lyc/miniconda3/envs/exo-control/bin/python -m unittest discover -s test/hud -v
```

Tests use fake asynchronous Bluetooth clients, loopback UDP and HTTP, and headless
Tk models. No glasses, ROS, X11, pip dependencies, or motor hardware required.
They cover compact official CustomView structure, incremental diffs, throttling,
critical toast/TTS, connection/write/timeout isolation, reconnect backoff, state
validation, exo_viz input mapping, JSONL, terminal, headless desktop, web and CLI.

Ubuntu desktop preview:

```bash
export PYTHONPATH=src/exo_hud:src/rokid_rpi_bt
python3 -m exo_hud --display ubuntu --source file --file test/hud/sample_hud_sequence.jsonl --interval 2
python3 -m exo_hud --display ubuntu --source mock
```

Headless / SSH:

```bash
python3 -m exo_hud --display terminal --plain --source mock --once --web
# Or --display ubuntu --headless: state model + automatic plain terminal fallback
```

Open localhost port 8765 (SSH `-L 8765:127.0.0.1:8765` if remote). Use `/state`
for JSON. `--duration 10` bounds any running input, including silent UDP.

Rokid (pair and trust Glasses_5557 first):

```bash
python3 -m exo_hud --display both --source mock --once --transport socket --channel 3
python3 -m exo_hud send-prompt --display rokid --text '急停状态，请检查设备' --alert-level CRITICAL --tts
python3 -m exo_hud --display rokid --source mock --once --rokid-mode toast
```

The default MAC/UUID come from the hardware handoff; override `--mac`/`--uuid`
or use `--ble BLE_MAC`. Observe prompt visibility, left/right numeric values,
revoke and urgent toast/speech. Disconnect glasses while using `--display both`:
the desktop must keep updating, and reconnection should reopen the view. Unit
tests verify schema against official local SDK sources; they cannot verify actual
firmware rendering, font support, BLE availability or Bluetooth connectivity.

Live Pi stream on laptop:

```bash
python3 -m exo_hud --display ubuntu --source udp --port 9870
```

Send flat HUD JSON or `exo_viz.TelemetryPacket` JSON to laptop UDP 9870 from the
Pi. For a local transport smoke test, send any line of the fixture using Python's
`socket.socket(AF_INET, SOCK_DGRAM).sendto(line.encode(), ('127.0.0.1',9870))`.
See [package README](../../src/exo_hud/README.md) for ROS types and schema details.

Current sandbox verification (2026-12-13): both system Python 3.10 and conda
`exo-control` ran 34 tests: 32 passed, 2 skipped, 0 failures. This sandbox denies
creation of TCP/UDP sockets (`EPERM`), so the real loopback tests explicitly skip;
the real UDP protocol and HTTP request handler also have passing in-memory
transport tests. Rerun the same commands on unrestricted Ubuntu to execute the
loopback tests. Bluetooth, ROS runtime, and actual GUI rendering need device-side
checks; they were not hardware-tested here.
