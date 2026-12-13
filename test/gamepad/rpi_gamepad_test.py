#!/usr/bin/env python3
"""Read-only Linux joystick diagnostics; no ROS or pygame dependency."""
from __future__ import annotations

import argparse
import csv
import errno
import glob
import grp
import json
import os
from pathlib import Path
import select
import stat
import struct
import subprocess
import time

JS_EVENT = struct.Struct('<IhBB')
DEFAULT_OUT = Path(__file__).parent / 'output' / 'gamepad_report.json'
BUTTON_MAPPING = {0: 'request', 1: 'revoke', 2: 'estop'}


def decode_event(packet: bytes) -> dict:
    timestamp, value, event_type, number = JS_EVENT.unpack(packet)
    kind = event_type & ~0x80
    if kind not in (1, 2):
        raise ValueError(f'unsupported js_event type {event_type}')
    return dict(device_time_ms=timestamp, value=value, kind='button' if kind == 1 else 'axis',
                number=number, initial=bool(event_type & 0x80))


def normalize(value: int) -> float:
    return max(-1.0, min(1.0, value / 32767.0))


def deadzone(value: float, threshold: float = 0.10) -> float:
    """Apply exo_hardware deadzone without rescaling the remaining range."""
    if not 0 <= threshold < 1:
        raise ValueError('deadzone must be in [0, 1)')
    value = max(-1.0, min(1.0, value))
    return 0.0 if abs(value) <= threshold else value


def command(args: list[str]) -> dict:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return dict(returncode=result.returncode, stdout=result.stdout.strip(), stderr=result.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(returncode=None, error=str(exc))


class Recorder:
    def __init__(self, left_y: int = 1, right_y: int = 4):
        if min(left_y, right_y) < 0 or left_y == right_y:
            raise ValueError('Y axis indices must be distinct and nonnegative')
        self.left_y, self.right_y = left_y, right_y
        self.buttons, self.axes = {}, {}
        self.edges, self.events, self.intervals = [], [], []
        self.previous_at = None
        self.axis_moved, self.axis_neutral = set(), set()
        self.disconnected = False
        self.error = None

    def feed(self, packet: bytes, received_s: float):
        event = decode_event(packet)
        event['received_monotonic_s'] = received_s
        if self.previous_at is not None:
            self.intervals.append((received_s - self.previous_at) * 1000)
        self.previous_at = received_s
        number, value = event['number'], event['value']
        if event['kind'] == 'button':
            old = self.buttons.get(number, False)
            pressed = bool(value)
            self.buttons[number] = pressed
            # Initialization is state, never an operator request/estop edge.
            if not event['initial'] and old != pressed:
                self.edges.append(dict(button=number, edge='press' if pressed else 'release',
                                       action=BUTTON_MAPPING.get(number, 'unmapped'), received_monotonic_s=received_s))
        else:
            value = normalize(value)
            self.axes[number] = value
            event['normalized'] = value
            event['after_deadzone'] = deadzone(value)
            if abs(value) > 0.10:
                self.axis_moved.add(number)
            else:
                self.axis_neutral.add(number)
        self.events.append(event)

    def disconnect(self, exc: OSError | None = None):
        self.disconnected = True
        self.error = 'EOF (device disconnected)' if exc is None else str(exc)

    def report(self, source: str, duration_s: float, mock: bool = False) -> dict:
        mapping = {}
        for button, action in BUTTON_MAPPING.items():
            edges = {e['edge'] for e in self.edges if e['button'] == button}
            mapping[action] = dict(button=button, press_seen='press' in edges, release_seen='release' in edges,
                                   passed=edges == {'press', 'release'})
        sticks = {}
        for side, axis in [('left_y', self.left_y), ('right_y', self.right_y)]:
            sticks[side] = dict(axis=axis, observed=axis in self.axes, moved=axis in self.axis_moved,
                                neutral_seen=axis in self.axis_neutral,
                                final_neutral=axis in self.axes and abs(self.axes[axis]) <= 0.10)
        return dict(schema_version=1, platform='rpi4b_ubuntu24_jazzy', mock=mock, device=source,
                    duration_s=duration_s, event_count=len(self.events), disconnected=self.disconnected,
                    error=self.error, button_mapping=mapping, sticks=sticks, deadzone=0.10,
                    mapping_note='Index coverage only: confirm physical labels and ROS /joy indices manually.',
                    mapping_exercised=all(v['passed'] for v in mapping.values()),
                    sticks_exercised=all(v['moved'] and v['neutral_seen'] and v['final_neutral'] for v in sticks.values()),
                    edges=self.edges, axes=self.axes, buttons=self.buttons,
                    inter_event_ms=dict(count=len(self.intervals), minimum=min(self.intervals, default=None),
                                        maximum=max(self.intervals, default=None),
                                        mean=sum(self.intervals) / len(self.intervals) if self.intervals else None))


def save_report(report: dict, out: str | Path, events=None, csv_path=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if csv_path:
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = ['received_monotonic_s', 'device_time_ms', 'kind', 'number', 'value', 'initial', 'normalized', 'after_deadzone']
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(events or [])


def discover() -> dict:
    groups = sorted({grp.getgrgid(g).gr_name for g in set(os.getgroups() + [os.getgid()])})
    devices = []
    for path in sorted(glob.glob('/dev/input/js*') + glob.glob('/dev/input/by-id/*')):
        try:
            info = os.stat(path)
            devices.append(dict(path=path, target=os.path.realpath(path), mode=stat.filemode(info.st_mode),
                                group=grp.getgrgid(info.st_gid).gr_name, readable=os.access(path, os.R_OK)))
        except OSError as exc:
            devices.append(dict(path=path, error=str(exc)))
    names = {}
    for path in glob.glob('/sys/class/input/js*/device/name'):
        try:
            names[path] = Path(path).read_text().strip()
        except OSError as exc:
            names[path] = str(exc)
    joy = command(['dpkg-query', '-W', '-f=${Status}', 'ros-jazzy-joy'])
    return dict(devices=devices, names=names, groups=groups, input_group_member='input' in groups,
                lsusb=command(['lsusb']), ros_jazzy_joy=joy,
                ros_jazzy_joy_installed=joy.get('returncode') == 0 and joy.get('stdout') == 'install ok installed',
                advice='If denied: sudo usermod -aG input "$USER"; log out and reconnect. No devices: check receiver/power and modprobe joydev.')


def probe(device: str, duration_s: float, left_y=1, right_y=4) -> tuple[dict, list]:
    recorder = Recorder(left_y, right_y)
    start = time.monotonic()
    try:
        fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
        try:
            pending = b''
            while time.monotonic() - start < duration_s:
                if not select.select([fd], [], [], min(0.25, max(0, duration_s - (time.monotonic() - start))))[0]:
                    continue
                try:
                    packet = os.read(fd, JS_EVENT.size * 64)
                except BlockingIOError:
                    continue
                if not packet:
                    recorder.disconnect()
                    break
                pending += packet
                while len(pending) >= JS_EVENT.size:
                    recorder.feed(pending[:JS_EVENT.size], time.monotonic())
                    pending = pending[JS_EVENT.size:]
            if pending:
                recorder.error = f'truncated js_event: {len(pending)} bytes'
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno in (errno.ENODEV, errno.EIO, errno.ENXIO):
            recorder.disconnect(exc)
        else:
            recorder.error = str(exc)
    return recorder.report(device, time.monotonic() - start), recorder.events


def mock_report() -> tuple[dict, list]:
    recorder = Recorder()
    events = [(0, 0x82, 1), (0, 0x82, 4), (0, 0x81, 0),
              (1, 1, 0), (1, 1, 0), (0, 1, 0), (1, 1, 1), (0, 1, 1),
              (1, 1, 2), (0, 1, 2), (20000, 2, 1), (-32768, 2, 4), (0, 2, 1), (0, 2, 4)]
    for i, (value, kind, number) in enumerate(events):
        recorder.feed(JS_EVENT.pack(i * 10, value, kind, number), i * 0.01)
    recorder.disconnect(OSError(errno.ENODEV, 'synthetic unplug'))
    return recorder.report('synthetic js_event', 0.15, mock=True), recorder.events


def positive(value):
    value = float(value)
    if not 0 < value < float('inf'):
        raise argparse.ArgumentTypeError('must be positive and finite')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('discover')
    for name in ('probe', 'mock'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=DEFAULT_OUT if name == 'probe' else DEFAULT_OUT.with_name('gamepad_mock_report.json'))
        p.add_argument('--csv', nargs='?', const=str(DEFAULT_OUT.with_name('gamepad_events.csv')))
        if name == 'probe':
            p.add_argument('--device', default='/dev/input/js0')
            p.add_argument('--duration-s', type=positive, default=15)
            p.add_argument('--left-y', type=int, default=1)
            p.add_argument('--right-y', type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == 'discover':
        print(json.dumps(discover(), indent=2))
        return 0
    if args.command == 'mock':
        report, events = mock_report()
    else:
        report, events = probe(args.device, args.duration_s, args.left_y, args.right_y)
    save_report(report, args.out, events, args.csv)
    print(json.dumps(report, indent=2))
    return int(args.command == 'probe' and (report['error'] is not None or not report['mapping_exercised'] or not report['sticks_exercised']))


if __name__ == '__main__':
    raise SystemExit(main())
