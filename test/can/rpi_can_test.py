#!/usr/bin/env python3
"""Pi 4B classic SocketCAN diagnostics, passive decoding and offline fixtures."""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import re
import select
import socket
import struct
import subprocess
import time

FRAME = struct.Struct('=IB3x8s')
EFF, RTR, ERR = 0x80000000, 0x40000000, 0x20000000
OUT = Path(__file__).parent / 'output'


def pack_frame(can_id: int, data: bytes, extended: bool = False) -> bytes:
    if not 0 <= can_id <= (0x1FFFFFFF if extended else 0x7FF):
        raise ValueError('identifier outside selected CAN format')
    if len(data) > 8:
        raise ValueError('classic CAN permits at most 8 payload bytes')
    return FRAME.pack(can_id | (EFF if extended else 0), len(data), data.ljust(8, b'\0'))


def unpack_frame(packet: bytes) -> dict:
    raw_id, dlc, data = FRAME.unpack(packet)
    if dlc > 8 or (not raw_id & (EFF | ERR) and raw_id & 0x1FFFF800):
        raise ValueError('invalid classic CAN frame')
    return dict(can_id=raw_id & (0x1FFFFFFF if raw_id & (EFF | ERR) else 0x7FF),
                extended=bool(raw_id & EFF), remote=bool(raw_id & RTR), error=bool(raw_id & ERR), data=data[:dlc])


def decode_frame(frame: dict, mit_ranges=(12.5, 50.0, 65.0), temp_offset_c=40.0) -> dict | None:
    if not math.isfinite(temp_offset_c):
        raise ValueError('temperature offset must be finite')
    cid, data, ext = frame['can_id'], frame['data'], frame['extended']
    if frame.get('error') or frame.get('remote'):
        return None
    comm = (cid >> 24) & 31
    # J1939 priority 6 also starts with type bits 24: resolve its PGN first.
    mi1_pgn = ext and ((cid >> 8) & 0x1FFFF) in (0xFF34, 0xFF37, 0xFF46)
    if ext and not mi1_pgn and comm in (2, 24) and len(data) == 8:
        p, v, t, temp = struct.unpack('>HHHH', data)
        status = (cid >> 8) & 65535
        return dict(protocol='RS01', type=comm, motor_id=status & 255, host_id=cid & 255,
                    faults=(status >> 8) & 63, mode=(status >> 14) & 3,
                    position_rad=p * 25.14 / 65535 - 12.57,
                    velocity_rad_s=v * 88 / 65535 - 44,
                    torque_nm=t * 34 / 65535 - 17, temperature_c=temp / 10)
    if not ext and cid == 0x22 and len(data) in (6, 8):
        values = struct.unpack('>hhh', data[:6])
        return dict(protocol='MTi-670', roll_deg=values[0] / 128, pitch_deg=values[1] / 128, yaw_deg=values[2] / 128)
    # Servo status uses mechanical degrees, electrical RPM and output current.
    if ext and cid >> 8 == 0x29 and len(data) == 8:
        pos, speed, current, temp, error = struct.unpack('>hhhbB', data)
        return dict(protocol='AK10-9 Servo', motor_id=cid & 255,
                    position_rad=math.radians(pos * .1),
                    velocity_rad_s=speed * 10 * 2 * math.pi / (60 * 21 * 9),
                    current_a=current * .01, torque_nm=current * .01 * 1.68,
                    temperature_c=temp, error=error, speed_erpm=speed * 10)
    # Reply starts with the motor ID; do not decode 8-byte command packets.
    # Unified V3 packet 0x08 has a different kp/kd/p/v/t codec; disabled.
    mit_wire = 'standard'
    mit_id = cid & 255
    mit_candidate = not ext and cid <= 255
    mit_special = len(data) == 8 and data[:7] == b'\xff' * 7 and data[7] in (0xFC, 0xFD, 0xFE)
    if mit_candidate and not mit_special and len(data) in (6, 8) and 1 <= data[0] <= 255 and (cid == 0 or mit_id == data[0]):
        if len(mit_ranges) != 3 or any(not math.isfinite(x) or x <= 0 for x in mit_ranges):
            raise ValueError('MIT position/velocity/torque ranges must be positive and finite')
        pos = int.from_bytes(data[1:3], 'big')
        speed = (data[3] << 4) | (data[4] >> 4)
        torque = ((data[4] & 15) << 8) | data[5]
        return dict(protocol='AK10-9 MIT', motor_id=data[0], wire=mit_wire,
                    position_rad=(pos / 65535 * 2 - 1) * mit_ranges[0],
                    velocity_rad_s=(speed / 4095 * 2 - 1) * mit_ranges[1],
                    torque_nm=(torque / 4095 * 2 - 1) * mit_ranges[2],
                    temp_raw=data[6] if len(data) == 8 else None,
                    temperature_c=float(data[6]) - temp_offset_c if len(data) == 8 else None,
                    error=data[7] if len(data) == 8 else None,
                    scaling_bounds=list(mit_ranges), scaling_verified=False)
    field = None
    if ext:
        node = cid & 255
        field = {0xFF34: 'accel', 0xFF37: 'gyro', 0xFF46: 'quat'}.get((cid >> 8) & 0x1FFFF)
        wire = 'j1939'
        acc_scale, gyro_scale = 0.00048828 * 9.80665, math.radians(0.061035)
    else:
        for base, candidate in ((0x180, 'accel'), (0x280, 'gyro'), (0x480, 'quat')):
            if 1 <= cid - base <= 126:
                node, field = cid - base, candidate
                break
        wire = 'canopen'
        acc_scale, gyro_scale = 0.001 * 9.80665, math.radians(0.1)
    if field is None or not 1 <= node <= 126:
        return None
    if field == 'quat':
        if len(data) != 8:
            return None
        values = [v * 0.0001 for v in struct.unpack('<hhhh', data)]
    else:
        if len(data) not in (6, 8):
            return None
        values = [v * (acc_scale if field == 'accel' else gyro_scale) for v in struct.unpack('<hhh', data[:6])]
    return dict(protocol='MI1', wire=wire, node_id=node, field=field, values=values,
                units={'accel': 'm/s^2', 'gyro': 'rad/s', 'quat': 'wxyz'}[field])



def check_bus_ids(motor_type='rs01', motor_ids=(1, 2), imu_protocol='mi1',
                  imu_ids=(1, 2), mit_id_mode='standard', mi1_wire='canopen', host_id=0xFD):
    """Offline allocation check. legacy imu_ids are literal IDs; MI1 IDs are nodes.

    Collisions mean overlapping allocations belonging to different devices. The
    shared Classic MIT reply ID zero is demultiplexed by data[0], not a conflict.
    """
    if motor_type not in ('rs01', 'ak10_9_servo', 'ak10_9_mit') or imu_protocol not in ('mi1', 'legacy', 'mti670'):
        raise ValueError('unknown motor or IMU protocol')
    if mit_id_mode == 'extended':
        raise ValueError('Unified V3 extended 0x08 MIT is disabled until its kp/kd/p/v/t codec is verified; use Servo or classic standard MIT')
    if mit_id_mode != 'standard' or mi1_wire not in ('canopen', 'j1939'):
        raise ValueError('unknown wire format')
    motor_ids, imu_ids = list(motor_ids), list(imu_ids)
    if not motor_ids or not imu_ids or any(not 1 <= n <= 255 for n in motor_ids) or not 0 <= host_id <= 255:
        raise ValueError('motor IDs must be 1..255; host ID must be 0..255; lists cannot be empty')
    imu_max = 126 if imu_protocol == 'mi1' else 0x7FF
    imu_min = 1 if imu_protocol == 'mi1' else 0
    if any(not imu_min <= n <= imu_max for n in imu_ids):
        raise ValueError('IMU ID outside protocol range')
    entries = []
    def add(owner, direction, cid, ext, label, mask=None, shared=False):
        entries.append(dict(owner=owner, direction=direction, can_id=cid,
                            id_hex=f'0x{cid:08X}' if ext else f'0x{cid:03X}',
                            extended=ext, frame_type='29-bit' if ext else '11-bit',
                            mask=mask if mask is not None else (0x1FFFFFFF if ext else 0x7FF),
                            label=label, shared_reply=shared))
    for i, mid in enumerate(motor_ids):
        owner = f'motor[{i}] id={mid}'
        if motor_type == 'rs01':
            add(owner, 'TX', 0x01000000 | mid, True, 'motion; data16 torque varies', 0x1F0000FF)
            for packet in (3, 4, 6, 18, 24):
                add(owner, 'TX', (packet << 24) | (host_id << 8) | mid, True, 'enable/stop/zero/parameter/active-report')
            for packet in (2, 24):
                add(owner, 'RX', (packet << 24) | (mid << 8) | host_id, True, 'feedback; faults/mode vary', 0x1F00FFFF)
        elif motor_type == 'ak10_9_servo':
            add(owner, 'TX', 0x100 | mid, True, 'SET_CURRENT, int32 BE mA')
            add(owner, 'RX', 0x2900 | mid, True, 'periodic STATUS')
        else:
            add(owner, 'TX', mid, False, 'MIT command / enter / exit / zero')
            add(owner, 'RX', mid, False, 'MIT reply (firmware dependent)')
            add(owner, 'RX', 0, False, 'shared reply; motor ID in data[0]', shared=True)
    for i, node in enumerate(imu_ids):
        owner = f'imu[{i}] id={node}'
        if imu_protocol == 'mi1':
            for base in ((0x180, 0x280, 0x480) if mi1_wire == 'canopen' else (0x18FF3400, 0x18FF3700, 0x18FF4600)):
                add(owner, 'RX', base + node, mi1_wire == 'j1939', 'MI1 upload')
        else:
            add(owner, 'RX', node, False, 'literal legacy frame ID' if imu_protocol == 'legacy' else 'MTi-670 Euler (default 0x22)')
    collisions = []
    for i, a in enumerate(entries):
        for b in entries[i + 1:]:
            if a['owner'] == b['owner'] or a['extended'] != b['extended']:
                continue
            if a['shared_reply'] and b['shared_reply']:
                continue
            mask = a['mask'] & b['mask']
            if (a['can_id'] & mask) == (b['can_id'] & mask):
                collisions.append(dict(first=a, second=b))
    return dict(test='check-bus-ids', motor_type=motor_type, imu_protocol=imu_protocol,
                entries=entries, collisions=collisions, passed=not collisions,
                notes=['TX/RX relative to Pi; masks mark variable RS01 ID fields.',
                       'MI1 J1939 IDs shown at priority 6; PGN/source determine decoding.',
                       'Classic MIT RX 0 is shared intentionally; verify actual firmware reply IDs.',
                       'Checks configured allocations only; does not measure bus load or discover devices.'])

def statistics(values: list[float]) -> dict:
    values = sorted(values)
    def percentile(q):
        if not values:
            return None
        index = (len(values) - 1) * q
        lo = int(index)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)
    return dict(count=len(values), min=min(values, default=None), max=max(values, default=None),
                mean=sum(values) / len(values) if values else None,
                p50=percentile(.50), p95=percentile(.95), p99=percentile(.99))


def parse_overlays(text: str) -> list[dict]:
    """Preserve conditional section; configured does not mean loaded/active."""
    section = 'all'
    result = []
    for line in text.splitlines():
        line = line.split('#', 1)[0].strip()
        if line.startswith('[') and line.endswith(']'):
            section = line[1:-1]
        if re.match(r'dtoverlay\s*=\s*(mcp2515|seeed-can-fd-hat|mcp251xfd)', line):
            result.append(dict(section=section, line=line))
    return result


def parse_ip_details(text: str) -> dict:
    state = re.search(r'\bcan(?:\s+<[^>]*>)?\s+state\s+(\S+)', text)
    bitrate = re.search(r'\bbitrate\s+(\d+)', text)
    link_state = re.search(r'\bstate\s+(UP|DOWN|UNKNOWN)\b', text)
    mtu = re.search(r'\bmtu\s+(\d+)', text)
    return dict(can_state=state.group(1) if state else None,
                link_state=link_state.group(1) if link_state else None,
                bitrate=int(bitrate.group(1)) if bitrate else None,
                mtu=int(mtu.group(1)) if mtu else None,
                loopback=bool(re.search(r'\bLOOPBACK\b', text)), raw=text)


def command(args):
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return dict(returncode=res.returncode, stdout=res.stdout.strip(), stderr=res.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(returncode=None, error=str(exc))


def read_text(path):
    try:
        return Path(path).read_text()
    except OSError as exc:
        return f'Unavailable: {exc}'


SETUP_COMMANDS = '''# Read the HAT schematic first: oscillator and interrupt GPIO MUST match.
# Example ONLY: single MCP2515 on SPI0 CE0, 16MHz crystal, IRQ GPIO25.
# For an 8MHz/12MHz board replace oscillator with 8000000/12000000.
sudo cp /boot/firmware/config.txt /boot/firmware/config.txt.pre-can
sudoedit /boot/firmware/config.txt
# Add under [all]:
# dtparam=spi=on
# dtoverlay=mcp2515-can0,oscillator=16000000,interrupt=25
sudo reboot
# After reboot, isolated bench bus at the actual device bitrate:
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 loopback on
sudo ip link set can0 up
# For a real multi-node bus instead: loopback off; match bitrate/termination.
# Offline kernel interface:
sudo modprobe vcan
sudo ip link add dev vcan0 type vcan
sudo ip link set vcan0 up'''


def inspect() -> dict:
    config = read_text('/boot/firmware/config.txt')
    modules = read_text('/proc/modules')
    names = sorted(Path(p).name for p in glob.glob('/sys/class/net/can*') + glob.glob('/sys/class/net/vcan*'))
    interfaces = {}
    diagnostics = []
    for name in names:
        raw = command(['ip', '-details', '-statistics', 'link', 'show', 'dev', name])
        interfaces[name] = dict(command=raw, parsed=parse_ip_details(raw.get('stdout', '')))
        state = interfaces[name]['parsed']['can_state']
        if state in ('BUS-OFF', 'ERROR-PASSIVE'):
            diagnostics.append(f'{name}: {state}; verify bitrate, wiring, ground and two 120-ohm terminators.')
    overlays = parse_overlays(config)
    if not names:
        diagnostics.append('No SocketCAN interface: check driver/overlay; ttyACM/ttyUSB may require SLCAN firmware + slcand.')
    if not overlays:
        diagnostics.append('No CAN HAT overlay found in main config.txt. Check include files, HAT EEPROM autoload and actual board model before editing.')
    return dict(platform='rpi4b_ubuntu24_jazzy', interfaces=interfaces,
                serial_devices=sorted(glob.glob('/dev/ttyACM*') + glob.glob('/dev/ttyUSB*')),
                spi_devices=sorted(glob.glob('/dev/spidev*')),
                modules={n: bool(re.search(r'^' + n + r'\s', modules, re.M)) for n in ('can', 'can_raw', 'mcp251x', 'mcp251xfd', 'gs_usb', 'slcan', 'vcan')},
                modules_note='Loaded module list excludes drivers built into the kernel.', overlays=overlays,
                config_text=config, dmesg=command(['dmesg', '--color=never']), diagnostics=diagnostics,
                setup_commands=SETUP_COMMANDS, mutations_performed=False)


def open_can(interface: str, receive_own=False):
    if not hasattr(socket, 'AF_CAN'):
        raise RuntimeError('SocketCAN unavailable; run --mock on this host')
    sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    try:
        # Local SocketCAN echo, distinct from controller loopback mode.
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK, 1)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, int(receive_own))
        sock.bind((interface,))
        sock.setblocking(False)
        return sock
    except BaseException:
        sock.close()
        raise


def loopback(interface: str, count=50, extended=False, mock=False, timeout_s=.25) -> dict:
    latencies, corrupt, lost = [], 0, 0
    sock = None if mock else open_can(interface, receive_own=True)
    try:
        for i in range(count):
            payload = struct.pack('>II', 0x45584F54, i)
            cid = 0x1FFFFF00 if extended else 0x7E0
            start = time.monotonic_ns()
            if mock:
                # Exercise binary packing/unpacking even without a kernel device.
                received = unpack_frame(pack_frame(cid, payload, extended))
                latencies.append(.05 + (i % 5) * .01)
                corrupt += received['data'] != payload
                continue
            sock.send(pack_frame(cid, payload, extended))
            deadline = time.monotonic() + timeout_s
            matched = False
            while time.monotonic() < deadline:
                if not select.select([sock], [], [], max(0, deadline - time.monotonic()))[0]:
                    break
                packet, _, flags, _ = sock.recvmsg(FRAME.size)
                frame = unpack_frame(packet)
                # MSG_CONFIRM identifies our own TX echo; unrelated traffic is ignored.
                if not flags & socket.MSG_CONFIRM or frame['can_id'] != cid or frame['extended'] != extended or frame['remote'] or frame['error']:
                    continue
                if frame['data'] != payload:
                    corrupt += 1
                    continue
                latencies.append((time.monotonic_ns() - start) / 1e6)
                matched = True
                break
            if not matched:
                lost += 1
    finally:
        if sock is not None:
            sock.close()
    return dict(schema_version=1, platform='rpi4b_ubuntu24_jazzy', test='loopback', mock=mock,
                interface=interface, extended=extended, sent=count, received=len(latencies), loss_count=lost,
                payload_errors=corrupt, passed=len(latencies) == count and corrupt == 0,
                rtt_ms=statistics(latencies),
                scope='SocketCAN own TX echo timing; does not establish external wiring, ACK, or peer reception. Test on isolated bench bus only.')


def sniff_report(frames: list[dict], duration_s: float, interface: str, bitrate=1000000, mock=False, mit_ranges=(12.5, 50.0, 65.0), temp_offset_c=40.0) -> dict:
    counts, times, bits = {}, {}, 0
    records = []
    for frame in frames:
        key = f"{'ext' if frame['extended'] else 'std'}:0x{frame['can_id']:X}"
        counts[key] = counts.get(key, 0) + 1
        times.setdefault(key, []).append(frame['received_monotonic_s'])
        # Approximation including a 20% stuffing allowance and intermission.
        bits += ((67 if frame['extended'] else 47) + 8 * len(frame['data'])) * 1.2
        record = {k: v for k, v in frame.items() if k != 'data'}
        record['data_hex'] = frame['data'].hex()
        record['decoded'] = decode_frame(frame, mit_ranges, temp_offset_c)
        records.append(record)
    gaps = [(b['received_monotonic_s'] - a['received_monotonic_s']) * 1000 for a, b in zip(frames, frames[1:])]
    per_id = {key: dict(count=count, hz=count / duration_s if duration_s > 0 else 0,
                       period_ms=statistics([(b - a) * 1000 for a, b in zip(times[key], times[key][1:])])) for key, count in counts.items()}
    return dict(schema_version=1, platform='rpi4b_ubuntu24_jazzy', test='sniff', mock=mock,
                interface=interface, duration_s=duration_s, frame_count=len(frames), per_id=per_id,
                inter_frame_gap_ms=statistics(gaps), assumed_bitrate=bitrate,
                bus_load_estimate_percent=bits / (duration_s * bitrate) * 100 if duration_s > 0 else 0,
                bus_load_note='Classic CAN estimate with 20% stuffing allowance; excludes unseen errors and CAN FD traffic.', frames=records)


def sniff(interface, duration_s=10, bitrate=1000000, mit_ranges=(12.5, 50.0, 65.0), temp_offset_c=40.0):
    frames = []
    start = time.monotonic()
    with open_can(interface) as sock:
        while time.monotonic() - start < duration_s:
            if select.select([sock], [], [], min(.25, max(0, duration_s - (time.monotonic() - start))))[0]:
                try:
                    frame = unpack_frame(sock.recv(FRAME.size))
                except BlockingIOError:
                    continue
                frame['received_monotonic_s'] = time.monotonic()
                frames.append(frame)
    return sniff_report(frames, time.monotonic() - start, interface, bitrate, mit_ranges=mit_ranges, temp_offset_c=temp_offset_c)


def mock_frames():
    vectors = [(0x020001FD, True, struct.pack('>HHHH', 32768, 32768, 32768, 250)),
               (0x180001FD, True, struct.pack('>HHHH', 0, 65535, 0, 300)),
               (0x181, False, struct.pack('<hhh', 0, 0, 1000)),
               (0x281, False, struct.pack('<hhh', 10, -20, 30)),
               (0x481, False, struct.pack('<hhhh', 10000, 0, 0, 0)),
               (0x18FF3401, True, struct.pack('<hhh', 0, 0, 2048)),
               (0x18FF3701, True, struct.pack('<hhh', 10, 0, -10)),
               (0x18FF4601, True, struct.pack('<hhhh', 10000, 0, 0, 0)),
               (0x22, False, struct.pack('>hhh', 128, -256, 384)),
               (0x2901, True, struct.pack('>hhhbB', -900, 126, -100, 35, 0)),
               (0x001, False, bytes.fromhex('010000000000')),
               (0x000, False, bytes.fromhex('02ffffffffff2300')),
               (0x001, False, bytes.fromhex('0180008008002400'))]
    frames = []
    for cycle in range(3):
        for cid, extended, data in vectors:
            frame = unpack_frame(pack_frame(cid, data, extended))
            frame['received_monotonic_s'] = len(frames) * .001
            frames.append(frame)
    return frames


def save_report(report, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError('must be finite')
    return value


def positive_float(value):
    value = float(value)
    if not 0 < value < float('inf'):
        raise argparse.ArgumentTypeError('must be positive and finite')
    return value


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inspect')
    bus = sub.add_parser('check-bus-ids', help='Offline CAN allocation check; sends no frames')
    bus.add_argument('--motor-type', choices=('rs01', 'ak10_9_servo', 'ak10_9_mit'), default='rs01')
    bus.add_argument('--motor-ids', nargs='+', type=lambda s: int(s, 0), default=[1, 2])
    bus.add_argument('--imu-protocol', choices=('mi1', 'legacy', 'mti670'), default='mi1')
    bus.add_argument('--imu-ids', nargs='+', type=lambda s: int(s, 0), help='MI1 nodes; legacy/MTi literal frame IDs')
    bus.add_argument('--mit-id-mode', choices=('standard',), default='standard')
    bus.add_argument('--mi1-wire', choices=('canopen', 'j1939'), default='canopen')
    bus.add_argument('--host-id', type=lambda s: int(s, 0), default=0xFD)
    for name in ('loopback', 'sniff', 'mock'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=OUT / f'can_{name}_report.json')
        if name in ('mock', 'sniff'):
            p.add_argument('--ak-mit-temp-offset', type=finite_float, default=40.0,
                           help='MIT Celsius = raw temperature byte minus this offset (default 40)')
            p.add_argument('--mit-ranges', nargs=3, type=positive_float, default=(12.5, 50.0, 65.0),
                           metavar=('P_RAD', 'V_RAD_S', 'T_NM'), help='Verified symmetric firmware bounds, NOT command limits')
        if name == 'mock':
            continue
        p.add_argument('--interface', default='can0')
        if name == 'loopback':
            p.add_argument('--count', type=positive_int, default=50)
            p.add_argument('--extended', action='store_true')
            p.add_argument('--mock', action='store_true')
            p.add_argument('--timeout-s', type=positive_float, default=.25)
        else:
            p.add_argument('--duration-s', type=positive_float, default=10)
            p.add_argument('--bitrate', type=positive_int, default=1000000)
    args = parser.parse_args(argv)
    if args.command == 'check-bus-ids':
        imu_ids = args.imu_ids if args.imu_ids is not None else {'mi1': [1, 2], 'legacy': [4, 33, 49, 51, 5, 34, 50, 52], 'mti670': [0x22]}[args.imu_protocol]
        try:
            report = check_bus_ids(args.motor_type, args.motor_ids, args.imu_protocol, imu_ids,
                                   args.mit_id_mode, args.mi1_wire, args.host_id)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return int(not report['passed'])
    if args.command == 'inspect':
        print(json.dumps(inspect(), indent=2))
        return 0
    try:
        if args.command == 'mock':
            report = dict(mock=True, loopback=loopback('synthetic', mock=True, extended=True),
                          sniff=sniff_report(mock_frames(), len(mock_frames()) * .001, 'synthetic', mock=True, mit_ranges=args.mit_ranges, temp_offset_c=args.ak_mit_temp_offset))
            report['passed'] = report['loopback']['passed'] and all(f['decoded'] for f in report['sniff']['frames'])
        elif args.command == 'loopback':
            report = loopback(args.interface, args.count, args.extended, args.mock, args.timeout_s)
        else:
            report = sniff(args.interface, args.duration_s, args.bitrate, args.mit_ranges, args.ak_mit_temp_offset)
    except (OSError, RuntimeError, ValueError) as exc:
        report = dict(schema_version=1, test=args.command, mock=False, passed=False, error=str(exc),
                      advice='Run inspect; verify interface UP, bitrate and driver. Configuration is never changed automatically.')
    save_report(report, args.out)
    print(json.dumps(report, indent=2))
    return int(not report.get('passed', True))


if __name__ == '__main__':
    raise SystemExit(main())
