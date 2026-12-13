"""ROS-free CAN link parsing, wire classification and explicit loopback probes.

Only run_loopback_probe transmits. Local echo tests the host path, not physical
wiring or a peer acknowledgement. Never run a probe during passive collection.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import re
import socket
import struct
import time
from typing import Any, Callable

from exo_hardware.can.socketcan import CAN_FRAME_FORMAT, CAN_FRAME_SIZE, CAN_EFF_FLAG
from exo_hardware.imu.exo_imu_protocol import LEGACY_IDS, decode_mi1
from exo_hardware.motor.rs01_protocol import decode_feedback_frame
from exo_hardware.motor.ak10_9_protocol import parse_servo_status_frame, parse_mit_feedback_frame, MIT_EXTENDED_DISABLED


def parse_ip_link(output: str) -> dict[str, Any]:
    """Parse iproute2 CAN details/statistics, retaining absent fields as null."""
    result: dict[str, Any] = dict.fromkeys((
        "state", "link_state", "bitrate", "restart_ms", "bus_error",
        "tx_packets", "rx_packets", "tx_errors", "rx_errors",
        "tx_dropped", "rx_dropped", "tx_error_counter", "rx_error_counter"))
    for key, pattern in (
        ("state", r"\bcan\s+(?:<[^>]*>\s+)?state\s+(\S+)"),
        ("link_state", r"\bstate\s+(\S+)"),
        ("bitrate", r"\bbitrate\s+(\d+)"),
        ("restart_ms", r"\brestart-ms\s+(\d+)"),
        ("tx_error_counter", r"berr-counter\s+tx\s+(\d+)"),
        ("rx_error_counter", r"berr-counter\s+tx\s+\d+\s+rx\s+(\d+)"),
    ):
        match = re.search(pattern, output)
        if match:
            result[key] = match.group(1) if key in ("state", "link_state") else int(match.group(1))
    lines = output.splitlines()
    for index, line in enumerate(lines[:-1]):
        fields = [field.replace("bus-errors", "bus_error") for field in line.strip().split()]
        values = lines[index + 1].strip().split()
        if not values or not all(v.isdigit() for v in values):
            continue
        if fields and fields[0] in ("RX:", "TX:"):
            prefix = fields[0][:-1].lower()
            for field, value in zip(fields[1:], values):
                if field in ("packets", "errors", "dropped"):
                    result[f"{prefix}_{field}"] = int(value)
        elif "bus_error" in fields:
            column = fields.index("bus_error")
            if column < len(values):
                result["bus_error"] = int(values[column])
    return result


def classify_frame(can_id: int, data: bytes, extended: bool = False,
                   include_mit: bool = False, mit_id_mode: str = "standard") -> dict[str, Any]:
    """Identify plausible wire formats, preserving ambiguous standard IDs.

    ID 0x22 is shared by MTi-670 and the legacy right quaternion. A single
    frame cannot establish device identity, so candidates lists both matches.
    """
    if mit_id_mode == "extended":
        raise ValueError(MIT_EXTENDED_DISABLED)
    if include_mit and mit_id_mode != "standard":
        raise ValueError("mit_id_mode must be standard")
    summary: dict[str, Any] = dict(can_id=can_id, extended=extended, dlc=len(data), protocol="unknown", candidates=[])
    if not 0 <= can_id <= (0x1FFFFFFF if extended else 0x7FF) or len(data) > 8:
        summary["protocol"] = "invalid"
        return summary
    candidates = summary["candidates"]
    if extended:
        fb = decode_feedback_frame(can_id, data)
        if fb is not None:
            candidates.append(dict(protocol="rs01", frame_type=(can_id >> 24) & 31, **asdict(fb)))
    servo = parse_servo_status_frame(can_id, data, extended=extended)
    if servo is not None:
        candidates.append(dict(protocol="ak10_9_servo", **asdict(servo)))
    if include_mit:
        mit = parse_mit_feedback_frame(can_id, data, extended=extended, expected_id_mode=mit_id_mode)
        if mit is not None:
            candidates.append(dict(protocol="ak10_9_mit", **asdict(mit)))
    # Try only the node derivable from the wire ID, then let the protocol
    # decoder validate the exact ID and length.
    nodes = [can_id & 255] if extended else [can_id - base for base in (0x180, 0x280, 0x480)]
    for node in nodes:
        if 1 <= node <= 126:
            decoded = decode_mi1("mi1_auto", node, can_id, extended, data)
            if decoded is not None:
                wire, field, values = decoded
                candidates.append(dict(protocol="mi1", wire=wire, node_id=node, field=field, values=values))
    if not extended:
        if can_id == 0x22 and len(data) in (6, 8):
            values = tuple(math.radians(v / 128.0) for v in struct.unpack(">hhh", data[:6]))
            candidates.append(dict(protocol="mti670", field="euler", values_rad=values, pitch_rad=values[1]))
        for side, ids in LEGACY_IDS.items():
            for field, identifier in ids.items():
                if can_id != identifier:
                    continue
                needed = 4 if field == "timestamp" else 8 if field == "quat" else 6
                if len(data) not in (needed, 8):
                    continue
                if field == "timestamp":
                    values = (struct.unpack(">I", data[:4])[0],)
                else:
                    scale = dict(quat=1 / 32767.0, gyro=2**-9, accel=2**-8)[field]
                    values = tuple(v * scale for v in struct.unpack(">hhhh" if field == "quat" else ">hhh", data[:needed]))
                candidates.append(dict(protocol="legacy_imu", side=side, field=field, values=values))
    if candidates:
        summary["protocol"] = candidates[0]["protocol"] if len(candidates) == 1 else "ambiguous"
    return summary


def run_loopback_probe(interface: str = "can0", timeout_s: float = 0.5,
                       can_id: int = 0x7DF, data: bytes = b"EXOPROBE",
                       extended: bool = False,
                       socket_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Explicitly send one frame and require its confirmed local SocketCAN echo.

    Inject a socket factory for offline tests. The owned socket is always
    closed. recvmsg MSG_CONFIRM distinguishes our echo from another sender.
    Socket/network errors propagate; an absent echo returns success false.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")
    if not 0 <= can_id <= (0x1FFFFFFF if extended else 0x7FF) or len(data) > 8:
        raise ValueError("invalid classic CAN probe frame")
    factory = socket_factory or socket.socket
    sock = factory(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    start = time.monotonic()
    result = dict(success=False, interface=interface, can_id=can_id, extended=extended, sent=0, received=0)
    try:
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK, 1)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, 1)
        sock.bind((interface,))
        packet = struct.pack(CAN_FRAME_FORMAT, can_id | (CAN_EFF_FLAG if extended else 0), len(data), data.ljust(8, b"\0"))
        sock.settimeout(timeout_s)
        if sock.send(packet) != CAN_FRAME_SIZE:
            raise OSError("incomplete CAN probe write")
        result["sent"] = 1
        deadline = start + timeout_s
        while time.monotonic() < deadline:
            sock.settimeout(max(0.000001, deadline - time.monotonic()))
            try:
                received, ancillary, flags, address = sock.recvmsg(CAN_FRAME_SIZE)
            except (TimeoutError, socket.timeout):
                break
            result["received"] += 1
            if received == packet and flags & socket.MSG_CONFIRM:
                result["success"] = True
                break
    finally:
        sock.close()
    result["elapsed_s"] = time.monotonic() - start
    return result


def classify_can_frame(can_id: int, data: bytes, extended: bool = False,
                       include_mit: bool = False, mit_id_mode: str = "standard") -> dict[str, Any]:
    """Classify a frame, optionally considering ambiguous MIT feedback."""
    return classify_frame(can_id, data, extended, include_mit, mit_id_mode)
