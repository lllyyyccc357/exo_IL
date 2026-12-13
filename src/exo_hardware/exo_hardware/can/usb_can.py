#!/usr/bin/env python3
"""
RobStride official USB-CAN adapter (AT serial framing).

Wire format:
  41 54 | <4-byte encoded ext id> | <len> | <0..8 data> | 0D 0A

Encoded id = (29-bit CAN ID) << 3, big-endian bytes.
Example from manual:
  90 07 E8 0C >> 3  =>  12 00 FD 01  (type18, master FD, motor 1)
"""

from __future__ import annotations


from typing import Any

import math
import time

from exo_hardware.motor.rs01_protocol import CanFrame

AT_HEAD = b"AT"  # 0x41 0x54
AT_TAIL = b"\r\n"  # 0x0D 0x0A


def encode_ext_id_bytes(can_id_29: int) -> bytes:
    # Manual: decode with >> 3. Wire low bits include ext-data flag 0x04
    # Example: 12 00 FD 01  →  90 07 E8 0C
    """Encode ext id bytes."""
    wire = ((can_id_29 & 0x1FFFFFFF) << 3) | 0x04
    return wire.to_bytes(4, byteorder="big")


def decode_ext_id_bytes(raw4: bytes) -> int:
    """Decode ext id bytes."""
    wire = int.from_bytes(raw4, byteorder="big")
    return (wire >> 3) & 0x1FFFFFFF


def build_at_packet(frame: CanFrame) -> bytes:
    """Build at packet."""
    pkt = bytearray()
    pkt += AT_HEAD
    pkt += encode_ext_id_bytes(frame.can_id)
    data = frame.data[:8]
    # RS01 command examples always carry eight bytes, including zero padding.
    pkt.append(8)
    pkt += data.ljust(8, b"\x00")
    pkt += AT_TAIL
    return bytes(pkt)


class UsbCanAdapter:
    """Serial transport to RobStride USB-CAN dongle (CH340, AT mode)."""

    def __init__(
        self, port: str, baudrate: int = 921600, dry_run: bool = False,
        write_timeout: float = 0.05,
    ) -> None:
        """Initialize configuration and owned resources."""
        if not math.isfinite(write_timeout) or write_timeout <= 0:
            raise ValueError("write_timeout must be finite and positive")
        self.write_timeout = write_timeout
        self.port = port
        self.baudrate = baudrate
        self.dry_run = dry_run
        self._ser = None

    def open(self) -> None:
        """Open the configured transport."""
        if self.dry_run or self._ser is not None:
            return
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required; install the serial package extra"
            ) from exc
        ser = serial.Serial(
            self.port, self.baudrate, timeout=0.05,
            write_timeout=self.write_timeout,
        )
        try:
            time.sleep(0.1)
            ser.reset_input_buffer()
        except Exception:
            ser.close()
            raise
        self._ser = ser

    @staticmethod
    def _write(ser: Any, data: bytes) -> None:
        """Reject partial writes; pyserial timeout errors inherit OSError."""
        if ser.write(data) != len(data):
            raise OSError("incomplete serial write")

    def close(self) -> None:
        """Close owned resources."""
        ser, self._ser = self._ser, None
        if ser is not None:
            ser.close()

    def send(self, frame: CanFrame) -> None:
        """Send one CAN frame using the adapter wire format."""
        pkt = build_at_packet(frame)
        if self.dry_run:
            return
        if self._ser is None:
            raise RuntimeError("USB-CAN not open")
        self._write(self._ser, pkt)

    def send_many(self, frames: list[CanFrame], gap_s: float = 0.002) -> None:
        """Send frames in order with an optional inter-frame delay."""
        for fr in frames:
            self.send(fr)
            if gap_s > 0:
                time.sleep(gap_s)
