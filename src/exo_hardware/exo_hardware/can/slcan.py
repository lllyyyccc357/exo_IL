#!/usr/bin/env python3
r"""
SLCAN transport for CANable / CANable2 (ttyACM).

Commands (ASCII):
  C\\r     close channel
  S8\\r    1 Mbit/s
  O\\r     open channel
  T<8 hex id><len><data hex>\\r   transmit extended frame
"""

from __future__ import annotations


from typing import Any

import math
import re
import time

from exo_hardware.motor.rs01_protocol import CanFrame

BITRATE_CMD = {
    10000: b"S0\r",
    20000: b"S1\r",
    50000: b"S2\r",
    100000: b"S3\r",
    125000: b"S4\r",
    250000: b"S5\r",
    500000: b"S6\r",
    800000: b"S7\r",
    1000000: b"S8\r",
}


class SlcanAdapter:
    """Send and receive Lawicel SLCAN serial commands."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        can_bitrate: int = 1000000,
        dry_run: bool = False,
        write_timeout: float = 0.05,
    ) -> None:
        """Initialize configuration and owned resources."""
        if not math.isfinite(write_timeout) or write_timeout <= 0:
            raise ValueError("write_timeout must be finite and positive")
        self.write_timeout = write_timeout
        self.port = port
        self.baudrate = baudrate
        if can_bitrate not in BITRATE_CMD:
            raise ValueError("unsupported SLCAN CAN bitrate")
        self.can_bitrate = can_bitrate
        self.dry_run = dry_run
        self._ser = None

    def open(self) -> None:
        """Open the configured transport."""
        if self.dry_run or self._ser is not None:
            return
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("pyserial is required for SLCAN") from exc

        ser = serial.Serial(
            self.port, self.baudrate, timeout=0.05,
            write_timeout=self.write_timeout,
        )
        try:
            time.sleep(0.1)
            ser.reset_input_buffer()
            for command in (b"C\r", BITRATE_CMD[self.can_bitrate], b"O\r"):
                self._write(ser, command)
                time.sleep(0.05)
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
            try:
                self._write(ser, b"C\r")
            finally:
                ser.close()

    def send(self, frame: CanFrame) -> None:
        # T + 8 hex ID + 1 hex len + 2*len data hex + CR
        """Send one CAN frame using the adapter wire format."""
        data = frame.data[:8]
        n = len(data)
        identifier = f"T{frame.can_id:08X}" if frame.extended else f"t{frame.can_id:03X}"
        line = f"{identifier}{n:X}{data.hex().upper()}\r".encode(
            "ascii"
        )
        if self.dry_run:
            return
        if self._ser is None:
            raise RuntimeError("SLCAN not open")
        self._write(self._ser, line)

    def send_many(self, frames: list[CanFrame], gap_s: float = 0.002) -> None:
        """Send frames in order with an optional inter-frame delay."""
        for fr in frames:
            self.send(fr)
            if gap_s > 0:
                time.sleep(gap_s)

    def read_raw(self, timeout_s: float = 1.0) -> bytes:
        """Read raw."""
        if self.dry_run or self._ser is None:
            return b""
        deadline = time.time() + timeout_s
        buf = bytearray()
        while time.time() < deadline:
            chunk = self._ser.read(256)
            if chunk:
                buf.extend(chunk)
            else:
                time.sleep(0.02)
        return bytes(buf)

    def read_available(self) -> bytes:
        """Drain at most 4096 bytes to avoid starving control under noise."""
        if self.dry_run or self._ser is None:
            return b""
        buf = bytearray()
        while len(buf) < 4096:
            waiting = getattr(self._ser, "in_waiting", 0) or 0
            if waiting <= 0:
                break
            chunk = self._ser.read(min(waiting, 4096 - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def parse_lines(raw: bytes) -> list[CanFrame]:
        """Decode complete data lines; ignore remote and malformed frames."""
        frames: list[CanFrame] = []
        for part in raw.replace(b"\n", b"\r").split(b"\r"):
            try:
                line = part.decode("ascii")
                if not line or line[0] not in ("T", "t"):
                    continue
                extended = line[0] == "T"
                width = 8 if extended else 3
                if len(line) < width + 2:
                    continue
                if not re.fullmatch(r"[0-9a-fA-F]+", line[1:]):
                    continue
                can_id = int(line[1 : width + 1], 16)
                size = int(line[width + 1], 16)
                if size > 8 or can_id > (0x1FFFFFFF if extended else 0x7FF):
                    continue
                payload_end = width + 2 + size * 2
                if len(line) not in (payload_end, payload_end + 4):
                    continue
                payload = line[width + 2 : payload_end]
                if len(payload) != size * 2:
                    continue
                frames.append(CanFrame(can_id, bytes.fromhex(payload), extended=extended))
            except (UnicodeDecodeError, ValueError):
                continue

        return frames


class SlcanCanAdapter:
    """Buffer partial SLCAN lines and return complete CAN frames."""

    def __init__(
        self, port: str, dry_run: bool = False, can_bitrate: int = 1000000
    ) -> None:
        """Initialize configuration and owned resources."""
        self.transport = SlcanAdapter(
            port, can_bitrate=can_bitrate, dry_run=dry_run
        )
        self._pending = bytearray()

    def open(self) -> None:
        """Open the configured transport."""
        self.transport.open()

    def close(self) -> None:
        """Close owned resources."""
        try:
            self.transport.close()
        finally:
            self._pending.clear()

    def send(self, frame: CanFrame) -> None:
        """Send one CAN frame using the adapter wire format."""
        self.transport.send(frame)

    def read_available(self) -> list[CanFrame]:
        """Drain complete serial lines while retaining an unfinished tail."""
        self._pending.extend(self.transport.read_available())
        frames = []
        while b"\r" in self._pending or b"\n" in self._pending:
            end = min(
                (
                    i
                    for i in (
                        self._pending.find(b"\r"),
                        self._pending.find(b"\n"),
                    )
                    if i >= 0
                )
            )
            line = bytes(self._pending[:end])
            del self._pending[: end + 1]
            try:
                frames.extend(SlcanAdapter.parse_lines(line))
            except ValueError:
                continue
        if len(self._pending) > 8192:
            self._pending.clear()
        return frames
