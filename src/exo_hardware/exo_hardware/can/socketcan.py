#!/usr/bin/env python3
"""Small SocketCAN transport used by the RS01 ROS 2 nodes."""

from __future__ import annotations


import socket
import struct

from exo_hardware.motor.rs01_protocol import CanFrame

CAN_FRAME_FORMAT = "=IB3x8s"
CAN_FRAME_SIZE = struct.calcsize(CAN_FRAME_FORMAT)
CAN_EFF_FLAG = 0x80000000
CAN_EFF_MASK = 0x1FFFFFFF


class SocketCanAdapter:
    """Send and receive extended CAN frames on a SocketCAN interface."""

    def __init__(self, interface: str = "can0", dry_run: bool = False,
                 accept_standard: bool = False) -> None:
        """Initialize configuration and owned resources."""
        self.accept_standard = accept_standard
        self.interface = str(interface)
        self.dry_run = bool(dry_run)
        self._sock: socket.socket | None = None

    def open(self) -> None:
        """Open the configured transport."""
        if self.dry_run:
            return
        if not hasattr(socket, "PF_CAN") or not hasattr(socket, "CAN_RAW"):
            raise RuntimeError("SocketCAN is not available on this system")
        sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            sock.bind((self.interface,))
            sock.setblocking(False)
        except Exception:
            sock.close()
            raise
        self._sock = sock

    def close(self) -> None:
        """Close owned resources."""
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def send(self, frame: CanFrame) -> None:
        """Send one CAN frame using the adapter wire format."""
        if self.dry_run:
            return
        if self._sock is None:
            raise RuntimeError("SocketCAN is not open")
        can_id = int(frame.can_id) & (CAN_EFF_MASK if frame.extended else 0x7FF)
        packet = struct.pack(
            CAN_FRAME_FORMAT,
            can_id | (CAN_EFF_FLAG if frame.extended else 0),
            len(frame.data),
            bytes(frame.data).ljust(8, b"\x00"),
        )
        self._sock.send(packet)

    def read_available(self, max_frames: int = 100, accept_standard: bool = False) -> list[CanFrame]:
        """Read available."""
        if self.dry_run or self._sock is None:
            return []

        frames: list[CanFrame] = []
        for _ in range(max(1, int(max_frames))):
            try:
                packet = self._sock.recv(CAN_FRAME_SIZE)
            except BlockingIOError:
                break
            if len(packet) != CAN_FRAME_SIZE:
                continue
            raw_can_id, data_length, data = struct.unpack(
                CAN_FRAME_FORMAT,
                packet,
            )
            extended = bool(raw_can_id & CAN_EFF_FLAG)
            if not extended and not (accept_standard or self.accept_standard):
                continue
            if raw_can_id & 0x60000000:
                continue
            if data_length > 8:
                continue
            frames.append(
                CanFrame(
                    raw_can_id & (CAN_EFF_MASK if extended else 0x7FF),
                    data[: min(int(data_length), 8)],
                    extended=extended,
                )
            )
        return frames
