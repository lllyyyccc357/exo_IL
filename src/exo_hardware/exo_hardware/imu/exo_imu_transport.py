"""Receive-only nonblocking SocketCAN transport."""

from __future__ import annotations

from typing import Iterable

from .exo_imu_protocol import ImuAssembler

import socket
import struct

EFF, RTR, ERR = 0x80000000, 0x40000000, 0x20000000


def unpack_frame(packet: bytes) -> tuple[int, bool, bytes] | None:
    """Decode a classic CAN packet, rejecting remote and error frames."""
    if len(packet) != 16:
        return None
    raw, size, data = struct.unpack("=IB3x8s", packet)
    if raw & (RTR | ERR) or size > 8:
        return None
    extended = bool(raw & EFF)
    return raw & (0x1FFFFFFF if extended else 0x7FF), extended, data[:size]


class CanReceiver:
    """Filter configured IMU identifiers on a receive-only CAN socket."""

    def __init__(
        self, interface: str, assemblers: Iterable[ImuAssembler]
    ) -> None:
        """Initialize configuration and owned resources."""
        self.sock = socket.socket(
            socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW
        )
        try:
            filters = []
            for assembler in assemblers:
                if assembler.protocol == "legacy_can":
                    filters.extend(
                        (i, EFF | RTR | 0x7FF) for i in assembler.ids.values()
                    )
                else:
                    if assembler.protocol in ("mi1_auto", "mi1_canopen"):
                        filters.extend(
                            (base + assembler.node_id, EFF | RTR | 0x7FF)
                            for base in (0x180, 0x280, 0x480)
                        )
                    if assembler.protocol in ("mi1_auto", "mi1_j1939"):
                        filters.extend(
                            (
                                EFF | (pgn << 8) | assembler.node_id,
                                EFF | RTR | 0x01FFFFFF,
                            )
                            for pgn in (0xFF34, 0xFF37, 0xFF46)
                        )
            self.sock.setsockopt(
                socket.SOL_CAN_RAW,
                socket.CAN_RAW_FILTER,
                b"".join(struct.pack("=II", *f) for f in filters),
            )
            self.sock.bind((interface,))
            self.sock.setblocking(False)
        except Exception:
            self.sock.close()
            raise

    def read_available(
        self, max_frames: int = 256
    ) -> list[tuple[int, bool, bytes]]:
        """Read available."""
        result = []
        for _ in range(max_frames):
            try:
                data = self.sock.recv(16)
            except BlockingIOError:
                break
            frame = unpack_frame(data)
            if frame is not None:
                result.append(frame)
        return result

    def close(self) -> None:
        """Close owned resources."""
        self.sock.close()
