"""Transport framing, receive filtering and partial serial input."""

import _support
import struct
import unittest
from unittest.mock import Mock, patch

from exo_hardware.motor.rs01_protocol import CanFrame
from exo_hardware.can.socketcan import SocketCanAdapter
from exo_hardware.can.slcan import SlcanAdapter, SlcanCanAdapter
from exo_hardware.can.usb_can import (
    UsbCanAdapter,
    build_at_packet,
    decode_ext_id_bytes,
)


class CanTests(unittest.TestCase):
    def test_usb_can_golden_packet(self) -> None:
        frame = CanFrame(0x1200FD01, bytes.fromhex("0570000000000000"))
        packet = build_at_packet(frame)
        self.assertEqual(packet.hex(), "41549007e80c0805700000000000000d0a")
        self.assertEqual(decode_ext_id_bytes(packet[2:6]), frame.can_id)
        self.assertEqual(len(build_at_packet(CanFrame(1, b"\x01"))), 17)

    def test_socketcan_layout_and_filtering(self) -> None:
        adapter = SocketCanAdapter()
        adapter._sock = Mock()
        frame = CanFrame(0x0300FD01, bytes(8))
        adapter.send(frame)
        self.assertEqual(
            adapter._sock.send.call_args.args[0],
            struct.pack("=IB3x8s", 0x8300FD01, 8, bytes(8)),
        )
        adapter._sock.recv.side_effect = (
            [b"bad"]
            + [
                struct.pack("=IB3x8s", can_id, dlc, bytes(8))
                for can_id, dlc in [
                    (0x22, 6),
                    (0xC300FD01, 8),
                    (0xA300FD01, 8),
                    (0x8300FD01, 9),
                    (0x8300FD01, 8),
                ]
            ]
            + [BlockingIOError()]
        )
        self.assertEqual(adapter.read_available(), [frame])
        adapter.close()
        with self.assertRaises(RuntimeError):
            adapter.send(frame)

    def test_slcan_transmit_and_partial_receive(self) -> None:
        adapter = SlcanAdapter("/unused")
        adapter._ser = Mock()
        adapter._ser.write.side_effect = len
        adapter.send(CanFrame(0x123, b"\x01\x02"))
        adapter._ser.write.assert_called_once_with(b"T0000012320102\r")
        receiver = SlcanCanAdapter("/unused")
        receiver.transport = Mock()
        receiver.transport.read_available.side_effect = [
            b"T1801FD0181122",
            b"334455667788\rTbadbadba8oops\r",
        ]
        self.assertEqual(receiver.read_available(), [])
        self.assertEqual(
            receiver.read_available(),
            [CanFrame(0x1801FD01, bytes.fromhex("1122334455667788"))],
        )
        receiver.close()
        self.assertFalse(receiver._pending)

    def test_dry_run_opens_no_hardware(self) -> None:
        with patch(
            "socket.socket", side_effect=AssertionError("hardware access")
        ):
            for adapter in (
                SocketCanAdapter(dry_run=True),
                SlcanAdapter("/unused", dry_run=True),
                UsbCanAdapter("/unused", dry_run=True),
            ):
                adapter.open()
                adapter.send(CanFrame(1, bytes(8)))
                adapter.close()

    def test_slcan_ignores_remote_invalid_and_recovers(self) -> None:
        raw = b"R000001230\rT00000123F00\rt1230\rTXYZ00001800\rt1241AB\r"
        self.assertEqual(
            SlcanAdapter.parse_lines(raw),
            [CanFrame(0x123, b""), CanFrame(0x124, b"\xab")],
        )
        with self.assertRaises(ValueError):
            SlcanAdapter("/unused", can_bitrate=123)
