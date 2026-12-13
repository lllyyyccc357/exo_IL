"""Known IMU vectors, SI conversion, isolation and temporal coherence."""

import _support
import math
import struct
import unittest
from unittest.mock import Mock, patch
from exo_hardware.imu.exo_imu_protocol import (
    ImuAssembler,
    LEGACY_IDS,
    decode_mi1,
    quaternion_to_euler,
)
from exo_hardware.imu.exo_imu_transport import unpack_frame, CanReceiver
from exo_hardware.imu.mti670_can import (
    decode_pitch_angle,
    decode_euler_angles,
    parse_candump_line,
    CandumpReceiver,
)


def frames(
    node: int = 1, j1939: bool = False
) -> list[tuple[int, bool, bytes]]:
    bases = (
        (0x18FF3400, 0x18FF3700, 0x18FF4600)
        if j1939
        else (0x180, 0x280, 0x480)
    )
    payloads = (
        struct.pack("<hhh", 0, 0, 2048 if j1939 else 1000),
        struct.pack("<hhh", -100, 0, 100),
        struct.pack("<hhhh", 10000, 0, 0, 0),
    )
    return [
        (base + node, j1939, payload) for base, payload in zip(bases, payloads)
    ]


class ImuTests(unittest.TestCase):
    def test_mi1_protocol_scales_and_no_field_reuse(self) -> None:
        for extended in (False, True):
            assembler = ImuAssembler()
            data = frames(j1939=extended)
            self.assertIsNone(assembler.feed(*data[0], 1))
            self.assertIsNone(assembler.feed(*data[1], 1.01))
            sample = assembler.feed(*data[2], 1.02)
            self.assertAlmostEqual(sample.acceleration[2], 9.80665, places=4)
            self.assertAlmostEqual(
                sample.angular_velocity[0],
                math.radians(-100 * (0.061035 if extended else 0.1)),
            )
            self.assertEqual(sample.quaternion, (1, 0, 0, 0))
            self.assertIsNone(assembler.feed(*data[2], 1.03))

    def test_isolation_staleness_and_recovery(self) -> None:
        left, right = ImuAssembler(), ImuAssembler(node_id=2)
        for frame in frames():
            left.feed(*frame, 1)
            self.assertIsNone(right.feed(*frame, 1))
        for frame in frames(j1939=True):
            self.assertIsNone(left.feed(*frame, 1.1))
        self.assertEqual(left.last_error, "mixed_protocol_rejected")
        data = frames()
        left.feed(*data[0], 2)
        left.feed(*data[1], 2.01)
        self.assertIsNone(left.feed(*data[2], 2.3))
        self.assertEqual(left.last_error, "incoherent_fields")
        left.feed(*data[0], 2.31)
        self.assertIsNotNone(left.feed(*data[1], 2.32))
        left.feed(*data[0], 3)
        left.feed(*data[1], 3)
        self.assertIsNone(left.feed(0x481, False, bytes(8), 3))
        self.assertEqual(left.last_error, "invalid_sample_range")

    def test_legacy_timestamp_endian_and_scales(self) -> None:
        assembler = ImuAssembler("legacy_can")
        ids = LEGACY_IDS["left"]
        self.assertIsNone(assembler.feed(ids["gyro"], False, bytes(6), 1))
        assembler.feed(ids["timestamp"], False, struct.pack(">I", 12345), 1)
        assembler.feed(
            ids["quat"], False, struct.pack(">hhhh", 32767, 0, 0, 0), 1.01
        )
        assembler.feed(
            ids["gyro"], False, struct.pack(">hhh", -512, 0, 512), 1.02
        )
        sample = assembler.feed(
            ids["accel"], False, struct.pack(">hhh", 0, 0, 2511), 1.03
        )
        self.assertEqual(sample.angular_velocity, (-1, 0, 1))
        self.assertEqual(sample.acceleration[2], 2511 / 256)
        self.assertEqual(sample.sample_time_us, 12345)
        self.assertEqual(quaternion_to_euler(sample.quaternion), (0, 0, 0))
        self.assertIsNone(assembler.feed(ids["accel"], False, bytes(6), 1.04))
        assembler.feed(ids["timestamp"], False, struct.pack(">I", 2), 2)
        assembler.feed(
            ids["quat"], False, struct.pack(">hhhh", 32767, 0, 0, 0), 2.01
        )
        assembler.feed(ids["timestamp"], False, struct.pack(">I", 3), 2.02)
        assembler.feed(ids["gyro"], False, bytes(6), 2.03)
        self.assertIsNone(
            assembler.feed(
                ids["accel"], False, struct.pack(">hhh", 0, 0, 2511), 2.04
            )
        )

    def test_transport_filters_and_rejections(self) -> None:
        for raw, dlc in ((0x40000181, 6), (0x20000181, 6), (0x181, 9)):
            self.assertIsNone(
                unpack_frame(struct.pack("=IB3x8s", raw, dlc, bytes(8)))
            )
        self.assertIsNone(unpack_frame(b"bad"))
        self.assertEqual(
            unpack_frame(struct.pack("=IB3x8s", 0x181, 6, bytes(8))),
            (0x181, False, bytes(6)),
        )
        self.assertIsNone(
            decode_mi1("mi1_auto", 1, 0x028001FD, True, bytes(8))
        )
        with patch(
            "exo_hardware.imu.exo_imu_transport.socket.socket"
        ) as factory:
            receiver = CanReceiver("can0", [ImuAssembler()])
            factory.return_value.bind.assert_called_once_with(("can0",))
            self.assertEqual(
                len(factory.return_value.setsockopt.call_args.args[2]), 6 * 8
            )
            factory.return_value.recv.side_effect = BlockingIOError()
            self.assertEqual(receiver.read_available(), [])
            receiver.close()

    def test_mti670_vectors_and_malformed_input(self) -> None:
        for line in (
            b"(0.0) can0 022#00800F801000",
            b"can0 022 [6] 00 80 0F 80 10 00",
        ):
            frame = parse_candump_line(line)
            self.assertEqual(frame.can_id, 0x22)
            self.assertEqual(decode_euler_angles(frame.data), (1, 31, 32))
            self.assertEqual(decode_pitch_angle(frame.data), 31)
        self.assertEqual(decode_pitch_angle(bytes.fromhex("0000ff800000")), -1)
        for line in (
            b"can0 00000022#00800F801000",
            b"can0 022 [6] 00",
            b"\xff",
            b"can0 022#0",
        ):
            self.assertIsNone(parse_candump_line(line))
        with self.assertRaises(ValueError):
            decode_pitch_angle(bytes(3))
        with self.assertRaises(ValueError):
            decode_euler_angles(bytes(5))

    def test_candump_process_failure_is_clear(self) -> None:
        with patch(
            "exo_hardware.imu.mti670_can.subprocess.Popen",
            side_effect=FileNotFoundError,
        ):
            with self.assertRaisesRegex(RuntimeError, "can-utils"):
                CandumpReceiver("can0", 0x22).open()

    def test_candump_read_available_nonblocking_on_partial_line(self) -> None:
        import os
        from types import SimpleNamespace

        r_fd, w_fd = os.pipe()
        reader_file = os.fdopen(r_fd, "rb", buffering=0)
        try:
            receiver = CandumpReceiver("can0", 0x22, max_read_bytes=256, max_lines=4)
            receiver._process = SimpleNamespace(stdout=reader_file, poll=lambda: None)
            # Write partial line without newline -> MUST return [] immediately without blocking
            os.write(w_fd, b"(0.0) can0 022#0080")
            self.assertEqual(receiver.read_available(), [])
            # Complete the line -> returns the complete line cleanly
            os.write(w_fd, b"0F801000\n")
            self.assertEqual(receiver.read_available(), [b"(0.0) can0 022#00800F801000\n"])
        finally:
            reader_file.close()
            os.close(w_fd)
