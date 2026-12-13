from __future__ import annotations

import struct
import unittest

from rokid_rpi_bt.caps import (
    Caps,
    CapsFormatError,
    CapsTruncatedError,
    CapsType,
    CapsTypeError,
    parse_stream,
)


class CapsTests(unittest.TestCase):
    def test_every_type_round_trip(self) -> None:
        nested = Caps().write_int32(-7).write_string("nested")
        original = (
            Caps()
            .write_int32(-2_147_483_648)
            .write_uint32(4_294_967_295)
            .write_int64(-9_223_372_036_854_775_808)
            .write_uint64(18_446_744_073_709_551_615)
            .write_float(1.5)
            .write_double(-2.25)
            .write_bool(True)
            .write_string("Hello, 眼镜")
            .write_bytes(b"\x00\xff\x10")
            .write_void()
            .write_caps(nested)
        )
        decoded = Caps.from_bytes(original.to_bytes())
        self.assertEqual(decoded.to_bytes(), original.to_bytes())
        self.assertEqual(
            [member.type for member in decoded],
            [
                CapsType.INT32,
                CapsType.UINT32,
                CapsType.INT64,
                CapsType.UINT64,
                CapsType.FLOAT,
                CapsType.DOUBLE,
                CapsType.UINT32,
                CapsType.STRING,
                CapsType.BINARY,
                CapsType.VOID,
                CapsType.OBJECT,
            ],
        )
        self.assertEqual(decoded.get_int32(0), -2_147_483_648)
        self.assertEqual(decoded.get_uint32(1), 4_294_967_295)
        self.assertEqual(decoded.get_int64(2), -9_223_372_036_854_775_808)
        self.assertEqual(decoded.get_uint64(3), 18_446_744_073_709_551_615)
        self.assertEqual(decoded.get_float(4), 1.5)
        self.assertEqual(decoded.get_double(5), -2.25)
        self.assertTrue(decoded.get_bool(6))
        self.assertEqual(decoded.get_string(7), "Hello, 眼镜")
        self.assertEqual(decoded.get_bytes(8), b"\x00\xff\x10")
        self.assertIsNone(decoded.at(9))
        self.assertEqual(decoded.get_caps(10).get_int32(0), -7)

    def test_golden_header_and_leb128_vectors(self) -> None:
        vectors = {
            "empty": (Caps(), "000000060500"),
            "int32 -1": (
                Caps().write_int32(-1),
                "000000080501697f",
            ),
            "int32 64": (
                Caps().write_int32(64),
                "00000009050169c000",
            ),
            "uint32 624485": (
                Caps().write_uint32(624485),
                "0000000a050175e58e26",
            ),
            "uint64 max": (
                Caps().write_uint64(18_446_744_073_709_551_615),
                "0000001105016bffffffffffffffffff01",
            ),
            "float32 1.5": (
                Caps().write_float(1.5),
                "0000000b0501660000c03f",
            ),
            "float64 -2.25": (
                Caps().write_double(-2.25),
                "0000000f05016400000000000002c0",
            ),
            "bool true": (
                Caps().write_bool(True),
                "0000000805017501",
            ),
            "void": (
                Caps().write_void(),
                "00000007050156",
            ),
            "string hello": (
                Caps().write_string("hello"),
                "0000000d0501530568656c6c6f",
            ),
            "utf8 string": (
                Caps().write_string("A中"),
                "0000000c0501530441e4b8ad",
            ),
            "binary": (
                Caps().write_bytes(b"\x00\xff"),
                "0000000a0501420200ff",
            ),
        }
        for label, (caps, expected_hex) in vectors.items():
            with self.subTest(label=label):
                self.assertEqual(caps.to_bytes().hex(), expected_hex)
                self.assertEqual(Caps.from_bytes(bytes.fromhex(expected_hex)), caps)

    def test_nested_caps_golden_vector(self) -> None:
        nested = Caps().write_int32(7)
        self.assertEqual(nested.to_bytes().hex(), "0000000805016907")
        outer = Caps().write_caps(nested)
        self.assertEqual(
            outer.to_bytes().hex(),
            "0000000f05014f0000000805016907",
        )

    def test_multiple_member_descriptor_order(self) -> None:
        caps = Caps().write_int32(1).write_string("A")
        self.assertEqual(caps.to_bytes().hex(), "0000000b05026953010141")
        value, consumed = parse_stream(caps.to_bytes())
        self.assertEqual(consumed, 11)
        self.assertEqual(value.to_bytes(), caps.to_bytes())

    def test_all_integer_edges(self) -> None:
        cases = [
            ("int32", CapsType.INT32, -(1 << 31), (1 << 31) - 1),
            ("uint32", CapsType.UINT32, 0, (1 << 32) - 1),
            ("int64", CapsType.INT64, -(1 << 63), (1 << 63) - 1),
            ("uint64", CapsType.UINT64, 0, (1 << 64) - 1),
        ]
        for label, kind, minimum, maximum in cases:
            for value in (minimum, -1, 0, 1, maximum):
                if kind in (CapsType.UINT32, CapsType.UINT64) and value < 0:
                    continue
                with self.subTest(kind=label, value=value):
                    caps = Caps()
                    getattr(caps, f"write_{label}")(value)
                    decoded = Caps.from_bytes(caps.to_bytes())
                    self.assertEqual(decoded.type_at(0), kind)
                    self.assertEqual(decoded.at(0), value)

    def test_stream_partial_and_multiple_frames(self) -> None:
        first = Caps().write_string("first").to_bytes()
        second = Caps().write_uint32(42).to_bytes()
        self.assertEqual(parse_stream(first[:4]), (None, 0))
        self.assertEqual(parse_stream(first[:5]), (None, 0))
        self.assertEqual(parse_stream(first[:-1]), (None, 0))
        value, consumed = parse_stream(first + second)
        self.assertEqual(value.get_string(0), "first")
        self.assertEqual(consumed, len(first))
        value2, consumed2 = parse_stream((first + second)[consumed:])
        self.assertEqual(value2.get_uint32(0), 42)
        self.assertEqual(consumed2, len(second))

    def test_multibyte_descriptor_count_and_string_length(self) -> None:
        caps = Caps()
        for _ in range(130):
            caps.write_void()
        raw = caps.to_bytes()
        self.assertEqual(raw[5:7], b"\x82\x01")  # ULEB128(130)
        self.assertEqual(len(Caps.from_bytes(raw)), 130)

        text = "x" * 300
        encoded = Caps().write_string(text).to_bytes()
        self.assertEqual(encoded[7:9], b"\xac\x02")  # ULEB128(300)
        self.assertEqual(Caps.from_bytes(encoded).get_string(0), text)

    def test_invalid_version_and_length(self) -> None:
        bad_version = bytearray(Caps().to_bytes())
        bad_version[4] = 4
        with self.assertRaises(CapsFormatError):
            parse_stream(bad_version)
        with self.assertRaises(CapsFormatError):
            parse_stream(struct.pack(">I", 4) + b"\x05")

    def test_malformed_payload_and_large_declared_frame(self) -> None:
        malformed = bytes.fromhex("0000000805016980")
        with self.assertRaises(CapsTruncatedError):
            Caps.from_bytes(malformed)
        incomplete = struct.pack(">I", 1000) + b"\x05\x00"
        self.assertEqual(parse_stream(incomplete), (None, 0))

    def test_typed_access_and_ranges(self) -> None:
        caps = Caps().write_uint32(3)
        with self.assertRaises(CapsTypeError):
            caps.get_string(0)
        with self.assertRaises(IndexError):
            caps.at(1)
        with self.assertRaises(OverflowError):
            Caps().write_uint32(-1)
        with self.assertRaises(OverflowError):
            Caps().write_int32(1 << 31)
        with self.assertRaises(OverflowError):
            Caps().write_int64(1 << 63)

    def test_to_python_and_inference(self) -> None:
        caps = Caps([True, 5, 1.25, "文", b"\x01", Caps().write_void()])
        self.assertEqual(
            caps.to_python(),
            [1, 5, 1.25, "文", b"\x01", [None]],
        )
        self.assertEqual(
            [member.type for member in caps],
            [
                CapsType.UINT32,
                CapsType.INT32,
                CapsType.DOUBLE,
                CapsType.STRING,
                CapsType.BINARY,
                CapsType.OBJECT,
            ],
        )


if __name__ == "__main__":
    unittest.main()

