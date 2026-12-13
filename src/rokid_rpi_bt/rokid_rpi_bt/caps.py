"""Rokid Caps v5 serialization.

The implementation mirrors the official C++ implementation in ``caps.cpp`` and
``leb128.h``. Header integers are big-endian; LEB128 integers and IEEE-754
floats are not.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import struct
from typing import Any, Iterable, Iterator

CAPS_VERSION = 5
HEADER_SIZE = 5
LEB128_MAX_INT32_BYTES = 5
LEB128_MAX_INT64_BYTES = 10


class CapsError(ValueError):
    """Base class for Caps errors."""


class CapsFormatError(CapsError):
    """The binary input does not contain a valid Caps v5 value."""


class CapsTruncatedError(CapsFormatError):
    """The binary input ended in the middle of a Caps value."""


class CapsTypeError(CapsError, TypeError):
    """A Caps value was accessed with the wrong type."""


class CapsType(str, Enum):
    INT32 = "i"
    UINT32 = "u"
    INT64 = "l"
    UINT64 = "k"
    FLOAT = "f"
    DOUBLE = "d"
    STRING = "S"
    BINARY = "B"
    OBJECT = "O"
    VOID = "V"

    @classmethod
    def from_byte(cls, value: int) -> "CapsType":
        try:
            return cls(chr(value))
        except ValueError as exc:
            raise CapsFormatError(
                f"unknown Caps member type 0x{value:02x}"
            ) from exc


@dataclass(slots=True, frozen=True)
class CapsValue:
    """A typed Caps member."""

    type: CapsType
    value: Any = None


def _uleb128_encode(value: int, bits: int) -> bytes:
    maximum = (1 << bits) - 1
    if not 0 <= value <= maximum:
        raise OverflowError(f"unsigned {bits}-bit integer out of range: {value}")
    out = bytearray()
    while True:
        current = value & 0x7F
        value >>= 7
        if value:
            out.append(current | 0x80)
        else:
            out.append(current)
            return bytes(out)


def _sleb128_encode(value: int, bits: int) -> bytes:
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    if not minimum <= value <= maximum:
        raise OverflowError(f"signed {bits}-bit integer out of range: {value}")
    out = bytearray()
    while True:
        current = value & 0x7F
        value >>= 7
        done = (value == 0 and current < 0x40) or (
            value == -1 and current >= 0x40
        )
        if done:
            out.append(current)
            return bytes(out)
        out.append(current | 0x80)


def _uleb128_decode(
    data: memoryview, offset: int, bits: int, limit: int = 0
) -> tuple[int, int]:
    max_bytes = LEB128_MAX_INT32_BYTES if bits == 32 else LEB128_MAX_INT64_BYTES
    result = 0
    consumed = 0
    maximum = (1 << bits) - 1
    while True:
        if consumed >= max_bytes:
            raise CapsFormatError("corrupted ULEB128 integer")
        if offset + consumed >= limit:
            raise CapsTruncatedError("not enough bytes for ULEB128 integer")
        current = data[offset + consumed]
        result = (
            result | ((current & 0x7F) << (consumed * 7))
        ) & maximum
        consumed += 1
        if current <= 0x7F:
            break
    return result, consumed


def _sleb128_decode(
    data: memoryview, offset: int, bits: int, limit: int = 0
) -> tuple[int, int]:
    max_bytes = LEB128_MAX_INT32_BYTES if bits == 32 else LEB128_MAX_INT64_BYTES
    result = 0
    consumed = 0
    mask = (1 << bits) - 1
    while True:
        if consumed >= max_bytes:
            raise CapsFormatError("corrupted SLEB128 integer")
        if offset + consumed >= limit:
            raise CapsTruncatedError("not enough bytes for SLEB128 integer")
        current = data[offset + consumed]
        result = (
            result | ((current & 0x7F) << (consumed * 7))
        ) & mask
        consumed += 1
        if current <= 0x7F:
            break
    bit_count = consumed * 7
    if bit_count < bits and (result & (1 << (bit_count - 1))):
        result |= -(1 << bit_count)
    elif bit_count >= bits and (result & (1 << (bits - 1))):
        result -= 1 << bits
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    if not minimum <= result <= maximum:
        raise CapsFormatError(f"SLEB128 value exceeds int{bits}")
    return result, consumed


class Caps:
    """An ordered collection of typed Caps values."""

    __slots__ = ("_members",)

    def __init__(self, members: Iterable[Any] | None = None) -> None:
        self._members: list[CapsValue] = []
        if members is not None:
            for member in members:
                self.append(member)

    def append(self, value: Any) -> Caps:
        """Append a value with C++ initializer-style type inference."""

        if isinstance(value, CapsValue):
            self._members.append(value)
        elif isinstance(value, Caps):
            self.write_caps(value)
        elif isinstance(value, str):
            self.write_string(value)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            self.write_bytes(bytes(value))
        elif isinstance(value, bool):
            self.write_bool(value)
        elif isinstance(value, int):
            # Python has no native width. The C++ initializer's ordinary int
            # overload is int32, so inference deliberately follows that rule.
            self.write_int32(value)
        elif isinstance(value, float):
            self.write_double(value)
        elif value is None:
            self.write_void()
        else:
            raise TypeError(f"cannot infer a Caps type for {type(value)!r}")
        return self

    def __len__(self) -> int:
        return len(self._members)

    def __iter__(self) -> Iterator[CapsValue]:
        return iter(self._members)

    def __repr__(self) -> str:
        return f"Caps({[member.value for member in self._members]!r})"

    def write_int32(self, value: int) -> Caps:
        self._members.append(CapsValue(CapsType.INT32, _check_int(value, 32)))
        return self

    def write_uint32(self, value: int) -> Caps:
        self._members.append(
            CapsValue(CapsType.UINT32, _check_uint(value, 32))
        )
        return self

    def write_int64(self, value: int) -> Caps:
        self._members.append(CapsValue(CapsType.INT64, _check_int(value, 64)))
        return self

    def write_uint64(self, value: int) -> Caps:
        self._members.append(
            CapsValue(CapsType.UINT64, _check_uint(value, 64))
        )
        return self

    def write_float(self, value: float) -> Caps:
        self._members.append(CapsValue(CapsType.FLOAT, float(value)))
        return self

    def write_double(self, value: float) -> Caps:
        self._members.append(CapsValue(CapsType.DOUBLE, float(value)))
        return self

    def write_bool(self, value: bool) -> Caps:
        self._members.append(CapsValue(CapsType.UINT32, 1 if value else 0))
        return self

    def write_string(self, value: str) -> Caps:
        if not isinstance(value, str):
            raise TypeError("Caps strings must be str")
        self._members.append(CapsValue(CapsType.STRING, value))
        return self

    def write_bytes(self, value: bytes) -> Caps:
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("Caps binary values must be bytes-like")
        self._members.append(CapsValue(CapsType.BINARY, bytes(value)))
        return self

    def write_caps(self, value: Caps) -> Caps:
        if not isinstance(value, Caps):
            raise TypeError("Caps object members must be Caps instances")
        self._members.append(CapsValue(CapsType.OBJECT, value))
        return self

    def write_void(self) -> Caps:
        self._members.append(CapsValue(CapsType.VOID, None))
        return self

    def member(self, index: int) -> CapsValue:
        try:
            return self._members[index]
        except IndexError as exc:
            raise IndexError(f"Caps index {index} out of range") from exc

    def at(self, index: int) -> Any:
        return self.member(index).value

    def type_at(self, index: int) -> CapsType:
        return self.member(index).type

    def is_type(self, index: int, expected: CapsType | str) -> bool:
        if isinstance(expected, str):
            expected = CapsType(expected)
        return self.member(index).type is expected

    def _typed(self, index: int, *expected: CapsType) -> Any:
        member = self.member(index)
        if member.type not in expected:
            names = ", ".join(item.value for item in expected)
            raise CapsTypeError(
                f"Caps index {index} is {member.type.value!r}, expected {names}"
            )
        return member.value

    def get_int32(self, index: int) -> int:
        return self._typed(index, CapsType.INT32)

    def get_uint32(self, index: int) -> int:
        return self._typed(index, CapsType.UINT32)

    def get_int64(self, index: int) -> int:
        return self._typed(index, CapsType.INT64)

    def get_uint64(self, index: int) -> int:
        return self._typed(index, CapsType.UINT64)

    def get_float(self, index: int) -> float:
        return self._typed(index, CapsType.FLOAT)

    def get_double(self, index: int) -> float:
        return self._typed(index, CapsType.DOUBLE)

    def get_bool(self, index: int) -> bool:
        return bool(self._typed(index, CapsType.UINT32))

    def get_string(self, index: int) -> str:
        return self._typed(index, CapsType.STRING)

    def get_bytes(self, index: int) -> bytes:
        return self._typed(index, CapsType.BINARY)

    def get_caps(self, index: int) -> Caps:
        return self._typed(index, CapsType.OBJECT)

    def to_python(self) -> list[Any]:
        result: list[Any] = []
        for member in self._members:
            if member.type is CapsType.OBJECT:
                result.append(member.value.to_python())
            else:
                result.append(member.value)
        return result

    def to_bytes(self) -> bytes:
        descriptor = _uleb128_encode(len(self._members), 32)
        descriptor += bytes(member.type.value.encode("ascii")[0] for member in self._members)
        payload = bytearray()
        for member in self._members:
            value = member.value
            if member.type is CapsType.INT32:
                payload += _sleb128_encode(value, 32)
            elif member.type is CapsType.UINT32:
                payload += _uleb128_encode(value, 32)
            elif member.type is CapsType.INT64:
                payload += _sleb128_encode(value, 64)
            elif member.type is CapsType.UINT64:
                payload += _uleb128_encode(value, 64)
            elif member.type is CapsType.FLOAT:
                payload += struct.pack("<f", value)
            elif member.type is CapsType.DOUBLE:
                payload += struct.pack("<d", value)
            elif member.type in (CapsType.STRING, CapsType.BINARY):
                encoded = value.encode("utf-8") if isinstance(value, str) else value
                payload += _uleb128_encode(len(encoded), 32)
                payload += encoded
            elif member.type is CapsType.OBJECT:
                payload += value.to_bytes()
            elif member.type is CapsType.VOID:
                pass
            else:  # pragma: no cover - CapsType is exhaustive
                raise CapsFormatError(f"unsupported Caps member {member.type}")
        total_size = HEADER_SIZE + len(descriptor) + len(payload)
        if total_size > 0xFFFFFFFF:
            raise OverflowError("Caps serialization exceeds uint32 length")
        return struct.pack(">I", total_size) + bytes([CAPS_VERSION]) + descriptor + payload

    serialize = to_bytes

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "Caps":
        raw = bytes(data)
        caps, consumed = parse_stream(raw)
        if caps is None:
            raise CapsTruncatedError("incomplete Caps frame")
        if consumed != len(raw):
            raise CapsFormatError(
                f"expected exactly one Caps frame, found {len(raw) - consumed} trailing bytes"
            )
        return caps

    @classmethod
    def parse(cls, data: bytes | bytearray | memoryview) -> "Caps":
        return cls.from_bytes(data)

    def __getitem__(self, index: int) -> Any:
        return self.at(index)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Caps):
            return NotImplemented
        return self.to_bytes() == other.to_bytes()


def _check_int(value: Any, bits: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected int{bits}")
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    if not minimum <= value <= maximum:
        raise OverflowError(f"signed {bits}-bit integer out of range: {value}")
    return value


def _check_uint(value: Any, bits: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected uint{bits}")
    if not 0 <= value <= (1 << bits) - 1:
        raise OverflowError(f"unsigned {bits}-bit integer out of range: {value}")
    return value


def _parse_frame(data: memoryview) -> Caps:
    total_size, consumed = _parse_header(data)
    if consumed < total_size:
        raise CapsTruncatedError(
            f"Caps frame says {total_size} bytes, received {consumed}"
        )
    if total_size < HEADER_SIZE + 1:
        raise CapsFormatError("Caps frame has no member-count descriptor")
    member_count, count_size = _uleb128_decode(
        data, HEADER_SIZE, 32, total_size
    )
    descriptor_start = HEADER_SIZE + count_size
    payload_start = descriptor_start + member_count
    if payload_start > total_size:
        raise CapsFormatError("Caps descriptor table exceeds frame size")
    descriptor = data[descriptor_start:payload_start]
    caps = Caps()
    offset = payload_start
    for type_byte in descriptor:
        member_type = CapsType.from_byte(type_byte)
        if member_type is CapsType.INT32:
            value, size = _sleb128_decode(data, offset, 32, total_size)
            offset += size
            caps.write_int32(value)
        elif member_type is CapsType.UINT32:
            value, size = _uleb128_decode(data, offset, 32, total_size)
            offset += size
            caps.write_uint32(value)
        elif member_type is CapsType.INT64:
            value, size = _sleb128_decode(data, offset, 64, total_size)
            offset += size
            caps.write_int64(value)
        elif member_type is CapsType.UINT64:
            value, size = _uleb128_decode(data, offset, 64, total_size)
            offset += size
            caps.write_uint64(value)
        elif member_type is CapsType.FLOAT:
            if offset + 4 > total_size:
                raise CapsTruncatedError("not enough bytes for float32")
            value = struct.unpack_from("<f", data, offset)[0]
            offset += 4
            caps.write_float(value)
        elif member_type is CapsType.DOUBLE:
            if offset + 8 > total_size:
                raise CapsTruncatedError("not enough bytes for float64")
            value = struct.unpack_from("<d", data, offset)[0]
            offset += 8
            caps.write_double(value)
        elif member_type in (CapsType.STRING, CapsType.BINARY):
            length, size = _uleb128_decode(data, offset, 32, total_size)
            offset += size
            if offset + length > total_size:
                raise CapsTruncatedError("Caps length exceeds frame")
            raw = bytes(data[offset : offset + length])
            offset += length
            if member_type is CapsType.STRING:
                try:
                    caps.write_string(raw.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    raise CapsFormatError("invalid UTF-8 Caps string") from exc
            else:
                caps.write_bytes(raw)
        elif member_type is CapsType.OBJECT:
            if offset + 4 > total_size:
                raise CapsTruncatedError("not enough bytes for nested Caps header")
            nested_size = struct.unpack_from(">I", data, offset)[0]
            if nested_size < HEADER_SIZE:
                raise CapsFormatError("nested Caps length is smaller than header")
            if offset + nested_size > total_size:
                raise CapsTruncatedError("nested Caps exceeds parent frame")
            nested = _parse_frame(data[offset : offset + nested_size])
            caps.write_caps(nested)
            offset += nested_size
        else:
            caps.write_void()
    return caps


def _parse_header(data: memoryview) -> tuple[int, int]:
    if len(data) < HEADER_SIZE:
        raise CapsTruncatedError("Caps header requires five bytes")
    total_size = struct.unpack_from(">I", data, 0)[0]
    version = data[4]
    if version != CAPS_VERSION:
        raise CapsFormatError(
            f"incorrect Caps version: expected {CAPS_VERSION}, got {version}"
        )
    if total_size < HEADER_SIZE:
        raise CapsFormatError(f"invalid Caps total size {total_size}")
    return total_size, len(data)


def parse_stream(data: bytes | bytearray | memoryview) -> tuple[Caps | None, int]:
    """Parse one Caps frame from the start of ``data``.

    Returns ``(None, 0)`` when fewer than five bytes or an incomplete frame are
    available. Invalid versions and impossible lengths raise
    :class:`CapsFormatError`, matching the observable behavior of
    ``Caps::parse2`` as used by the CXR stream reader.
    """

    view = memoryview(data)
    if len(view) < HEADER_SIZE:
        return None, 0
    total_size, available = _parse_header(view)
    if total_size > available:
        return None, 0
    caps = _parse_frame(view[:total_size])
    return caps, total_size


def get_binary_size(data: bytes | bytearray | memoryview) -> int:
    """Return the big-endian Caps frame length from the first four bytes."""

    if len(data) < 4:
        raise CapsTruncatedError("at least four bytes are required")
    return struct.unpack_from(">I", data, 0)[0]


__all__ = [
    "CAPS_VERSION",
    "HEADER_SIZE",
    "Caps",
    "CapsDecodeError",
    "CapsError",
    "CapsFormatError",
    "CapsTruncatedError",
    "CapsType",
    "CapsTypeError",
    "CapsValue",
    "get_binary_size",
    "parse_stream",
]

# A descriptive compatibility alias used by callers coming from the Android API.
CapsDecodeError = CapsFormatError
