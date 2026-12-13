"""Rokid Glasses Bluetooth SDK for Raspberry Pi."""

from .ble_bootstrap import (
    BLE_SERVICE_UUID,
    BOOTSTRAP_CHARACTERISTIC_UUID,
    DeviceCache,
    DeviceInfo,
    bootstrap_device,
    parse_bootstrap_caps,
    scan_devices,
)
from .caps import (
    Caps,
    CapsDecodeError,
    CapsFormatError,
    CapsTruncatedError,
    CapsType,
    CapsTypeError,
    CapsValue,
)
from .client import RokidGlassesClient
from .protocol import (
    CXR_PROTO_MAJOR_VERSION,
    CXR_PROTO_MINOR_VERSION,
    AudioRecordParam,
    AuthenticationError,
    AuthResult,
    ClientInfo,
    CXRProtocol,
    ProtocolError,
    ProtocolStateError,
    RequestTimeoutError,
)
from .transport import (
    BluezDbusRfcommTransport,
    MockLoopbackTransport,
    SocketRfcommTransport,
    Transport,
    TransportError,
)

__all__ = [
    "BLE_SERVICE_UUID",
    "BOOTSTRAP_CHARACTERISTIC_UUID",
    "AudioRecordParam",
    "AuthenticationError",
    "AuthResult",
    "BluezDbusRfcommTransport",
    "CXRProtocol",
    "CXR_PROTO_MAJOR_VERSION",
    "CXR_PROTO_MINOR_VERSION",
    "Caps",
    "CapsDecodeError",
    "CapsFormatError",
    "CapsTruncatedError",
    "CapsType",
    "CapsTypeError",
    "CapsValue",
    "ClientInfo",
    "DeviceCache",
    "DeviceInfo",
    "MockLoopbackTransport",
    "ProtocolError",
    "ProtocolStateError",
    "RequestTimeoutError",
    "RokidGlassesClient",
    "SocketRfcommTransport",
    "Transport",
    "TransportError",
    "bootstrap_device",
    "parse_bootstrap_caps",
    "scan_devices",
]

__version__ = "0.1.0"

