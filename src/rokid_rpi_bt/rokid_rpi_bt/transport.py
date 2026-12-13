"""Classic Bluetooth RFCOMM transports used by the CXR protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
import importlib
import inspect
import logging
import os
import re
import shutil
import socket
import subprocess
from types import SimpleNamespace
from typing import Any
import uuid

LOGGER = logging.getLogger(__name__)


class TransportError(ConnectionError):
    """A transport could not connect or lost its connection."""


class Transport(ABC):
    """Asynchronous byte-stream transport used by :class:`CXRProtocol`."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the transport can currently carry bytes."""

    @abstractmethod
    async def connect(self) -> None:
        """Connect the transport."""

    @abstractmethod
    async def send(self, data: bytes) -> None:
        """Send all bytes in ``data``."""

    @abstractmethod
    async def recv(self, max_bytes: int) -> bytes:
        """Receive at most ``max_bytes`` bytes; return ``b''`` on EOF."""

    @abstractmethod
    async def close(self) -> None:
        """Close the transport and release resources."""


class MockLoopbackTransport(Transport):
    """A bidirectional in-memory transport for tests and protocol simulations."""

    def __init__(self) -> None:
        self._incoming: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._peer: MockLoopbackTransport | None = None
        self._connected = False
        self._closed = False
        self.sent_chunks: list[bytes] = []
        self.received_chunks: list[bytes] = []
        self._recv_buffer = bytearray()

    @classmethod
    def pair(cls) -> tuple["MockLoopbackTransport", "MockLoopbackTransport"]:
        left = cls()
        right = cls()
        left._peer = right
        right._peer = left
        return left, right

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    async def connect(self) -> None:
        if self._peer is None:
            raise TransportError("loopback transport has no peer")
        if self._peer._closed:
            raise TransportError("loopback peer is closed")
        self._connected = True

    async def send(self, data: bytes) -> None:
        if not self.is_connected or self._peer is None:
            raise TransportError("loopback transport is not connected")
        payload = bytes(data)
        self.sent_chunks.append(payload)
        await self._peer._incoming.put(payload)

    async def recv(self, max_bytes: int) -> bytes:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if self._recv_buffer:
            item = bytes(self._recv_buffer[:max_bytes])
            del self._recv_buffer[:max_bytes]
            self.received_chunks.append(item)
            return item
        if not self.is_connected and self._incoming.empty():
            return b""
        item = await self._incoming.get()
        if item is None:
            return b""
        if len(item) > max_bytes:
            # Preserve ordering across queue entries and later sends.
            self._recv_buffer.extend(item[max_bytes:])
            item = item[:max_bytes]
        self.received_chunks.append(item)
        return item

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._connected = False
        await self._incoming.put(None)


class SocketRfcommTransport(Transport):
    """Direct AF_BLUETOOTH/AF_RFCOMM transport.

    This fallback uses either an explicit RFCOMM channel or ``sdptool`` to
    resolve the channel for the supplied service UUID.
    """

    def __init__(
        self,
        mac: str,
        socket_uuid: str,
        channel: int | None = None,
        *,
        sdptool_timeout: float = 12.0,
    ) -> None:
        self.mac = normalize_mac(mac)
        self.socket_uuid = socket_uuid
        self.channel = channel
        self.sdptool_timeout = sdptool_timeout
        self._socket: socket.socket | None = None
        self._read_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        return self._socket is not None

    async def resolve_channel(self) -> int:
        if self.channel is not None:
            if not 1 <= self.channel <= 30:
                raise ValueError("RFCOMM channel must be between 1 and 30")
            return self.channel
        executable = shutil.which("sdptool")
        if executable is None:
            raise TransportError(
                "RFCOMM channel was not supplied and sdptool is unavailable"
            )
        command = [
            executable,
            "search",
            "--bdaddr",
            self.mac,
            self.socket_uuid,
        ]
        try:
            completed = await asyncio.to_thread(
                subprocess.run,
                command,
                capture_output=True,
                text=True,
                timeout=self.sdptool_timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TransportError(f"sdptool failed: {exc}") from exc
        match = re.search(r"(?im)^\s*Channel:\s*(\d+)\s*$", completed.stdout)
        if match is None:
            details = (completed.stderr or completed.stdout).strip()
            raise TransportError(
                f"sdptool did not report an RFCOMM channel: {details}"
            )
        self.channel = int(match.group(1))
        return self.channel

    async def connect(self) -> None:
        if self._socket is not None:
            return
        channel = await self.resolve_channel()
        self._socket = await asyncio.to_thread(
            self._connect_blocking, channel
        )

    def _connect_blocking(self, channel: int) -> socket.socket:
        af_bluetooth = getattr(socket, "AF_BLUETOOTH", None)
        btproto_rfcomm = getattr(socket, "BTPROTO_RFCOMM", None)
        if af_bluetooth is None or btproto_rfcomm is None:
            raise TransportError(
                "this Python build does not expose Linux Bluetooth sockets"
            )
        sock = socket.socket(af_bluetooth, socket.SOCK_STREAM, btproto_rfcomm)
        try:
            sock.settimeout(15.0)
            sock.connect((self.mac, channel))
            sock.settimeout(None)
            return sock
        except Exception:
            sock.close()
            raise

    async def send(self, data: bytes) -> None:
        sock = self._socket
        if sock is None:
            raise TransportError("RFCOMM transport is not connected")
        async with self._write_lock:
            try:
                await asyncio.to_thread(sock.sendall, bytes(data))
            except OSError as exc:
                raise TransportError(f"RFCOMM send failed: {exc}") from exc

    async def recv(self, max_bytes: int) -> bytes:
        sock = self._socket
        if sock is None:
            return b""
        async with self._read_lock:
            try:
                return await asyncio.to_thread(sock.recv, max_bytes)
            except OSError as exc:
                raise TransportError(f"RFCOMM receive failed: {exc}") from exc

    async def close(self) -> None:
        sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            await asyncio.to_thread(sock.close)


class BluezDbusRfcommTransport(Transport):
    """BlueZ Profile1 RFCOMM transport.

    BlueZ owns profile registration and passes the connected RFCOMM file
    descriptor to ``Profile1.NewConnection``. This path works with stock Ubuntu
    24.04 BlueZ without compatibility mode or SDP tooling.
    """

    def __init__(
        self,
        device_address: str,
        socket_uuid: str,
        *,
        connect_timeout: float = 20.0,
    ) -> None:
        self.device_address = normalize_mac(device_address)
        self.socket_uuid = socket_uuid
        self.connect_timeout = connect_timeout
        self.profile_path = (
            f"/org/rokid/rpi/bt/profile/{os.getpid()}/{uuid.uuid4().hex[:8]}"
        )
        self._bus: Any = None
        self._profile_object: Any = None
        self._profile_manager: Any = None
        self._device_path: str | None = None
        self._socket: socket.socket | None = None
        self._profile_registered = False
        self._read_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        return self._socket is not None

    @staticmethod
    def _load_dbus() -> Any:
        for module_name in ("dbus_fast", "dbus_next"):
            try:
                root = importlib.import_module(module_name)
                aio = importlib.import_module(f"{module_name}.aio")
                service = importlib.import_module(f"{module_name}.service")
                return SimpleNamespace(
                    BusType=root.BusType,
                    Variant=root.Variant,
                    aio=aio,
                    service=service,
                )
            except ImportError:
                continue
        raise TransportError(
            "BlueZ D-Bus transport requires dbus-fast or dbus-next"
        )

    async def connect(self) -> None:
        if self._socket is not None:
            return
        dbus = self._load_dbus()
        self._bus = dbus.aio.MessageBus(
            bus_type=dbus.BusType.SYSTEM,
            negotiate_unix_fd=True,
        )
        await self._bus.connect()
        connected_future: asyncio.Future[socket.socket] = (
            asyncio.get_running_loop().create_future()
        )

        transport_self = self

        class Profile(dbus.service.ServiceInterface):
            def __init__(self) -> None:
                super().__init__("org.bluez.Profile1")

            def NewConnection(self, device, fd, properties):
                del properties
                file_descriptor: int | None = None
                try:
                    file_descriptor = _coerce_unix_fd(fd)
                    af_bluetooth = getattr(socket, "AF_BLUETOOTH", None)
                    btproto_rfcomm = getattr(socket, "BTPROTO_RFCOMM", None)
                    if af_bluetooth is None or btproto_rfcomm is None:
                        raise TransportError(
                            "Python Bluetooth socket constants are unavailable"
                        )
                    sock = socket.fromfd(
                        file_descriptor,
                        af_bluetooth,
                        socket.SOCK_STREAM,
                        btproto_rfcomm,
                    )
                    sock.settimeout(None)
                    if not connected_future.done():
                        connected_future.set_result(sock)
                    LOGGER.info(
                        "BlueZ NewConnection from %s, fd=%s",
                        device,
                        file_descriptor,
                    )
                except Exception as exc:
                    if not connected_future.done():
                        connected_future.set_exception(exc)
                finally:
                    if file_descriptor is not None:
                        try:
                            os.close(file_descriptor)
                        except OSError:
                            LOGGER.debug(
                                "unable to close BlueZ D-Bus fd %s",
                                file_descriptor,
                                exc_info=True,
                            )

            NewConnection.__annotations__ = {
                "device": "o",
                "fd": "h",
                "properties": "a{sv}",
            }
            NewConnection = dbus.service.method()(NewConnection)

            def Release(self):
                LOGGER.debug("BlueZ released temporary profile")

            Release.__annotations__ = {}
            Release = dbus.service.method()(Release)

            def RequestDisconnection(self, device):
                LOGGER.info("BlueZ requested profile disconnection for %s", device)
                sock, transport_self._socket = transport_self._socket, None
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

            RequestDisconnection.__annotations__ = {"device": "o"}
            RequestDisconnection = dbus.service.method()(RequestDisconnection)

        self._profile_object = Profile()
        self._bus.export(self.profile_path, self._profile_object)

        bluez_introspection = await self._bus.introspect(
            "org.bluez", "/org/bluez"
        )
        bluez_object = self._bus.get_proxy_object(
            "org.bluez", "/org/bluez", bluez_introspection
        )
        self._profile_manager = bluez_object.get_interface(
            "org.bluez.ProfileManager1"
        )
        await self._profile_manager.call_register_profile(
            self.profile_path,
            self.socket_uuid,
            {
                "Role": dbus.Variant("s", "client"),
                "AutoConnect": dbus.Variant("b", False),
            },
        )
        self._profile_registered = True
        self._device_path = await self._find_device_path()
        await self._connect_device_profile(self._device_path)
        try:
            self._socket = await asyncio.wait_for(
                connected_future, timeout=self.connect_timeout
            )
        except Exception:
            await self.close()
            raise

    async def _find_device_path(self) -> str:
        introspection = await self._bus.introspect("org.bluez", "/")
        root = self._bus.get_proxy_object("org.bluez", "/", introspection)
        manager = root.get_interface("org.freedesktop.DBus.ObjectManager")
        objects = await manager.call_get_managed_objects()
        wanted = self.device_address.upper()
        fallback: str | None = None
        for path, interfaces in objects.items():
            device = interfaces.get("org.bluez.Device1")
            if not device:
                continue
            address = _variant_value(device.get("Address"))
            if address and str(address).upper() == wanted:
                return path
            alias_values = (
                device.get("Name"),
                device.get("Alias"),
            )
            aliases = {
                str(_variant_value(item))
                for item in alias_values
                if item is not None
            }
            if wanted in {item.upper() for item in aliases if item}:
                fallback = fallback or path
        if fallback:
            return fallback
        raise TransportError(
            f"BlueZ has no Device1 object for {self.device_address}; pair it first"
        )

    async def _connect_device_profile(self, device_path: str) -> None:
        introspection = await self._bus.introspect("org.bluez", device_path)
        device_object = self._bus.get_proxy_object(
            "org.bluez", device_path, introspection
        )
        device = device_object.get_interface("org.bluez.Device1")
        await device.call_connect_profile(self.socket_uuid)

    async def send(self, data: bytes) -> None:
        sock = self._socket
        if sock is None:
            raise TransportError("BlueZ RFCOMM transport is not connected")
        async with self._write_lock:
            try:
                await asyncio.to_thread(sock.sendall, bytes(data))
            except OSError as exc:
                raise TransportError(f"RFCOMM send failed: {exc}") from exc

    async def recv(self, max_bytes: int) -> bytes:
        sock = self._socket
        if sock is None:
            return b""
        async with self._read_lock:
            try:
                return await asyncio.to_thread(sock.recv, max_bytes)
            except OSError as exc:
                raise TransportError(f"RFCOMM receive failed: {exc}") from exc

    async def close(self) -> None:
        sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            await asyncio.to_thread(sock.close)
        if self._profile_registered and self._profile_manager is not None:
            try:
                await self._profile_manager.call_unregister_profile(
                    self.profile_path
                )
            except Exception:
                LOGGER.debug("unable to unregister BlueZ profile", exc_info=True)
            self._profile_registered = False
        if self._bus is not None:
            try:
                unexport_result = self._bus.unexport(self.profile_path)
                if inspect.isawaitable(unexport_result):
                    await unexport_result
            except Exception:
                pass
            self._bus.disconnect()
            self._bus = None
        self._profile_object = None
        self._profile_manager = None


def normalize_mac(mac: str) -> str:
    value = mac.strip().replace("-", ":").upper()
    if not re.fullmatch(r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}", value):
        raise ValueError(f"invalid Bluetooth MAC address: {mac!r}")
    return value


def _coerce_unix_fd(value: Any) -> int:
    if isinstance(value, int):
        return value
    for method_name in ("take", "steal"):
        method = getattr(value, method_name, None)
        if callable(method):
            return int(method())
    if hasattr(value, "file_descriptor"):
        return int(value.file_descriptor)
    if hasattr(value, "fd"):
        return int(value.fd)
    if hasattr(value, "_fd"):
        return int(value._fd)
    if hasattr(value, "fileno") and callable(value.fileno):
        return int(value.fileno())
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _coerce_unix_fd(value[0])
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise TransportError(f"invalid D-Bus Unix FD: {value!r}") from exc


def _variant_value(value: Any) -> Any:
    return getattr(value, "value", value)


__all__ = [
    "BluezDbusRfcommTransport",
    "MockLoopbackTransport",
    "SocketRfcommTransport",
    "Transport",
    "TransportError",
    "normalize_mac",
]
