from __future__ import annotations

import enum
import functools
import inspect
import os
import re
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from rokid_rpi_bt import transport as transport_module
from rokid_rpi_bt.transport import BluezDbusRfcommTransport


class _BusType(enum.Enum):
    SYSTEM = 1


class _Variant:
    def __init__(self, signature: str, value: object) -> None:
        self.signature = signature
        self.value = value


class _FakeServiceInterface:
    def __init__(self, name: str) -> None:
        self.name = name


def _fake_dbus_modules() -> tuple[dict[str, ModuleType], SimpleNamespace]:
    state = SimpleNamespace(
        message_bus_kwargs=[],
        method_calls=[],
        method_specs={},
        registered=None,
        unregistered=None,
    )

    def method(name: str | None = None, disabled: bool = False):
        state.method_calls.append((name, disabled))

        def decorator(fn):
            parameters = inspect.signature(fn).parameters.values()
            annotations = {}
            for index, parameter in enumerate(parameters):
                if index == 0:
                    continue
                annotation = parameter.annotation
                if (
                    not isinstance(annotation, str)
                    or not re.fullmatch(r"[ybnqiuxtdsoga\(\)v\{\}h]+", annotation)
                ):
                    raise ValueError(
                        f"invalid D-Bus parameter annotation {annotation!r}"
                    )
                annotations[parameter.name] = annotation
            return_annotation = inspect.signature(fn).return_annotation
            if return_annotation is not inspect.Signature.empty:
                if (
                    not isinstance(return_annotation, str)
                    or not re.fullmatch(
                        r"[ybnqiuxtdsoga\(\)v\{\}h]+", return_annotation
                    )
                ):
                    raise ValueError(
                        f"invalid D-Bus return annotation {return_annotation!r}"
                    )
                annotations["return"] = return_annotation
            else:
                annotations["return"] = ""
            state.method_specs[fn.__name__] = annotations

            @functools.wraps(fn)
            def wrapped(*args, **kwargs):
                return fn(*args, **kwargs)

            return wrapped

        return decorator

    service = ModuleType("dbus_fast.service")
    service.ServiceInterface = _FakeServiceInterface
    service.method = method

    class FakeMessageBus:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.exported = {}
            self.profile_path = None
            state.message_bus_kwargs.append(kwargs)

        async def connect(self) -> None:
            return None

        async def introspect(self, destination: str, path: str):
            del destination
            return path

        def get_proxy_object(
            self, destination: str, path: str, introspection
        ):
            del destination, introspection
            if path == "/org/bluez":
                return SimpleNamespace(
                    get_interface=lambda name: _FakeProfileManager(self, name)
                )
            if path == "/":
                return SimpleNamespace(
                    get_interface=lambda name: _FakeObjectManager(name)
                )
            return SimpleNamespace(
                get_interface=lambda name: _FakeDevice(self, path, name)
            )

        def export(self, path: str, interface) -> None:
            self.exported[path] = interface
            self.profile_path = path

        def unexport(self, path: str) -> None:
            self.exported.pop(path, None)

        def disconnect(self) -> None:
            return None

    aio = ModuleType("dbus_fast.aio")
    aio.MessageBus = FakeMessageBus

    root = ModuleType("dbus_fast")
    root.__path__ = []
    root.BusType = _BusType
    root.Variant = _Variant

    return (
        {
            "dbus_fast": root,
            "dbus_fast.aio": aio,
            "dbus_fast.service": service,
        },
        state,
    )


class _FakeProfileManager:
    def __init__(self, bus, name: str) -> None:
        self.bus = bus
        self.name = name

    async def call_register_profile(
        self, path: str, uuid: str, options: dict
    ) -> None:
        self.bus.profile_path = path
        self.bus.registration = (path, uuid, options)

    async def call_unregister_profile(self, path: str) -> None:
        self.bus.unregistered_path = path


class _FakeObjectManager:
    def __init__(self, name: str) -> None:
        self.name = name

    async def call_get_managed_objects(self) -> dict:
        return {
            "/org/bluez/hci0/dev_AA_BB_CC_DD_EE_FF": {
                "org.bluez.Device1": {
                    "Address": _Variant("s", "AA:BB:CC:DD:EE:FF")
                }
            }
        }


class _FakeDevice:
    def __init__(self, bus, path: str, name: str) -> None:
        self.bus = bus
        self.path = path
        self.name = name

    async def call_connect_profile(self, uuid: str) -> None:
        del uuid
        profile = self.bus.exported[self.bus.profile_path]
        profile.NewConnection(self.path, 42, {})


class BluezDbusTransportTests(unittest.IsolatedAsyncioTestCase):
    def test_profile_path_is_unique_per_instance(self) -> None:
        first = BluezDbusRfcommTransport(
            "AA:BB:CC:DD:EE:FF", "00001101-0000-1000-8000-00805f9b34fb"
        )
        second = BluezDbusRfcommTransport(
            "AA:BB:CC:DD:EE:FF", "00001101-0000-1000-8000-00805f9b34fb"
        )
        path_pattern = (
            rf"^/org/rokid/rpi/bt/profile/{os.getpid()}/[0-9a-f]{{8}}$"
        )

        self.assertNotEqual(first.profile_path, second.profile_path)
        self.assertRegex(first.profile_path, path_pattern)
        self.assertRegex(second.profile_path, path_pattern)

    async def test_profile_annotations_fd_negotiation_and_fd_close(self) -> None:
        modules, state = _fake_dbus_modules()
        profile_socket = Mock()
        transport = BluezDbusRfcommTransport(
            "AA:BB:CC:DD:EE:FF",
            "00001101-0000-1000-8000-00805f9b34fb",
        )

        with (
            patch.dict(sys.modules, modules),
            # The socket is a mock: execute its close inline and avoid
            # creating a real executor while process-wide os.close is patched.
            patch.object(
                transport_module.asyncio,
                "to_thread",
                new=AsyncMock(side_effect=lambda fn, *args: fn(*args)),
            ),
            patch.object(
                transport_module.socket, "AF_BLUETOOTH", 31, create=True
            ),
            patch.object(
                transport_module.socket, "BTPROTO_RFCOMM", 3, create=True
            ),
            patch.object(
                transport_module.socket,
                "fromfd",
                return_value=profile_socket,
            ) as fromfd,
            patch.object(transport_module.os, "close") as close_fd,
        ):
            await transport.connect()
            await transport.close()

        self.assertEqual(
            state.message_bus_kwargs,
            [
                {
                    "bus_type": _BusType.SYSTEM,
                    "negotiate_unix_fd": True,
                }
            ],
        )
        self.assertEqual(
            state.method_calls,
            [(None, False), (None, False), (None, False)],
        )
        self.assertEqual(
            state.method_specs["NewConnection"],
            {
                "device": "o",
                "fd": "h",
                "properties": "a{sv}",
                "return": "",
            },
        )
        self.assertEqual(
            state.method_specs["Release"],
            {"return": ""},
        )
        self.assertEqual(
            state.method_specs["RequestDisconnection"],
            {"device": "o", "return": ""},
        )
        fromfd.assert_called_once_with(
            42,
            31,
            transport_module.socket.SOCK_STREAM,
            3,
        )
        close_fd.assert_called_once_with(42)
        profile_socket.settimeout.assert_called_once_with(None)


if __name__ == "__main__":
    unittest.main()
