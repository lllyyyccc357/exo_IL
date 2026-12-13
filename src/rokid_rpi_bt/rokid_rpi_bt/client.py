"""High-level Rokid Glasses client API matching Android ``CxrApi``."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import platform
from typing import Any, Callable

from .ble_bootstrap import (
    DeviceCache,
    DeviceInfo,
    bootstrap_with_cache,
)
from .caps import Caps, CapsType
from .protocol import (
    AudioRecordParam,
    AuthResult,
    CXRProtocol,
    ProtocolStateError,
)
from .transport import (
    BluezDbusRfcommTransport,
    SocketRfcommTransport,
    Transport,
)

LOGGER = logging.getLogger(__name__)


class RokidGlassesClient:
    """High-level async client for Rokid Glasses CXR commands."""

    def __init__(
        self,
        protocol: CXRProtocol | Any | None = None,
        *,
        cache: DeviceCache | None = None,
        request_timeout: float = 5.0,
    ) -> None:
        self.protocol = protocol
        self.cache = cache or DeviceCache()
        self.request_timeout = request_timeout
        self.device_info: DeviceInfo | None = None
        self.auth_result: AuthResult | None = None
        self._transport: Transport | None = None
        self._transfer_waiters: dict[
            str, list[asyncio.Future[tuple[Caps, bytes]]]
        ] = {}
        self._forwarded_transfer_callback: Callable[..., Any] | None = None
        if protocol is not None:
            self._bind_protocol(protocol)

    @property
    def is_connected(self) -> bool:
        return bool(self.protocol is not None and self.protocol.connected)

    @property
    def remote_version(self) -> tuple[int, int]:
        if self.protocol is None:
            return (0, 0)
        return tuple(self.protocol.protocol_version)

    def _bind_protocol(self, protocol: CXRProtocol | Any) -> None:
        self.protocol = protocol
        previous = getattr(protocol, "on_transfer", None)
        if previous is not None:
            self._forwarded_transfer_callback = previous
        protocol.on_transfer = self._handle_transfer

    async def connect_via_ble(
        self,
        ble_mac: str,
        custom_info: str = "RaspberryPi-Ubuntu24",
        *,
        transport_mode: str = "auto",
        channel: int | None = None,
        timeout: float = 20.0,
        refresh_cache: bool = False,
        extra_type: int = 0,
    ) -> AuthResult:
        info = await bootstrap_with_cache(
            ble_mac,
            cache=self.cache,
            refresh=refresh_cache,
            save=True,
            timeout=timeout,
        )
        self.device_info = info
        return await self.connect_direct(
            info.classic_mac,
            info.socket_uuid,
            channel=channel,
            custom_info=custom_info,
            transport_mode=transport_mode,
            timeout=timeout,
            extra_type=extra_type,
        )

    async def connect_direct(
        self,
        classic_mac: str,
        socket_uuid: str,
        *,
        channel: int | None = None,
        custom_info: str = "RaspberryPi-Ubuntu24",
        transport_mode: str = "auto",
        timeout: float = 20.0,
        extra_type: int = 0,
        transport: Transport | None = None,
    ) -> AuthResult:
        if self.protocol is not None and self.is_connected:
            await self.disconnect()
        mode = transport_mode.lower()
        if mode not in {"auto", "dbus", "bluez", "socket"}:
            raise ValueError("transport_mode must be auto, dbus, bluez, or socket")

        candidates: list[Transport]
        if transport is not None:
            candidates = [transport]
        elif mode in {"dbus", "bluez"}:
            candidates = [
                BluezDbusRfcommTransport(
                    classic_mac,
                    socket_uuid,
                    connect_timeout=timeout,
                )
            ]
        elif mode == "socket":
            candidates = [
                SocketRfcommTransport(classic_mac, socket_uuid, channel)
            ]
        elif channel is not None or platform.system() != "Linux":
            candidates = [
                SocketRfcommTransport(classic_mac, socket_uuid, channel)
            ]
        else:
            candidates = [
                BluezDbusRfcommTransport(
                    classic_mac,
                    socket_uuid,
                    connect_timeout=timeout,
                ),
                SocketRfcommTransport(classic_mac, socket_uuid, None),
            ]

        last_error: BaseException | None = None
        for candidate in candidates:
            protocol = CXRProtocol(
                candidate, request_timeout=self.request_timeout
            )
            self._bind_protocol(protocol)
            try:
                result = await protocol.open(
                    socket_uuid,
                    custom_info,
                    extra_type=extra_type,
                    timeout=timeout,
                    connect_transport=True,
                )
            except BaseException as exc:
                last_error = exc
                await protocol.close()
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)):
                    raise
                if transport is not None or len(candidates) == 1:
                    raise
                LOGGER.warning(
                    "transport %s failed, trying fallback: %s",
                    type(candidate).__name__,
                    exc,
                )
                continue
            self._transport = candidate
            self.auth_result = result
            return result
        if last_error is not None:
            raise last_error
        raise ProtocolStateError("no transport candidate was available")

    async def disconnect(self) -> None:
        if self.protocol is not None:
            await self.protocol.close()
        self._transport = None
        for waiters in self._transfer_waiters.values():
            for waiter in waiters:
                if not waiter.done():
                    waiter.set_exception(
                        ProtocolStateError("client disconnected")
                    )
        self._transfer_waiters.clear()

    async def request(
        self,
        cmd: str,
        args: Caps | None = None,
        *,
        timeout: float | None = None,
    ) -> Caps:
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        return await self.protocol.request(
            cmd,
            args if args is not None else Caps(),
            timeout=self.request_timeout if timeout is None else timeout,
        )

    async def _send_without_response(self, cmd: str, args: Caps) -> Caps:
        """Send an SDK command with no response callback.

        client-m-1.2.2 CxrApi uses CxrController.request(..., null) for
        photo, messages, brightness and volume. BluetoothController sends
        CXR_CMD_REQUEST even with no callback (not CXR_CMD_NOTIFY).
        Return empty Caps to preserve the public setters' return type;
        successful sending does not imply a device acknowledgement.
        """
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        await self.protocol.send_request(cmd, args, req_id=0)
        return Caps()

    async def get_glass_info(self, timeout: float = 5.0) -> Caps:
        return await self.request(
            "Dev", Caps().write_string("Dev_GetGlassInfo"), timeout=timeout
        )

    async def set_brightness(self, level: int) -> Caps:
        _validate_level(level)
        return await self._send_without_response(
            "Dev",
            Caps()
            .write_string("Dev_GlassBrightness")
            .write_uint32(level),
        )

    async def set_volume(self, level: int) -> Caps:
        _validate_level(level)
        return await self._send_without_response(
            "Dev",
            Caps().write_string("Dev_GlassSound").write_uint32(level),
        )

    async def screen_off(self) -> Caps:
        return await self.request(
            "Sys", Caps().write_string("Sys_Screen_Off")
        )

    async def reboot(self) -> Caps:
        return await self.request("Sys", Caps().write_string("Sys_Reboot"))

    async def shutdown(self) -> Caps:
        return await self.request("Sys", Caps().write_string("Sys_Shutdown"))

    async def send_toast(
        self,
        content: str,
        icon_type: int = 0,
        play_tts: bool = False,
    ) -> Caps:
        return await self._send_without_response(
            "Sys",
            Caps()
            .write_string("Msg_SendGlobalToast")
            .write_string(_message_json(content, icon_type, play_tts)),
        )

    async def send_global_msg(
        self,
        content: str,
        icon_type: int = 0,
        play_tts: bool = False,
    ) -> Caps:
        return await self._send_without_response(
            "Sys",
            Caps()
            .write_string("Msg_SendGlobalMsg")
            .write_string(_message_json(content, icon_type, play_tts)),
        )

    async def send_tts(self, content: str) -> Caps:
        payload = json.dumps(
            {"content": content},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return await self._send_without_response(
            "Sys",
            Caps()
            .write_string("Msg_SendGlobalLocalTtsMsg")
            .write_string(payload),
        )

    async def open_custom_view(self, layout_json: str) -> Caps:
        return await self._send_without_response(
            "Custom_View",
            Caps()
            .write_string("Open_Custom_View")
            .write_string(layout_json),
        )

    async def update_custom_view(self, update_json: str) -> Caps:
        return await self._send_without_response(
            "Custom_View",
            Caps()
            .write_string("Update_Custom_View")
            .write_string(update_json),
        )

    async def close_custom_view(self) -> Caps:
        return await self._send_without_response(
            "Custom_View", Caps().write_string("Close_Custom_View")
        )

    async def take_photo(
        self,
        width: int = 1280,
        height: int = 720,
        quality: int = 80,
        timeout: float = 15.0,
    ) -> bytes:
        if width <= 0 or height <= 0:
            raise ValueError("photo width and height must be positive")
        if not 1 <= quality <= 100:
            raise ValueError("photo quality must be between 1 and 100")
        command = "Med_Take_Photo_CXR"
        waiter = self._expect_transfer(command)
        try:
            await self._send_without_response(
                "Med",
                Caps()
                .write_string(command)
                .write_string(
                    json.dumps(
                        {
                            "width": width,
                            "height": height,
                            "quality": quality,
                        },
                        separators=(",", ":"),
                    )
                ),
            )
            _, payload = await asyncio.wait_for(waiter, timeout=timeout)
            return payload
        finally:
            self._discard_transfer_waiter(command, waiter)

    async def open_audio_record(
        self,
        codec: int = 1,
        mode: int = 1,
        intent: str = "rpi",
        denoise_mode: int = 2,
        dtln_aec: bool = False,
        bf: bool = False,
    ) -> None:
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        if codec == 0:
            raise ValueError("codec 0 is invalid")
        _, minor = self.remote_version
        if minor < 6:
            converted = _convert_codec_1_5(codec, mode)
            if converted == 0:
                raise ValueError(
                    "codec/mode combination is not supported by protocol <1.6"
                )
            args = (
                Caps()
                .write_string("openAudioRecord")
                .write_uint32(converted)
                .write_string(intent)
                .write_caps(Caps())
                .write_caps(Caps().write_int32(denoise_mode))
            )
        else:
            args = (
                Caps()
                .write_string("openAudioRecord2")
                .write_uint32(codec)
                .write_uint32(mode)
                .write_string(intent)
                .write_caps(
                    Caps()
                    .write_int32(denoise_mode)
                    .write_bool(dtln_aec)
                    .write_bool(bf)
                )
            )
        await self.protocol.send_request("CXRControl", args, req_id=0)

    async def close_audio_record(self, intent: str = "rpi") -> None:
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        await self.protocol.send_request(
            "CXRControl",
            Caps()
            .write_string("closeAudioRecord")
            .write_string(intent),
            req_id=0,
        )

    async def send_custom_cmd(self, cmd: str, args: Caps) -> Caps:
        return await self.request(cmd, args)

    async def send_stream(self, cmd: str, args: Caps, payload: bytes) -> None:
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        await self.protocol.send_transfer(cmd, args, payload)

    async def active_connect(self, mac: str = "") -> None:
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        await self.protocol.active(mac)

    async def change_rokid_account(self, account: str) -> None:
        if self.protocol is None:
            raise ProtocolStateError("client has no protocol")
        await self.protocol.change_rokid_account(account)

    def _expect_transfer(self, command: str) -> asyncio.Future[tuple[Caps, bytes]]:
        future: asyncio.Future[tuple[Caps, bytes]] = (
            asyncio.get_running_loop().create_future()
        )
        self._transfer_waiters.setdefault(command, []).append(future)
        return future

    async def _handle_transfer(self, cmd: str, args: Caps, payload: bytes) -> None:
        command_keys: list[str] = []
        if len(args) > 0 and args.type_at(0) is CapsType.STRING:
            command_keys.append(args.get_string(0))
        if cmd not in command_keys:
            command_keys.append(cmd)
        for command_key in command_keys:
            waiters = self._transfer_waiters.get(command_key)
            if not waiters:
                continue
            waiter = waiters.pop(0)
            if not waiters:
                self._transfer_waiters.pop(command_key, None)
            if not waiter.done():
                waiter.set_result((args, bytes(payload)))
            break
        callback = self._forwarded_transfer_callback
        if callback is not None:
            result = callback(cmd, args, payload)
            if inspect.isawaitable(result):
                await result

    def _discard_transfer_waiter(
        self, command: str, waiter: asyncio.Future[tuple[Caps, bytes]]
    ) -> None:
        waiters = self._transfer_waiters.get(command)
        if waiters is None:
            return
        try:
            waiters.remove(waiter)
        except ValueError:
            pass
        if not waiters:
            self._transfer_waiters.pop(command, None)
        if not waiter.done():
            waiter.cancel()


def _validate_level(level: int) -> None:
    if isinstance(level, bool) or not isinstance(level, int):
        raise TypeError("level must be an integer")
    if not 0 <= level <= 100:
        raise ValueError("level must be between 0 and 100")


def _message_json(content: str, icon_type: int, play_tts: bool) -> str:
    return json.dumps(
        {
            "type": icon_type,
            "content": content,
            "autoLocalTts": play_tts,
            "autoTts": play_tts,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _convert_codec_1_5(codec: int, mode: int) -> int:
    mapping = {
        (1, 1): 1,
        (2, 1): 2,
        (1, 2): 3,
        (2, 2): 4,
        (1, 3): 5,
        (2, 3): 6,
        (1, 4): 7,
        (2, 4): 8,
    }
    return mapping.get((codec, mode), 0)


__all__ = ["RokidGlassesClient"]
