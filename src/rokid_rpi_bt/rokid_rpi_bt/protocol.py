"""Client-side CXR protocol engine.

This follows the client paths in the official ``cxr-proto.h`` implementation,
including request correlation, transfer reassembly, audio stream layouts, and
the 500-byte outer transport fragmentation MTU.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import logging
import time
from typing import Any, Awaitable, Callable

from .caps import Caps, CapsType, parse_stream
from .transport import Transport

LOGGER = logging.getLogger(__name__)

CXR_PROTO_MAJOR_VERSION = 1
CXR_PROTO_MINOR_VERSION = 12
DEFAULT_MTU = 500
TRANSFER_CHUNK_SIZE = 480
ARTC_FRAME_CHUNK_SIZE = 490
AUDIO_STREAM_CHUNK_SIZE = 3200

CXR_CMD_REQUEST = 0x1001
CXR_CMD_RESPONSE = 0x1002
CXR_CMD_NOTIFY = 0x1003
CXR_CMD_AUTH_REQ = 0x1004
CXR_CMD_AUTH_RESP = 0x1005
CXR_CMD_CHANGE_ROKID_ACCOUNT = 0x1006
CXR_CMD_DISCONNECT = 0x1007
CXR_CMD_ACTIVE_REQ = 0x1008
CXR_CMD_ACTIVE_NOTIFY = 0x1009
CXR_CMD_CLIENT_LIST_REQ = 0x100A
CXR_CMD_CLIENT_LIST_RESP = 0x100B
CXR_CMD_REMOVE_CLIENT_REQ = 0x100C
CXR_CMD_REMOVE_CLIENT_RESP = 0x100D
CXR_CMD_TRANSFER_START = 0x2001
CXR_CMD_TRANSFER = 0x2002
CXR_CMD_TRANSFER_LAST = 0x2003
CXR_CMD_ARTC_FRAME_START = 0x2011
CXR_CMD_ARTC_FRAME_TRANSFER = 0x2012
CXR_CMD_ARTC_FRAME_LAST = 0x2013
CXR_CMD_START_AUDIO_STREAM = 0x3001
CXR_CMD_AUDIO_STREAM = 0x3002
CXR_CMD_AUDIO_STREAM_FINISH = 0x3003


class ProtocolError(RuntimeError):
    """Base class for CXR protocol failures."""


class AuthenticationError(ProtocolError):
    """The glasses rejected authentication."""


class RequestTimeoutError(ProtocolError, TimeoutError):
    """A request or authentication response did not arrive in time."""


class ProtocolStateError(ProtocolError):
    """A protocol operation is invalid in the current state."""


@dataclass(slots=True, frozen=True)
class AuthResult:
    ret_code: int
    major: int
    minor: int
    client_mac: str

    @property
    def active(self) -> bool:
        return self.ret_code == 1

    @property
    def accepted(self) -> bool:
        return self.ret_code >= 0


@dataclass(slots=True, frozen=True)
class ClientInfo:
    status: int
    mac: str
    custom_info: str


@dataclass(slots=True, frozen=True)
class AudioRecordParam:
    denoise_mode: int = 2
    rokid_dtln_aec: bool = False
    rokid_bf: bool = False


@dataclass(slots=True)
class _IncomingTransfer:
    total_size: int
    cmd: str
    args: Caps
    data: bytearray


@dataclass(slots=True)
class _IncomingARTC:
    size: int
    key: int
    timestamp: int
    send_time: int
    data: bytearray


Callback = Callable[..., Any | Awaitable[Any]] | None


class CXRProtocol:
    """Asynchronous CXR client engine over a byte-stream transport."""

    def __init__(
        self,
        transport: Transport,
        *,
        mtu: int = DEFAULT_MTU,
        request_timeout: float = 5.0,
    ) -> None:
        if mtu <= 0:
            raise ValueError("mtu must be positive")
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        self.transport = transport
        self.mtu = mtu
        self.request_timeout = request_timeout

        self.remote_major = CXR_PROTO_MAJOR_VERSION
        self.remote_minor = 0
        self.authorized = False

        self.on_auth_result: Callback = None
        self.on_response: Callback = None
        self.on_notify: Callback = None
        self.on_transfer: Callback = None
        self.on_audio_start: Callback = None
        self.on_audio_data: Callback = None
        self.on_audio_finish: Callback = None
        self.on_artc_frame: Callback = None
        self.on_active_status: Callback = None
        self.on_client_list: Callback = None
        self.on_remove_client_result: Callback = None
        self.on_disconnect: Callback = None

        self._reader_task: asyncio.Task[None] | None = None
        self._read_buffer = bytearray()
        self._write_lock = asyncio.Lock()
        self._req_counter = 0
        self._response_waiters: dict[int, asyncio.Future[Caps]] = {}
        self._client_list_waiters: dict[
            int, asyncio.Future[list[ClientInfo]]
        ] = {}
        self._remove_client_waiters: dict[int, asyncio.Future[tuple[int, str]]] = {}
        self._auth_future: asyncio.Future[AuthResult] | None = None
        self._incoming_transfer: _IncomingTransfer | None = None
        self._incoming_artc: _IncomingARTC | None = None
        self._audio_streams: dict[int, tuple[int, int, str, Caps]] = {}
        self._closed = False
        self._closing = False

    @property
    def connected(self) -> bool:
        return (
            self.transport.is_connected
            and not self._closed
            and self._reader_task is not None
            and not self._reader_task.done()
        )

    @property
    def protocol_version(self) -> tuple[int, int]:
        return self.remote_major, self.remote_minor

    async def start(self, *, connect_transport: bool = True) -> None:
        """Connect if requested and start the background stream reader."""

        if self._reader_task is not None and not self._reader_task.done():
            return
        if connect_transport and not self.transport.is_connected:
            await self.transport.connect()
        self._closed = False
        self._closing = False
        self._read_buffer.clear()
        self._reader_task = asyncio.create_task(
            self._read_loop(), name="rokid-cxr-reader"
        )

    async def open(
        self,
        service_record: str,
        custom_info: str = "RaspberryPi-Ubuntu24",
        *,
        extra_type: int = 0,
        timeout: float | None = None,
        connect_transport: bool = True,
    ) -> AuthResult:
        await self.start(connect_transport=connect_transport)
        return await self.authenticate(
            service_record,
            custom_info,
            extra_type=extra_type,
            timeout=timeout,
        )

    async def authenticate(
        self,
        service_record: str,
        custom_info: str = "RaspberryPi-Ubuntu24",
        *,
        extra_type: int = 0,
        timeout: float | None = None,
    ) -> AuthResult:
        if not self.connected:
            raise ProtocolStateError("protocol is not started")
        if not 0 <= extra_type <= 0xFFFFFFFF:
            raise ValueError("extra_type must fit uint32")
        loop = asyncio.get_running_loop()
        self._auth_future = loop.create_future()
        request = (
            Caps()
            .write_uint32(CXR_CMD_AUTH_REQ)
            .write_uint32(CXR_PROTO_MAJOR_VERSION)
            .write_uint32(CXR_PROTO_MINOR_VERSION)
            .write_string(service_record)
            .write_uint64(time.time_ns())
            .write_uint32(extra_type)
            .write_string(custom_info)
        )
        await self._send_caps(request)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(self._auth_future),
                timeout=self.request_timeout if timeout is None else timeout,
            )
            if not result.accepted:
                raise AuthenticationError(
                    f"glasses rejected authentication with result {result.ret_code}"
                )
            return result
        except asyncio.TimeoutError as exc:
            raise RequestTimeoutError("authentication timed out") from exc
        finally:
            self._auth_future = None

    def _next_req_id(self) -> int:
        while True:
            self._req_counter = (self._req_counter + 1) & 0xFFFFFFFF
            if self._req_counter == 0:
                self._req_counter = 1
            if (
                self._req_counter not in self._response_waiters
                and self._req_counter not in self._client_list_waiters
                and self._req_counter not in self._remove_client_waiters
            ):
                return self._req_counter

    async def request(
        self,
        cmd: str,
        args: Caps | None = None,
        *,
        timeout: float | None = None,
        req_id: int | None = None,
    ) -> Caps:
        if not self.connected:
            raise ProtocolStateError("protocol is not connected")
        request_id = self._next_req_id() if req_id is None else req_id
        if not 0 <= request_id <= 0xFFFFFFFF:
            raise ValueError("req_id must fit uint32")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Caps] = loop.create_future()
        self._response_waiters[request_id] = future
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_REQUEST)
            .write_uint32(request_id)
            .write_string(cmd)
            .write_caps(args if args is not None else Caps())
        )
        try:
            await self._send_caps(envelope)
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=self.request_timeout if timeout is None else timeout,
            )
        except asyncio.TimeoutError as exc:
            raise RequestTimeoutError(
                f"request {cmd!r} (id {request_id}) timed out"
            ) from exc
        finally:
            self._response_waiters.pop(request_id, None)

    async def send_request(
        self,
        cmd: str,
        args: Caps | None = None,
        *,
        req_id: int = 0,
    ) -> None:
        """Send a Request without waiting for a correlated Response.

        The official ``openAudioRecord`` and ``closeAudioRecord`` client paths
        use request id 0 and do not create a response waiter.
        """

        if not 0 <= req_id <= 0xFFFFFFFF:
            raise ValueError("req_id must fit uint32")
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_REQUEST)
            .write_uint32(req_id)
            .write_string(cmd)
            .write_caps(args if args is not None else Caps())
        )
        await self._send_caps(envelope)

    async def response(self, req_id: int, args: Caps | None = None) -> None:
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_RESPONSE)
            .write_uint32(req_id)
            .write_caps(args if args is not None else Caps())
        )
        await self._send_caps(envelope)

    async def notify(
        self,
        cmd: str,
        args: Caps | None = None,
        *,
        confirm: Callable[[], Any] | None = None,
    ) -> None:
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_NOTIFY)
            .write_string(cmd)
            .write_caps(args if args is not None else Caps())
        )
        await self._send_caps(envelope)
        if confirm is not None:
            await _maybe_await(confirm())

    async def change_rokid_account(self, account: str) -> None:
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_CHANGE_ROKID_ACCOUNT)
            .write_string(account)
        )
        await self._send_caps(envelope)

    async def active(self, mac: str = "") -> None:
        self._require_version(9, "ActiveRequest")
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_ACTIVE_REQ)
            .write_uint64(time.time_ns())
            .write_string(mac)
        )
        await self._send_caps(envelope)

    async def get_client_list(
        self, *, timeout: float | None = None
    ) -> list[ClientInfo]:
        self._require_version(11, "ClientListReq")
        request_id = self._next_req_id()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[ClientInfo]] = loop.create_future()
        self._client_list_waiters[request_id] = future
        await self._send_caps(
            Caps()
            .write_uint32(CXR_CMD_CLIENT_LIST_REQ)
            .write_uint32(request_id)
        )
        try:
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=self.request_timeout if timeout is None else timeout,
            )
        except asyncio.TimeoutError as exc:
            raise RequestTimeoutError("client list request timed out") from exc
        finally:
            self._client_list_waiters.pop(request_id, None)

    async def remove_client(
        self, mac: str, *, timeout: float | None = None
    ) -> tuple[int, str]:
        self._require_version(12, "RemoveClientReq")
        request_id = self._next_req_id()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[int, str]] = loop.create_future()
        self._remove_client_waiters[request_id] = future
        await self._send_caps(
            Caps()
            .write_uint32(CXR_CMD_REMOVE_CLIENT_REQ)
            .write_uint32(request_id)
            .write_string(mac)
        )
        try:
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=self.request_timeout if timeout is None else timeout,
            )
        except asyncio.TimeoutError as exc:
            raise RequestTimeoutError("remove client request timed out") from exc
        finally:
            self._remove_client_waiters.pop(request_id, None)

    async def send_transfer(self, cmd: str, args: Caps, payload: bytes) -> None:
        """Send the exact TransferInfo start/transfer/last sequence."""

        data = bytes(payload)
        await self._send_caps(
            Caps()
            .write_uint32(CXR_CMD_TRANSFER_START)
            .write_uint32(len(data))
            .write_string(cmd)
            .write_caps(args)
        )
        offset = 0
        while offset < len(data):
            chunk = data[offset : offset + TRANSFER_CHUNK_SIZE]
            offset += len(chunk)
            command = (
                CXR_CMD_TRANSFER_LAST
                if offset == len(data)
                else CXR_CMD_TRANSFER
            )
            await self._send_caps(
                Caps().write_uint32(command).write_bytes(chunk)
            )

    async def send_artc_frame(
        self,
        payload: bytes,
        *,
        key: int = 0,
        timestamp: int = 0,
        send_time: int | None = None,
    ) -> None:
        """Send an ARTC frame using the RecvARTCFrame-compatible layout."""

        data = bytes(payload)
        envelope = (
            Caps()
            .write_uint32(CXR_CMD_ARTC_FRAME_START)
            .write_uint32(len(data))
            .write_uint32(key)
            .write_uint64(timestamp)
            .write_uint64(time.time_ns() // 1_000_000 if send_time is None else send_time)
        )
        await self._send_caps(envelope)
        offset = 0
        while offset < len(data):
            chunk = data[offset : offset + ARTC_FRAME_CHUNK_SIZE]
            offset += len(chunk)
            command = (
                CXR_CMD_ARTC_FRAME_LAST
                if offset == len(data)
                else CXR_CMD_ARTC_FRAME_TRANSFER
            )
            await self._send_caps(
                Caps().write_uint32(command).write_bytes(chunk)
            )

    async def start_audio_stream(
        self,
        stream_id: int,
        codec: int,
        channels: int = 1,
        intent: str = "playAudio",
        args: Caps | None = None,
        *,
        origin_codec: int | None = None,
        priority: int = 0,
        playback_speed: float = 1.0,
    ) -> None:
        custom_args = args if args is not None else Caps()
        original_codec = codec if origin_codec is None else origin_codec
        if self.remote_minor < 4:
            envelope = (
                Caps()
                .write_uint32(CXR_CMD_START_AUDIO_STREAM)
                .write_uint32(codec)
                .write_string(intent)
                .write_caps(custom_args)
            )
        elif self.remote_minor < 6:
            envelope = (
                Caps()
                .write_uint32(CXR_CMD_START_AUDIO_STREAM)
                .write_uint32(codec)
                .write_string(intent)
                .write_caps(Caps())
                .write_uint32(stream_id)
                .write_int32(priority)
                .write_float(playback_speed)
                .write_uint32(original_codec)
            )
        else:
            envelope = (
                Caps()
                .write_uint32(CXR_CMD_START_AUDIO_STREAM)
                .write_uint32(codec)
                .write_string(intent)
                .write_caps(custom_args)
                .write_uint32(stream_id)
                .write_uint32(original_codec)
                .write_uint32(channels)
            )
        await self._send_caps(envelope)

    async def send_audio_stream(
        self,
        stream_id: int,
        data: bytes,
        timestamp: int = 0,
    ) -> None:
        payload = bytes(data)
        if not payload:
            raise ValueError("audio payload must not be empty")
        for offset in range(0, len(payload), AUDIO_STREAM_CHUNK_SIZE):
            chunk = payload[offset : offset + AUDIO_STREAM_CHUNK_SIZE]
            if self.remote_minor < 4:
                envelope = (
                    Caps()
                    .write_uint32(CXR_CMD_AUDIO_STREAM)
                    .write_bytes(chunk)
                )
            elif self.remote_minor < 7:
                envelope = (
                    Caps()
                    .write_uint32(CXR_CMD_AUDIO_STREAM)
                    .write_bytes(chunk)
                    .write_uint32(stream_id)
                )
            else:
                envelope = (
                    Caps()
                    .write_uint32(CXR_CMD_AUDIO_STREAM)
                    .write_bytes(chunk)
                    .write_uint32(stream_id)
                    .write_uint64(timestamp)
                )
            await self._send_caps(envelope)

    async def finish_audio_stream(self, stream_id: int) -> None:
        if self.remote_minor < 4:
            # generateAudioPacket in cxr-proto.h suppresses FINISH for <1.4.
            return
        await self._send_caps(
            Caps()
            .write_uint32(CXR_CMD_AUDIO_STREAM_FINISH)
            .write_uint32(stream_id)
        )

    async def send_disconnect(self) -> None:
        await self._send_caps(Caps().write_uint32(CXR_CMD_DISCONNECT))

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        reader = self._reader_task
        self._reader_task = None
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass
        self._closed = True
        self._fail_pending(ProtocolStateError("protocol closed"))
        await self.transport.close()
        self._closing = False

    async def _send_caps(self, caps: Caps) -> None:
        if not self.transport.is_connected:
            raise ProtocolStateError("transport is not connected")
        raw = caps.to_bytes()
        async with self._write_lock:
            for offset in range(0, len(raw), self.mtu):
                await self.transport.send(raw[offset : offset + self.mtu])

    async def _read_loop(self) -> None:
        unexpected = True
        error: BaseException | None = None
        try:
            while not self._closed:
                chunk = await self.transport.recv(4096)
                if not chunk:
                    break
                self._read_buffer.extend(chunk)
                while self._read_buffer:
                    caps, consumed = parse_stream(self._read_buffer)
                    if caps is None:
                        break
                    del self._read_buffer[:consumed]
                    await self._handle_caps(caps)
        except asyncio.CancelledError:
            unexpected = False
            raise
        except Exception as exc:
            error = exc
            LOGGER.exception("CXR reader stopped")
        finally:
            if not self._closing:
                self._closed = True
                self._fail_pending(
                    ProtocolStateError(
                        f"connection lost: {error}"
                        if error is not None
                        else "connection closed"
                    )
                )
                if unexpected:
                    await self._emit("on_disconnect", error)

    async def _handle_caps(self, caps: Caps) -> None:
        command = caps.get_uint32(0)
        if command == CXR_CMD_RESPONSE:
            req_id = caps.get_uint32(1)
            args = caps.get_caps(2)
            waiter = self._response_waiters.get(req_id)
            if waiter is not None and not waiter.done():
                waiter.set_result(args)
            await self._emit("on_response", req_id, args)
        elif command == CXR_CMD_NOTIFY:
            await self._emit(
                "on_notify", caps.get_string(1), caps.get_caps(2)
            )
        elif command == CXR_CMD_AUTH_RESP:
            result = AuthResult(
                ret_code=caps.get_int32(3),
                major=caps.get_uint32(1),
                minor=caps.get_uint32(2),
                client_mac=caps.get_string(4)
                if len(caps) > 4
                else "",
            )
            self.remote_major = result.major
            self.remote_minor = result.minor
            self.authorized = result.accepted
            if self._auth_future is not None and not self._auth_future.done():
                self._auth_future.set_result(result)
            await self._emit(
                "on_auth_result",
                result.ret_code,
                result.major,
                result.minor,
                result.client_mac,
            )
            if result.accepted:
                await self._emit("on_active_status", result.ret_code, "", "")
        elif command == CXR_CMD_ACTIVE_NOTIFY:
            status = caps.get_int32(1)
            mac = caps.get_string(2) if self.remote_minor >= 10 else ""
            custom_info = (
                caps.get_string(3) if self.remote_minor >= 10 else ""
            )
            await self._emit("on_active_status", status, mac, custom_info)
        elif command == CXR_CMD_CLIENT_LIST_RESP:
            req_id = caps.get_uint32(1)
            clients = _parse_client_list(caps.get_caps(2))
            waiter = self._client_list_waiters.get(req_id)
            if waiter is not None and not waiter.done():
                waiter.set_result(clients)
            await self._emit("on_client_list", req_id, clients)
        elif command == CXR_CMD_REMOVE_CLIENT_RESP:
            req_id = caps.get_uint32(1)
            result = caps.get_int32(2)
            mac = caps.get_string(3)
            waiter = self._remove_client_waiters.get(req_id)
            if waiter is not None and not waiter.done():
                waiter.set_result((result, mac))
            await self._emit("on_remove_client_result", req_id, result, mac)
        elif command == CXR_CMD_TRANSFER_START:
            self._start_transfer(caps)
            if (
                self._incoming_transfer is not None
                and self._incoming_transfer.total_size == 0
            ):
                await self._finish_transfer()
        elif command == CXR_CMD_TRANSFER:
            await self._continue_transfer(caps, last=False)
        elif command == CXR_CMD_TRANSFER_LAST:
            await self._continue_transfer(caps, last=True)
        elif command == CXR_CMD_ARTC_FRAME_START:
            self._start_artc(caps)
            if self._incoming_artc is not None and self._incoming_artc.size == 0:
                await self._finish_artc()
        elif command == CXR_CMD_ARTC_FRAME_TRANSFER:
            await self._continue_artc(caps, last=False)
        elif command == CXR_CMD_ARTC_FRAME_LAST:
            await self._continue_artc(caps, last=True)
        elif command == CXR_CMD_START_AUDIO_STREAM:
            await self._handle_audio_start(caps)
        elif command == CXR_CMD_AUDIO_STREAM:
            await self._handle_audio_data(caps)
        elif command == CXR_CMD_AUDIO_STREAM_FINISH:
            stream_id = caps.get_uint32(1) if self.remote_minor >= 4 else 0
            if stream_id in self._audio_streams:
                self._audio_streams.pop(stream_id, None)
                await self._emit("on_audio_finish", stream_id)
        else:
            LOGGER.debug("ignoring unsupported CXR command 0x%x", command)

    def _start_transfer(self, caps: Caps) -> None:
        total_size = caps.get_uint32(1)
        incoming = _IncomingTransfer(
            total_size=total_size,
            cmd=caps.get_string(2),
            args=caps.get_caps(3),
            data=bytearray(),
        )
        self._incoming_transfer = incoming

    async def _continue_transfer(self, caps: Caps, *, last: bool) -> None:
        incoming = self._incoming_transfer
        if incoming is None:
            raise ProtocolError("received transfer chunk without a start")
        chunk = caps.get_bytes(1)
        next_size = len(incoming.data) + len(chunk)
        if last:
            if next_size != incoming.total_size:
                self._incoming_transfer = None
                raise ProtocolError(
                    "transfer last chunk size mismatch: "
                    f"{next_size}/{incoming.total_size}"
                )
        elif next_size >= incoming.total_size:
            self._incoming_transfer = None
            raise ProtocolError("non-last transfer chunk reached total size")
        incoming.data.extend(chunk)
        if last:
            await self._finish_transfer()

    async def _finish_transfer(self) -> None:
        incoming, self._incoming_transfer = self._incoming_transfer, None
        if incoming is None:
            return
        await self._emit(
            "on_transfer",
            incoming.cmd,
            incoming.args,
            bytes(incoming.data),
        )

    def _start_artc(self, caps: Caps) -> None:
        self._incoming_artc = _IncomingARTC(
            size=caps.get_uint32(1),
            key=caps.get_uint32(2),
            timestamp=caps.get_uint64(3),
            send_time=caps.get_uint64(4),
            data=bytearray(),
        )

    async def _continue_artc(self, caps: Caps, *, last: bool) -> None:
        incoming = self._incoming_artc
        if incoming is None:
            raise ProtocolError("received ARTC chunk without a start")
        chunk = caps.get_bytes(1)
        next_size = len(incoming.data) + len(chunk)
        if last:
            if next_size != incoming.size:
                self._incoming_artc = None
                raise ProtocolError("ARTC last chunk size mismatch")
        elif next_size >= incoming.size:
            self._incoming_artc = None
            raise ProtocolError("non-last ARTC chunk reached total size")
        incoming.data.extend(chunk)
        if last:
            await self._finish_artc()

    async def _finish_artc(self) -> None:
        incoming, self._incoming_artc = self._incoming_artc, None
        if incoming is None:
            return
        await self._emit(
            "on_artc_frame",
            bytes(incoming.data),
            incoming.key,
            incoming.timestamp,
            incoming.send_time,
        )

    async def _handle_audio_start(self, caps: Caps) -> None:
        transfer_codec = caps.get_uint32(1)
        intent = caps.get_string(2)
        args = caps.get_caps(3)
        stream_id = 0
        origin_codec = transfer_codec
        channels = 1
        if self.remote_minor >= 6:
            stream_id = caps.get_uint32(4)
            origin_codec = caps.get_uint32(5)
            if self.remote_minor >= 8 and len(caps) > 6:
                channels = caps.get_uint32(6)
        elif self.remote_minor >= 4:
            stream_id = caps.get_uint32(4)
            priority = caps.get_int32(5) if len(caps) > 5 else 0
            playback_speed = caps.get_float(6) if len(caps) > 6 else 1.0
            if len(caps) > 7:
                origin_codec = caps.get_uint32(7)
            args = Caps().write_int32(priority).write_float(playback_speed)
        self._audio_streams[stream_id] = (
            origin_codec,
            channels,
            intent,
            args,
        )
        await self._emit(
            "on_audio_start",
            stream_id,
            origin_codec,
            channels,
            intent,
            args,
        )

    async def _handle_audio_data(self, caps: Caps) -> None:
        data = caps.get_bytes(1)
        stream_id = caps.get_uint32(2) if self.remote_minor >= 4 else 0
        if stream_id not in self._audio_streams:
            return
        timestamp = (
            caps.get_uint64(3)
            if self.remote_minor >= 7 and len(caps) > 3
            else 0
        )
        await self._emit("on_audio_data", stream_id, data, timestamp)

    def _require_version(self, minor: int, message: str) -> None:
        if self.remote_minor < minor:
            raise ProtocolStateError(
                f"{message} requires CXR protocol 1.{minor}; "
                f"remote is 1.{self.remote_minor}"
            )

    async def _emit(self, callback_name: str, *args: Any) -> None:
        callback = getattr(self, callback_name)
        if callback is None:
            return
        try:
            await _maybe_await(callback(*args))
        except Exception:
            LOGGER.exception("CXR callback %s failed", callback_name)

    def _fail_pending(self, exc: Exception) -> None:
        futures: list[asyncio.Future[Any]] = [
            *self._response_waiters.values(),
            *self._client_list_waiters.values(),
            *self._remove_client_waiters.values(),
        ]
        if self._auth_future is not None:
            futures.append(self._auth_future)
        for future in futures:
            if not future.done():
                future.set_exception(exc)
        self._response_waiters.clear()
        self._client_list_waiters.clear()
        self._remove_client_waiters.clear()


def _parse_client_list(caps: Caps) -> list[ClientInfo]:
    result: list[ClientInfo] = []
    for index in range(len(caps)):
        info = caps.get_caps(index)
        result.append(
            ClientInfo(
                status=info.get_int32(0),
                mac=info.get_string(1),
                custom_info=info.get_string(2),
            )
        )
    return result


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


__all__ = [
    "ARTC_FRAME_CHUNK_SIZE",
    "AUDIO_STREAM_CHUNK_SIZE",
    "AuthResult",
    "AudioRecordParam",
    "AuthenticationError",
    "CXR_CMD_ACTIVE_NOTIFY",
    "CXR_CMD_ACTIVE_REQ",
    "CXR_CMD_ARTC_FRAME_LAST",
    "CXR_CMD_ARTC_FRAME_START",
    "CXR_CMD_ARTC_FRAME_TRANSFER",
    "CXR_CMD_AUDIO_STREAM",
    "CXR_CMD_AUDIO_STREAM_FINISH",
    "CXR_CMD_AUTH_REQ",
    "CXR_CMD_AUTH_RESP",
    "CXR_CMD_CHANGE_ROKID_ACCOUNT",
    "CXR_CMD_CLIENT_LIST_REQ",
    "CXR_CMD_CLIENT_LIST_RESP",
    "CXR_CMD_DISCONNECT",
    "CXR_CMD_NOTIFY",
    "CXR_CMD_REMOVE_CLIENT_REQ",
    "CXR_CMD_REMOVE_CLIENT_RESP",
    "CXR_CMD_REQUEST",
    "CXR_CMD_RESPONSE",
    "CXR_CMD_START_AUDIO_STREAM",
    "CXR_CMD_TRANSFER",
    "CXR_CMD_TRANSFER_LAST",
    "CXR_CMD_TRANSFER_START",
    "CXR_PROTO_MAJOR_VERSION",
    "CXR_PROTO_MINOR_VERSION",
    "CXRProtocol",
    "ClientInfo",
    "DEFAULT_MTU",
    "ProtocolError",
    "ProtocolStateError",
    "RequestTimeoutError",
    "TRANSFER_CHUNK_SIZE",
]
