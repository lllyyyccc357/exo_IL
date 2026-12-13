from __future__ import annotations

import asyncio
import unittest

from rokid_rpi_bt.client import RokidGlassesClient
from rokid_rpi_bt.caps import Caps, CapsType, parse_stream
from rokid_rpi_bt.protocol import (
    CXR_CMD_ACTIVE_NOTIFY,
    CXR_CMD_ACTIVE_REQ,
    CXR_CMD_ARTC_FRAME_LAST,
    CXR_CMD_ARTC_FRAME_START,
    CXR_CMD_ARTC_FRAME_TRANSFER,
    CXR_CMD_AUDIO_STREAM,
    CXR_CMD_AUDIO_STREAM_FINISH,
    CXR_CMD_AUTH_REQ,
    CXR_CMD_AUTH_RESP,
    CXR_CMD_CHANGE_ROKID_ACCOUNT,
    CXR_CMD_CLIENT_LIST_REQ,
    CXR_CMD_CLIENT_LIST_RESP,
    CXR_CMD_NOTIFY,
    CXR_CMD_REMOVE_CLIENT_REQ,
    CXR_CMD_REMOVE_CLIENT_RESP,
    CXR_CMD_REQUEST,
    CXR_CMD_RESPONSE,
    CXR_CMD_START_AUDIO_STREAM,
    CXR_CMD_TRANSFER,
    CXR_CMD_TRANSFER_LAST,
    CXR_CMD_TRANSFER_START,
    CXRProtocol,
    AuthenticationError,
    AuthResult,
    RequestTimeoutError,
)
from rokid_rpi_bt.transport import MockLoopbackTransport


class CapsReader:
    def __init__(self, transport: MockLoopbackTransport) -> None:
        self.transport = transport
        self.buffer = bytearray()

    async def read(self, timeout: float = 1.0) -> Caps:
        async def _read() -> Caps:
            while True:
                caps, consumed = parse_stream(self.buffer)
                if caps is not None:
                    del self.buffer[:consumed]
                    return caps
                chunk = await self.transport.recv(4096)
                if not chunk:
                    raise EOFError("transport closed")
                self.buffer.extend(chunk)

        return await asyncio.wait_for(_read(), timeout)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client_transport, self.server_transport = (
            MockLoopbackTransport.pair()
        )
        await self.client_transport.connect()
        await self.server_transport.connect()
        self.protocol = CXRProtocol(
            self.client_transport, request_timeout=1.0
        )
        await self.protocol.start(connect_transport=False)
        self.server_reader = CapsReader(self.server_transport)

    async def asyncTearDown(self) -> None:
        await self.protocol.close()

    async def test_client_commands_without_responses(self) -> None:
        client = RokidGlassesClient(self.protocol)
        for method, value, outer, command in (
            (client.send_toast, "toast", "Sys", "Msg_SendGlobalToast"),
            (client.send_global_msg, "message", "Sys", "Msg_SendGlobalMsg"),
            (client.send_tts, "speech", "Sys", "Msg_SendGlobalLocalTtsMsg"),
            (client.set_brightness, 50, "Dev", "Dev_GlassBrightness"),
            (client.set_volume, 60, "Dev", "Dev_GlassSound"),
        ):
            with self.subTest(command=command):
                result = await asyncio.wait_for(method(value), 0.5)
                self.assertIsInstance(result, Caps)
                self.assertEqual(len(result), 0)
                packet = await self.server_reader.read()
                self.assertEqual(packet.get_uint32(0), CXR_CMD_REQUEST)
                self.assertEqual(packet.get_uint32(1), 0)
                self.assertEqual(packet.get_string(2), outer)
                self.assertEqual(packet.get_caps(3).get_string(0), command)
                self.assertFalse(self.protocol._response_waiters)

    async def test_client_photo_optional_response(self) -> None:
        client = RokidGlassesClient(self.protocol, request_timeout=0.01)
        sender = CXRProtocol(self.server_transport)
        payload = b"RIFF" + b"x" * 42474
        for response_order in ("none", "before", "after"):
            with self.subTest(response_order=response_order):
                photo = asyncio.create_task(client.take_photo(timeout=1.0))
                packet = await self.server_reader.read()
                self.assertEqual(packet.get_uint32(0), CXR_CMD_REQUEST)
                self.assertEqual(packet.get_string(2), "Med")
                self.assertEqual(packet.get_caps(3).get_string(0), "Med_Take_Photo_CXR")
                if response_order == "before":
                    await sender.response(packet.get_uint32(1), Caps())
                # Transfer may arrive after the ordinary response timeout.
                await asyncio.sleep(0.02)
                await sender.send_transfer(
                    "Med", Caps().write_string("Med_Take_Photo_CXR"), payload
                )
                if response_order == "after":
                    await sender.response(packet.get_uint32(1), Caps())
                self.assertEqual(await photo, payload)
                self.assertFalse(client._transfer_waiters)
                self.assertFalse(self.protocol._response_waiters)

    async def test_client_photo_timeout_and_cancellation_cleanup(self) -> None:
        client = RokidGlassesClient(self.protocol)
        with self.assertRaises(asyncio.TimeoutError):
            await client.take_photo(timeout=0.01)
        await self.server_reader.read()
        self.assertFalse(client._transfer_waiters)
        photo = asyncio.create_task(client.take_photo())
        await self.server_reader.read()
        photo.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await photo
        self.assertFalse(client._transfer_waiters)
        self.assertFalse(self.protocol._response_waiters)

    async def test_client_photo_send_failure_cleanup(self) -> None:
        client = RokidGlassesClient(self.protocol)
        await self.protocol.close()
        with self.assertRaises(RuntimeError):
            await client.take_photo()
        self.assertFalse(client._transfer_waiters)

    async def _authenticate(self, minor: int = 12) -> None:
        client_auth = asyncio.create_task(
            self.protocol.authenticate(
                "00001101-0000-1000-8000-00805f9b34fb",
                "RaspberryPi-test",
            )
        )
        packet = await self.server_reader.read()
        self.assertEqual(packet.get_uint32(0), CXR_CMD_AUTH_REQ)
        self.assertEqual(packet.get_uint32(1), 1)
        self.assertEqual(packet.get_uint32(2), 12)
        self.assertEqual(
            packet.get_string(3),
            "00001101-0000-1000-8000-00805f9b34fb",
        )
        self.assertEqual(packet.type_at(4), CapsType.UINT64)
        self.assertGreater(packet.get_uint64(4), 0)
        self.assertEqual(packet.get_uint32(5), 0)
        self.assertEqual(packet.get_string(6), "RaspberryPi-test")
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_AUTH_RESP)
            .write_uint32(1)
            .write_uint32(minor)
            .write_int32(1)
            .write_string("AA:BB:CC:DD:EE:FF")
            .to_bytes()
        )
        result = await client_auth
        self.assertTrue(result.accepted)
        self.assertTrue(result.active)
        self.assertEqual(self.protocol.protocol_version, (1, minor))
        self.assertTrue(self.protocol.authorized)

    async def test_auth_request_response_and_notify(self) -> None:
        notifications: list[tuple[str, Caps]] = []
        self.protocol.on_notify = (
            lambda cmd, args: notifications.append((cmd, args))
        )
        await self._authenticate()
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_NOTIFY)
            .write_string("Dev_BatteryChanged")
            .write_caps(Caps().write_int32(73))
            .to_bytes()
        )
        await asyncio.sleep(0)
        self.assertEqual(notifications[0][0], "Dev_BatteryChanged")
        self.assertEqual(notifications[0][1].get_int32(0), 73)

    async def test_request_correlation_and_mtu_fragmentation(self) -> None:
        await self._authenticate()
        request_task = asyncio.create_task(
            self.protocol.request(
                "Dev",
                Caps().write_string("Dev_GetGlassInfo"),
            )
        )
        request = await self.server_reader.read()
        self.assertEqual(request.get_uint32(0), CXR_CMD_REQUEST)
        req_id = request.get_uint32(1)
        self.assertGreater(req_id, 0)
        self.assertEqual(request.get_string(2), "Dev")
        self.assertEqual(
            request.get_caps(3).get_string(0), "Dev_GetGlassInfo"
        )
        response_args = Caps().write_string("Rokid Glasses")
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_RESPONSE)
            .write_uint32(req_id)
            .write_caps(response_args)
            .to_bytes()
        )
        response = await request_task
        self.assertEqual(response.get_string(0), "Rokid Glasses")
        self.assertTrue(
            all(len(chunk) <= 500 for chunk in self.client_transport.sent_chunks)
        )

    async def test_request_timeout(self) -> None:
        await self._authenticate()
        with self.assertRaises(RequestTimeoutError):
            await self.protocol.request(
                "Dev",
                Caps().write_string("Dev_GetGlassInfo"),
                timeout=0.05,
            )

    async def test_rejected_authentication(self) -> None:
        auth_task = asyncio.create_task(
            self.protocol.authenticate(
                "00001101-0000-1000-8000-00805f9b34fb",
                "RaspberryPi-test",
            )
        )
        await self.server_reader.read()
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_AUTH_RESP)
            .write_uint32(1)
            .write_uint32(12)
            .write_int32(-2)
            .write_string("")
            .to_bytes()
        )
        with self.assertRaises(AuthenticationError):
            await auth_task
        self.assertFalse(self.protocol.authorized)

    def test_auth_result_active_flag_uses_protocol_ret_code(self) -> None:
        active = AuthResult(1, 1, 12, "AA:BB:CC:DD:EE:FF")
        inactive = AuthResult(0, 1, 12, "AA:BB:CC:DD:EE:FF")

        self.assertTrue(active.active)
        self.assertTrue(active.accepted)
        self.assertFalse(inactive.active)
        self.assertTrue(inactive.accepted)

    async def test_client_list_remove_client_and_account_change(self) -> None:
        await self._authenticate()
        list_task = asyncio.create_task(self.protocol.get_client_list())
        list_request = await self.server_reader.read()
        self.assertEqual(list_request.get_uint32(0), CXR_CMD_CLIENT_LIST_REQ)
        list_id = list_request.get_uint32(1)
        clients = Caps()
        clients.write_caps(
            Caps()
            .write_int32(1)
            .write_string("AA:BB:CC:DD:EE:01")
            .write_string("phone")
        )
        clients.write_caps(
            Caps()
            .write_int32(0)
            .write_string("AA:BB:CC:DD:EE:02")
            .write_string("tablet")
        )
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_CLIENT_LIST_RESP)
            .write_uint32(list_id)
            .write_caps(clients)
            .to_bytes()
        )
        client_list = await list_task
        self.assertEqual(
            [(item.status, item.mac, item.custom_info) for item in client_list],
            [
                (1, "AA:BB:CC:DD:EE:01", "phone"),
                (0, "AA:BB:CC:DD:EE:02", "tablet"),
            ],
        )

        remove_task = asyncio.create_task(
            self.protocol.remove_client("AA:BB:CC:DD:EE:02")
        )
        remove_request = await self.server_reader.read()
        self.assertEqual(
            remove_request.get_uint32(0), CXR_CMD_REMOVE_CLIENT_REQ
        )
        remove_id = remove_request.get_uint32(1)
        self.assertEqual(
            remove_request.get_string(2), "AA:BB:CC:DD:EE:02"
        )
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_REMOVE_CLIENT_RESP)
            .write_uint32(remove_id)
            .write_int32(0)
            .write_string("AA:BB:CC:DD:EE:02")
            .to_bytes()
        )
        self.assertEqual(
            await remove_task, (0, "AA:BB:CC:DD:EE:02")
        )

        await self.protocol.change_rokid_account("account@example.com")
        account_request = await self.server_reader.read()
        self.assertEqual(
            account_request.get_uint32(0), CXR_CMD_CHANGE_ROKID_ACCOUNT
        )
        self.assertEqual(
            account_request.get_string(1), "account@example.com"
        )

    async def test_large_transfer_send_and_receive(self) -> None:
        await self._authenticate()
        payload = bytes(range(256)) * 200  # 51,200 bytes
        args = Caps().write_string("photo-args")
        await self.protocol.send_transfer("Med_Take_Photo_CXR", args, payload)

        start = await self.server_reader.read()
        self.assertEqual(start.get_uint32(0), CXR_CMD_TRANSFER_START)
        self.assertEqual(start.get_uint32(1), len(payload))
        self.assertEqual(start.get_string(2), "Med_Take_Photo_CXR")
        self.assertEqual(start.get_caps(3).get_string(0), "photo-args")
        received = bytearray()
        last_command = None
        while len(received) < len(payload):
            chunk_packet = await self.server_reader.read()
            last_command = chunk_packet.get_uint32(0)
            self.assertIn(last_command, (CXR_CMD_TRANSFER, CXR_CMD_TRANSFER_LAST))
            chunk = chunk_packet.get_bytes(1)
            self.assertLessEqual(len(chunk), 480)
            received.extend(chunk)
        self.assertEqual(last_command, CXR_CMD_TRANSFER_LAST)
        self.assertEqual(bytes(received), payload)
        self.assertTrue(
            all(len(chunk) <= 500 for chunk in self.client_transport.sent_chunks)
        )

        transfer_result: list[tuple[str, Caps, bytes]] = []
        self.protocol.on_transfer = (
            lambda cmd, transfer_args, data: transfer_result.append(
                (cmd, transfer_args, data)
            )
        )
        await self.server_transport.send(
            Caps()
            .write_uint32(CXR_CMD_TRANSFER_START)
            .write_uint32(len(payload))
            .write_string("Med_PhotoResult")
            .write_caps(Caps().write_int32(1))
            .to_bytes()
        )
        for offset in range(0, len(payload), 480):
            chunk = payload[offset : offset + 480]
            is_last = offset + len(chunk) == len(payload)
            await self.server_transport.send(
                Caps()
                .write_uint32(
                    CXR_CMD_TRANSFER_LAST if is_last else CXR_CMD_TRANSFER
                )
                .write_bytes(chunk)
                .to_bytes()
            )
        for _ in range(100):
            if transfer_result:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(transfer_result[0][0], "Med_PhotoResult")
        self.assertEqual(transfer_result[0][1].get_int32(0), 1)
        self.assertEqual(transfer_result[0][2], payload)

    async def test_audio_stream_and_active_status_callbacks(self) -> None:
        await self._authenticate()
        events: list[tuple] = []
        self.protocol.on_audio_start = (
            lambda stream_id, codec, channels, intent, args: events.append(
                ("start", stream_id, codec, channels, intent, args)
            )
        )
        self.protocol.on_audio_data = (
            lambda stream_id, data, timestamp: events.append(
                ("data", stream_id, data, timestamp)
            )
        )
        self.protocol.on_audio_finish = (
            lambda stream_id: events.append(("finish", stream_id))
        )
        self.protocol.on_active_status = (
            lambda status, mac, info: events.append(
                ("active", status, mac, info)
            )
        )
        await self.server_transport.send(
            (
                Caps()
                .write_uint32(CXR_CMD_START_AUDIO_STREAM)
                .write_uint32(2)
                .write_string("record")
                .write_caps(Caps())
                .write_uint32(7)
                .write_uint32(1)
                .write_uint32(1)
            ).to_bytes()
        )
        await self.server_transport.send(
            (
                Caps()
                .write_uint32(CXR_CMD_AUDIO_STREAM)
                .write_bytes(b"\x01\x02\x03")
                .write_uint32(7)
                .write_uint64(123456)
            ).to_bytes()
        )
        await self.server_transport.send(
            (
                Caps()
                .write_uint32(CXR_CMD_AUDIO_STREAM_FINISH)
                .write_uint32(7)
            ).to_bytes()
        )
        await self.server_transport.send(
            (
                Caps()
                .write_uint32(CXR_CMD_ACTIVE_NOTIFY)
                .write_int32(1)
                .write_string("AA:BB:CC:DD:EE:FF")
                .write_string("RPi")
            ).to_bytes()
        )
        for _ in range(100):
            if any(event[0] == "active" for event in events):
                break
            await asyncio.sleep(0.01)
        self.assertEqual(events[0][0:5], ("start", 7, 1, 1, "record"))
        self.assertEqual(events[1], ("data", 7, b"\x01\x02\x03", 123456))
        self.assertEqual(events[2], ("finish", 7))
        self.assertEqual(events[3], ("active", 1, "AA:BB:CC:DD:EE:FF", "RPi"))

        active_task = asyncio.create_task(self.protocol.active("AA:BB:CC:DD:EE:FF"))
        active_request = await self.server_reader.read()
        await active_task
        self.assertEqual(active_request.get_uint32(0), CXR_CMD_ACTIVE_REQ)
        self.assertGreater(active_request.get_uint64(1), 0)
        self.assertEqual(active_request.get_string(2), "AA:BB:CC:DD:EE:FF")

    async def test_audio_stream_send_layout_and_3200_byte_chunks(self) -> None:
        await self._authenticate()
        await self.protocol.start_audio_stream(
            5,
            2,
            channels=1,
            intent="record",
            args=Caps().write_int32(8),
            origin_codec=1,
        )
        start = await self.server_reader.read()
        self.assertEqual(start.get_uint32(0), CXR_CMD_START_AUDIO_STREAM)
        self.assertEqual(start.get_uint32(1), 2)
        self.assertEqual(start.get_string(2), "record")
        self.assertEqual(start.get_caps(3).get_int32(0), 8)
        self.assertEqual(start.get_uint32(4), 5)
        self.assertEqual(start.get_uint32(5), 1)
        self.assertEqual(start.get_uint32(6), 1)

        payload = bytes(range(256)) * 28  # 7,168 bytes
        await self.protocol.send_audio_stream(5, payload, timestamp=9876)
        chunks = []
        for _ in range(3):
            packet = await self.server_reader.read()
            self.assertEqual(packet.get_uint32(0), CXR_CMD_AUDIO_STREAM)
            self.assertEqual(packet.get_uint32(2), 5)
            self.assertEqual(packet.get_uint64(3), 9876)
            chunks.append(packet.get_bytes(1))
        self.assertEqual([len(chunk) for chunk in chunks], [3200, 3200, 768])
        self.assertEqual(b"".join(chunks), payload)

        await self.protocol.finish_audio_stream(5)
        finish = await self.server_reader.read()
        self.assertEqual(finish.get_uint32(0), CXR_CMD_AUDIO_STREAM_FINISH)
        self.assertEqual(finish.get_uint32(1), 5)

    async def test_artc_frame_reassembly(self) -> None:
        await self._authenticate()
        received: list[tuple[bytes, int, int, int]] = []
        self.protocol.on_artc_frame = (
            lambda data, key, timestamp, send_time: received.append(
                (data, key, timestamp, send_time)
            )
        )
        payload = bytes(range(256)) * 5
        await self.server_transport.send(
            (
                Caps()
                .write_uint32(CXR_CMD_ARTC_FRAME_START)
                .write_uint32(len(payload))
                .write_uint32(9)
                .write_uint64(111)
                .write_uint64(222)
            ).to_bytes()
        )
        for offset in range(0, len(payload), 490):
            chunk = payload[offset : offset + 490]
            is_last = offset + len(chunk) == len(payload)
            await self.server_transport.send(
                Caps()
                .write_uint32(
                    CXR_CMD_ARTC_FRAME_LAST
                    if is_last
                    else CXR_CMD_ARTC_FRAME_TRANSFER
                )
                .write_bytes(chunk)
                .to_bytes()
            )
        for _ in range(100):
            if received:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(received, [(payload, 9, 111, 222)])


if __name__ == "__main__":
    unittest.main()

