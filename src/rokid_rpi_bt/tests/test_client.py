from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import AsyncMock

from rokid_rpi_bt.ble_bootstrap import DeviceCache, parse_bootstrap_caps
from rokid_rpi_bt.caps import Caps, CapsType
from rokid_rpi_bt.client import RokidGlassesClient


class RecordingProtocol:
    def __init__(
        self,
        minor: int = 12,
        *,
        photo_transfer_cmd: str = "Med_Take_Photo_CXR",
        photo_transfer_has_subcommand: bool = False,
    ) -> None:
        self.connected = True
        self.protocol_version = (1, minor)
        self.calls: list[tuple[str, Caps]] = []
        self.transfers: list[tuple[str, Caps, bytes]] = []
        self.active_calls: list[str] = []
        self.accounts: list[str] = []
        self.photo_transfer_cmd = photo_transfer_cmd
        self.photo_transfer_has_subcommand = photo_transfer_has_subcommand
        self.on_transfer = None

    async def request(
        self, cmd: str, args: Caps, timeout: float | None = None
    ) -> Caps:
        del timeout
        self.calls.append((cmd, args))
        return Caps().write_string("ok")

    async def send_request(
        self,
        cmd: str,
        args: Caps,
        *,
        req_id: int = 0,
    ) -> None:
        assert req_id == 0
        self.calls.append((cmd, args))
        if cmd == "Med":
            transfer_args = Caps()
            if self.photo_transfer_has_subcommand:
                transfer_args.write_string("Med_Take_Photo_CXR")
            transfer_args.write_string("result")
            await self.on_transfer(
                self.photo_transfer_cmd,
                transfer_args,
                b"photo-bytes",
            )

    async def send_transfer(
        self, cmd: str, args: Caps, payload: bytes
    ) -> None:
        self.transfers.append((cmd, args, payload))

    async def active(self, mac: str = "") -> None:
        self.active_calls.append(mac)

    async def change_rokid_account(self, account: str) -> None:
        self.accounts.append(account)

    async def close(self) -> None:
        self.connected = False


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_device_and_notification_payloads(self) -> None:
        protocol = RecordingProtocol()
        client = RokidGlassesClient(protocol)

        await client.get_glass_info()
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "Dev")
        self.assertEqual(args.type_at(0), CapsType.STRING)
        self.assertEqual(args.get_string(0), "Dev_GetGlassInfo")

        await client.set_brightness(9)
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "Dev")
        self.assertEqual(args.get_string(0), "Dev_GlassBrightness")
        self.assertEqual(args.type_at(1), CapsType.UINT32)
        self.assertEqual(args.get_uint32(1), 9)

        await client.set_volume(75)
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "Dev")
        self.assertEqual(args.get_string(0), "Dev_GlassSound")
        self.assertEqual(args.get_uint32(1), 75)

        await client.send_toast("Hello Pi", icon_type=3, play_tts=True)
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "Sys")
        self.assertEqual(args.get_string(0), "Msg_SendGlobalToast")
        message = json.loads(args.get_string(1))
        self.assertEqual(
            message,
            {
                "type": 3,
                "content": "Hello Pi",
                "autoLocalTts": True,
                "autoTts": True,
            },
        )

    async def test_custom_view_commands_do_not_wait_for_response(self) -> None:
        protocol = RecordingProtocol()
        protocol.request = AsyncMock(side_effect=ConnectionResetError)
        protocol.send_request = AsyncMock(wraps=protocol.send_request)
        client = RokidGlassesClient(protocol)

        for method, command, payload in (
            (client.open_custom_view, "Open_Custom_View", '{"text":"Hi"}'),
            (client.update_custom_view, "Update_Custom_View", '{"text":"Bye"}'),
            (client.close_custom_view, "Close_Custom_View", None),
        ):
            with self.subTest(command=command):
                protocol.send_request.reset_mock()
                result = await method() if payload is None else await method(payload)

                self.assertIsInstance(result, Caps)
                self.assertEqual(len(result), 0)
                cmd, args = protocol.calls[-1]
                self.assertEqual(cmd, "Custom_View")
                self.assertEqual(args.get_string(0), command)
                self.assertEqual(len(args), 1 if payload is None else 2)
                if payload is not None:
                    self.assertEqual(args.get_string(1), payload)
                protocol.send_request.assert_awaited_once_with(
                    "Custom_View", args, req_id=0
                )
                protocol.request.assert_not_awaited()

    async def test_photo_and_audio_command_layouts(self) -> None:
        protocol = RecordingProtocol()
        client = RokidGlassesClient(protocol)
        photo = await client.take_photo(640, 480, 90, timeout=1.0)
        self.assertEqual(photo, b"photo-bytes")
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "Med")
        self.assertEqual(args.get_string(0), "Med_Take_Photo_CXR")
        self.assertEqual(
            json.loads(args.get_string(1)),
            {"width": 640, "height": 480, "quality": 90},
        )

        await client.open_audio_record(
            codec=2,
            mode=3,
            intent="rpi-test",
            denoise_mode=1,
            dtln_aec=True,
            bf=True,
        )
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "CXRControl")
        self.assertEqual(args.get_string(0), "openAudioRecord2")
        self.assertEqual(args.get_uint32(1), 2)
        self.assertEqual(args.get_uint32(2), 3)
        self.assertEqual(args.get_string(3), "rpi-test")
        params = args.get_caps(4)
        self.assertEqual(params.get_int32(0), 1)
        self.assertTrue(params.get_bool(1))
        self.assertTrue(params.get_bool(2))

        await client.close_audio_record("rpi-test")
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "CXRControl")
        self.assertEqual(args.get_string(0), "closeAudioRecord")
        self.assertEqual(args.get_string(1), "rpi-test")

    async def test_photo_transfer_correlates_outer_cmd_and_subcommand(
        self,
    ) -> None:
        protocol = RecordingProtocol(
            photo_transfer_cmd="Med",
            photo_transfer_has_subcommand=True,
        )
        client = RokidGlassesClient(protocol)

        photo = await client.take_photo(timeout=1.0)

        self.assertEqual(photo, b"photo-bytes")

    async def test_photo_transfer_correlates_direct_subcommand(self) -> None:
        protocol = RecordingProtocol(photo_transfer_cmd="Med_Take_Photo_CXR")
        client = RokidGlassesClient(protocol)

        photo = await client.take_photo(timeout=1.0)

        self.assertEqual(photo, b"photo-bytes")

    async def test_audio_protocol_1_5_layout(self) -> None:
        protocol = RecordingProtocol(minor=5)
        client = RokidGlassesClient(protocol)
        await client.open_audio_record(
            codec=1,
            mode=2,
            intent="legacy",
            denoise_mode=2,
        )
        cmd, args = protocol.calls[-1]
        self.assertEqual(cmd, "CXRControl")
        self.assertEqual(args.get_string(0), "openAudioRecord")
        self.assertEqual(args.get_uint32(1), 3)
        self.assertEqual(args.get_string(2), "legacy")
        self.assertEqual(len(args.get_caps(3)), 0)
        self.assertEqual(args.get_caps(4).get_int32(0), 2)

    async def test_custom_stream_active_and_account(self) -> None:
        protocol = RecordingProtocol()
        client = RokidGlassesClient(protocol)
        command_args = Caps().write_string("x")
        await client.send_custom_cmd("Other", command_args)
        self.assertEqual(protocol.calls[-1], ("Other", command_args))
        await client.send_stream("Trans", command_args, b"payload")
        self.assertEqual(protocol.transfers, [("Trans", command_args, b"payload")])
        await client.active_connect("AA:BB:CC:DD:EE:FF")
        self.assertEqual(protocol.active_calls, ["AA:BB:CC:DD:EE:FF"])
        await client.change_rokid_account("account@example.com")
        self.assertEqual(protocol.accounts, ["account@example.com"])

    async def test_level_validation(self) -> None:
        client = RokidGlassesClient(RecordingProtocol())
        with self.assertRaises(ValueError):
            await client.set_brightness(-1)
        with self.assertRaises(ValueError):
            await client.set_volume(101)


class BootstrapTests(unittest.TestCase):
    def test_android_bootstrap_parser_and_cache(self) -> None:
        raw = (
            Caps()
            .write_string("00001101-0000-1000-8000-00805f9b34fb")
            .write_string("AA:BB:CC:DD:EE:FF")
            .write_string("user@rokid")
            .write_int32(3)
            .to_bytes()
        )
        device = parse_bootstrap_caps(raw, ble_mac="11-22-33-44-55-66")
        self.assertEqual(
            device.socket_uuid, "00001101-0000-1000-8000-00805f9b34fb"
        )
        self.assertEqual(device.classic_mac, "AA:BB:CC:DD:EE:FF")
        self.assertEqual(device.rokid_account, "user@rokid")
        self.assertEqual(device.glasses_type, 3)
        self.assertEqual(device.ble_mac, "11:22:33:44:55:66")

        with tempfile.TemporaryDirectory() as directory:
            cache = DeviceCache(f"{directory}/devices.json")
            cache.save_device(device)
            loaded = cache.get("11:22:33:44:55:66")
            self.assertEqual(loaded, device)

    def test_ios_mfi_six_field_bootstrap_layout(self) -> None:
        socket_uuid = "00001101-0000-1000-8000-00805f9b34fb"
        raw = (
            Caps()
            .write_uint32(1)
            .write_string(socket_uuid)
            .write_string("user@rokid")
            .write_int32(7)
            .write_uint32(0x10203)
            .write_string("AA:BB:CC:DD:EE:FF")
            .to_bytes()
        )
        messages: list[str] = []
        device = parse_bootstrap_caps(raw, logger=messages.append)
        self.assertEqual(device.socket_uuid, socket_uuid)
        self.assertEqual(device.classic_mac, "AA:BB:CC:DD:EE:FF")
        self.assertEqual(device.rokid_account, "user@rokid")
        self.assertEqual(device.glasses_type, 7)
        self.assertTrue(messages)

    def test_ios_mfi_optional_fields_and_mac_fallback(self) -> None:
        socket_uuid = "00001101-0000-1000-8000-00805f9b34fb"
        raw = (
            Caps()
            .write_uint32(1)
            .write_string(socket_uuid)
            .to_bytes()
        )

        device = parse_bootstrap_caps(raw, logger=lambda _: None)

        self.assertEqual(device.socket_uuid, socket_uuid)
        self.assertEqual(device.classic_mac, "")
        self.assertEqual(device.rokid_account, "")
        self.assertEqual(device.glasses_type, 0)


if __name__ == "__main__":
    unittest.main()
