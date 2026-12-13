"""Offline tests: real SDK signatures, mocked Bluetooth operations."""
import asyncio
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, create_autospec, patch

from test import rokid_laptop_test as harness
from rokid_rpi_bt import Caps, DeviceInfo, RokidGlassesClient

WEBP = b'RIFF' + (16).to_bytes(4, 'little') + b'WEBPVP8 ' + (4).to_bytes(4, 'little') + b'data'


class ParsingTests(unittest.TestCase):
    def test_scan(self):
        args = harness.parse_args(['scan', '--timeout', '3', '--all', '--name', 'Rokid'])
        self.assertEqual((args.timeout, args.all_devices, args.name), (3, True, 'Rokid'))

    def test_bootstrap(self):
        args = harness.parse_args(['bootstrap', 'BLE', '--save'])
        self.assertEqual(args.ble_mac, 'BLE')
        self.assertTrue(args.save)

    def test_verify(self):
        for transport in ('auto', 'dbus', 'bluez', 'socket'):
            args = harness.parse_args(['verify', '--mac', 'MAC', '--uuid', 'UUID',
                                       '--transport', transport, '--toast', 'hello', '--tts',
                                       '--photo', 'x.webp', '--audio', 'x.pcm', '--duration', '2'])
            self.assertEqual(args.transport, transport)
            self.assertEqual(args.photo, Path('x.webp'))
            self.assertTrue(args.tts)
        self.assertEqual(harness.parse_args(['verify', '--ble', 'BLE', '--channel', '3']).channel, 3)

    def test_invalid_arguments(self):
        invalid = [[], ['verify'], ['verify', '--mac', 'MAC'],
                   ['verify', '--ble', 'BLE', '--mac', 'MAC'],
                   ['verify', '--ble', 'BLE', '--uuid', 'UUID'],
                   ['verify', '--ble', 'BLE', '--tts'],
                   ['verify', '--ble', 'BLE', '--channel', '0'],
                   ['verify', '--ble', 'BLE', '--transport', 'invalid'],
                   ['verify', '--ble', 'BLE', '--transport', 'dbus', '--channel', '1'],
                   ['verify', '--ble', 'BLE', '--photo', 'same', '--audio', './same']]
        invalid += [['scan', '--timeout', n] for n in ('0', '-1', 'nan', 'inf')]
        invalid += [['verify', '--ble', 'BLE', '--duration', '0']]
        for argv in invalid:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    harness.parse_args(argv)
                self.assertEqual(caught.exception.code, 2)


class WebPTests(unittest.TestCase):
    def test_container(self):
        harness.validate_webp(WEBP)

    def test_invalid(self):
        for payload in (b'', b'RIFF', b'RIFF\x04\x00\x00\x00WEBP', b'JPEG' + WEBP[4:],
                        WEBP[:8] + b'WAVE' + WEBP[12:], WEBP[:-1]):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                harness.validate_webp(payload)


class FlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = create_autospec(RokidGlassesClient, instance=True)
        self.previous_callback = object()
        self.client.protocol = SimpleNamespace(on_audio_data=self.previous_callback)
        self.client.get_glass_info.return_value = Caps().write_string('test glasses')
        self.client.take_photo.return_value = WEBP
        self.output = io.StringIO()

    async def run_verify(self, argv):
        with patch.object(harness, 'RokidGlassesClient', return_value=self.client), redirect_stdout(self.output):
            return await harness.verify(harness.parse_args(['verify'] + argv))

    async def test_ble_all_steps(self):
        async def emit_audio(**kwargs):
            self.client.protocol.on_audio_data(1, b'PCM data', 42)
        self.client.open_audio_record.side_effect = emit_audio
        with TemporaryDirectory() as folder, patch.object(harness.asyncio, 'sleep', new_callable=AsyncMock):
            photo, audio = Path(folder) / 'photo.webp', Path(folder) / 'audio.pcm'
            result = await self.run_verify(['--ble', 'BLE', '--toast', 'hello', '--tts',
                                            '--photo', str(photo), '--audio', str(audio)])
            self.assertEqual(photo.read_bytes(), WEBP)
            self.assertEqual(audio.read_bytes(), b'PCM data')
        self.assertEqual(result, 0)
        self.client.connect_via_ble.assert_awaited_once_with(
            'BLE', refresh_cache=True, custom_info='Laptop-Ubuntu22.04',
            transport_mode='auto', channel=None, timeout=20.0)
        self.client.get_glass_info.assert_awaited_once_with(timeout=15.0)
        self.client.send_toast.assert_awaited_once_with('hello', play_tts=True)
        self.client.open_audio_record.assert_awaited_once_with(codec=1, mode=1, intent='laptop')
        self.client.close_audio_record.assert_awaited_once_with(intent='laptop')
        self.assertIs(self.client.protocol.on_audio_data, self.previous_callback)
        self.client.disconnect.assert_awaited_once()
        self.assertIn('SUMMARY: 6 PASS, 0 FAIL', self.output.getvalue())

    async def test_direct(self):
        self.assertEqual(await self.run_verify(['--mac', 'MAC', '--uuid', 'UUID',
                                              '--transport', 'socket', '--channel', '7']), 0)
        self.client.connect_direct.assert_awaited_once_with(
            'MAC', 'UUID', custom_info='Laptop-Ubuntu22.04', transport_mode='socket',
            channel=7, timeout=20.0)
        self.client.connect_via_ble.assert_not_awaited()

    async def test_connection_failure_cleanup(self):
        self.client.connect_via_ble.side_effect = RuntimeError('offline')
        self.assertEqual(await self.run_verify(['--ble', 'BLE']), 1)
        self.client.get_glass_info.assert_not_awaited()
        self.client.disconnect.assert_awaited_once()
        self.assertIn('FAIL connect/authenticate', self.output.getvalue())

    async def test_info_failure_continues_optional_checks(self):
        self.client.get_glass_info.side_effect = TimeoutError('no response')
        self.assertEqual(await self.run_verify(['--ble', 'BLE', '--toast', 'hello']), 1)
        self.client.send_toast.assert_awaited_once()
        self.client.disconnect.assert_awaited_once()

    async def test_bad_photo_not_written(self):
        self.client.take_photo.return_value = b'not webp'
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.webp'
            self.assertEqual(await self.run_verify(['--ble', 'BLE', '--photo', str(path)]), 1)
            self.assertFalse(path.exists())

    async def test_empty_audio_and_open_failure_cleanup(self):
        for error in (None, RuntimeError('open failed')):
            self.client.open_audio_record.side_effect = error
            self.client.close_audio_record.reset_mock()
            with TemporaryDirectory() as folder, patch.object(harness.asyncio, 'sleep', new_callable=AsyncMock):
                path = Path(folder) / 'empty.pcm'
                self.assertEqual(await self.run_verify(['--ble', 'BLE', '--audio', str(path)]), 1)
                self.assertFalse(path.exists())
            self.client.close_audio_record.assert_awaited_once()
            self.assertIs(self.client.protocol.on_audio_data, self.previous_callback)

    async def test_disconnect_failure(self):
        self.client.disconnect.side_effect = RuntimeError('close failed')
        self.assertEqual(await self.run_verify(['--ble', 'BLE']), 1)
        self.assertIn('FAIL disconnect', self.output.getvalue())

    async def test_scan_forwarding(self):
        scan = AsyncMock(return_value=[SimpleNamespace(address='BLE', name='Rokid', rssi=-40,
                                                       service_uuids=(harness.BLE_SERVICE_UUID,))])
        with patch.object(harness, 'scan_devices', scan), redirect_stdout(self.output):
            result = await harness.run_command(harness.parse_args(['scan', '--all', '--name', 'Rokid']))
        self.assertEqual(result, 0)
        scan.assert_awaited_once_with(timeout=8.0, name_filter='Rokid', all_devices=True)

    async def test_bootstrap_forwarding(self):
        bootstrap = AsyncMock(return_value=DeviceInfo('BLE', 'MAC', 'UUID'))
        with patch.object(harness, 'bootstrap_device', bootstrap), redirect_stdout(self.output):
            result = await harness.run_command(harness.parse_args(['bootstrap', 'BLE', '--save']))
        self.assertEqual(result, 0)
        self.assertTrue(bootstrap.await_args.kwargs['save'])
        self.assertIn('"classic_mac": "MAC"', self.output.getvalue())


class ExitTests(unittest.TestCase):
    def test_command_exception_exit_code(self):
        with patch.object(harness, 'scan_devices', AsyncMock(side_effect=RuntimeError('no adapter'))), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            self.assertEqual(harness.main(['scan']), 1)


if __name__ == '__main__':
    unittest.main()
