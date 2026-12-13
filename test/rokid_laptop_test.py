#!/usr/bin/env python3
"""Laptop live checks using the repository's unmodified Rokid SDK."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import sys

# Resolve relative to this file, so running from another directory also works.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'rokid_rpi_bt'))
from rokid_rpi_bt import BLE_SERVICE_UUID, DeviceCache, RokidGlassesClient
from rokid_rpi_bt import bootstrap_device, scan_devices


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be a finite positive number')
    return number


def build_parser():
    parser = argparse.ArgumentParser(description='Rokid Ubuntu 22.04 laptop live-test harness')
    commands = parser.add_subparsers(dest='command', required=True)
    scan = commands.add_parser('scan', help='scan for the Rokid BLE service')
    scan.add_argument('--timeout', type=positive_float, default=8.0)
    scan.add_argument('--all', dest='all_devices', action='store_true')
    scan.add_argument('--name', help='case-insensitive name substring')
    bootstrap = commands.add_parser('bootstrap', help='read Classic MAC and RFCOMM UUID')
    bootstrap.add_argument('ble_mac')
    bootstrap.add_argument('--save', action='store_true')
    bootstrap.add_argument('--timeout', type=positive_float, default=15.0)
    verify = commands.add_parser('verify', help='connect and run live checks')
    target = verify.add_mutually_exclusive_group(required=True)
    target.add_argument('--ble')
    target.add_argument('--mac')
    verify.add_argument('--uuid')
    verify.add_argument('--transport', choices=('auto', 'dbus', 'bluez', 'socket'), default='auto')
    verify.add_argument('--channel', type=int, choices=range(1, 31), metavar='1..30')
    verify.add_argument('--connect-timeout', type=positive_float, default=20.0)
    verify.add_argument('--request-timeout', type=positive_float, default=15.0)
    verify.add_argument('--toast', metavar='TEXT')
    verify.add_argument('--tts', action='store_true')
    verify.add_argument('--photo', type=Path)
    verify.add_argument('--audio', type=Path)
    verify.add_argument('--duration', type=positive_float, default=5.0)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'verify':
        if args.mac and not args.uuid:
            parser.error('--mac requires --uuid from bootstrap')
        if args.ble and args.uuid:
            parser.error('--uuid is only valid with --mac')
        if args.tts and args.toast is None:
            parser.error('--tts requires --toast TEXT')
        if args.channel is not None and args.transport in ('dbus', 'bluez'):
            parser.error('--channel applies only to auto/socket transport')
        if args.photo and args.audio and args.photo.resolve() == args.audio.resolve():
            parser.error('--photo and --audio must use different output paths')
    return args


def validate_webp(payload: bytes) -> None:
    """Check a nonempty RIFF/WEBP container, not full image decoding."""
    if len(payload) <= 12:
        raise ValueError('empty or truncated WebP payload')
    if payload[:4] != b'RIFF' or payload[8:12] != b'WEBP':
        raise ValueError('photo has no RIFF/WEBP header')
    if int.from_bytes(payload[4:8], 'little') != len(payload) - 8:
        raise ValueError('RIFF size does not match photo byte count')


def save_payload(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    count = path.write_bytes(payload)
    if count != len(payload) or path.stat().st_size == 0:
        raise OSError(f'incomplete or empty output: {path}')
    print(f'  saved {count} bytes: {path}')


async def record_audio(client, path, duration):
    protocol = client.protocol
    if protocol is None:
        raise RuntimeError('audio protocol unavailable')
    previous = protocol.on_audio_data
    buffer = bytearray()

    def on_audio_data(stream_id, data, timestamp):
        buffer.extend(data)

    protocol.on_audio_data = on_audio_data
    try:
        # Close even if opening partially succeeds and then raises.
        try:
            await client.open_audio_record(codec=1, mode=1, intent='laptop')
            await asyncio.sleep(duration)
        finally:
            await client.close_audio_record(intent='laptop')
            await asyncio.sleep(0.2)
    finally:
        protocol.on_audio_data = previous
    if not buffer:
        raise ValueError('no audio bytes received')
    save_payload(path, buffer)


async def verify(args):
    results = []

    async def step(name, operation):
        print(f'[{len(results) + 1}] {name} ...', flush=True)
        try:
            await operation()
        except Exception as exc:
            results.append((name, False))
            print(f'FAIL {name}: {type(exc).__name__}: {exc}', flush=True)
            return False
        results.append((name, True))
        print(f'PASS {name}', flush=True)
        return True

    client = RokidGlassesClient(request_timeout=args.request_timeout)

    async def connect():
        options = dict(custom_info='Laptop-Ubuntu22.04', transport_mode=args.transport,
                       channel=args.channel, timeout=args.connect_timeout)
        if args.ble:
            await client.connect_via_ble(args.ble, refresh_cache=True, **options)
        else:
            await client.connect_direct(args.mac, args.uuid, **options)

    async def info():
        response = await client.get_glass_info(timeout=args.request_timeout)
        print('  glass info:', response.to_python())

    async def photo():
        payload = await client.take_photo(timeout=args.request_timeout)
        validate_webp(payload)
        save_payload(args.photo, payload)

    try:
        if await step('connect/authenticate', connect):
            await step('get_glass_info', info)
            if args.toast is not None:
                await step('toast/TTS', lambda: client.send_toast(args.toast, play_tts=args.tts))
            if args.photo:
                await step('photo/WebP', photo)
            if args.audio:
                await step('audio/PCM', lambda: record_audio(client, args.audio, args.duration))
        else:
            print('SKIP device checks: connection failed')
    finally:
        await step('disconnect', client.disconnect)
        passed = sum(ok for _, ok in results)
        failed = len(results) - passed
        print(f'SUMMARY: {passed} PASS, {failed} FAIL')
    return 1 if any(not ok for _, ok in results) else 0


async def run_command(args):
    if args.command == 'verify':
        return await verify(args)
    if args.command == 'scan':
        print(f'Scanning {"all BLE devices" if args.all_devices else BLE_SERVICE_UUID} ...')
        devices = await scan_devices(timeout=args.timeout, name_filter=args.name,
                                     all_devices=args.all_devices)
        for device in devices:
            print(f'{device.address}\t{device.name or "(unknown)"}\tRSSI={device.rssi}'
                  f'\t{",".join(device.service_uuids)}')
        print(f'{"PASS" if devices else "FAIL"} scan: {len(devices)} matching device(s)')
        return 0 if devices else 1
    cache = DeviceCache()
    device = await bootstrap_device(args.ble_mac, cache=cache, save=args.save, timeout=args.timeout)
    if not device.classic_mac or not device.socket_uuid:
        raise ValueError('bootstrap did not return Classic MAC and RFCOMM UUID')
    print(json.dumps(dict(ble_mac=device.ble_mac, classic_mac=device.classic_mac,
                          socket_uuid=device.socket_uuid), indent=2))
    print('PASS bootstrap' + (f'; saved to {cache.path}' if args.save else ''))
    return 0


def main(argv=None):
    args = parse_args(argv)
    try:
        return asyncio.run(run_command(args))
    except KeyboardInterrupt:
        print('FAIL interrupted', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'FAIL {args.command}: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
