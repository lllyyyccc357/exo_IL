"""Command-line interface for the Rokid Raspberry Pi Bluetooth SDK."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import logging
from pathlib import Path
import shlex
import sys
from typing import Any, Sequence

from .ble_bootstrap import DeviceCache, bootstrap_device, scan_devices
from .caps import Caps
from .client import RokidGlassesClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rokid-bt",
        description="Control Rokid Glasses over Bluetooth from Raspberry Pi.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="enable diagnostic logging"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="scan for BLE bootstrap service")
    scan.add_argument("--timeout", type=float, default=8.0)
    scan.add_argument("--all", action="store_true", dest="all_devices")
    scan.add_argument(
        "--name",
        help="case-insensitive device name substring filter",
    )

    bootstrap = subparsers.add_parser(
        "bootstrap", help="read classic connection details over BLE"
    )
    bootstrap.add_argument("ble_mac")
    bootstrap.add_argument("--save", action="store_true")
    bootstrap.add_argument("--timeout", type=float, default=15.0)

    info = subparsers.add_parser("info", help="show glasses information")
    _add_connection_arguments(info)

    toast = subparsers.add_parser("toast", help="display a toast notification")
    toast.add_argument("--text", required=True)
    toast.add_argument("--icon-type", type=int, default=0)
    toast.add_argument("--tts", action="store_true")
    _add_connection_arguments(toast)

    brightness = subparsers.add_parser("brightness", help="set display brightness")
    brightness.add_argument("level", type=int)
    _add_connection_arguments(brightness)

    volume = subparsers.add_parser("volume", help="set speaker volume")
    volume.add_argument("level", type=int)
    _add_connection_arguments(volume)

    photo = subparsers.add_parser("photo", help="take a photo")
    photo.add_argument("--out", default="photo.webp")
    photo.add_argument("--width", type=int, default=1280)
    photo.add_argument("--height", type=int, default=720)
    photo.add_argument("--quality", type=int, default=80)
    photo.add_argument("--transfer-timeout", type=float, default=15.0)
    _add_connection_arguments(photo)

    audio = subparsers.add_parser("audio", help="record glasses microphone audio")
    audio.add_argument("--out", default="record.pcm")
    audio.add_argument("--duration", type=float, default=5.0)
    audio.add_argument("--codec", type=int, default=1)
    audio.add_argument("--mode", type=int, default=1)
    audio.add_argument("--intent", default="rpi")
    audio.add_argument("--denoise-mode", type=int, default=2)
    audio.add_argument("--dtln-aec", action="store_true")
    audio.add_argument("--bf", action="store_true")
    _add_connection_arguments(audio)

    custom = subparsers.add_parser("custom-view", help="open or update a custom view")
    custom.add_argument("--layout", required=True, help="JSON file to send")
    custom.add_argument("--update", action="store_true")
    _add_connection_arguments(custom)

    shell = subparsers.add_parser("shell", help="interactive command session")
    _add_connection_arguments(shell)
    return parser


def _add_connection_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("connection")
    target = group.add_mutually_exclusive_group(required=True)
    target.add_argument("--ble", metavar="BLE_MAC")
    target.add_argument("--mac", metavar="CLASSIC_MAC")
    parser.add_argument("--uuid", help="classic RFCOMM service UUID")
    parser.add_argument("--channel", type=int)
    parser.add_argument(
        "--transport",
        choices=("auto", "dbus", "bluez", "socket"),
        default="auto",
    )
    parser.add_argument(
        "--custom-info", default="RaspberryPi-Ubuntu24"
    )
    parser.add_argument("--connect-timeout", type=float, default=20.0)


async def run_command(args: argparse.Namespace) -> int:
    if args.command == "scan":
        results = await scan_devices(
            timeout=args.timeout,
            name_filter=args.name,
            all_devices=args.all_devices,
        )
        for item in results:
            services = ",".join(item.service_uuids)
            print(
                f"{item.address}\t{item.rssi if item.rssi is not None else '-'}"
                f"\t{item.name or '(unknown)'}\t{services}"
            )
        return 0
    if args.command == "bootstrap":
        device = await bootstrap_device(
            args.ble_mac,
            cache=DeviceCache(),
            save=args.save,
            timeout=args.timeout,
        )
        print(json.dumps(asdict(device), ensure_ascii=False, indent=2))
        return 0

    client = RokidGlassesClient()
    try:
        await _connect(client, args)
        if args.command == "info":
            _print_caps(await client.get_glass_info())
        elif args.command == "toast":
            await client.send_toast(args.text, args.icon_type, args.tts)
            print("toast sent")
        elif args.command == "brightness":
            await client.set_brightness(args.level)
            print(f"brightness set to {args.level}")
        elif args.command == "volume":
            await client.set_volume(args.level)
            print(f"volume set to {args.level}")
        elif args.command == "photo":
            payload = await client.take_photo(
                args.width,
                args.height,
                args.quality,
                timeout=args.transfer_timeout,
            )
            Path(args.out).write_bytes(payload)
            print(f"saved {len(payload)} bytes to {args.out}")
        elif args.command == "audio":
            await _record_audio(client, args)
        elif args.command == "custom-view":
            layout = Path(args.layout).read_text(encoding="utf-8")
            if args.update:
                await client.update_custom_view(layout)
                print("custom view updated")
            else:
                await client.open_custom_view(layout)
                print("custom view opened")
        elif args.command == "shell":
            await _shell(client)
        else:  # pragma: no cover - argparse prevents this
            raise ValueError(f"unknown command {args.command}")
    finally:
        await client.disconnect()
    return 0


async def _connect(client: RokidGlassesClient, args: argparse.Namespace) -> None:
    if args.ble:
        await client.connect_via_ble(
            args.ble,
            args.custom_info,
            transport_mode=args.transport,
            channel=args.channel,
            timeout=args.connect_timeout,
        )
        return
    if not args.uuid:
        raise SystemExit("--uuid is required with --mac")
    await client.connect_direct(
        args.mac,
        args.uuid,
        channel=args.channel,
        custom_info=args.custom_info,
        transport_mode=args.transport,
        timeout=args.connect_timeout,
    )


async def _record_audio(
    client: RokidGlassesClient, args: argparse.Namespace
) -> None:
    if client.protocol is None:
        raise RuntimeError("client protocol is unavailable")
    buffer = bytearray()

    def on_audio_data(
        stream_id: int, data: bytes, timestamp: int
    ) -> None:
        del stream_id, timestamp
        buffer.extend(data)

    client.protocol.on_audio_data = on_audio_data
    await client.open_audio_record(
        codec=args.codec,
        mode=args.mode,
        intent=args.intent,
        denoise_mode=args.denoise_mode,
        dtln_aec=args.dtln_aec,
        bf=args.bf,
    )
    try:
        await asyncio.sleep(args.duration)
    finally:
        await client.close_audio_record(args.intent)
        await asyncio.sleep(0.2)
    Path(args.out).write_bytes(buffer)
    print(f"saved {len(buffer)} audio bytes to {args.out}")


async def _shell(client: RokidGlassesClient) -> None:
    help_text = (
        "commands: info | toast TEXT [--tts] | brightness N | volume N | "
        "photo PATH | custom PATH | send CMD JSON | quit"
    )
    print(help_text)
    while True:
        try:
            line = await asyncio.to_thread(input, "rokid-bt> ")
        except EOFError:
            break
        parts = shlex.split(line)
        if not parts:
            continue
        command, *rest = parts
        try:
            if command in {"quit", "exit"}:
                break
            if command == "help":
                print(help_text)
            elif command == "info":
                _print_caps(await client.get_glass_info())
            elif command == "brightness" and rest:
                await client.set_brightness(int(rest[0]))
            elif command == "volume" and rest:
                await client.set_volume(int(rest[0]))
            elif command == "toast" and rest:
                play_tts = "--tts" in rest
                text = " ".join(item for item in rest if item != "--tts")
                await client.send_toast(text, play_tts=play_tts)
            elif command == "photo" and rest:
                payload = await client.take_photo()
                Path(rest[0]).write_bytes(payload)
                print(f"saved {len(payload)} bytes")
            elif command == "custom" and rest:
                layout = Path(rest[0]).read_text(encoding="utf-8")
                await client.open_custom_view(layout)
            elif command == "send" and len(rest) >= 2:
                args_json = json.loads(" ".join(rest[1:]))
                args = Caps()
                for value in args_json:
                    args.append(value)
                _print_caps(await client.request(rest[0], args))
            else:
                print(help_text)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)


def _print_caps(caps: Caps) -> None:
    print(json.dumps(_jsonable(caps.to_python()), ensure_ascii=False, indent=2))


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"binary_hex": value.hex()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return asyncio.run(run_command(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if args.verbose:
            logging.getLogger(__name__).exception("command failed")
        else:
            print(f"rokid-bt: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

