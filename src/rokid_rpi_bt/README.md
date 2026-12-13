# Rokid Glasses Bluetooth SDK for Raspberry Pi / Ubuntu 24.04

This package talks directly to Rokid Glasses from Raspberry Pi over Classic
Bluetooth RFCOMM. It includes the Rokid Caps v5 codec, the CXR 1.12 client
protocol engine, BLE bootstrap discovery, BlueZ D-Bus and direct RFCOMM
transports, an async Python API, and the `rokid-bt` command-line tool.

本包让 Raspberry Pi 通过经典蓝牙 RFCOMM 直接连接 Rokid 眼镜，不依赖 Android
手机。包含 Caps v5 编解码、CXR 1.12 客户端协议、BLE 引导信息读取、BlueZ
D-Bus/RFCOMM 传输、异步 Python API 与 `rokid-bt` 命令行工具。

## Requirements / 环境要求

- Raspberry Pi with a working Bluetooth adapter
- Ubuntu 24.04 or Raspberry Pi OS based on Ubuntu 24.04
- BlueZ 5.72+ (the Ubuntu 24.04 default)
- Python 3.10+
- Rokid Glasses already paired and trusted by BlueZ

The Pi's adapter must support Classic Bluetooth RFCOMM. BLE alone is enough to
read the bootstrap record, but it is not enough to carry the CXR byte stream.

树莓派的蓝牙适配器必须支持经典蓝牙 RFCOMM。BLE 只能读取连接引导信息，CXR
数据流仍需要经典蓝牙。

## Install / 安装

Copy or clone this directory to the Pi, then run:

```bash
cd rokid_rpi_bt
chmod +x scripts/setup_ubuntu24_rpi.sh
./scripts/setup_ubuntu24_rpi.sh
```

After logging out and back in:

```bash
cd rokid_rpi_bt
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For tests:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

## Pair and trust / 配对与信任

The glasses must be paired with BlueZ before the RFCOMM transport can connect.
The pairing address is usually the Classic Bluetooth MAC returned by
`rokid-bt bootstrap`.

```bash
bluetoothctl
power on
agent on
default-agent
scan on
pair AA:BB:CC:DD:EE:FF
trust AA:BB:CC:DD:EE:FF
connect AA:BB:CC:DD:EE:FF
scan off
quit
```

You can also inspect it with:

```bash
bluetoothctl info AA:BB:CC:DD:EE:FF
```

Do not use the BLE address as the Classic address unless the bootstrap record
reports that they are identical.

## Discover and bootstrap / 发现与引导

Scan for the BLE service `00009100-0000-1000-8000-00805f9b34fb`:

```bash
rokid-bt scan --timeout 8
rokid-bt scan --all --name Rokid
```

Read characteristic `00009301-0000-1000-8000-00805f9b34fb` to obtain the
Classic MAC, RFCOMM service UUID, Rokid account, and glasses type:

```bash
rokid-bt bootstrap <BLE_MAC> --save
rokid-bt info --ble <BLE_MAC>
```

`--save` stores the record in
`~/.config/rokid-bt/devices.json`. If the BLE service is no longer advertised
after pairing, connect using the saved Classic details:

```bash
rokid-bt info \
  --mac AA:BB:CC:DD:EE:FF \
  --uuid 00001101-0000-1000-8000-00805f9b34fb
```

## CLI / 命令行

Transport options are available on every connected command:

```text
--transport auto|dbus|bluez|socket
--channel N
```

Examples:

```bash
rokid-bt brightness 8 --ble <BLE_MAC>
rokid-bt brightness 8 --mac AA:BB:CC:DD:EE:FF --uuid <UUID>

rokid-bt volume 70 --ble <BLE_MAC>
rokid-bt toast --text "Hello from Raspberry Pi" --tts --ble <BLE_MAC>

rokid-bt photo \
  --out photo.webp --width 1280 --height 720 --quality 80 \
  --ble <BLE_MAC>

rokid-bt audio \
  --out record.pcm --duration 5 --codec 1 --mode 1 --intent rpi \
  --ble <BLE_MAC>

rokid-bt custom-view --layout layout.json --ble <BLE_MAC>
rokid-bt custom-view --layout update.json --update --ble <BLE_MAC>

rokid-bt shell --ble <BLE_MAC>
```

The `audio` file is stream bytes as supplied by the glasses. With the default
codec `1`, it is PCM; choose codec `2` for Ogg Opus. The CLI does not transcode.

`audio` 命令原样写出眼镜发送的音频字节。默认 codec `1` 是 PCM，codec `2`
是 Ogg Opus，命令行不做转码。

## Python API / Python 接口

All network operations are asynchronous:

```python
import asyncio
from rokid_rpi_bt import RokidGlassesClient


async def main() -> None:
    client = RokidGlassesClient()
    try:
        await client.connect_via_ble("<BLE_MAC>", transport_mode="auto")

        info = await client.get_glass_info()
        print(info.to_python())

        await client.set_brightness(8)
        await client.set_volume(70)
        await client.send_toast("Hello Pi", play_tts=False)

        photo = await client.take_photo(1280, 720, 80)
        with open("photo.webp", "wb") as output:
            output.write(photo)
    finally:
        await client.disconnect()


asyncio.run(main())
```

Connect by known Classic details:

```python
await client.connect_direct(
    "AA:BB:CC:DD:EE:FF",
    "<RFCOMM_SERVICE_UUID>",
    channel=None,
    transport_mode="dbus",
)
```

Receive notifications and streaming data at protocol level:

```python
from rokid_rpi_bt import CXRProtocol

protocol: CXRProtocol = client.protocol

def on_notify(command: str, args) -> None:
    print(command, args.to_python())

async def on_audio_start(stream_id, codec, channels, intent, args) -> None:
    print("audio", stream_id, codec, channels, intent)

protocol.on_notify = on_notify
protocol.on_audio_start = on_audio_start
```

## Transport behavior / 传输策略

- `auto`: tries BlueZ D-Bus first on Linux, then the direct RFCOMM path.
- `dbus` / `bluez`: registers a temporary BlueZ `Profile1` client,
  calls `Device1.ConnectProfile(socket_uuid)`, and wraps the FD passed to
  `NewConnection`.
- `socket`: opens `AF_BLUETOOTH`/`BTPROTO_RFCOMM` directly. Supply `--channel`;
  otherwise `sdptool` is used to resolve it.

Use `bluez` for stock Ubuntu 24.04. It does not require `bluetoothd --compat`.
Classic `sdptool` is deprecated on some distributions, so keep it as a fallback.

Ubuntu 24.04 默认优先使用 `bluez`/D-Bus。直接 socket 模式需要明确的 RFCOMM
channel，或系统仍提供 `sdptool`。

## Troubleshooting / 排错

Check the adapter and service:

```bash
systemctl status bluetooth.service
journalctl -u bluetooth.service -b --no-pager
bluetoothctl show
bluetoothctl info AA:BB:CC:DD:EE:FF
```

If `org.bluez.Error.NotReady` appears, power the adapter on. If access is
denied, confirm the user is in the `bluetooth` group and log in again. If the
device is not trusted, pair and trust it with `bluetoothctl`. If auto mode
fails, retry with `--transport bluez`/`dbus`, then `--transport socket
--channel N`.

`org.bluez.Error.NotReady` 通常表示适配器未上电；权限错误请检查 `bluetooth`
用户组并重新登录；连接失败时先确认设备已 `pair` 和 `trust`。

## Wire compatibility / 协议兼容性

- Caps header: big-endian `uint32(total_size)` + one-byte version `5`.
- Descriptor: ULEB128 member count, then one ASCII type tag per member.
- Integers: signed/unsigned LEB128. Floats: little-endian IEEE-754.
- Strings/binary: ULEB128 byte length + bytes. Nested Caps: complete Caps frame.
- CXR protocol: client version `1.12`, command IDs at Caps index 0.
- Outer RFCOMM writes: fragmented at 500 bytes.
- CXR Transfer payload capsules: 480 bytes.
- ARTC frame payload capsules: 490 bytes.
- Audio layout versions: `<1.4`, `1.4-1.5`, and `>=1.6`, with timestamp and
  channel fields at `>=1.7` and `>=1.8` respectively.

The implementation was checked against the official `caps.cpp`, `leb128.h`,
`cxr-proto.h`, `artc-frame.h`, and `RGCxrProtocol.swift` files supplied in the
SDK documentation tree.
