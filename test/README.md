# Rokid 笔记本蓝牙实测

适用目标：Ubuntu 22.04、Python 3.10+、BlueZ 5.64。脚本直接导入仓库
`src/rokid_rpi_bt`，无需安装 SDK，也不修改其源码。原 SDK 文档的运行环境是
Ubuntu 24.04 / BlueZ 5.72+；本工具用于验证当前笔记本的兼容性，单元测试通过不代表实机已通过。
适配器必须同时支持 BLE 和经典蓝牙 RFCOMM。

## 准备

在仓库根目录执行（仅首次需要安装依赖）：

```bash
cd /home/lyc/Documents/exo_IL
sudo apt update
sudo apt install bluez python3-venv
python3 -m venv test/.venv
source test/.venv/bin/activate
python -m pip install 'bleak>=0.22' 'dbus-fast>=2.21'
bluetoothctl --version
bluetoothctl show
```

让眼镜进入可发现状态，避免手机占用连接。扫描并读取连接信息：

```bash
python3 test/rokid_laptop_test.py scan --timeout 10
python3 test/rokid_laptop_test.py scan --all --name Rokid
python3 test/rokid_laptop_test.py bootstrap BLE_MAC --save
```

将示例中的 `BLE_MAC`、`CLASSIC_MAC`、`RFCOMM_UUID` 替换为实测值。
默认扫描服务 `00009100-0000-1000-8000-00805f9b34fb`；`--all` 取消服务过滤，
`--name` 为忽略大小写的名称子串。无匹配设备返回 1。
`bootstrap` 读取 BLE 特征并打印 Classic MAC / RFCOMM UUID。
`--save` 使用 SDK 缓存：`${XDG_CONFIG_HOME:-~/.config}/rokid-bt/devices.json`。

用 bootstrap 返回的 **Classic MAC** 配对、信任，不要混用 BLE 地址：

```text
bluetoothctl
power on
agent on
default-agent
scan on
pair CLASSIC_MAC
trust CLASSIC_MAC
scan off
quit
```

## 验证

```bash
python3 test/rokid_laptop_test.py verify --ble BLE_MAC
python3 test/rokid_laptop_test.py verify --mac CLASSIC_MAC --uuid RFCOMM_UUID --transport dbus
python3 test/rokid_laptop_test.py verify --mac CLASSIC_MAC --uuid RFCOMM_UUID \
  --toast '笔记本测试' --tts --photo test/output/photo.webp \
  --audio test/output/audio.pcm --duration 5
```

每次都会连接、认证并调用 `get_glass_info`，随后执行指定的可选检查，最后断开连接。
`--ble` 强制重新读取 BLE 引导信息并更新 SDK 缓存；BLE 不再广播时可用 `--mac/--uuid`。
`--connect-timeout` 默认 20 秒，`--request-timeout` 默认 15 秒；录音时长必须大于零。
输出逐步 PASS/FAIL 和汇总；检查或清理失败返回 1，参数错误返回 2，中断返回 130。
连接失败跳过后续检查；其他检查失败后继续执行其余项目。

- `auto`：Linux 下先 D-Bus，失败再尝试 socket；指定 `--channel` 时直接走 socket。
- `dbus` / `bluez`：SDK 中是同一模式，使用 BlueZ Profile1 / ConnectProfile。
- `socket`：已知真实通道时加 `--channel N`（1–30），否则 SDK 调用 `sdptool` 解析。
  不要猜测通道；可用 `sdptool browse CLASSIC_MAC` 检查服务记录。

照片写入前检查非空、RIFF/WEBP 标识及 RIFF 长度；这不是完整图像解码验证。
录音默认 codec=1、mode=1，原样保存 PCM 字节，不生成 WAV 头、不转码；零字节判失败。
输出目录自动创建，同名文件覆盖。Toast/TTS 的 PASS 表示 API 调用成功，显示与发声仍需现场观察。

## 排错与离线测试

```bash
systemctl status bluetooth.service
rfkill list bluetooth
bluetoothctl info CLASSIC_MAC
journalctl -u bluetooth.service -b --no-pager
python3 -m unittest test/test_rokid_laptop_unit.py
```

遇到 NotReady 先检查蓝牙开关；连接失败检查配对、信任和手机占用。
BlueZ 5.64 上 D-Bus 失败时可单独试 `--transport socket --channel N`，保留具体错误输出。
权限错误检查系统 D-Bus/BlueZ 策略；不要直接用 sudo 运行整个 Python 工具。
离线测试使用 mock，不需要蓝牙硬件、bleak 或 dbus-fast。
