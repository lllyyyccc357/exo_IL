# 树莓派 4B CAN 扩展板 / USB-CAN 测试

Ubuntu Server 24.04 arm64，Python 3.10+ 标准库，无 ROS/python-can 依赖。
在仓库根目录运行。报告与合成数据均位于 `test/can/output/`。
`inspect` 和 `sniff` 不发送 CAN 帧，不自动 sudo、不修改系统；`loopback` 会发送测试帧，
请先在隔离台架上测试，断开电机或其使能电源。mock 是离线验证，不是实物验收。

## 1. 识别扩展板

```bash
python3 test/can/rpi_can_test.py inspect
```

检查 can*/vcan* 接口、ttyACM/ttyUSB、spidev、内核模块、config.txt 覆盖行和
`ip -details -statistics link show`。dmesg 权限不足会记录错误，其余检查仍继续。
配置行保留 `[pi4]`/`[all]` 条件，不能单凭“找到配置行”认定驱动已加载；还要查 include 文件。
SPI CAN 驱动占用片选后，对应 spidev 消失可以是正常现象。内建驱动也可能不出现在模块列表。

```bash
sudo apt-get install can-utils iproute2
ip -details -statistics link show can0
```

## 2. Pi 4B SPI HAT 配置（人工选择后执行）

先查板子型号、晶振丝印、CS 和 IRQ 接线；GPIO 使用 BCM 编号。
MCP2515 常见 8/12/16 MHz，不可随意试一个值；错误晶振会导致实际码率错误。
先备份，再编辑 Ubuntu 的 `/boot/firmware/config.txt`，在适用的 `[all]` 段添加对应配置，然后重启。

```bash
sudo cp /boot/firmware/config.txt /boot/firmware/config.txt.pre-can
sudoedit /boot/firmware/config.txt
sudo reboot
```

下面都是接线示例，**只选与你的实物一致的一组**；不同时启用占用相同片选的 overlay。
系统必须有对应 `.dtbo` 文件，先检查 `/boot/firmware/overlays/` 和本机 overlay README。

单路 MCP2515（常见 Waveshare / 兼容板；示例 CE0、IRQ25、16 MHz）：

```ini
[all]
dtparam=spi=on
dtoverlay=mcp2515-can0,oscillator=16000000,interrupt=25
```

8 MHz 板改 `oscillator=8000000`，12 MHz 改 `oscillator=12000000`。
双路 MCP2515（示例 CE0/CE1、IRQ25/24、均 16 MHz）：

```ini
[all]
dtparam=spi=on
dtoverlay=mcp2515-can0,oscillator=16000000,interrupt=25
dtoverlay=mcp2515-can1,oscillator=16000000,interrupt=24
```

标为 “2-CH CAN HAT” 的板子也可能是双 MCP2518FD，必须按芯片识别，不能套用 MCP2515。
MCP2517FD / MCP2518FD 使用 mcp251xfd，示例 CE0、IRQ25、40 MHz：

```ini
[all]
dtparam=spi=on
dtoverlay=mcp251xfd,spi0-0,interrupt=25,oscillator=40000000
# 若确有第二路 CE1/IRQ24，才加：
# dtoverlay=mcp251xfd,spi0-1,interrupt=24,oscillator=40000000
```

Seeed CAN-FD HAT 部分版本使用厂商 `seeed-can-fd-hat-*` overlay，按对应版本安装说明配置；
本机没有该 dtbo 时只加一行名称无效。MCP2515 和 mcp251xfd 参数以
[Raspberry Pi 官方 overlay 参考](https://github.com/raspberrypi/firmware/blob/master/boot/overlays/README)为准。

## 3. USB CANable2：先确认固件

SocketCAN/candleLight 固件：通常由 `gs_usb` 驱动直接出现 can0，不需要 SPI overlay：

```bash
sudo modprobe gs_usb
ip -details link show
```

SLCAN 固件：通常出现 ttyACM0/ttyUSB0，需要 slcand（不要同时让 ROS 串口驱动占用）：

```bash
sudo modprobe slcan
# -s8 = 1 Mbit/s；必须匹配实际总线。串口设备号按 inspect 结果替换。
sudo slcand -o -c -s8 -S 115200 /dev/ttyACM0 slcan0
sudo ip link set slcan0 up
python3 test/can/rpi_can_test.py sniff --interface slcan0 --duration-s 10
```

SLCAN 通常不支持控制器 `loopback on`，某些驱动也不返回本机发送确认，导致 echo 测试超时；
这不直接证明硬件损坏。用第二个已知良好适配器做收发交叉检查。
测试结束按实际 slcand 进程 PID 停止服务并将接口 down。

## 4. 分层回环验证

先做纯 Python：

```bash
python3 test/can/rpi_can_test.py mock
python3 test/can/rpi_can_test.py loopback --mock --extended --count 50
python3 -m unittest discover -s test/can -v
```

再做 Linux vcan（不需要 CAN 板，以下 sudo 命令仅由用户手动执行）：

```bash
sudo modprobe vcan
sudo ip link add dev vcan0 type vcan
sudo ip link set vcan0 up
python3 test/can/rpi_can_test.py loopback --interface vcan0 --count 50
python3 test/can/rpi_can_test.py loopback --interface vcan0 --count 50 --extended
# 清理：sudo ip link del vcan0
```

控制器内部回环（本地硬件，先停止使用该接口的服务）：

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 loopback on
sudo ip link set can0 up
python3 test/can/rpi_can_test.py loopback --interface can0 --count 50 --extended \
  --out test/can/output/can_loopback_report.json
ip -details -statistics link show can0
```

报告含发送/接收数、loss_count、payload_errors 和主机 RTT 的 P50/P95/P99（ms）。
测试使用标准 ID 0x7E0 / 扩展 ID 0x1FFFFF00，负载含序列号；不发送 RS01 电机命令。
匹配自身发送确认 `MSG_CONFIRM`，不会把其他节点同 ID 的帧算作自己的 echo。
SocketCAN local echo 和控制器 loopback 是两层机制；该测试不能验证外部线缆、另一节点接收或力矩控制。
`--extended` 验证 29 位传输能力，mock 解码向量另覆盖 RS01、AK10-9 Servo/MIT、MI1 和 MTi-670 协议。

## 5. 实际总线被动监听

退出回环，按设备的实际码率（下面仅示例 1 Mbit/s）配置。核对 CAN_H/CAN_L、共同参考地、
两端各 120 Ω（断电总线两线间约 60 Ω）。先不使能电机。

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 loopback off
sudo ip link set can0 up
python3 test/can/rpi_can_test.py sniff --interface can0 --duration-s 10 \
  --bitrate 1000000 --out test/can/output/can_sniff_report.json
```

`sniff` 没有应用层发送，但正常工作的 CAN 控制器可能发 ACK；若必须电气静默，
在硬件支持时由用户配置 `listen-only on`。第二路用 `--interface can1`。
每 ID 的 Hz=count/总观察时长，同时给出帧周期和全局间隔。
总线负载是 classic CAN 帧位数加 20% 位填充余量的估计；`--bitrate` 应与实际配置一致，
不包括未捕获错误重传，不支持 CAN FD 负载。

自动解码与仓库驱动保持相同单位：

| 类型 | 标识符 | 输出 |
| --- | --- | --- |
| RS01 | 扩展 type 2 / 24 | motor/host ID、fault/mode、rad、rad/s、Nm、℃ |
| MI1 CANopen | 标准 0x180/0x280/0x480 + node(1..126) | 加速度 m/s²、角速度 rad/s、四元数 wxyz |
| MI1 J1939 | 扩展 PGN FF34/FF37/FF46，低字节 node | 同上，使用 J1939 缩放 |
| MTi-670 | 标准 0x22 | 大端 int16 roll/pitch/yaw × 2^-7 度 |

J1939 的高位可与 RS01 type24 相同，本工具优先识别已知 MI1 PGN。
自动识别只是协议假设；记录原始 data_hex，现场确认节点 ID 和厂商协议。
空报告表示没有捕获消息，不代表 CAN 功能通过；某些电机上电后默认不主动反馈。
BUS-OFF/ERROR-PASSIVE 时先检查线序、终端、码率/晶振，再人工恢复接口。

Pi 4B 初始化脚本：`bash src/exo_il/scripts/setup_rpi4b_ubuntu24_ros2.sh --dry-run`；
实际安装使用 `--apply`，会安装 can-utils，但不擅自启用任何 HAT overlay。

## 6. AK10-9 V3.0 KV60 与总线 ID 共存检查

完整接线、R-Link + CubeMarsTool 设置和无人台架验收见 [AK10-9 V3 指南](../../docs/AK10_9_V3_SETUP_GUIDE.md)。
`sniff` 和 `mock` 增加以下解码，保留前述 RS01 / MI1 / MTi-670：

| 类型 | 标识符与载荷 | 输出 |
| --- | --- | --- |
| AK Servo | 29-bit `0x29xx`，8 bytes | 位置 rad、输出速度 rad/s（21 极对、9:1）、电流 A、估计力矩 N·m（kt=1.68）、有符号温度、错误码 |
| AK MIT | 仅标准 11-bit motor_id / 0；扩展 `0x08xx` 禁用；6/8 bytes，data[0]=motor_id | p16/v12/t12 的 rad、rad/s、N·m；8-byte 附温度/错误，6-byte 为 null |

MIT 默认对称范围为 ±12.5 rad / ±50 rad/s / ±65 N·m，必须在 CubeMarsTool 固件页确认。
另一些 V3 使用 ±95.5 / ±30 / ±18；传 `--mit-ranges 95.5 30 18` 给 `sniff` 或 `mock`。
诊断结果保留 `scaling_verified: false`，工具无法自行验证固件配置；范围不是外骨骼的 10 N·m 指令限幅。
自动解码只检查格式，MIT 无协议签名，其他设备若使用相同 ID/载荷可能被误识别；已知 MTi-670 0x22 优先解释为 IMU。
MIT 温度同时记录 `temp_raw` 与 `temperature_c = temp_raw - 40.0`；用 `--ak-mit-temp-offset` 配置与固件一致的偏移。Unified V3 扩展 `0x08` 使用不同的 kp/kd/p/v/t 布局，验证前禁止使用，`--mit-id-mode` 仅接受 `standard`。

```bash
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_servo --motor-ids 1 2 --imu-protocol mi1 --imu-ids 1 2
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_mit --motor-ids 1 2 --mit-id-mode standard \
  --imu-protocol mi1 --mi1-wire j1939 --imu-ids 1 2
# legacy 的 imu-ids 是实际帧 ID，不是节点号
python3 test/can/rpi_can_test.py check-bus-ids --motor-type rs01 \
  --imu-protocol legacy --imu-ids 0x4 0x21 0x31 0x33 0x5 0x22 0x32 0x34
# 故意碰撞，退出 1：MIT 电机 0x22 和 MTi-670
python3 test/can/rpi_can_test.py check-bus-ids --motor-type ak10_9_mit \
  --motor-ids 0x22 --imu-protocol mti670 --imu-ids 0x22
```

`check-bus-ids` 纯离线，不打开接口、不发帧；默认 motor IDs=1/2、MI1 nodes=1/2，
legacy 默认取仓库双腿全部八个帧 ID，MTi 默认 0x22。支持十进制/0x 十六进制。
报告包含 Pi 视角 TX/RX、数值 ID、11-bit/29-bit 帧类型及碰撞对；RS01 用 mask 表示力矩/状态可变位，
`--host-id` 默认 0xFD。退出 0=无分配冲突、1=碰撞、2=非法参数。
Classic MIT 的 RX 0 是预期共享回复（由 data[0] 区分），同电机 TX/RX 共 ID 不报冲突，重复设备 ID 会报冲突。
标准与扩展同数值不冲突；AK Servo 与 MI1 CANopen/J1939 均可共存。
检查仅覆盖列出的协议/节点分配，不能发现未知设备、配置以外的固件回复或测量总线负载。

MCP2515 12 MHz 在 1 Mbps 下要核对实际位时序与错误/丢帧，不能以接口 UP 代替验收。
双 IMU 和双电机共线时实测负载与周期抖动；超限时降低非必要上报频率，或使用双通道 HAT 分离电机与 IMU。
Servo 上位机设置主动上报后可完全被动监视；MIT 无命令时可能不回复，本工具不会主动进入/请求 MIT。
