# Raspberry Pi 4B 无头硬件控制

目标平台：**Raspberry Pi 4B（8 GB），Ubuntu Server 24.04 LTS arm64 + ROS 2 Jazzy**。
当前板端系统为 Ubuntu Server 24.04.5 LTS arm64。唯一机载计算机直接处理双侧
IMU CAN、双侧电机 CAN（RS01 或 AK10-9）、USB 手柄及无头 CSV 记录；笔记本用于开发与离线工作。
相同接口也兼容 Raspberry Pi 5，保留 `scripts/start_rpi5_headless.sh` 作为兼容入口。
板端使用系统 Python 3.12；离线协议测试兼容 Python 3.10+。
包路径为 `exo_hardware`。纯协议、力矩联锁和 CSV 工具仅需 Python 3.10+；
ROS 节点在板端运行。没有相机、窗口、绘图依赖或旧工作空间依赖。

## 安装与离线检查

在本仓库根目录运行：

```bash
python3 -m pip install -e './src/exo_hardware[serial]'
/home/lyc/miniconda3/envs/exo-control/bin/python -m unittest discover -s src/exo_hardware/tests -v
PYTHON_BIN=/home/lyc/miniconda3/envs/exo-control/bin/python \
  src/exo_hardware/scripts/start_rpi4b_headless.sh --check
src/exo_hardware/scripts/setup_mti670_can_permission.sh --check
```

`--check` 只检查包导入、配置可读性与脚本语法，不加载 `ROS_SETUP`、构建、
安装、创建日志、连接设备或发送 CAN 帧。通过不代表板上 ROS、设备或链路可用；
正常启动会另行验证运行依赖与接口状态。

`rclpy`、ROS 消息包通过板上 ROS 2 Jazzy 环境提供，不由 pip 安装。
只有 SLCAN/USB-CAN 打开串口时需要 `pyserial`。没有 ROS 时可以导入所有模块；
尝试构造或运行节点会抛出明确的 `RuntimeError`，而不是导入失败。

## Raspberry Pi 4B 启动

先由系统配置好 1 Mbps SocketCAN 接口，确保 ROS 的 `joy` 包、手柄设备与权限可用：

```bash
ROS_SETUP=/opt/ros/jazzy/setup.bash \
CAN_BACKEND=socketcan CAN_INTERFACE=can0 \
WITH_IMU=true WITH_RECORDER=true \
  src/exo_hardware/scripts/start_rpi4b_headless.sh
```

主要环境变量：

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `PYTHON_BIN` | `/usr/bin/python3` | 必须能导入板上 ROS 包 |
| `ROS_SETUP` | `/opt/ros/jazzy/setup.bash` | 正常启动时加载 |
| `CAN_BACKEND` | `socketcan` | 也可使用 `slcan` |
| `CAN_INTERFACE` | `can0` | 电机 SocketCAN 接口 |
| `CAN_PORT` | `/dev/mti670_can` | SLCAN 串口 |
| `MOTOR_MODE` | `control` | `control` 手动使能力矩控制；`monitor` 只接收实物反馈 |
| `MOTOR_PROFILE` | `rs01` | 选择 `rs01`、`ak10_9_servo` 或 `ak10_9_mit` |
| `MOTOR_CONFIG` | 所选 profile 对应的 `config/motor_<profile>.yaml` | 自定义 YAML 覆盖 |
| `DRY_RUN` | RS01 为 `false`；AK control 为 `true`；monitor 为 `false` | `true` 时电机不打开 CAN，仍需要 ROS 和 joy |
| `IMU_CAN_INTERFACE` | 电机接口名 | IMU 接收用 SocketCAN 接口 |
| `WITH_IMU` | `false` | 启动 exo IMU 双节点接收器 |
| `WITH_MTI670` | `false` | 启动 MTi-670 pitch 接收器，需要 `can-utils` |
| `WITH_RECORDER` | `true` | 启动 CSV 录制器 |
| `RECORDINGS_DIR` | `$HOME/exo_recordings` | 每次创建独立时间戳子目录 |
| `EXO_HARDWARE_LOCK_FILE` | `/tmp/exo_hardware.lock` | 防止此脚本重复启动 |

SLCAN 电机串口与 IMU SocketCAN 是独立传输；不要让串口后端与系统 slcand
同时占用同一个适配器。USB-CAN AT 后端作为协议/传输库保留，电机节点与源实现
一致，只选择 SocketCAN 或 SLCAN。

默认必须手动使能；使能请求后还需要新鲜的双侧中立摇杆命令及健康电机反馈：

```bash
ros2 service call /exo/motors/enable std_srvs/srv/SetBool '{data: true}'
ros2 service call /exo/motors/enable std_srvs/srv/SetBool '{data: false}'
```

启动参数及 YAML 的 `auto_enable` 均为 `false`。纯逻辑 `TorqueGuard` 的默认参数
保留源接口行为，实际节点显式传入手动模式。任一子进程退出或收到退出信号，
脚本通知所有节点停止并等待清理；control 模式的电机节点尝试给两台电机分别发送零力矩及停止帧，monitor 模式仅关闭接收句柄。
退出清理使用 ROS 的 SIGTERM 处理，直接启动 joy 可执行文件以避免遗留包装进程。

权限脚本显式运行时会通过 sudo 安装 udev 规则、重载规则并设置设备权限。
保留 CANable2 的 VID/PID `16d0:117e` 与 `/dev/mti670_can` 别名；
将源规则中固定的用户 `lyc` 和临时 `0666` 权限改为 `dialout` 组、`0660`。
操作者需已属于 `dialout` 组。

## 无助力实物反馈采集

配置好 CAN 接口后，使用只读模式采集；该模式启动 `joy_node`，不启动摇杆到力矩
映射，也不启动 `torque_driver`。按钮事件仅供记录。可选 IMU 接收器和 CSV
录制器仍由同一台 4B 运行：

```bash
MOTOR_MODE=monitor WITH_IMU=true WITH_RECORDER=true \
  CAN_BACKEND=socketcan CAN_INTERFACE=can0 \
  src/exo_hardware/scripts/start_rpi4b_headless.sh

# 单独启动，不需要手柄或 CSV 录制器：
exo-rs01-monitor --ros-args -p backend:=socketcan -p can_interface:=can0
```

`RS01FeedbackMonitor` 在打开、运行、异常和关闭阶段均不发送 CAN 帧；不发送
使能、停止、力矩、模式、报告周期或主动上报请求。`DRY_RUN=true` 与 monitor
模式不兼容。电机必须已在未使能时自主上报；固件未上报时状态显示缺失，
不能以无数据证明零助力或电机安全。只读接收不会改变此前已有的电机使能状态。
SocketCAN 接口需事先配置；应用不修改链路，也不设置控制器的 listen-only 模式。

SLCAN 模式仅打开并读取 **已配置为持续输出帧的串口**（115200 baud）。
不发送 `C`、`S`、`O` 或任何 ASCII 命令，包括退出时。尚未开启接收的适配器
不会有数据；可优先把适配器配置为系统 SocketCAN 后再使用 monitor。
不要同时让 slcand 和串口 monitor 占用同一设备。

话题与单位：

- `/exo/joint_states`：`JointState`，顺序 `[left_motor, right_motor]`，
  位置 rad、速度 rad/s、估计力矩 N·m。两侧均收到新帧且未超时才发布一对。
- `/exo/motors/angles`：`Vector3Stamped`，x 为左侧 rad，y 为右侧 rad，z 为 0。
- `/exo/motor_<id>/position`：`Float64` rad，兼容 CSV 录制器的角度订阅。
- `/exo/motors/status`：`String` JSON，`read_only: true`，`motors.left/right`
  分别包含 `motor_id`、`fresh`、`age_s`、`fault`、`mode`、`temp_c`、`frame_count`。
  未收到的数据为 null，接收时间按主机单调时钟计算；陈旧测量不伪装成新样本。

默认左/右电机 ID 为 1/2，接收主机 ID 为 253，安装符号 -1/+1；位置、速度、
力矩同时应用符号，温度与故障保持原值。可用只读 ROS 参数 `left_motor_id`、
`right_motor_id`、`master_id`、`left_motor_sign`、`right_motor_sign` 覆盖。
`poll_hz=100.0` 为轮询频率，`feedback_timeout_s=0.15` 为反馈超时；
实际电机上报频率不由 monitor 修改。

## CAN 离线诊断辅助库

`exo_hardware.can.diagnostics` 不依赖 ROS 或串口库：

- `parse_ip_link(output)` 解析 `ip -details -statistics link show can0` 文本，
  返回 CAN state、link_state、bitrate、restart_ms、bus_error、收发 packets/errors/
  dropped 和收发错误计数器；未出现的字段为 null。
- `classify_frame(can_id, data, extended=False)` 返回协议候选及解码值。
  支持 RS01 type 2/24、AK10-9 Servo、MI1 CANopen/J1939、legacy IMU 和 MTi-670。
  MIT 需显式传入 `include_mit=True`；扩展 ID 还需 `mit_id_mode="extended"`。
  `classify_can_frame` 提供相同接口；MIT 与 IMU 重叠时同样保留全部候选。
  标准 ID `0x22` 在 MTi-670 与 legacy 右侧四元数之间重叠，部分 J1939 ID
  也可能匹配 RS01 type 24；多解时返回 `protocol="ambiguous"` 和全部候选，
  必须结合设备 ID、总线配置及连续帧判断设备来源。
- `run_loopback_probe(interface="can0", timeout_s=0.5, ...)` **主动发送一个探测帧**，
  使用 SocketCAN 自身回显和 `MSG_CONFIRM` 验证本机收发路径。默认标准 ID
  `0x7DF`、8 字节 `EXOPROBE`，可自定义 ID/载荷并注入 `socket_factory` 测试。
  超时返回 `success: false`，链路错误抛出异常，所有路径关闭句柄。
  仅在单独诊断时显式调用，monitor 与启动检查都不调用；本机回显不能证明
  物理总线、对端 ACK 或电机可用。

## 保留的协议与行为

- **RS01**：29 位扩展 ID `[type:5 | data:16 | motor_id:8]`；类型 1 的力矩
  位于 ID 的 data16，位置、速度、Kp、Kd 为载荷中的大端 uint16；参数索引与
  float32 参数为小端。保留类型 3/4/6 使能、停止、置零，类型 18 参数写入、
  `0x7026` 报告周期及 `01 02 03 04 05 06 01 00` 主动反馈配置。
  类型 2/24 解析电机号、故障、模式、位置、速度、力矩及 0.1°C 温度。
- **传输**：SocketCAN `=IB3x8s`，拒绝 RTR、错误帧及异常 DLC；SLCAN ASCII
  `T + 8 位 ID + DLC + 数据 + CR`，保留半帧缓冲；USB-CAN 为
  `AT + ((ID << 3) | 4) 大端 + 08 + 8 字节数据 + CRLF`。
  修正源 SLCAN 短帧 DLC 固定为 8 的问题；8 字节电机控制帧不变。
- **力矩联锁**：RS01 ±17 Nm 协议范围、独立配置硬限幅（最高 10 Nm）、
  中立位使能、原子双电机命令、命令源时间检查、0.2 s 命令看门狗、
  0.15 s 双侧反馈看门狗、可配置变化率、故障锁存与手动重新使能。
  左右安装符号默认为 -1/+1，仅在电机层转换；单侧发送失败仍尝试停止另一侧。
- **exo IMU**：保留 MI1 CANopen `0x180/0x280/0x480 + node_id`，以及 J1939
  PGN `FF34/FF37/FF46` 的小端数据及原缩放比例；legacy 时间戳/四元数/角速度/
  加速度采用大端，比例分别为 1、1/32767、2^-9、2^-8。输出 SI 单位和 wxyz
  四元数；保留节点隔离、自动协议锁定、字段新鲜度/跨度和样本范围校验。
- **MTi-670**：标准 ID `0x22`；三个大端有符号 int16，比例 2^-7 度/LSB，
  pitch 在字节 2–3。保留两种 candump 文本格式、过滤及只接收行为。
- **手柄**：控制节点默认左右 Y 索引 1/4、死区 0.10，正 Y 对应负力矩；
  保留 A/B 上升沿调幅、上下限、deadman、输入时间戳及失联失效。
  独立 `joy_axes_bridge` 保留源默认 1/3，可配置；不要误认为两种默认布局相同。
- **俯仰映射**：保留自动零点校准、低通、角度死区扣除、增益、反向、限幅、
  变化率和超时归零显示。与源模块一致，仅输出终端诊断，不发送电机命令。
- **录制**：保留 `control.csv`、`motor_angles.csv`、`joint_states.csv`、
  `motor_status.csv` 及动态发现 `/exo/imu/<name>/data` 的 `imu_<name>.csv`。
  保留源时间/接收时间、原始状态 JSON、逐行 flush、会话防覆盖和退出关闭。
  增加净化后 IMU 文件名冲突保护。MTi-670 的 Float32 pitch 话题不属于原 IMU
  自动发现范围。移除了相机订阅、视频及相机时间戳文件。

## 完整迁移清单

以下路径均相对于本目录，代码、配置、脚本和测试均位于此目录下：

| 目标文件 | 来源或用途 |
| --- | --- |
| `pyproject.toml` | 独立安装元数据、可选串口依赖与 8 个命令入口 |
| `README.md` | 本迁移说明 |
| `config/imu.yaml` | exo_imu_driver/config/imu.yaml |
| `config/motor_*.yaml` | RS01、AK10-9 Servo / MIT 一键切换配置 |
| `config/torque_control.yaml` | rs01_driver/config/torque_control.yaml；手动使能 |
| `udev/99-mti670-canable2.rules` | 源同名规则，改为可移植组权限 |
| `scripts/start_rpi4b_headless.sh` | 4B 无头启动，control/monitor 模式 |
| `scripts/start_rpi5_headless.sh` | Pi 5 兼容入口，保持原行为 |
| `scripts/setup_mti670_can_permission.sh` | 源同名脚本重构 |
| `exo_hardware/__init__.py` | 包入口 |
| `exo_hardware/can/__init__.py` | CAN 子包 |
| `exo_hardware/can/socketcan.py` | rs01_driver/socketcan.py |
| `exo_hardware/can/slcan.py` | rs01_driver/slcan.py |
| `exo_hardware/can/usb_can.py` | rs01_driver/usb_can.py |
| `exo_hardware/motor/__init__.py` | 电机子包 |
| `exo_hardware/motor/rs01_protocol.py` | rs01_driver/protocol.py |
| `exo_hardware/motor/torque_logic.py` | rs01_driver/torque_logic.py |
| `exo_hardware/can/diagnostics.py` | CAN 链路解析、协议候选和显式回显探测 |
| `exo_hardware/motor/feedback_monitor.py` | RS01 只读实物反馈 ROS 节点 |
| `exo_hardware/motor/torque_driver.py` | rs01_driver/torque_driver.py |
| `exo_hardware/imu/__init__.py` | IMU 子包 |
| `exo_hardware/imu/exo_imu_protocol.py` | exo_imu_driver/protocol.py |
| `exo_hardware/imu/exo_imu_transport.py` | exo_imu_driver/transport.py |
| `exo_hardware/imu/exo_imu_node.py` | exo_imu_driver/imu_node.py |
| `exo_hardware/imu/mti670_can.py` | mti670_can_receiver/mti670_can_receiver.py |
| `exo_hardware/gamepad/__init__.py` | 手柄子包 |
| `exo_hardware/gamepad/joy_axes_bridge.py` | rs01_driver/joy_axes_bridge.py |
| `exo_hardware/gamepad/stick_to_torque.py` | rs01_driver/stick_to_torque.py；stick_torque_control 原本为它的别名 |
| `exo_hardware/gamepad/pitch_to_torque.py` | pitch_to_torque/pitch_to_torque.py |
| `exo_hardware/recorder/__init__.py` | 录制子包 |
| `exo_hardware/recorder/headless_recorder.py` | rs01_driver/exo_recorder.py 的 CSV 数据通路 |
| `tests/_support.py` | 根目录发现路径注入、局部 ROS/CAN 测试替身 |
| `tests/test_audit_regressions.py` | 串口、非有限值、录制资源及 10 Nm 硬上限安全回归 |
| `tests/test_can_backends.py` | 传输字节布局、分包与过滤 |
| `tests/test_ak10_9_and_dual_motor.py` | AK 协议、混合 CAN 帧、三种 profile 与切换回归 |
| `tests/test_rs01_protocol_and_torque.py` | RS01 协议、联锁及驱动故障 |
| `tests/test_imu_drivers.py` | MI1、legacy、MTi-670 及接收器 |
| `tests/test_gamepad_and_mapping.py` | 摇杆、按钮、俯仰映射 |
| `tests/test_headless_recorder.py` | CSV 模式、时间戳与资源关闭 |
| `tests/test_rpi4b_monitor_and_diag.py` | 4B 启动、零写接收和诊断工具 |
| `tests/test_no_gui_and_scripts.py` | AST、注解、可选导入与脚本检查 |

测试使用固定字节向量和局部 ROS/CAN 替身，不需要 PYTHONPATH、ROS 或设备。
离线检查不能替代树莓派实机 ROS executor、CAN 总线和电机时序验证。

## 树莓派设备配置

通过 Ubuntu 的 ROS 2 Jazzy 安装流程准备 ROS 环境，并安装运行依赖：

```bash
sudo apt install ros-jazzy-ros-base ros-jazzy-joy python3-serial can-utils
```

CAN HAT 需要根据所用型号配置内核驱动、设备树及中断引脚；确认系统出现
`can0` 后，由操作者设置与电机一致的 1 Mbps 速率：

```bash
sudo ip link set can0 up type can bitrate 1000000
CAN_BACKEND=socketcan CAN_INTERFACE=can0 src/exo_hardware/scripts/start_rpi4b_headless.sh
```

USB CANable2 使用 SLCAN 固件时，加入 dialout 组并重新登录，显式安装设备规则：

```bash
sudo usermod -aG dialout "$USER"
src/exo_hardware/scripts/setup_mti670_can_permission.sh /dev/ttyACM0
CAN_BACKEND=slcan CAN_PORT=/dev/mti670_can src/exo_hardware/scripts/start_rpi4b_headless.sh
```

规则安装后可重新插拔设备。多个同型号适配器应使用各自的 `/dev/serial/by-id/`
路径，避免共用别名。若 CANable2 使用原生 SocketCAN 固件，则选择 socketcan 后端，
不适用串口 udev 规则。启动脚本不自动更改设备、网络接口或系统权限。
启动脚本强制手动使能及 10 Nm 上限，驱动也拒绝高于 10 Nm 的限幅配置。
串口有限写超时、接收排空上限、严格十六进制解析、非有限值拒绝、录制器构造回滚
及逐流关闭、摇杆负下标防护均由 `tests/test_audit_regressions.py` 保持回归覆盖。


## Switch motor sets on Raspberry Pi 4B

Run these commands from the repository root. `MOTOR_PROFILE` selects the motor
set for both control and monitoring; stop the running stack before switching.
All YAML profiles set dry run and manual enable, with a 10 N·m hardware ceiling.
The launcher defaults AK control to dry run, but overrides RS01 to `DRY_RUN=false`
for compatibility. Set `DRY_RUN=true` explicitly for offline RS01 control.
Monitor mode defaults to `DRY_RUN=false` and rejects `true`:

```bash
MOTOR_PROFILE=rs01 src/exo_hardware/scripts/start_rpi4b_headless.sh --check
MOTOR_PROFILE=ak10_9_servo src/exo_hardware/scripts/start_rpi4b_headless.sh --check
MOTOR_PROFILE=ak10_9_mit src/exo_hardware/scripts/start_rpi4b_headless.sh --check
MOTOR_PROFILE=ak10_9_servo src/exo_hardware/scripts/start_rpi4b_headless.sh
# Physical control after configuring the motor firmware and CAN interface:
MOTOR_PROFILE=ak10_9_servo DRY_RUN=false src/exo_hardware/scripts/start_rpi4b_headless.sh
# Passive collection, with no CAN or serial writes on open, poll or close:
MOTOR_PROFILE=ak10_9_mit MOTOR_MODE=monitor src/exo_hardware/scripts/start_rpi4b_headless.sh
```

`MOTOR_CONFIG=/absolute/path/to/profile.yaml` overrides the selected profile file.
For custom files, set `motor_type` in both `torque_driver` and
`rs01_feedback_monitor`; these ROS node names and their existing topics remain
stable. The launcher never changes a motor's firmware protocol setting. Select
Servo or MIT in the motor configuration first, with 1 Mbps CAN and distinct IDs
1 and 2. `--check` checks the profile name, file readability, imports and shell syntax
without hardware or startup side effects; it does not validate custom YAML contents.

The AK10-9 V3.0 KV60 is a 48 V motor with a 9:1 gearbox, 21 pole pairs,
18 N·m rated and 53 N·m peak output torque. Servo mode uses extended IDs,
current commands, and 0x29 status frames. `ak_kt_output` defaults to 1.68 N·m/A;
feedback velocity converts electrical RPM using `ak_pole_pairs` and
`ak_gear_ratio`. Its stop is zero current/freewheel, never current braking.
MIT defaults to standard IDs; set `ak_mit_id_mode: extended` for packet-8
extended IDs. Limits and temperature offset are configurable in the MIT YAML.
MIT stop sends zero feedforward torque then exits control. Quantization follows
the reference truncation, so represented zero torque has a half-step residual.

Manual enable still requires a fresh neutral pair and healthy feedback from both
motors. Mounting signs (-1 left / +1 right) are applied once by the driver.
Feedback faults latch and either watchdog stops both motors. Profiles cannot
raise the driver's independent 10 N·m ceiling. Existing `torque_control.yaml`
continues to select RS01; `motor_rs01.yaml` is its explicit switching profile.
