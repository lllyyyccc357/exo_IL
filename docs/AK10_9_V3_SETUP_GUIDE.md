# CubeMars AK10-9 V3.0 KV60 首次接入与台架设置指南

适用：树莓派 4B、Ubuntu Server 24.04 arm64、ROS 2 Jazzy、1 Mbps classic CAN。所有命令从仓库根目录执行。先做无人、卸载、机械固定台架，再考虑穿戴。本文参数基于已核对的 KV60 型号；收到电机后仍需记录铭牌、驱动固件及 CubeMarsTool 版本。

## 1. AK10-9 V3.0 KV60 参数速查与灵足 RS01 对比

| 项目 | CubeMars AK10-9 V3.0 KV60 | 灵足 RS01 / 仓库当前协议 |
| --- | --- | --- |
| 传动 / 电压 | 行星减速 9:1；额定 48 V | 实物减速比、电压按铭牌核对 |
| 极对数 | 21 | 由 RS01 固件处理，不套用 AK 参数 |
| 输出力矩 | 额定 18 N·m，峰值 53 N·m | 仓库 RS01 协议编码范围 ±17 N·m；不代表持续额定能力 |
| 电流 | 额定 10.7 A，峰值 31.9 A | 按 RS01 铭牌及驱动限流核对 |
| 编码器 | 双磁编码器，内 21-bit + 外 15-bit | 按实物与固件核对 |
| 反馈 / 命令 | Servo 电流控制或 MIT；见下文 | 29-bit 扩展，通信类型 1 控制、2/24 反馈 |
| 波特率 | 1 Mbps | 本项目统一 1 Mbps |
| 纯力矩换算 | Servo 输出侧 kt 约 1.68 N·m/A，台架需校准 | RS01 使用自身力矩编码 |
| 外骨骼软件上限 | **torque_limit_nm ≤10.0 N·m** | **同为 ≤10.0 N·m** |

AK 的 53 N·m 峰值不是外骨骼允许指令。保持 `auto_enable: false`，左右输出符号 `-1/+1`，通过中立位置解锁、通信看门狗和急停验收后才手动使能。

## 2. 首次上电前接线与 R-Link + CubeMarsTool 设置

### 2.1 断电接线与电源

1. 固定电机外壳和输出端活动范围，移除人体和易卷入物。独立硬线急停能切断驱动功率，Pi 不能承担该功能。
2. 用 **24–48 V 可调限流台架电源**起步；48 V 为额定值。先按厂家允许电压和当前欠压阈值选值，低压可能触发欠压，不能靠忽略错误运行。先设置小电流限值并验证无负载上电；允许电流按实测逐步增加，不能直接设成 31.9 A 峰值。Pi 使用独立稳定的 5 V 电源。
3. 按该批电机及 R-Link 引脚图接电源正负、CAN_H、CAN_L 和参考地。**按标签确认引脚，不能凭线色接线**。电源线不能接 Pi GPIO。
4. 总线采用干线加短支线，两端各一个 120 Ω 终端。断电后 H–L 约 60 Ω；R-Link/HAT 自带终端也要计数，不能每个节点都开终端。
5. 首次只接一台电机和 R-Link，第二台与 Pi 暂不接入。R-Link USB 接运行厂家上位机的电脑，按厂家版本安装驱动和 CubeMarsTool。

### 2.2 上位机逐台设置

界面名称会随版本变化，以下按功能查找；不要在未核对型号时刷固件。官方入口：[软件下载与手册](https://www.cubemars.com/technical-support-and-software-download.html)。

1. 电源关闭时完成接线，再给 R-Link USB 和电机上电。打开 CubeMarsTool，选择 R-Link 对应设备/端口和 CAN 通道，连接并读取设备。若只能走 UART，则按 R-Link/电机手册切换正确端口，不能把 UART 接到 CAN 引脚。
2. **先读后写**：保存当前参数截图/导出，记录型号 KV60、固件版本、编码器和电压。上位机扫描不到时先核对供电、驱动、码率和线序，不发送运动测试。
3. 左电机设置 CAN ID **1**、CAN 波特率 **1 Mbps**，执行保存到设备；按工具提示重启后重新读取确认。断电换接右电机，设 ID **2**，同样保存、重启、读取。避免两台默认相同 ID 时同时配置。
4. 选择与软件配置一致的协议：
   - **Servo / 电流力矩控制**：项目选 `ak10_9_servo`。设置周期主动上报，先用每电机 **50 Hz** 验证，再按实际采样需求和总线负载调整，例如 100 Hz。记录实际反馈频率；仅保存界面数值不能证明上报成功。
   - **MIT / 运控**：项目选 `ak10_9_mit`。仅支持经典标准 11-bit MIT，配置 `ak_mit_id_mode: standard`。**Unified V3 扩展 `0x08` MIT 使用不同的 kp/kd/p/v/t 线格式，在对应 codec 验证前软件为安全起见明确禁用 `extended`；首次接入优先使用 Servo Mode `ak10_9_servo`，或已核对固件的 Classic Standard 11-bit `ak10_9_mit`。**部分 Unified V3 页面无需独立切换 Servo/MIT，而由报文类型选择，按本机固件页面核对。MIT 回复可能依赖命令触发，**monitor 不主动请求反馈，也不进入 MIT**；没有反馈不能当作通过。
5. 在无力矩、输出端处于约定机械零位时，按厂家流程保存零点；保持人体不在装置内。零点保存可能改变绝对位置，不在穿戴或加载状态操作。断电重启并手动小幅转动，核对左右位置、速度方向与零位是否保持。
6. MIT **必须逐项核对固件页面的缩放范围**，截图存档。项目默认 `P=±12.5 rad、V=±50 rad/s、Kp=0..500、Kd=0..5、T=±65 N·m`；部分 V3 使用 `P=±95.5、V=±30、T=±18`。将实际范围同步到电机 YAML、诊断工具和遥测参数，未核对前禁止使能。范围是编码尺度，10 N·m 是指令安全限幅，两者不能互换。
7. 关闭上位机的自动发送/测试功能，断电后移除 R-Link 或以只读方式接入，避免两个控制主机同时发指令。再接 Pi 和第二台电机进行被动监听。

### 2.3 报文与错误码核对

| 协议 | 命令 / 回复格式 |
| --- | --- |
| Servo 纯力矩 | 29-bit ID `(1 << 8) \| motor_id`；4-byte 大端 int32，单位 mA；电流约为 `torque_nm / 1.68` A |
| Servo 周期状态 | 29-bit ID `(0x29 << 8) \| motor_id`；8-byte：大端 int16 位置 ×0.1°、速度 ×10 ERPM、电流 ×0.01 A、int8 温度、uint8 错误 |
| Servo 速度单位 | 输出 rad/s = `ERPM × 2π / (60 × 21 × 9)`；原始电角速度不能直接当输出 RPM |
| Classic MIT | 11-bit ID = motor_id；进入 `FF FF FF FF FF FF FF FC`，退出尾字节 FD，设零尾字节 FE |
| Unified V3 MIT（禁用） | 29-bit ID `(0x08 << 8) \| motor_id`；不同的 kp/kd/p/v/t 布局，软件不支持 |
| Classic MIT 普通命令 / 回复 | 命令 8-byte：p16/v12/kp12/kd12/t12；回复 6 或 8-byte：motor_id、p16、v12、t12，8-byte 再附温度/错误 |

Servo 停止发送**零电流**使电机自由转动；外骨骼停止**禁止使用制动电流命令**。零电流不是机械保持，也不能替代急停。

周期状态中的紧凑错误码按 [CubeMars V3 驱动手册](https://www.cubemars.com/data/cms/202610/ak-series-motor-module-v3-driver-software-user-manual-en.pdf#page=35)核对：

| 错误码 | 含义 | 台架处理 |
| --- | --- | --- |
| 0 | 无故障 | 仍须检查数据新鲜度 |
| 1 | 电机过温 | 零力矩、停机冷却，查负载 |
| 2 | 过流 | 停机检查限流、堵转和接线 |
| 3 | 过压 | 查供电与回生吸收能力 |
| 4 | 欠压 | 查供电压降与欠压设置 |
| 5 | 编码器故障 | 停机检查连接与固件，禁止强行解锁 |
| 6 | MOSFET 过温 | 停机冷却，查散热 |
| 7 | 堵转 | 断能并排查机械干涉 |

MIT 8-byte 回复的温度是否含偏移须核对固件；诊断工具同时输出 `temp_raw` 与 `temperature_c = temp_raw - 40.0`，可用 `--ak-mit-temp-offset` 调整偏移；驱动 YAML 的 `ak_mit_temp_offset_c` 默认同为 40.0，须与实物对应。

该表针对 CAN 紧凑状态字节；不把 UART/上位机长故障枚举直接套到 0–7。不同固件若显示不同定义，以匹配版本手册为准，未知码按故障处理。

## 3. 与双腿 IMU 共用树莓派 4B CAN 总线的防冲突核对

| 设备 / 模式 | 帧类型 | Pi TX | Pi RX（左右 ID 1/2） |
| --- | --- | --- | --- |
| RS01 | 29-bit | type1：`0x01xxxx01/02`（xxxx 是力矩）；type24 主动上报启动：`0x1800FD01/02`；其他类型见工具输出 | type2/24：`0x02ss01FD/02ss02FD`、`0x18ss01FD/18ss02FD`，ss 为状态 |
| AK Servo | 29-bit | `0x00000101/102` | `0x00002901/2902` |
| AK Classic MIT | 11-bit | `0x001/002` | `0x000` 或 `0x001/002`，data[0] 为电机 ID |
| AK Unified MIT（禁用） | 29-bit | 软件拒绝 `extended`，不发送 `0x00000801/802` | 不使用 Classic MIT codec 解码 |
| MI1 CANopen | 11-bit | 监视阶段无 | `0x181/281/481`、`0x182/282/482` |
| MI1 J1939 | 29-bit | 监视阶段无 | 优先级 6 示例：`0x18FF3401/02`、`0x18FF3701/02`、`0x18FF4601/02` |
| legacy 双腿 IMU | 11-bit | 无 | 左 `0x004/021/031/033`；右 `0x005/022/032/034` |
| MTi-670 简化姿态 | 11-bit | 无 | `0x022`，不能与 legacy 右四元数共用 |

上述 AK ID 与 MI1 两种协议无碰撞；标准帧与扩展帧即使数值相同也不是同一分配。Classic MIT 的共享 `0x000` 按载荷区分电机，不标为冲突；仍需确认固件和总线不会同时发送冲突载荷。legacy ID 应按真实配置逐一列出。

```bash
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_servo --motor-ids 1 2 --imu-protocol mi1 --imu-ids 1 2
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_mit --motor-ids 1 2 --mit-id-mode standard \
  --imu-protocol mi1 --mi1-wire j1939 --imu-ids 1 2
# 故意冲突示例，退出码为 1：电机 0x22 与 MTi-670 重合
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_mit --motor-ids 0x22 --imu-protocol mti670 --imu-ids 0x22
python3 test/can/rpi_can_test.py sniff --interface can0 --duration-s 10
# 只有固件确为此范围时才使用：
python3 test/can/rpi_can_test.py sniff --interface can0 --duration-s 10 --mit-ranges 95.5 30 18
```

`check-bus-ids` 完全离线，输出 TX/RX、11/29-bit、RS01 可变 ID 掩码及碰撞清单；退出 0 表示配置分配干净，1 表示冲突，2 表示参数非法。它不能检测未列出的节点或证明物理总线通过。

当前 **MCP2515 12 MHz** 先按 [CAN 测试说明](../test/can/README.md)核对 overlay 晶振/IRQ。12 MHz 控制器在 1 Mbps 下可用位时间组合较少，必须查看 `ip -details -statistics link show can0` 的实际 bitrate、sample-point、错误/丢帧和 BUS-OFF，不能只看接口 UP。双 IMU 200 Hz 三类消息加双电机命令/反馈、SPI 和相机并发时，要用 sniff 实测负载、周期 P95/P99，并比较接口 RX dropped/overrun。估计负载不含未捕获的重传，干净 ID 不保证实时性。

负载或 SPI 服务延迟不达标时优先降低非必要上报频率；建议双通道 HAT 将电机置 can0、IMU 置 can1，各自保持 1 Mbps 和独立的两端终端，分别配置驱动接口。确认板上是 MCP2515 还是 MCP2518FD，并核对两路独立 CE/IRQ；不能复制同一 IRQ 的单路示例。

## 4. 配置文件一键切换 RS01 与 AK10-9

硬件入口使用 `MOTOR_PROFILE=rs01|ak10_9_servo|ak10_9_mit` 选择对应 YAML；`MOTOR_MODE=monitor|control` 选择只读或控制。先用 `--check` 核对安装版本能识别该 profile 和配置文件，再实际启动。配置分别为 [motor_rs01.yaml](../src/exo_hardware/config/motor_rs01.yaml)、[motor_ak10_9_servo.yaml](../src/exo_hardware/config/motor_ak10_9_servo.yaml)、[motor_ak10_9_mit.yaml](../src/exo_hardware/config/motor_ak10_9_mit.yaml)；不要把 RS01 YAML 的协议范围原样复制给 AK。

```bash
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=monitor \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh --check
# 无人台架，被动读取已设置主动上报的设备
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=monitor WITH_IMU=true WITH_RECORDER=false \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
# 切回 RS01；仍须先确认 RS01 已自主上报
MOTOR_PROFILE=rs01 MOTOR_MODE=monitor WITH_IMU=true WITH_RECORDER=false \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
# 离线控制检查（AK 默认）：DRY_RUN=true，零 CAN TX；确保未继承 DRY_RUN=false
unset DRY_RUN
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=control \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
# 已授权的无人台架实物控制：完成被动监听与台架安全检查后才显式设 false
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=control DRY_RUN=false \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
# 笔记本先启动 dashboard，再在 Pi 推流；地址替换为实际笔记本地址
python3 -m exo_viz stream --source raw --motor-type ak10_9_servo \
  --target-host 192.168.1.100 --target-port 9870
```

实物控制前，在所选 YAML 的 `ros__parameters` 中将 `torque_limit_nm` 降至 `1.0`–`2.0` N·m（例如 `torque_limit_nm: 1.0`），保持 `auto_enable: false`；启动器保留 YAML 限值，不覆盖为 10.0。离线 control 不接收实物反馈，不能替代被动 monitor 验收；`DRY_RUN=false` 的 control 启动会发送协议初始化报文，即使尚未使能。

切换 MIT 前核对 YAML 的 `ak_mit_id_mode`、P/V/Kp/Kd/T 范围；遥测 `--motor-type` 与实际协议相同。旧部署版本可能尚无这些参数，以本机 `--help`、脚本检查输出及 YAML 为准，升级完整匹配版本后才运行。ROS2 推流读取已有话题；raw 直接读 CAN，避免重复占用相机。

无人台架逐项记录验收结果：

1. **断能检查**：固定机构、120 Ω×2、共地、电源限流、硬线急停有效；所有软件限幅 `torque_limit_nm ≤10.0`，`auto_enable: false`。
2. **单电机只读**：核对 ID、位置零点、手动转动方向、温度、错误码、频率与超时。Servo 确认无需发送也能收到 `0x29xx`。MIT 没有被动回复时单独记录，不能自动发进入命令补测。
3. **双电机与 IMU**：运行 ID 检查和 sniff；验证左右对应、符号 `-1/+1`、码率/负载、旧数据拒绝及反馈丢失提示。
4. **小力矩解锁**：无人、空载、中立输入下手动使能，从约 0.2–0.5 N·m 起测；MIT 纯力矩时 Kp/Kd=0，确认输出方向、电流与实际力矩一致。未经独立传感器校准，不将反馈估计量视为测量真值。
5. **停止与故障**：验证撤销、手柄断连、CAN 断线、上层命令超时均撤回力矩；Servo 使用零电流、MIT 按固件退出与零力矩流程，硬件急停可独立切断。禁止制动停机；断 CAN 时零电流命令可能无法到达，必须验证驱动自身超时和硬线断能。
6. **重启与持续运行**：断电重启不会自动使能；完成并发传感器/视频写盘与温升验收，留存原始报告、固件截图、YAML 和零位标定。以上通过后再进入项目规定的穿戴验收流程。
