# exo_IL · 树莓派 4B 双侧髋部外骨骼的上楼助力与多模态采集

更新于 2026-12-13。项目研究人在接近同一处楼梯时，系统怎样区分上楼、停步、转身和路过，并在意图改变时及时撤回助力。

**平台约定**　从传感器联调、先导与正式采集到推理、控制和验收，唯一机载上位机为 **Raspberry Pi 4B（8 GB）**。笔记本负责离线训练、回放、备份、开发和 LAN 图形化遥测显示。旧文档中的平台规划以本页为准。

**当前目标**　在树莓派 4B 上完成双腿 IMU 与双侧电机（灵足 RS01 / CubeMars AK10-9 V3.0 KV60）的 CAN 数据收发、解码与处理，接入 USB 手柄、前视 USB 摄像头和 Rokid 眼镜，完成同步采集、状态提示及后续助力任务。优先验收零助力采集，再进入无人台架控制与穿戴验证。

**当前进度**　树莓派 4B 已跑通 USB 相机、Rokid 蓝牙和视觉基准，并已验证 USB 手柄及手柄 + HZXC 相机到笔记本的 `exo_viz` raw LAN 流；MCP2515 12 MHz HAT 待配置 overlay 并重启。下一步在无助力条件下验证双腿 IMU、关节反馈、手柄与视频的同步记录。整机台架、人体先导采集和穿戴闭环仍待完成。

## 快速启动与程序入口（Startup Interfaces）

**日常从本机 Ubuntu 图形化总控台开始，可直接启停树莓派！** 以下命令均从各自机器的仓库根目录执行；`<...>` 替换为实际配置，表内 `{a|b}` / `[--check]` 表示选择项 / 可选项，不是要粘贴执行的 Shell 语法。原有第 1–7 节编号与锚点保留。

| 启动接口 | 运行位置与入口 | 用途与边界 |
| --- | --- | --- |
| ① **本机 Ubuntu 图形化总控台（推荐日常主入口）** | `./scripts/start_exo_console.sh --open`；离线自检 `./scripts/start_exo_console.sh --check`；等价 `exo-console` / `PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard` | SSH 启停 Pi 只读推流、录制服务及独立 HUD；相机、采集、回放、删除与传感器刷新 |
| ② **树莓派 4B 硬件驱动与双电机切换** | `MOTOR_PROFILE=rs01\|ak10_9_servo\|ak10_9_mit MOTOR_MODE=monitor\|control bash src/exo_hardware/scripts/start_rpi4b_headless.sh [--check]` | `monitor` 零助力被动监听；`control` 无人台架控制，AK 默认 `DRY_RUN=true`；两种电机均有独立 **≤10 N·m** 硬限幅 |
| ③ **树莓派正式 ROS 2 采集、校验与导出** | `PYTHONPATH=src/exo_il python3 -m exo_il.data_collection {record\|validate\|export}` | 原始传感器与相机试次；完整命令见 [6.2](#62-在-4b-上录制到-microsd)，离线流程见 [6.1](#61-离线采集校验导出) |
| ④ **Rokid / Ubuntu 桌面 HUD 独立入口** | `PYTHONPATH=src/exo_hud python3 -m exo_hud {run\|send-prompt}` / 安装后 `exo-hud` | 独立只读状态提示；眼镜需要蓝牙 SDK 与配对，桌面可独立预览 |
| ⑤ **硬件单项测试与总线冲突诊断** | `python3 test/gamepad/rpi_gamepad_test.py {discover\|probe\|mock}`；`python3 test/can/rpi_can_test.py {inspect\|check-bus-ids\|loopback\|sniff\|mock}`；`test/rokid_laptop_test.py`、`test/yolo/rpi_yolo_bench.py` | 手柄、CAN、眼镜和相机/视觉独立验收；loopback 须按第 2.4 节先隔离电机 |
| ⑥ **离线回放验收与全仓库回归** | `PYTHONPATH=src/exo_il python3 -m exo_il.cli --output /tmp/exo-acceptance`；[6.3 全部 9 套单元测试](#63-开发机回归与离线回放) | 12 场景合成验收与软件回归，不能替代真机验收 |

**① 本机直接启动：**

```bash
./scripts/start_exo_console.sh --check
./scripts/start_exo_console.sh --open
# 新板或更换账户时，使用实际主机名和 SSH 用户
./scripts/start_exo_console.sh --open \
  --pi-host '<RPI_HOST>' --pi-user '<RPI_USER>' --pi-motor-type ak10_9_servo
# 以下是替代入口，选一个运行，勿重复占用 8765 端口
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --pi-host '<RPI_HOST>' --pi-user '<RPI_USER>' --pi-motor-type ak10_9_servo
# 在虚拟环境安装 python3 -m pip install -e src/exo_viz 后可用
exo-console --pi-host '<RPI_HOST>' --pi-user '<RPI_USER>' --pi-motor-type ak10_9_servo
```

打开 **http://127.0.0.1:8765** 后依次操作：**Test SSH → 选择电机配置（`ak10_9_servo` / `rs01` / `ak10_9_mit`）→ Start/Stop 树莓派 4B 推流与录制服务 → 独立启停 Rokid 眼镜 HUD → 开关摄像头 → 网页或手柄 `Start` 键启停采集 → 历史记录回放与删除 → 各传感器独立刷新重连**。服务启动后仍需点击录制按钮或按手柄 Start（默认 button 7）才开始写入试次；网页录制按钮与 Pi 服务按钮分开。删除前确认备份，活动试次不能删除。

**安全边界：图形总控台仅启停只读遥测 / 摄像头 / 录制 / HUD，绝不自动使能或输出电机力矩。** Pi 必须已有源码、依赖、配置好的免密 SSH 与传感器权限；首次使用核对网页高级设置中的远程仓库和 Python 路径，详见 [2.4 ⑤](#⑤-ubuntu-笔记本lan-图形化遥测)。总控台不会自动部署 ROS 或启动台架力矩驱动。遥测 JSONL 不包含原始视频，正式采集另用③。

**② 切换硬件配置：** 把下面 `ak10_9_servo` 换为 `rs01` 或 `ak10_9_mit` 即切换双电机协议。

```bash
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=monitor \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh --check
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=monitor DRY_RUN=false WITH_IMU=true \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
# 替代模式：无人台架离线 control，仍需 ROS 与 joy；明确不发送 CAN
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=control DRY_RUN=true \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
```

`monitor` 仅接收、不主动请求电机反馈；`control` 默认手动使能，RS01 默认真实 CAN、AK 默认离线。实物控制前按 [AK 台架指南](docs/AK10_9_V3_SETUP_GUIDE.md)完成检查并降低 YAML 限值，不把 ≤10 N·m 上限当作起始测试力矩。

**③ 正式采集：** 先按 [6.2](#52-在-4b-上录制到-microsd)启动 ROS 传感器/相机发布者并激活采集环境，然后执行：

```bash
export PYTHONPATH="src/exo_il:${PYTHONPATH:-}"
EXO_TRIAL="bench_$(date +%Y%m%d_%H%M%S)"
python3 -m exo_il.data_collection record --source ros2 \
  --subject bench --stair rig --trial-id "$EXO_TRIAL" \
  --scenario level_walk --duration-s 25 --out-dir "$HOME/exo_recordings"
EXO_DATASET="$HOME/exo_recordings/bench/rig/$EXO_TRIAL"
python3 -m exo_il.data_collection validate --dataset-root "$EXO_DATASET"
python3 -m exo_il.data_collection export --dataset-root "$EXO_DATASET" \
  --out-manifest "$HOME/exo_recordings/$EXO_TRIAL-manifest.json"
```

**④ HUD 与⑤单项诊断：** 以下入口相互独立，按需选用；HUD UDP 使用 9871，避免与看板 9870 冲突。

```bash
# 本机桌面模拟预览
PYTHONPATH=src/exo_hud python3 -m exo_hud run --display ubuntu --source mock
# Pi 眼镜：先配对并配置实际蓝牙参数，接收同一推流的 HUD 副流
PYTHONPATH=src/exo_hud:src/rokid_rpi_bt python3 -m exo_hud run \
  --display rokid --source udp --host 127.0.0.1 --port 9871
PYTHONPATH=src/exo_hud:src/rokid_rpi_bt python3 -m exo_hud send-prompt \
  --display rokid --text '准备采集'
python3 test/gamepad/rpi_gamepad_test.py discover
python3 test/gamepad/rpi_gamepad_test.py probe --device /dev/input/js0 --duration-s 15
python3 test/gamepad/rpi_gamepad_test.py mock
python3 test/can/rpi_can_test.py inspect
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_servo --motor-ids 1 2 --imu-protocol mi1 --imu-ids 1 2
python3 test/can/rpi_can_test.py sniff --interface can0 --duration-s 10
python3 test/can/rpi_can_test.py mock
python3 test/rokid_laptop_test.py --help
python3 test/yolo/rpi_yolo_bench.py --help
```

眼镜实测与 YOLO 模型压测参数分别见 [眼镜工具](test/README.md)和 [视觉压测](test/yolo/README.md)；CAN `loopback` 接线与命令见 [CAN 测试](test/can/README.md)。⑥ 的可复制完整回归命令集中在 [6.3](#63-开发机回归与离线回放)。

## 1. 建议采用的整机配置

| 部件 | 本轮选型与目标配置 | 依据与当前状态 |
| --- | --- | --- |
| 前视相机 | **HZXC USB Camera**（`0edc:2050`），UVC，MJPG 640×480 @ 30 fps，固定在躯干前方 | 已实测，选作唯一实时主视觉。保留原始视野，地形模型输入计划缩放至 224×224 |
| 眼镜 | **Rokid Glasses_5557**，经典蓝牙 RFCOMM | 已验证设备信息、Toast 和单拍。仅作提示与按需留档，连续抓拍太慢，语音、自定义 HUD 和检测联动待测 |
| 双腿 IMU | 优先选 **两块支持 MI1 CAN 协议的有线六轴 IMU 模块**，左右大腿各一块，经 CAN 适配器接入 4B。目标原始 200 Hz，滤波后输出 100 Hz | 现有驱动支持 MI1。具体型号待核对，选型时确认能输出六轴原始数据、采样时间和独立节点 ID |
| 髋部执行器 | **灵足 RS01 ×2 或 CubeMars AK10-9 V3.0 KV60 ×2**。SocketCAN `can0`，1 Mbps，CANable2 SLCAN 备用 | `MOTOR_PROFILE=rs01\|ak10_9_servo\|ak10_9_mit` 配合 YAML 一键切换；AK 首次接入见[台架指南](docs/AK10_9_V3_SETUP_GUIDE.md)，两种电机均保留 10 N·m 硬限幅 |
| 关节测量 | 先记录所选 RS01 / AK10-9 的位置、速度、力矩反馈。每侧用独立标定的关节力矩传感器作对照 | 参考传感器型号待定。校准前把电机回报值标为估计量，教师目标力矩单独记录 |
| 手柄与急停 | 有线 USB 手柄 ×1，独立硬线禁用和常闭急停 | 已有 ROS 手柄节点。实物按键映射、断连和硬线切断待验收 |
| 参考相机 | 第三视角相机 ×1，≥60 fps，固定在楼梯侧前方 | 型号待定。用于离线标注双脚触地、离地、先行腿和实际结局 |
| 表面肌电 | 闭环评估使用 4–8 通道隔离式 sEMG，1–2 kHz，硬件同步 | 后期评估设备待选，不作为控制输入 |
| 计算与采集 | **Pi 4B 8 GB**，32 GB microSD 同时存放系统和试次，按批次转存笔记本 | 已装 Ubuntu Server 24.04.5 arm64。待部署 ROS 2 Jazzy 无桌面版并测全负载性能 |

**4B 直连方式**　前视相机和手柄走 USB，眼镜走蓝牙，IMU 与所选 RS01 / AK10-9 通过 CAN 适配器接入 4B。若共用总线，先核对波特率、帧 ID 和总线负载。[IMU 驱动](src/exo_hardware/exo_hardware/imu/exo_imu_node.py)默认读取 MI1，也支持 legacy CAN。ICM-42688-P 裸芯片不能直接使用该协议，MTi-670 现有节点只发布俯仰角。

## 2. 树莓派 4B 基础配置、连接与迁移指南

本节适用于从空白 microSD 部署任意新 Raspberry Pi 4B；整机验收基线仍为 **8 GB RAM / 32 GB microSD**。所有 `<...>` 均须替换为本机参数，不能直接照抄执行。除标明“笔记本”的命令外，均在树莓派执行；源码命令以 `~/exo_IL` 为根目录。当前实验机地址、账户和配对备忘见本地 [RPI_SETUP_README.md](docs/RPI_SETUP_README.md)，不要把个人密码、私钥或 Wi-Fi 密码写入 README 或提交到仓库。

快速定位：[镜像烧录](#21-系统镜像与烧录规范) · [SSH 与固定寻址](#22-首次连接免密-ssh-与固定寻址) · [软件环境](#23-基础系统软件源与运行环境) · [五类连接](#24-五大外设接线与配置) · [同步存储](#25-源码同步与-32-gb-存储管理) · [验收清单](#26-新树莓派迁移验收-checklist)

### 2.1 系统镜像与烧录规范

**项目统一使用 Ubuntu Server 24.04.x LTS，64-bit arm64，无桌面版**。镜像名称为 `ubuntu-24.04.x-preinstalled-server-arm64+raspi.img.xz`，从 [Ubuntu 树莓派下载页](https://ubuntu.com/download/raspberry-pi)选择 24.04 Server。该基线匹配本仓库 Rokid 安装脚本及已验证的 BlueZ 5.72+ 环境，原生支持 ROS 2 Jazzy；无桌面可节约 32 GB 卡空间、内存与 CPU，减少图形进程对采集及快环的调度干扰，但不等于已达到实时指标。系统、依赖和试次共享卡空间，实际余量以 `df -h` 为准。

在 Raspberry Pi Imager 选择 `Raspberry Pi 4` → `Ubuntu Server 24.04 LTS (64-bit)`，或 `Use custom` 载入上述 `.img.xz`，选择目标 microSD。烧录会清空该卡，先核对目标盘。在 OS Customisation 中设置：

| 配置项 | 迁移规范 |
| --- | --- |
| Hostname | 每块板唯一，例如 `exo-pi-01`，下文记作 `<RPI_HOST>` |
| 用户 | 自建 `<RPI_USER>`，设置自己的强密码；不假定默认用户为 `ubuntu` |
| Wi-Fi | 与笔记本同一局域网的 SSID 和密码，国家码 `CN`；优先用有线网完成首次部署 |
| 本地化 | 时区 `Asia/Shanghai`，键盘 `us` |
| SSH | 开启 SSH，优先预置 `<YOUR_SSH_KEY>.pub`；也可首次密码登录后安装公钥 |

若当前 Imager 对该 Ubuntu 镜像不提供自定义设置，在写入后的启动分区用 Ubuntu cloud-init 的 `user-data` / `network-config` 完成相同设置后再首次上电。使用稳定的 5 V / 3 A 电源和散热；USB 外设供电不足时用有源 Hub，电机使用独立的额定电源。

### 2.2 首次连接、免密 SSH 与固定寻址

首次上电等待 **2–3 分钟**让 cloud-init 初始化。以下在 **Ubuntu 笔记本**执行，`.local` 需要 mDNS；解析失败时到路由器 DHCP 租约中找新设备，`ip neigh` 仅显示已发现的邻居，并非完整扫描。

```bash
ssh '<RPI_USER>'@'<RPI_HOST>'.local
ip neigh
ssh '<RPI_USER>'@'<RPI_IP>'
# 已有密钥可直接复用；没有时生成一对，私钥只留在笔记本
ssh-keygen -t ed25519 -f ~/.ssh/'<YOUR_SSH_KEY>'
ssh-copy-id -i ~/.ssh/'<YOUR_SSH_KEY>'.pub '<RPI_USER>'@'<RPI_IP>'
```

在笔记本 `~/.ssh/config` 添加别名（将尖括号及其中内容整体替换）：

```sshconfig
Host exo-pi
    HostName <RPI_IP>
    User <RPI_USER>
    IdentityFile ~/.ssh/<YOUR_SSH_KEY>
    IdentitiesOnly yes
    ServerAliveInterval 30
```

之后用 `ssh exo-pi`。在树莓派运行 `cloud-init status --wait`、`hostnamectl`、`uname -m`（应为 `aarch64`）和 `ip -br address` 核对状态。若需 `.local` 服务，安装并启用 `avahi-daemon`。**推荐在路由器按新板网卡 MAC 保留 DHCP 地址**，使 `<RPI_IP>` 固定；新板 MAC 不同，必须更新绑定和 SSH 别名。

无权设置路由器时，可在树莓派现有 `/etc/netplan/*.yaml` 中为实际网卡合并静态地址配置：`dhcp4: false`、`addresses: [<RPI_IP>/<PREFIX>]`、`routes: [{to: default, via: <GATEWAY_IP>}]`、`nameservers: {addresses: [<DNS_IP>]}`。保留 Wi-Fi 的 `access-points`，不要重复定义同一网卡；地址须避开 DHCP 池并核对网关。用 `sudo netplan try` 验证连接后确认生效。换网后重新发现地址，不把旧实验机 IP 当作默认值。

### 2.3 基础系统、软件源与运行环境

Ubuntu 24.04 使用 deb822 源 `/etc/apt/sources.list.d/ubuntu.sources`。国内网络可先备份该文件，再将 Ubuntu **arm64 ports** 的 `URIs:` 改为 `https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/`，保留 `Signed-By`、组件及 `noble` / `noble-updates` / `noble-backports` / `noble-security` 套件；不要混入 amd64 的 `ubuntu/` 源或其他发行版。

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y ca-certificates curl locales software-properties-common \
  openssh-server avahi-daemon rsync git iproute2 usbutils rfkill \
  can-utils v4l-utils joystick python3-venv python3-pip python3-serial bluez
sudo timedatectl set-timezone Asia/Shanghai
sudo timedatectl set-ntp true
sudo systemctl enable --now ssh avahi-daemon bluetooth
sudo usermod -aG dialout,video,input,bluetooth "$USER"
# 可选：仅配置当前用户的 pip 镜像
python3 -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

**退出 SSH 并重新登录**使组权限生效，`id` 核对四个组。各终端分别加载 ROS 环境；时间同步用于跨机展示和归档，传感器同步仍按第 4 节验证。安装 ROS 源及无桌面组件，依据 [ROS 2 Jazzy 官方安装流程](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Installation/Ubuntu-Install-Debs.rst)及其 [APT 源配置](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Installation/_Apt-Repositories.rst)：

```bash
sudo locale-gen en_US.UTF-8
export LANG=en_US.UTF-8
sudo add-apt-repository -y universe
EXO_ROS_APT_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' \
  https://github.com/ros-infrastructure/ros-apt-source/releases/latest)
EXO_ROS_APT_VERSION=${EXO_ROS_APT_VERSION##*/}
curl -fL -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${EXO_ROS_APT_VERSION}/ros2-apt-source_${EXO_ROS_APT_VERSION}.noble_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
sudo apt install -y ros-jazzy-ros-base ros-jazzy-joy ros-jazzy-v4l2-camera
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages ~/.venvs/exo-capture
source ~/.venvs/exo-capture/bin/activate
python3 -m pip install --only-binary=:all: numpy 'av>=12,<17'
python3 -c 'import rclpy, av, numpy; print(av.codec.Codec("libx264", "w"))'
```

最后一条必须成功，确认虚拟环境同时能访问系统 ROS 包和 H.264 编码器。源码同步后可在此环境安装 `python3 -m pip install -e src/rokid_rpi_bt -e src/exo_hud -e src/exo_viz`。4B 不安装 ROS Desktop 或大体积训练环境；训练在笔记本完成。

### 2.4 五大外设接线与配置

#### ① CAN 扩展板 / USB-CAN：双腿 IMU 与双侧 RS01 / AK10-9

断电接线，CAN_H 对 CAN_H、CAN_L 对 CAN_L，按适配器规范连接参考地；总线两端各一个 120 Ω 终端，断电测 H–L 约 60 Ω。核对设备电压、左右节点 ID、协议和 **1 Mbit/s** 波特率。Pi GPIO 为 3.3 V 逻辑，裸 MCP2515 控制器需 CAN 收发器，不能直接接 CAN_H/L；具体 HAT 引脚以板卡原理图为准。

**SPI CAN HAT**：安装在 40-pin 排针，核对 SPI 总线、片选、IRQ 和晶振。备份后编辑 `/boot/firmware/config.txt`，在适用的 `[all]` 段启用；下面的 overlay **只启用与实物一致的一种**：

```ini
[all]
dtparam=spi=on
# 当前 MCP2515 12 MHz HAT：单通道 SPI0 CE0，BCM GPIO25 中断
dtoverlay=mcp2515-can0,oscillator=12000000,interrupt=25,spimaxfrequency=2000000
# MCP2515 16 MHz 板卡示例（替换上一行，须核对实物晶振）
# dtoverlay=mcp2515-can0,oscillator=16000000,interrupt=25
# MCP2518FD 示例（替换上一行）：SPI0 CE0，40 MHz，BCM GPIO25
# dtoverlay=mcp251xfd,spi0-0,oscillator=40000000,interrupt=25
```

双通道 MCP2515 HAT 需分别配置 `mcp2515-can0` / `mcp2515-can1`，按板卡原理图核对两路 CE、IRQ 和晶振，重启后分别检查 `can0` / `can1`；不要把单通道 GPIO25 示例直接复制到第二路。当前 12 MHz HAT 尚待写入 overlay 并重启验证。8 / 12 / 16 / 40 MHz 等必须核对实物，IRQ 为 BCM 编号；不可因能生成 `can0` 就认为晶振参数正确。overlay 语法见 [Raspberry Pi 官方说明](https://github.com/raspberrypi/firmware/blob/master/boot/overlays/README)。重启后用 `ip -br link`、`sudo dmesg | grep -iE 'can|mcp|spi'` 核对驱动；内核未带对应 overlay 时需先解决板卡支持，不复制其他型号设置。

**USB CANable2**：插入 USB，`lsusb` 和 `ip -br link` 检查固件模式。gs_usb / candleLight 固件直接呈现 SocketCAN；SLCAN 固件呈现 `/dev/ttyACM*`，用权限脚本创建稳定别名并授权 `dialout`：

```bash
bash src/exo_hardware/scripts/setup_mti670_can_permission.sh /dev/ttyACM0
# 重新插拔并重新登录，核对 /dev/mti670_can
ls -l /dev/mti670_can
# SLCAN 若需转成内核网络接口，-s8 为 1 Mbit/s；随后核对实际接口名
sudo slcand -o -c -s8 /dev/mti670_can can0
sudo ip link set can0 up
```

串口直连后端 `CAN_BACKEND=slcan CAN_PORT=/dev/mti670_can` 与 `slcand` 二选一，不能同时占用串口。SLCAN 接口波特率由串口命令配置；下面 `type can bitrate` 用于原生 SocketCAN 控制器。

```bash
# 原生 SocketCAN 正常总线模式（每次重启后检查并配置）
sudo ip link set can0 down
sudo ip link set can0 up type can bitrate 1000000 loopback off
ip -details -statistics link show can0
candump -L can0
```

独立台架、**断开电机与实物总线**后才做发送环回；适配器须支持控制器环回：

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 loopback on
sudo ip link set can0 up
# 终端 A
candump -L can0
# 终端 B，发送测试帧；终端 A 应看到该帧
cansend can0 123#11223344
# 结束测试后恢复正常模式，再接回设备
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 loopback off
sudo ip link set can0 up
python3 test/can/rpi_can_test.py inspect
python3 test/can/rpi_can_test.py sniff --interface can0 --duration-s 10
```

双电机兼容 **灵足 RS01** 和 **CubeMars AK10-9 V3.0 KV60**。使用 `MOTOR_PROFILE=rs01|ak10_9_servo|ak10_9_mit` 选择 [YAML profiles](src/exo_hardware/config/) 中的 `motor_rs01.yaml`、`motor_ak10_9_servo.yaml` 或 `motor_ak10_9_mit.yaml`，用 `MOTOR_MODE=monitor|control` 切换只读/控制。AK 需先通过 R-Link + CubeMarsTool 设置 ID 1/2、1 Mbps、主动上报或 MIT 格式与缩放范围，详见 [AK10-9 V3 台架设置指南](docs/AK10_9_V3_SETUP_GUIDE.md)。Servo 使用扩展 `0x0101/0102` 电流命令与 `0x2901/2902` 状态；Classic MIT 用标准 `0x001/002`，均不与 MI1 `0x181/281/481` 等 ID 冲突。切换前运行：

```bash
python3 test/can/rpi_can_test.py check-bus-ids \
  --motor-type ak10_9_servo --motor-ids 1 2 --imu-protocol mi1 --imu-ids 1 2
MOTOR_PROFILE=ak10_9_servo MOTOR_MODE=monitor \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh --check
```

`test/can/` 提供环回和被动解码工具；本机回显不证明物理总线已打通，还须核对双 IMU 与左右电机实际反馈。**零助力采集只监听反馈**，在已能自主上报的设备上运行：

```bash
MOTOR_PROFILE=rs01 MOTOR_MODE=monitor WITH_IMU=true WITH_RECORDER=false \
  bash src/exo_hardware/scripts/start_rpi4b_headless.sh
```

该模式不启动力矩调幅节点、不发 CAN 控制命令；IMU 型号和 ID 须先核对 `src/exo_hardware/config/imu.yaml`。AK Servo 应在上位机配置周期主动上报；MIT 可能仅在收到命令后回复，monitor 不发送进入/请求命令。RS01 未使能时是否自主上报仍待实测，若没有反馈需先在无人台架处理设备上报配置，不能把空话题当成功。助力控制使用 `MOTOR_MODE=control`，保持 `auto_enable: false`，中立解锁后手动使能、**10 N·m 硬限幅**，左右符号 `-1/+1`；AK Servo 停止使用零电流自由转动，禁止制动电流停机，并完成第 4 节急停与通信故障验收。4B 主入口为 `start_rpi4b_headless.sh`，旧 Pi 5 脚本仅保留兼容用途。

#### ② USB 手柄 / 2.4G 接收器

接收器或有线手柄插树莓派 USB，`ls -l /dev/input/js0`、`id` 确认设备与 `input` 权限。无 `js0` 时检查 `sudo modprobe joydev`；多手柄时重新核对设备序号。逐键按下、保持、释放及拔线：

```bash
python3 test/gamepad/rpi_gamepad_test.py discover
python3 test/gamepad/rpi_gamepad_test.py probe --device /dev/input/js0 --duration-s 15
jstest /dev/input/js0
# 另开终端，不要与已经运行的 joy_node 重复启动
source /opt/ros/jazzy/setup.bash
ros2 run joy joy_node --ros-args -p device_id:=0 -p autorepeat_rate:=50.0
# 再开终端并 source ROS，查看全部轴和按钮
ros2 topic echo /joy
```

录制开关使用 **Start（button 7）**：每次按下边沿切换开始/停止录制，长按不应重复切换；映射需逐手柄实测。`exo_viz stream` 可用 `--record-toggle-btn 7` 配置，也可分配独立 start/stop 按钮；录制状态须与文件落盘一起验收。

采集器按钮 **0 / 1 / 2 = 请求 / 撤销 / 紧急标记**，每个新手柄都需实测映射。紧急标记不替代硬线急停。驱动用按钮 0 / 1 调幅，不能与采集映射混用；只采集时用独立 `joy_node` 或上述 monitor 模式。

#### ③ 前视 USB 摄像头：HZXC `0edc:2050`

插树莓派 USB，按 USB ID 与设备能力定位，`/dev/video0` 不是跨板固定编号。优先使用 `/dev/v4l/by-id/` 的稳定路径（如可用）：

```bash
lsusb -d 0edc:2050
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
v4l2-ctl -d /dev/video0 --set-fmt-video=width=640,height=480,pixelformat=MJPG \
  --set-parm=30 --stream-mmap --stream-count=300 --stream-to=/dev/null
```

主采集配置为 **MJPG 640×480 @ 30 fps**，先结束独占测试再启动 ROS 相机节点。安装了 `v4l2_camera` 不代表当前版本可直接解码 MJPG；用 `ros2 run v4l2_camera v4l2_camera_node --ros-args -p video_device:=/dev/video0` 检查支持参数与格式。若只支持 YUYV，需实测该模式吞吐，或使用已验证的 MJPG 解码发布器（可选安装 `ros-jazzy-usb-cam`，配置 `mjpeg2rgb`）。**采集器最终需要 `/camera/image_raw` 的 `sensor_msgs/Image`，`rgb8` / `bgr8`，不是 JPEG 压缩话题**。通过话题重映射或采集参数对齐名称，核对实际 30 fps、颜色及 CPU 后再录制，不能把 MJPG 的独占测试结果当作 ROS 并发结果。

若选择 MJPG 解码路径，可用下面的 `usb_cam` 起点（格式参数参见 [驱动说明](https://github.com/ros-drivers/usb_cam)；需在本机验证）：

```bash
sudo apt install -y ros-jazzy-usb-cam
source /opt/ros/jazzy/setup.bash
ros2 run usb_cam usb_cam_node_exe --ros-args \
  -p video_device:=/dev/video0 -p image_width:=640 -p image_height:=480 \
  -p framerate:=30.0 -p pixel_format:=mjpeg2rgb -r image_raw:=/camera/image_raw
# 另开 ROS 终端
ros2 topic hz /camera/image_raw
```

#### ④ Rokid 智能眼镜：树莓派蓝牙直连与 HUD

在 4B 仓库根目录安装蓝牙依赖，完成后退出 SSH 并重新登录，再激活 `exo-capture` 环境：

```bash
bash src/rokid_rpi_bt/scripts/setup_ubuntu24_rpi.sh
source ~/.venvs/exo-capture/bin/activate
python3 -m pip install -e src/rokid_rpi_bt
bluetoothctl --version
rokid-bt scan --timeout 8
# 若发现 BLE 引导服务，用它读取真实 Classic MAC 和 RFCOMM 服务信息
rokid-bt bootstrap '<BLE_MAC>' --save
bluetoothctl
```

在 `bluetoothctl` 交互终端依次执行 `power on`、`agent on`、`default-agent`、`scan on`、`pair <CLASSIC_MAC>`、`trust <CLASSIC_MAC>`、`connect <CLASSIC_MAC>`、`scan off`、`quit`。眼镜需可配对并确认提示；BLE 地址与 Classic 地址不能混用。

```bash
# BLE 引导可用时
rokid-bt info --ble '<BLE_MAC>'
rokid-bt toast --ble '<BLE_MAC>' --text "4B connection OK"
# 已知 Classic MAC、服务 UUID 和 Channel 时可直接连接，无需 BLE 广播
rokid-bt info --mac '<CLASSIC_MAC>' --uuid '<RFCOMM_UUID>' --transport socket --channel '<CHANNEL>'
rokid-bt toast --mac '<CLASSIC_MAC>' --uuid '<RFCOMM_UUID>' --transport socket \
  --channel '<CHANNEL>' --text "4B connection OK"
```

当前眼镜实测服务 UUID 为 `6f09b1e1-446d-4fa7-b0f1-1e7e122f6c2d`、Channel `3`；新眼镜需重新发现，已绑定设备可能不广播 BLE 引导服务。状态 HUD / Toast 入口为 [src/exo_hud/](src/exo_hud/)，支持眼镜提示和 Ubuntu 桌面显示，运行参数用 `PYTHONPATH=src/exo_hud python3 -m exo_hud --help` 核对。HUD 显示 REC/IDLE 录制指示，开始/停止事件通过 Rokid Toast 提示；需使用同一录制遥测副流，核对眼镜提示与手柄、看板及落盘状态一致。Toast 已有实测证据，自定义 HUD 与全链路联动仍需真机验收；眼镜不作为连续主视觉源，掉线不应中断采集。

<a id="⑤-ubuntu-笔记本lan-图形化遥测"></a>

#### ⑤ Ubuntu 笔记本：LAN 图形化遥测与控制中心

[src/exo_viz/](src/exo_viz/) 提供 4B 遥测推流与笔记本图形化看板入口，查看双腿 IMU、双电机、手柄、相机与提示状态。笔记本保持 Ubuntu 22.04，**无需重装 ROS 2 Jazzy**；4B 采集并通过 LAN 发送遥测，笔记本使用独立 Python 环境运行看板。两机在同一可互通网段，核对监听地址、端口及防火墙。看板支持远程录制开始/停止，以及归档列表 Replay / Delete；传感器展示保持只读，录制控制不改变电机使能或力矩。删除前核对试次和备份；活动试次不能删除。

```bash
# 两机均可从源码查看 CLI，按 --help 选择推流/看板子命令与地址
PYTHONPATH=src/exo_viz python3 -m exo_viz --help
# 笔记本独立虚拟环境，不复制树莓派的 arm64 .venv
python3 -m venv ~/.venvs/exo-view
source ~/.venvs/exo-view/bin/activate
python3 -m pip install -e src/exo_viz -e src/exo_hud
```

**推荐统一启动**（自动管理 Pi SSH 进程和远程控制目标）：

```bash
./scripts/start_exo_console.sh --check
./scripts/start_exo_console.sh --open \
  --pi-host '<RPI_HOST>' --pi-user '<RPI_USER>' --pi-motor-type ak10_9_servo
# 高级路径 / 多网卡设置使用 dashboard CLI；脚本不转发这些高级参数
PYTHONPATH=src/exo_viz python3 -m exo_viz dashboard \
  --pi-host '<RPI_HOST>' --pi-user '<RPI_USER>' --pi-motor-type ak10_9_servo \
  --pi-repo '~/exo_IL' --pi-python '~/.venvs/exo-capture/bin/python' \
  --laptop-host '<LAPTOP_IP>'
```

以上启动方式选一个。脚本解释器顺序为 `EXO_PY` → conda `exo-control` → `python3`；仅 `--open` 自动打开浏览器，`--check` 不启动服务、不联网。脚本支持 `--host`、`--port`、`--udp-port`、`--pi-host`、`--pi-user`、`--pi-ssh-key`、`--pi-motor-type`、`--recordings-dir`、`--demo`、`--open`、`--check`、`--help`（或 `-h`）。`exo-console` 等价于 dashboard 子命令，不能接收脚本专用 `--open` / `--check`。

默认 SSH 为 `lycraspi@lycraspi.local`，远程源码 `~/exo_il_rpi`，推流 Python `~/yolo_bench/.venv/bin/python`；HUD Python / Rokid 仓库为 `~/rokid_rpi_bt/.venv/bin/python` / `~/rokid_rpi_bt`。新板须在网页高级设置中改为实际路径。SSH 使用公钥及 BatchMode，不提供密码输入框。多网卡时填写 Laptop IP。启动成功后，确认实时遥测和设备就绪状态；Running 仅表示 SSH 子进程尚在运行。

`--camera-off` **仅用于 `exo_viz stream`**，不能传给 dashboard 或一键脚本。总控台中取消 Start Camera，或 `/api/pi/start` 配置 `{"camera_off":true}`，即可启动时关闭相机；之后可独立开关。手动启动示例：

```bash
PYTHONPATH=src/exo_viz python3 -m exo_viz stream --source raw \
  --target-host '<LAPTOP_IP>' --motor-type ak10_9_servo --camera-off \
  --recordings-dir "$HOME/exo_recordings" --control-host 127.0.0.1 --control-port 9872
```

总控台 HTTP 默认 `127.0.0.1:8765`；自动启动的 Pi 控制服务供可信 LAN 访问（默认 9872），遥测发到笔记本 UDP 9870，HUD 副流发到 Pi 回环 UDP 9871。各 API 均校验 Host / Origin / Referer，无额外认证或 TLS。

| 方法 | API | 用途 / 请求体 |
| --- | --- | --- |
| GET | `/api/pi/status` | 配置、进程状态、错误与日志 |
| POST | `/api/pi/probe`、`/api/pi/start` | Test SSH / 启动；可传 `PiLaunchConfig` 字段，如 `{"motor_type":"ak10_9_servo","camera_off":true}` |
| POST | `/api/pi/stop` | `{}`；停止推流及 HUD，清除远程目标 |
| POST | `/api/pi/hud/start`、`/api/pi/hud/stop` | 独立启停 HUD；start 可传配置，stop 使用 `{}` |
| GET | `/api/camera/status`、`/api/sensors/status` | 相机与各传感器状态 |
| POST | `/api/camera/start`、`/api/camera/stop` | `{}`；独立开关相机 |
| POST | `/api/sensors/refresh` | `{"sensor":"all"}`；也支持 `imu`、`imu_left`、`imu_right`、`motors`、`can`、`gamepad`、`camera` |

raw 刷新会重开对应设备；CAN 仍只接收，相机 OFF 时刷新不强行打开。ROS 模式只报告话题新鲜度，关闭相机只停止此订阅者处理，不停止外部 ROS 相机发布者。HUD 独立停止不影响推流；Stop Pi 会停止两者。关闭总控台也会尝试清理远端，同一 Pi 用户下匹配的其他 stream/HUD 实例可能被一起停止，因此只运行一个控制中心。

**手动 ROS 2 推流方式**：用于已有 ROS 发布者的链路，替代上面的自动启动；不要同时启动两套推流/相机实例。先在笔记本启动看板，再在 4B 启动推流：

```bash
# 笔记本（已安装 src/exo_viz 的环境），浏览器打开 http://127.0.0.1:8765
python3 -m exo_viz dashboard --host 127.0.0.1 --udp-host 0.0.0.0 --udp-port 9870 \
  --recordings-dir "$HOME/rpi_archive" --replay-root "$HOME/rpi_archive" \
  --remote-control-url http://127.0.0.1:9872
# 笔记本另一终端：经 SSH 转发 Pi 录制控制端口
ssh -N -L 9872:127.0.0.1:9872 exo-pi
# 4B（已安装 src/exo_viz、source ROS 的 exo-capture 环境）
python3 -m exo_viz stream --source ros2 --target-host '<LAPTOP_IP>' --target-port 9870 \
  --also-hud-host 127.0.0.1 --also-hud-port 9871 \
  --motor-type ak10_9_servo --record-toggle-btn 7 \
  --recordings-dir "$HOME/exo_recordings" --control-host 127.0.0.1 --control-port 9872
# 4B 另一终端：将同一遥测流的提示发送眼镜；配对参数取本机值
python3 -m exo_hud --source udp --host 127.0.0.1 --port 9871 --display rokid \
  --rokid-mode toast --mac '<CLASSIC_MAC>' --uuid '<RFCOMM_UUID>' --channel '<CHANNEL>'
# 笔记本可单独验证桌面 HUD，明确此处为模拟输入；需 sudo apt install python3-tk
python3 -m exo_hud --source mock --display ubuntu --once
```

录制控制默认 `--control-host 127.0.0.1`，上例显式保持仅回环监听，通过 SSH 转发访问。`--control-allowed-hosts HOST:PORT` 可重复指定额外允许的 HTTP Host，仅在确需额外访问地址时配置；它不是监听地址或客户端 IP 白名单。看板用 `--replay-root` 指定允许回放的目录（可重复），回放文件必须位于允许目录内。

上例中 `exo_hud` 在 4B 本地运行，副流显式发往 `127.0.0.1:9871`，主遥测仍发往笔记本 `9870`。若改在笔记本运行 `exo_hud`，推流端设置 `--also-hud-host <LAPTOP_IP>`，HUD 监听 `--host 0.0.0.0 --port 9871`。看板 UDP `9870` 与 HUD UDP `9871` 分开，避免同机端口冲突；如启用防火墙，放行 4B 到笔记本的 UDP `9870`，HUD 也在笔记本时再放行 UDP `9871`。使用 `python3 -m exo_viz stream --help` 核对部署版本参数。浏览器 Recording Control & Archive 中 Start/Stop 操作经 SSH 转发发送到 Pi；列表区分 Pi/Local，支持回放与删除。此处归档为遥测 JSONL，完整原始相机/传感器试次仍按第 6.2 节采集与校验。ROS 模式订阅已有话题，避免直接重复打开正在采集的相机；可选缩略图依赖 OpenCV，按模块说明安装并实测带宽/CPU。`--source mock` 仅验证显示，不能作为实物验收证据。

### 2.5 源码同步与 32 GB 存储管理

以下在 **笔记本仓库根目录**执行；先按 2.2 节设置 `exo-pi` 别名。仅同步源码，在新板重建虚拟环境，不同步开发机的训练权重、环境或大数据：

```bash
ssh exo-pi 'mkdir -p ~/exo_IL ~/exo_recordings'
rsync -av --exclude='.git/' --exclude='.venv/' --exclude='.venvs/' \
  --exclude='__pycache__/' --exclude='build/' --exclude='install/' --exclude='log/' \
  --exclude='exo_recordings/' --exclude='rpi_archive/' --exclude='weights/' --exclude='data/' \
  ./ exo-pi:~/exo_IL/
# 每批结束后回传整个试次目录；本地选择实际归档目录
mkdir -p ./rpi_archive
rsync -av --progress exo-pi:~/exo_recordings/ ./rpi_archive/
PYTHONPATH=src/exo_il python3 -m exo_il.data_collection validate --dataset-root ./rpi_archive
```

源码同步已排除 `rpi_archive/`，避免把备份传回板卡。同步不使用 `--delete`。归档端须安装 NumPy / PyAV；校验哈希和视频、抽查回放并确认第二份备份后，再按试次 ID 手动清理板卡副本，不能只凭 rsync 成功删除原件。

4B 每轮运行 `df -h "$HOME"`、`du -sh ~/exo_recordings`；为系统、更新与收尾预留空间，建议开始录制前至少留 4 GiB，并按实测码率估算整批容量。采集器低于 1 GiB 会报错收尾，该阈值是最后防线。第 5 节约 260 MB / 5 分钟来自模拟，不作为实际容量保证。不装训练环境；依赖安装后可 `python3 -m pip cache purge`、`sudo apt clean` 清理下载缓存。

### 2.6 新树莓派迁移验收 Checklist

按顺序逐项记录型号、版本、命令输出与通过时间；离线测试通过不能替代以下实机验收。

1. [ ] **系统与连接**：确认 Pi 4B、`aarch64`、Ubuntu Server 24.04、时区/NTP、`cloud-init` 完成；SSH 别名可免密登录，DHCP 保留或静态地址重启后稳定。
2. [ ] **软件与权限**：`id` 含四个设备组，BlueZ ≥5.72，ROS Jazzy 与 `exo-capture` 的 `rclpy` / NumPy / PyAV / `libx264` 导入成功；完成源码同步。
3. [ ] **CAN**：按 `test/can/` 先做隔离环回，再被动监听真实总线；左右 MI1 与所选 RS01 / AK10-9 的 ID、单位、频率和错误计数正确；只读监视不发送控制帧。未上报的设备单独标记待验收。
4. [ ] **手柄**：按 `test/gamepad/` 验证全部轴、按钮 0/1/2、Start 7 录制边沿与断连，`/joy` 正常；无力矩调幅节点与采集按钮冲突。
5. [ ] **相机**：`v4l2-ctl` 确认 HZXC ID 与 MJPG 640×480 @ 30 fps，ROS 原始图像话题可用；核对颜色、独立帧率与时钟。
6. [ ] **眼镜与提示**：`rokid-bt info/toast` 成功；`exo_hud` 的桌面/HUD 状态显示与真实输入一致，按 `test/hud/` 复查；断开眼镜后主采集继续。
7. [ ] **跨机遥测**：按 `src/exo_viz/` 启动 4B 推流和笔记本看板，按 `test/viz/` 验证数据、陈旧/断流提示与重连；明确真实流和 mock，展示不改变控制状态。
8. [ ] **整机录制与归档**：执行第 6.2 节 `exo_il.data_collection`，先 25 s 再 300 s，最后 30 min；检查各路计数、视频、同步误差、温度/降频和磁盘余量，`validate` 与备份回放通过。助力控制另按第 4 节完成无人台架与急停验收。

## 3. 已完成的工作与测试证据

| 环节 | 结果 | 对下一步的影响 |
| --- | --- | --- |
| 4B + HZXC | MJPG 640×480 实测 29.66 fps，720p 和 1080p 均约 30 fps。[相机样图](test/output/usb_cam_sample.jpg) | 先用 640×480，补测走动模糊、视野、延迟和并发写盘 |
| 4B + Rokid | 三档连续单拍仅 0.07–0.14 fps，单帧 P50 约 1.55–1.70 s。[眼镜样图](test/output/rpi_photo.webp) | 未达到 ≥5 fps、帧年龄 P95 ≤200 ms 的视觉要求。眼镜掉线时主采集应继续 |
| 4B + YOLO11n | 320×320 FP32、4 线程、60 帧，端到端 7.52 fps，推理 P95 124.84 ms。[原始指标](test/yolo/output/rpi_yolo_metrics.json) | 尚不能支撑 10 Hz 慢环。该测试只衡量吞吐，不提供楼梯识别精度 |
| 控制与训练 | 已实现双速率回放、状态机、三阶段训练、ROS 2 桥、日志与导出。12 个合成场景离线验收通过 | GTX 1650 冒烟记录见[软件交接](docs/HANDOFF.md)。真实教师权重、实采训练和边缘延迟待验证 |
| 本地回归（2026-12-13） | 全部 9 套共 553 项在开发机完整通过（0 失败、0 错误、0 跳过，含 `test/viz` 111 项全部 socket 与子进程测试）；12 场景合成验收通过 | 分套数量见 [6.3](#63-开发机回归与离线回放)；离线结果不替代整机验收 |
| 4B + 手柄（2026-12-13） | `Flydigi Dune Fox`（Xbox 360 手柄）已在 `/dev/input/js0` 验证 | 继续验收采集按钮映射、断连与硬线急停 |
| 4B → Ubuntu 笔记本（2026-12-13） | `exo_viz` 的 live LAN `raw` 流已验证手柄 + HZXC 摄像头 | ROS 话题、CAN 反馈与眼镜联动仍需独立验收 |
| 4B + CAN HAT（2026-12-13） | 已确认 MCP2515、12 MHz 晶振；尚待配置 `/boot/firmware/config.txt` overlay 并重启 | 接口枚举、隔离环回和实物总线反馈待验证 |

[硬件交接记录](docs/HANDOFF_20261212.md)提供 4B 实测条件。下文沿用[实验方案](docs/EXPERIMENT_PLAN.md)中的实验设计和延迟预算。所有目标均需在 4B 整机上重新验收。

## 4. 后续测试顺序与验收标准

### 4.1 单设备测试

建议单设备原始流先录 60 s 静态基线，再录动态动作，保留原始数据、设备序列号、固件、安装照片、标定参数和测试结果。用源时间戳或帧号计算实际频率、丢包和最大间隔，分开报告重复值与缺失值。

| 通道 | 操作 | 通过条件或需提交的结果 |
| --- | --- | --- |
| 前视 RGB | 俯角从 20°–35° 试装，白天、暗光、逆光下分别接近、转身和路过。用同步灯核对帧与时钟 | 约 30 个不同帧/s，能看清前方 0.8–3.5 m 和首级边缘。报告丢帧率及帧年龄 P50/P95/P99，P95 ≤200 ms |
| 左右 IMU | 六面静置，测零偏、重力模长和噪声。两块板固定在一起同步摆动，再分别抬左右腿 | 轴向与符号正确，静止加速度模长约 9.81 m/s²，无饱和。原始 200 Hz，双侧采样时间差 <2 ms，输出 100 Hz。记录 m/s² 和 rad/s |
| RS01 与编码器 | 无人台架逐侧核对 ID、零位、方向和角度，再核对双侧反馈与参考力矩，记录温度和故障 | 左右顺序正确，位置 rad、速度 rad/s、力矩 N·m。给出零漂、力矩误差曲线、跟踪 RMSE 和最大变化率，关节测量误差目标 ≤0.5 N·m |
| 手柄 | 逐键按下、保持、松开，测试短按、撤销、重请求及拔线。同步记录原始 Joy 和事件 | 每次动作对应正确边沿，按键到接收延迟目标 <20 ms。释放、撤销、禁用分别验证，重连不应自动恢复助力 |
| 第三视角 | 固定侧前方，完整拍下双脚和首级台阶，拍到首尾同步灯 | ≥60 fps，能逐帧辨认左右脚触地、离地及首级落脚。60 fps 时每帧约 16.7 ms，视频判读精度与硬件同步误差分别报告 |
| Rokid | 先验证连接和 Toast，再测识别结果提示、按需抓拍、音频、自定义 HUD 及断连 | 记录提示延迟与失败率，对比开关眼镜前后的主采集丢帧及快环延迟 |
| sEMG | 闭环评估前做静息、参考收缩和同步脉冲测试，双侧记录股直肌及臀大肌或股二头肌 | 检查通道、噪声、削顶、运动伪迹与时钟漂移，首步和稳态分别计算 RMS、iEMG |

### 4.2 全链路与台架测试

1. **只采集，无助力。** 在 4B 上部署 Jazzy、相机和传感器节点。先联调单路，再并发录制。以 4B 单调时钟为基准，试次首尾用 4B 控制两台相机可见的同步灯并记录切换时刻。将设备时间映射到主机时钟，另用双 IMU 同步摆动验证相对偏差。报告偏移、漂移和残差，传感器同步目标 <10 ms。缺少源时间戳时标记同步精度未验证，不能仅凭 ROS 接收时间或视频帧间隔判定达标。
2. **持续录制与故障回放。** 建议先测 25 s，再连续运行 30 min。记录各路有效率、最长断流、CPU 温度、降频、磁盘吞吐、队列积压和循环超期次数。回放时注入 IMU 丢包、相机陈旧帧和手柄撤销，核对 IMU 超过 30 ms 禁止新确认、视觉超过 200 ms 禁止新准备、撤销后旧计划失效。
3. **部署性能。** 在同一组楼梯视频上比较 224×224 地形 CNN 和 YOLO11n INT8，记录识别错误与速度，视觉单路争取 ≥15 fps。在 4B 上将视觉推理限制为 1–2 线程，与日志分离，预留一个核心给快环。全负载下测 10 Hz 慢环 P95 ≤60 ms、P99 ≤80 ms 和 100 Hz 快环 P99 ≤5 ms。负载过高时优先保障采集和快环，只处理最新图像，暂停 HUD 和在线推理，保留原始视频做离线回放。若快环仍超预算，在 4B 上评估 C++ 与 ONNX Runtime 或 NCNN。降级结果单独记录。
4. **无人台架与硬件在环（HIL）。** 由 4B 通过 CAN 适配器直连 RS01。先核实电机固件是否支持通信超时保护，再测手动使能、限幅、斜率、进程停顿、CAN 断连、驱动故障和硬线急停。记录失联后电机的实际响应、切断时间和机械衰减时间。4B 上的超时检查依赖驱动进程持续运行。独立停机能力未验证前，穿戴试次仅做无助力采集。

[驱动配置](src/exo_hardware/config/torque_control.yaml)的命令与报告设定为 50 Hz，力矩上限 10 N·m，斜率参数为 0。100 Hz 是算法快环目标。台架上需分别测量实际命令与反馈频率，并根据本体实测确定力矩和变化率边界。

## 5. 4B 数据采集方案

### 5.1 先导前需要打通的接口

[ROS 采集源](src/exo_il/exo_il/data_collection/sources.py)每 10 ms 取一次各话题的最新值，保存接收时间 `stream_receipt_ns` 和有效标记。**100 Hz 日志不代表每个传感器都更新了 100 次。** 正式采集应另存源时间、序号、主机接收时间和特征就绪时间，统一用单调时钟纳秒。回放时仅使用决策时刻已就绪的数据。

| 数据流 | 当前接口 | 先导前要完成的事 |
| --- | --- | --- |
| IMU | `/exo/imu/left/data`、`/exo/imu/right/data`，`sensor_msgs/Imu` | 在 4B 另存 200 Hz 原始六轴流，验证左右顺序、SI 单位和缺包。模块提供采样时间时同步记录两侧 `sample_time_us` 话题 |
| 关节 | `/exo/joint_states`，`JointState`，按左、右取前两项位置和力矩 | 另存原始速度、指令、反馈和 `/exo/motors/status`。确认关节名及顺序，明确教师曲线来源、版本和时间基准 |
| 手柄 | `/joy`，`Joy`。采集器读取按钮 0/1/2 为请求、撤销、紧急标记 | 另存摇杆和全部按键边沿。驱动的摇杆映射用按钮 0/1 调节力矩，采集时单独运行 joy 节点，避免混用 |
| 前视 | `/camera/image_raw`，`Image`，推荐 `rgb8` / `bgr8`。可选 `/vision/stair_score` | 已按相机实际到达的帧独立编码和索引。检查 4B 实际写入帧率和丢帧。未发布的分数不能视作模型预测 |
| 参考视频、肌电与教师 | 独立文件，以 `trial_id` 和同步事件关联 | 建立文件索引和校验清单。视频标注、肌电和教师目标仅供离线监督或评估，不进入 `controller_inputs` |

**32 GB 卡的容量预算**　开发机用加速模拟时钟录了 5 分钟等长数据，640×480、30 fps 的合成运动画面共 9,000 帧，双腿 IMU 各 60,000 条，关节与手柄各 15,000 条。总计约 **260 MB**，其中视频约 226 MB，30,000 条同步快照约 24 MB，其余为原始 CSV、时间索引和元数据。未计第三视角视频。模拟时限制了送帧速度，4B 的实时吞吐、丢帧和实际容量需按现场录制结果核算。

| 每次 ROS 录制生成的文件 | 内容 |
| --- | --- |
| `camera.mp4`、`camera_timestamps.csv` | 有图像时生成。H.264 软件编码，目标码率上限 6 Mbit/s。每个接收并入队的图像只写一次。零起始帧号关联主机接收时间和 ROS 消息时间 |
| `imu_left.csv`、`imu_right.csv` | 每条收到的 IMU 消息一行，记录三轴加速度和角速度，保留 100 Hz 快照间的更新 |
| `motors.csv`、`gamepad.csv` | 关节名称、位置、速度、力矩，以及手柄全部轴和按钮。数组列为 JSON |
| `samples.jsonl` | 100 Hz 同步快照，图像仅引用 `uvc_frame_id` 和时间戳。重复帧号表示沿用上一帧 |
| `metadata.json`、`metadata.sha256` | 试次状态、样本数及文件校验值。无消息的传感器 CSV 只有表头 |

CSV 中 `t_receipt_ns` 使用 4B 单调时钟，`ros_stamp_ns` 原样保留消息头时间。两者可能来自不同的时钟，不能直接相减。视频时间轴按接收时间生成，训练按帧号顺序解码。旧版内嵌图像日志仍可读取。

### 5.2 试次分配

先在同一楼梯匹配接近路线、起点与步速，再随机安排结局和先行腿。手柄请求与最终动作交叉安排，包括不按也上楼、按后取消、不按且路过。下表每列为每人每处楼梯的互斥次数，先导按正式配额减半。

| 任务 | CLI 的 `--scenario` | 先导 | 正式 | 记录要求 |
| --- | --- | ---: | ---: | --- |
| 左腿先上 | `left_lead_stair` | 4 | 8 | 记录实际先行腿和首级落脚 |
| 右腿先上 | `right_lead_stair` | 4 | 8 | 步速、距离与左腿匹配 |
| 接近后停步 | `approach_stop` | 4 | 8 | 改变停步点，记录停步时刻 |
| 接近后转身 | `approach_turn_left`、`approach_turn_right` | 4 | 8 | 左右各半，覆盖 90° 和 180° |
| 路过 | `pass_by` | 4 | 8 | 改变横向偏移，楼梯在视野内 |
| 视觉干扰 | `occlusion_perturbation` | 5 | 10 | 上述五类先导各 1 次、正式各 2 次，仅遮相机或回放注入延迟，另记真实结局 |
| 撤销与恢复 | `handheld_revoke_recover` | 5 | 10 | 正式按启动前撤销 4、启动后撤销 4、重新请求 2 分配。无助力阶段用影子控制器记录状态 |
| **每组** | | **30** | **60** | 每次保留 25 s 有效信号 |

- **先导**共 4 人 × 2 处 × 30 次 = **240 次**。检查同步、疲劳、标注一致性和写盘余量，冻结标定、阈值和协议后再正式采集。
- **正式主集**采用 24 人、8 处楼梯的部分交叉设计。训练 14 人 × 4 处 × 60 = 3,360，验证 4 名新人 × 1 处新楼梯 × 60 = 240，锁定测试 6 名新人 × 3 处新楼梯 × 60 = 1,080。共 **4,680 次，32.5 小时**。
- **诊断集**另存。测试人员 × 1 处训练楼梯共 360 次，4 名训练人员 × 3 处测试楼梯共 720 次。加上主集为 **5,760 次，40 小时**，不含先导。

### 5.3 每次采集与质检

1. **开始前**给人员、物理楼梯和试次分配匿名 ID，例如 `s01/st01/s01_st01_t001`。记录设备、安装、标定版本、光照、速度、干扰与预定结局。检查 microSD 剩余空间、话题更新和参考视频取景。
2. **录制中**先启动原始流和参考视频，打同步标记，覆盖接近、结局及恢复，末尾再打标。核对 25 s 约 2,500 条快照、每腿约 5,000 个原始 IMU 样本、约 750 个独立前视帧和至少 1,500 帧参考视频（按 60 fps 计）。记录实际时长及最大间隔。
3. **视频标注**保留只读原件，用首尾同步标记将参考视频对齐到 4B 单调时钟。按左右脚逐帧标记首次接触地面或台阶、完全离地的时刻，保存试次 ID、侧别、事件、帧号和时间戳。只在同侧两次连续触地之间标注完整步态周期，遮挡或无法判断的片段标为无效。
4. **复核**由两人独立复核至少 10% 试次，核对先行腿、首步离地、首级着地、停转和实际结局。撤销时刻以手柄事件为准。记录事件时间差和结局一致率，分歧逐条裁决。
5. **入库**运行 `validate` 检查文件、哈希与统计，再检查 `user_metadata.status == "complete"`、实际同步误差、各路有效率和标注完整性。校验通过不能证明硬件同步达标。中断、缺关键流或同步超限的试次隔离并记录原因，补录使用新 ID。每天核对配额、备份并抽查回放。

**训练前需接入视频标注。** [当前导出器](src/exo_il/exo_il/data_collection/export.py)尚不能读取人工视频标注，默认用试次起点代替上楼首步时刻，并按场景名推断结局。接入后需核对实际首步和结局，检查步态相位有效标记 `phase_valid` 与离地事件 `toe_off`。导出成功不代表已有可用的步态标签。

**防止划分错误**　先导、主集、诊断、废片和模拟数据分目录。正式主集采前固定人员与楼梯名单，切窗前完成划分。[默认划分器](src/exo_il/exo_il/data/splits.py)依共享人员、楼梯或试次 ID 建连通组，至少需要三组。对上述主集直接导出会把 1,080 次分到验证、240 次分到测试。正式使用前需按预定名单生成并核对清单，确保三组互斥。诊断集混入主集会把独立组重新连起来。

## 6. 从仓库根目录复现

### 6.1 离线采集、校验、导出

在开发机用含 NumPy、PyTorch 和 Pillow 或系统 libwebp 的环境。下例创建三个独立组，每组 5 s、500 条记录，使用模拟眼镜测试 WebP 文件链路。重复运行时用新的临时目录。

```bash
# 本地开发机可先指定：export EXO_PY=/home/lyc/miniconda3/envs/exo-control/bin/python
EXO_PY="${EXO_PY:-python3}"
EXO_DEMO=$(mktemp -d)
export PYTHONPATH=src/exo_il
for id in 01 02 03
do
  "$EXO_PY" -m exo_il.data_collection record --source mock --with-rokid \
    --subject "s$id" --stair "st$id" --trial-id "s${id}_st${id}_t01" \
    --scenario left_lead_stair --duration-s 5 --out-dir "$EXO_DEMO/mock"
done
"$EXO_PY" -m exo_il.data_collection validate --dataset-root "$EXO_DEMO/mock"
"$EXO_PY" -m exo_il.data_collection export --dataset-root "$EXO_DEMO/mock" \
  --out-manifest "$EXO_DEMO/manifest.json"
```

每个试次目录包含 `metadata.json`、`metadata.sha256` 和 `samples.jsonl`。启用眼镜还会生成 `rokid_index.jsonl` 和 `rokid_frames/`。新试次的平台标记默认为 `rpi4b_ubuntu24_jazzy`，旧日志仍可读取。模拟结果仅验证数据流程。

<a id="52-在-4b-上录制到-microsd"></a>

### 6.2 在 4B 上录制到 microSD

按[本页迁移指南](#2-树莓派-4b-基础配置连接与迁移指南)准备 Ubuntu Server 24.04 arm64、ROS 2 Jazzy、`joy` 和输出原始图像的相机节点。推荐 640×480，宽高需为偶数。下面在能访问系统 ROS 包的虚拟环境中安装 NumPy 和 PyAV，首次配置时运行。开发机读取新视频也需要 PyAV，可安装核心包的 `camera` 可选依赖。

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages ~/.venvs/exo-capture
source ~/.venvs/exo-capture/bin/activate
python3 -m pip install --only-binary=:all: numpy 'av>=12,<17'
python3 -c 'import rclpy, av, numpy; print(av.codec.Codec("libx264", "w"))'
```

先确认相机设备与各路发布者。硬件脚本的 `--check` 仅检查结构，不打开设备。**去掉该参数默认使用 control 模式：RS01 默认真实 CAN，AK 默认 `DRY_RUN=true`、零 CAN TX**，且默认不启动 IMU 和相机；零助力采集应显式选 `MOTOR_MODE=monitor`（见第 2.4 节）。[电机驱动](src/exo_hardware/exo_hardware/motor/torque_driver.py)在 control 模式启动时会写入运行模式和上报配置，`DRY_RUN=true` 不发送 CAN，也不接收实物反馈。AK 只支持 Servo 29-bit 扩展帧及 `ak_mit_id_mode: standard` 的经典 11-bit MIT；Unified V3 扩展 `0x08` 的 kp/kd/p/v/t codec 未验证，软件禁用。AK 实物控制须完成被动监听和无人台架安全检查后显式设置 `DRY_RUN=false`，先在对应 YAML 将 `torque_limit_nm` 降到 1.0–2.0 N·m；启动器保留该限值。短录先单独启动传感器节点，验证 RS01 在未使能时能上报反馈后，通过只读监视器纳入关节数据；若未收到反馈，不将其标为已验收。

```bash
source /opt/ros/jazzy/setup.bash
bash src/exo_hardware/scripts/start_rpi4b_headless.sh --check
v4l2-ctl --list-devices
ros2 topic list -t
ros2 topic hz /exo/imu/left/data
```

用 Ctrl+C 结束频率检查，依次核对右腿、相机、关节和手柄。按需用 `--topic-imu-left`、`--topic-imu-right`、`--topic-image`、`--topic-joints` 或 `--topic-joy` 覆盖话题名。从仓库根目录运行以下命令，每次录制一个独立试次。首次可把 `--duration-s 300` 改成 `--duration-s 25` 试录。

```bash
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="src/exo_il:$PYTHONPATH"
source ~/.venvs/exo-capture/bin/activate
df -h "$HOME"
EXO_TRIAL="bench_rig_$(date +%Y%m%d_%H%M%S)"
python3 -m exo_il.data_collection record \
  --source ros2 --subject bench --stair rig --trial-id "$EXO_TRIAL" \
  --scenario level_walk --duration-s 300 --out-dir "$HOME/exo_recordings"
EXO_DIR="$HOME/exo_recordings/bench/rig/$EXO_TRIAL"
du -sh "$EXO_DIR"
python3 -m exo_il.data_collection validate --dataset-root "$EXO_DIR"
```

核对 `camera_frame_count`、`camera_fps`、`sensor_counts` 和视频回放。`camera_dropped_frames` 只统计编码队列满时丢弃的帧，无法统计上游漏帧。传感器队列溢出、编码失败或可用空间低于 1 GiB 时，录制会报错并尝试收尾。每轮把整个试次目录复制到笔记本，复验通过后再清理卡上的副本。

主采集默认关闭 `--with-rokid`。同时启用时，带有 UVC 视频的试次优先读取 UVC，眼镜照片单独留档。

### 6.3 开发机回归与离线回放

2026-12-13 本次在开发机执行以下 **9 套**发现入口，共 **553 项全部通过**（0 失败、0 错误、0 跳过）；核心与其他工具使用 conda `exo-control`，YOLO 使用系统 Python：

| 测试套件 | 发现数量 | 本次结果 |
| --- | --- | --- |
| `src/exo_il/tests` | 157 | OK |
| `src/exo_hardware/tests` | 104 | OK |
| `src/rokid_rpi_bt/tests` | 39 | OK |
| `test/hud` | 51 | OK |
| `test/viz` | 111 | OK（含全部本地 socket 与 SIGTERM 子进程测试） |
| `test/gamepad` | 23 | OK |
| `test/can` | 46 | OK |
| `test`（仅 `test_rokid*.py`） | 16 | OK |
| `test/yolo` | 6 | OK |

`exo_il.cli` 的 **12 场景验收通过**（`acceptance: true`、无失败检查）。总控台 `--check`、README 全部内部锚点与本地文件链接、Bash 代码块语法及控制台参数核对通过；未连接 Pi 或操作实物硬件。

```bash
# 本地开发机可先指定：export EXO_PY=/home/lyc/miniconda3/envs/exo-control/bin/python
EXO_PY="${EXO_PY:-python3}"
export PYTHONPATH=src/exo_il:src/exo_hardware:src/rokid_rpi_bt:src/exo_hud:src/exo_viz
export PYTHONDONTWRITEBYTECODE=1
for suite in src/exo_il/tests src/exo_hardware/tests src/rokid_rpi_bt/tests \
  test/hud test/viz test/gamepad test/can
do
  OMP_NUM_THREADS=2 "$EXO_PY" -m unittest discover -s "$suite" -q
done
# 顶层 Rokid 笔记本工具回归；子目录已在上面的循环中分别发现
OMP_NUM_THREADS=2 "$EXO_PY" -m unittest discover -s test -p 'test_rokid*.py' -q
# YOLO 工具使用已安装 OpenCV 的系统 Python
python3 -m unittest discover -s test/yolo -q
PYTHONPATH=src/exo_il "$EXO_PY" -m exo_il.cli --output /tmp/exo-acceptance
```

## 7. 控制、训练与文档入口

10 Hz 慢环融合双腿 1.28 s IMU、前视图像和手柄，生成带有效期的左右先行候选。100 Hz 快环使用 0.32 s IMU 窗口估计步态，决定确认、撤回和恢复。实时推理、日志和视觉解码分开调度。

```mermaid
flowchart LR
    A[双腿 IMU] --> C[CAN 适配器]
    B[双侧 RS01 关节反馈] --> C
    C --> P[树莓派 4B]
    D[USB 前视相机与手柄] --> P
    P --> E[32 GB microSD]
    P --> F[Rokid 提示]
    E --> G[离线标注与训练]
    H[第三视角参考视频] --> G
```

离线依次训练快环与视觉头、缓存 IMUDINO-85M 教师特征并蒸馏 TinyIMUStudent、训练融合与双候选回归。4B 只部署轻量学生模型。锁定测试集报告首步误差、误触发率、撤销延迟和多余力矩积分。HIL 通过后再比较零力矩、规则基线与学习控制，评估肌电、机械功和主观评分。

| 入口 | 内容 |
| --- | --- |
| [项目结构](docs/PROJECT_STRUCTURE.md) · [核心库](src/exo_il/README.md) · [采集源码](src/exo_il/exo_il/data_collection/) | 模型、回放、训练和数据格式 |
| [硬件驱动](src/exo_hardware/README.md) · [蓝牙 SDK](src/rokid_rpi_bt/README.md) | CAN、IMU、手柄、录制器与眼镜接口 |
| [一键总控台](scripts/start_exo_console.sh) · [控制中心说明](src/exo_viz/README.md) · [CLI](src/exo_viz/exo_viz/cli.py) | `--open` / `--check`；SSH 启停 Pi、相机、录制归档、传感器刷新与 `/api/pi/*` 接口 |
| [状态 HUD / Toast](src/exo_hud/README.md) · [硬件启动器](src/exo_hardware/scripts/start_rpi4b_headless.sh) · [AK 台架指南](docs/AK10_9_V3_SETUP_GUIDE.md) | HUD 独立入口、双电机 profile 切换、monitor / control 边界 |
| [手柄测试](test/gamepad/) · [CAN 测试](test/can/) · [HUD 测试](test/hud/) · [遥测测试](test/viz/) | 4B 接入、环回、被动监听与显示验收 |
| [眼镜联调](test/README.md) · [视觉压测](test/yolo/README.md) | 独立测试工具及复现方法 |
| [笔记本离线对比](test/offline_bench/) · [4B 推理实测](test/rpi_bench/RPI4B_SUMMARY.md) | 在笔记本仓库根目录运行 `bash test/rpi_bench/deploy_and_run_rpi.sh --threads 1,4 --iters 30`，仅测 ONNX 推理 |
| [软件交接](docs/HANDOFF.md) · [4B 实机交接](docs/HANDOFF_20261212.md) · [4B 部署](docs/RPI_SETUP_README.md) | 已完成工作、环境配置及历史测试 |
| [实验设计](docs/EXPERIMENT_PLAN.md) · [论文源码](paper/main.tex) · [论文初稿](paper/main.pdf) | 数据规模、模型设计、消融与评估协议 |
