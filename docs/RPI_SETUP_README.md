# 硬件环境与树莓派 4B 部署配置说明

> **记录日期**：2026-12-13  
> **适用项目**：`exo_IL`（髋部外骨骼多模态助力控制 + Rokid 智能眼镜蓝牙直连）

本文档记录当前实际使用的开发机、树莓派 4B 系统选型、烧录配置以及 `rokid_rpi_bt` 部署联调步骤，便于后续复现与交接。

---

## 1. 当前设备与系统环境清单

| 角色 | 硬件 / 规格 | 操作系统与版本 | 职责说明 |
| :--- | :--- | :--- | :--- |
| **开发机（Ubuntu 笔记本）** | `x86_64` | **Ubuntu 22.04.5 LTS** (Jammy Jellyfish)<br>内核 `6.8.0-149-generic` | 算法训练、离线回放、论文编译、SSH 远程调试树莓派（保持 22.04 不重装；后续如需与树莓派 ROS 2 Jazzy 跨机可视化，用 Docker 启 Jazzy 容器） |
| **边缘上位机（树莓派）** | **Raspberry Pi 4B**<br>**32GB microSD 卡** | **Ubuntu Server 24.04.x LTS (64-bit)**（无桌面版） | Rokid 眼镜蓝牙直连、传感器/相机接入、ROS 2 Jazzy 通信、100 Hz 快环与轻量推理 |
| **烧录主机** | Windows 电脑 | Windows + **Raspberry Pi Imager** | 用于将 Ubuntu Server 24.04 镜像写入 32GB microSD 卡 |
| **交互外设** | Rokid 智能眼镜 | 经典蓝牙 RFCOMM（CXR 1.12 / Caps v5） | 由 `src/rokid_rpi_bt/` 直连控制与拍照/音频采集 |

---

## 2. 树莓派系统镜像选型与原因

- **选定镜像**：**`Ubuntu Server 24.04.x LTS (64-bit)`**（ARM64，无桌面版）
- **官方下载地址**：<https://ubuntu.com/download/raspberry-pi>
- **镜像文件名格式**：
  ```text
  ubuntu-24.04.x-preinstalled-server-arm64+raspi.img.xz
  ```
  （下载页选择 **Ubuntu Server 24.04 LTS → Download 64-bit**，不要选 32-bit，也不要选 Desktop 版）

### 为什么选 24.04 Server（而不选 22.04 或 Desktop）
1. **Rokid SDK 强依赖 Ubuntu 24.04**：`src/rokid_rpi_bt/` 与 `scripts/setup_ubuntu24_rpi.sh` 面向 Ubuntu 24.04 默认 **BlueZ 5.72+** 原生 D-Bus `Profile1` 经典蓝牙 RFCOMM 编写，无需旧版兼容模式。
2. **原生匹配 ROS 2 Jazzy**：Ubuntu 24.04 可直接 `apt` 安装 ROS 2 Jazzy（支持周期至 2029）。
3. **适配 32GB 卡与 4B 性能**：
   - 无桌面 Server 版仅占约 **3–4 GB**（装完 `rokid_rpi_bt` + `ros-jazzy-ros-base` + ONNX/NCNN 后约占 8–10 GB，剩余约 **20 GB**）；
   - 避免桌面环境常驻占用内存和 CPU，降低 100 Hz 快环调度抖动；
   - 后续如升级 **Raspberry Pi 5**，24.04 脚本与环境可直接无缝迁移（Pi 5 不支持 22.04）。

### 树莓派 4B 算力边界提示
- **适合直接跑**：Rokid 眼镜蓝牙直连、IMU/手柄/相机采集、ROS 2 通信、100 Hz 快环 TCN、轻量视觉（ONNX Runtime / NCNN）。
- **算力瓶颈**：原版 `IMUDINO-85M` 在 4B 纯 CPU 上推理需 200–800 ms，无法跑满 10 Hz 慢环；真机闭环时采用 **IMUDINO 蒸馏轻量学生模型**（`TinyIMUStudent`），或后续将上位机升级为 Raspberry Pi 5 / Jetson Orin Nano。

---

## 3. Windows 烧录配置（Raspberry Pi Imager）

1. **选择设备**：`Raspberry Pi 4`
2. **选择操作系统**：
   - 方式 A：拉到最底部点 **Use custom（使用自定义镜像）**，直接选中下载好的 `.img.xz`（**无需解压**）；
   - 方式 B：在软件内直接选 `Other general-purpose OS → Ubuntu → Ubuntu Server 24.04.x LTS (64-bit)`。
3. **选择储存卡**：32GB microSD 卡。
4. **编辑系统自定义设置（OS Customisation）**：
   - **主机名（Hostname）**：建议 `exo-pi`
   - **用户名 / 密码**：建议 `ubuntu` / 自定义密码
   - **Wi-Fi**：填写与 Ubuntu 笔记本相同的 Wi-Fi SSID 与密码，无线局域网国家选 **`CN`**
   - **本地化**：时区 **`Asia/Shanghai`**，键盘布局 `us`
   - **服务（Services）**：勾选 **开启 SSH**，选择 **使用密码登录（Use password authentication）**（避免 Windows/Ubuntu 公钥不一致导致锁死，上电后再从 Ubuntu 笔记本一键配置公钥免密）。

---

## 4. 上电连接与 `rokid_rpi_bt` 部署步骤

### 4.1 查找 IP 与配置免密 SSH（在 Ubuntu 笔记本执行）
树莓派插卡上电后，**首次启动等待 2–3 分钟**完成 `cloud-init` 初始化：

```bash
# 1. 尝试直接用主机名连接（或通过路由器/手机热点查看 IP）
ssh ubuntu@exo-pi.local

# 若 .local 无法解析，可在 Ubuntu 笔记本查同网段邻居/扫描
ip neigh

# 2. 配置 Ubuntu 笔记本到树莓派的公钥免密登录（只需输入一次密码）
ssh-copy-id ubuntu@<树莓派IP或exo-pi.local>
```

### 4.2 上传并配置 `rokid_rpi_bt`

```bash
# 在 Ubuntu 笔记本上上传代码目录
scp -r /home/lyc/Documents/exo_IL/src/rokid_rpi_bt ubuntu@<树莓派IP>:~/
```

登录树莓派执行系统依赖安装与单元测试：

```bash
ssh ubuntu@<树莓派IP>
cd ~/rokid_rpi_bt
chmod +x scripts/setup_ubuntu24_rpi.sh
./scripts/setup_ubuntu24_rpi.sh
```

> **注意**：跑完脚本后务必**退出 SSH 并重新登录一次**，使 `bluetooth` 用户组权限生效。

重新登录后创建虚拟环境并验证：

```bash
cd ~/rokid_rpi_bt
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[test]'
python -m pytest
```

### 4.3 Rokid 眼镜真机配对与通信验证

```bash
# 1. BLE 扫描并读取 Classic Bluetooth MAC 与 RFCOMM Service UUID
rokid-bt scan --timeout 8
rokid-bt bootstrap <BLE_MAC> --save

# 2. 使用 bluetoothctl 对 Classic MAC 配对并信任
bluetoothctl
# 依次执行：
# power on
# agent on
# default-agent
# scan on
# pair <CLASSIC_MAC>
# trust <CLASSIC_MAC>
# connect <CLASSIC_MAC>
# scan off
# quit

# 3. 实测通信
rokid-bt info --ble <BLE_MAC>
rokid-bt toast --ble <BLE_MAC> --text "Hello from Raspberry Pi"
rokid-bt photo --ble <BLE_MAC> --out photo.webp --width 1280 --height 720 --quality 80
```

---

## 5. 32GB 存储空间使用规范

1. 安装 ROS 2 Jazzy 时只装无 GUI 基础版：`ros-jazzy-ros-base`（不要装 `ros-jazzy-desktop`）。
2. 树莓派端推理仅安装轻量运行时（ONNX Runtime / NCNN），不在树莓派上安装大体积 PyTorch 训练环境。
3. 采集的大体积视频、音频与传感器日志测完及时通过 `scp` / `rsync` 回传到 Ubuntu 笔记本归档。

---

## 6. 实机连接信息备忘（2026-12-13 实测更新）

| 字段 | 当前值 |
| :--- | :--- |
| 树莓派主机名 | `lycraspi`（Ubuntu 24.04.5 LTS / `aarch64` / 8GB RAM / 32GB 卡剩余 26GB） |
| 树莓派用户名 | `lycraspi` |
| 树莓派局域网 IP | `192.168.1.104`（当前 DHCP 地址；`lycraspi.local`，MAC：`d8:3a:dd:89:85:f1`，OpenSSH 9.6p1；换网或续租后需重新核对） |
| USB 手柄（2026-12-13） | ✅ `Flydigi Dune Fox`（Xbox 360 手柄），已在 `/dev/input/js0` 验证 |
| CAN HAT（2026-12-13） | MCP2515，12 MHz 晶振；待在 `/boot/firmware/config.txt` 配置 `dtparam=spi=on` 与 `dtoverlay=mcp2515-can0,oscillator=12000000,interrupt=25,spimaxfrequency=2000000`（单通道示例，须核对接线），再重启验证接口、环回与实物总线 |
| `exo_hardware` 回归（2026-12-13） | ✅ Pi 4B arm64 上 68/68 PASS；CAN 实物收发仍待验收 |
| LAN 遥测（2026-12-13） | ✅ Pi 4B `exo_viz` live `raw` 流已向 Ubuntu 笔记本验证手柄 + HZXC 摄像头；ROS/CAN/HUD 联动另行验收 |
| SSH 免密状态 | ✅ 已配置（使用本机 `~/.ssh/id_ed25519_rdk_x5`） |
| 树莓派板载蓝牙适配器 | `D8:3A:DD:89:85:F2`（BlueZ `5.72`，`Powered: yes`，已验证 `rokid-bt scan` 正常） |
| `rokid_rpi_bt` 环境状态 | ✅ 已部署至 `~/rokid_rpi_bt/.venv`（`bleak 3.1.0` / `dbus-fast 5.2.0`，`pytest` 38/38 通过，pip 已配清华源） |
| Rokid 眼镜真机联调状态 | ✅ **笔记本 + 树莓派 4B 双端全通**：`connect/auth`、`info`、`toast`、`photo`（WebP 实拍）全部 PASS（`--transport socket --channel 3`） |
| Rokid 蓝牙连续抓帧压测（树莓派 4B 实测） | ❌ 不满足 10 Hz 慢环：`320×240 q50` 单帧 P50 `1548 ms`（连续请求约 50% 冷却超时，实测 `0.11 FPS`；加冷却极限 `< 0.6 FPS`）；`640×480 q60` P50 `1560 ms`；`1280×720 q70` P50 `1698 ms`。瓶颈在眼镜端单拍 Camera2 启停而非蓝牙带宽。 |
| 外接 USB 摄像头（树莓派 4B 实测） | ✅ **`HZXC USB Camera` (`0edc:2050`, `/dev/video0`)**：`MJPG` 模式下 `640×480` 实测 **29.66 FPS**、`1280×720` **29.92 FPS**、`1920×1080` **29.92 FPS**（稳态零丢帧，`lycraspi` 已加入 `video` 组，已装 `v4l-utils`），完全满足 `exo_il` 10 Hz 慢环视觉需求。 |
| 轻量视觉推理压测（树莓派 4B 实测） | ✅ **`YOLO11n 320×320` FP32 ONNX Runtime 1.32（4 线程）+ 实时 USB 摄像头**：端到端稳态 **7.52 FPS**（`capture 5.4 ms` / `preprocess 2.2 ms` / `inference P50 122.3 ms, P95 124.8 ms` / `postprocess 2.9 ms`），环境位于 `~/yolo_bench/.venv`，源码见 `test/yolo/`。 |
| Rokid 眼镜设备名 / 序列号 | `Glasses_5557` / `1901092534045557`（固件 `1.22.009-20260710-150201`，CXR `1.12`） |
| Rokid Classic MAC | `AC:86:D1:54:A4:A9` |
| Rokid RFCOMM UUID / Channel | `6f09b1e1-446d-4fa7-b0f1-1e7e122f6c2d`（`rokid.CXRTransfer`，Channel `3`；备选 Channel `4` `00000000-deca-fade-deca-deafdecacaff`） |
