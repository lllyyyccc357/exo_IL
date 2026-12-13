# `exo_IL` 整理后项目结构说明

> **整理日期**：2026-12-13  
> **工作空间根目录**：`/home/lyc/Documents/exo_IL`

本目录已将原交接压缩包 `exo_IL_handoff_20261211.zip` 解压并按“源码 (`src/`) / 论文 (`paper/`) / 文档 (`docs/`) / 第三方参考 SDK (`third_party/`)”完成规范整理，现已包含 `exo_il` 控制、训练与采集核心库、Pi 4B 无头硬件包、Rokid 蓝牙 SDK、`exo_hud` 状态提示和 `exo_viz` LAN 遥测模块。机载平台统一为 Raspberry Pi 4B（Ubuntu Server 24.04 arm64 / ROS 2 Jazzy）；笔记本负责离线训练、回放和看板。

---

## 目录树总览

```text
exo_IL/
├── README.md                          # 项目总入口（核心架构、快速开始与目录索引）
├── exo_IL_handoff_20261211.zip        # 原始交接归档压缩包（只读备份）
│
├── src/                               # 全部工程与算法源码（回归范围与最新状态见根 README 第 3、6.3 节）
│   ├── exo_il/                        # 髋部外骨骼双速率多模态助力控制核心代码库（控制、训练、回放与多模态采集）
│   │   ├── pyproject.toml             # 包元信息
│   │   ├── config.default.json        # 默认控制/安全/超时配置
│   │   ├── README.md                  # M1 接口契约与复现说明
│   │   ├── FILE_MANIFEST.txt          # M1 文件清单
│   │   ├── exo_il/
│   │   │   ├── contracts.py           # 核心数据结构（SensorPacket/FeaturePacket/CandidatePlan/GateDecision/TorqueCommand）
│   │   │   ├── config.py              # 配置加载与校验
│   │   │   ├── cli.py                 # 12 场景合成回放与验收 CLI 入口
│   │   │   ├── timing/
│   │   │   │   ├── clock.py           # 跨时钟域偏移与漂移映射（禁止异域直接相减）
│   │   │   │   └── readiness.py       # ReadinessLedger（严格强制 t_ready <= t_now 与依赖就绪）
│   │   │   ├── models/
│   │   │   │   ├── fast_tcn.py        # 100 Hz 因果 TCN（<0.3M 参数，严格因果性验证）
│   │   │   │   ├── tiny_student.py    # 1–3M 双腿共享 Tiny IMU Student（缺失清零+掩码屏蔽，全缺失无 NaN）
│   │   │   │   ├── imu_teacher.py     # IMUDINO-85M 教师适配器（缺权重显式报错，禁止静默随机输出）
│   │   │   │   ├── vision.py          # 轻量视觉 CNN + 手柄 MLP 编码器
│   │   │   │   ├── fusion.py          # 2 层 128 维 4 头组因果多模态 Transformer（[B,4,19,128]）
│   │   │   │   ├── heads.py           # 适用性头（p_prepare/p_applicable）+ 左右双候选回归头（[B,2,4,2,4]）
│   │   │   │   └── flow.py            # 可选条件 Flow Matching 速度场与 Euler 积分采样器
│   │   │   ├── control/
│   │   │   │   ├── templates.py       # C¹ 周期连续平地/上楼髋屈伸样条模板
│   │   │   │   ├── decoder.py         # 门控模板 + 有界门控残差力矩解码器
│   │   │   │   ├── state_machine.py   # Prepare-Confirm-Withdraw-Recover-Fault 6 状态显式门控机
│   │   │   │   └── safety.py          # 独立安全层（幅值/斜率约束、IMU与慢环看门狗、急停/NaN 锁存硬切）
│   │   │   ├── training/
│   │   │   │   ├── losses.py          # 三阶段可微损失（L_fast / L_KD / L_fusion / L_FM）
│   │   │   │   ├── augmentations.py   # 物理一致数据增强（SO(3)安装旋转/噪声/速度缩放+标签重映射/IMU丢包/视觉延迟）
│   │   │   │   ├── dataset.py         # Stage 1–3 窗口数据集（严格隔离 controller_inputs 与 targets）
│   │   │   │   ├── train_fast.py      # Stage 1 快环 TCN + 视觉训练与 K 折 OOF 相位预测
│   │   │   │   ├── distill.py         # Stage 2 掩码教师特征缓存与 TinyIMUStudent 蒸馏
│   │   │   │   ├── train_fusion.py    # Stage 3 因果融合两阶段训练（先模板后残差）与双候选回归/CFM 对比
│   │   │   │   └── benchmark.py       # CPU / CUDA（GTX 1650）实测参数量、P50/P95/P99 延迟与峰值显存
│   │   │   ├── adapters/
│   │   │   │   ├── mcu_protocol.py    # STM32 二进制安全协议（CRC16-CCITT/session_id/序号回绕/防重放看门狗/FSR隔离）
│   │   │   │   ├── log_io.py          # 同步试次日志读写器（samples.jsonl + metadata.json + SHA-256 + 标签隔离）
│   │   │   │   ├── ros2_bridge.py     # ROS 2 Jazzy 双速率节点骨架（有界队列 + 无 rclpy 离线 mock 模式）
│   │   │   │   └── rokid_bench.py     # Rokid 眼镜持续拍照 FPS / 年龄分布 / 丢包压测工具
│   │   │   ├── data_collection/       # 多模态+Rokid 同步采集、离线 FSR 相位标注与 Stage 1–3 训练导出
│   │   │   │   ├── schema.py          # 试次元数据、RokidFrameRecord 与 RawSyncSample 校验
│   │   │   │   ├── sources.py         # Mock / ROS 2 Jazzy（对齐 exo_hardware 话题）/ Rokid 异步采集源
│   │   │   │   ├── collector.py       # TrialDataCollector（原子写 WebP、SHA-256 与标签零泄漏）
│   │   │   │   ├── labeler.py         # 离线 FsrGaitLabeler（滞回 HS/TO 检测与连续步态相位）
│   │   │   │   ├── export.py          # SHA-256 与防符号链接校验加载 + 零泄漏训练划分清单导出
│   │   │   │   └── cli.py             # record（--with-rokid）/ validate / export CLI
│   │   │   ├── data/
│   │   │   │   ├── splits.py          # 受试者/楼梯/试次零泄漏划分器
│   │   │   │   └── synthetic.py       # 12 场景合成试次生成器（controller_inputs 与 evaluation_labels 隔离）
│   │   │   ├── replay/
│   │   │   │   └── engine.py          # 单虚拟时钟 100Hz/10Hz 异步确定性流式回放与故障注入引擎
│   │   │   └── evaluation/
│   │   │       └── metrics.py         # Matched-Approach 指标评测（首步误差/误触发率/撤销延迟/力矩积分）
│   │   ├── scripts/
│   │   │   ├── setup_rpi4b_ubuntu24_ros2.sh     # Pi 4B Ubuntu 24.04 + ROS 2 Jazzy 无桌面部署
│   │   │   ├── configure_rpi4b_rt_isolation.sh  # Pi 4B CPU 核隔离/SCHED_FIFO 配置（默认 --dry-run）
│   │   │   ├── setup_rpi5_ubuntu24_ros2.sh     # 旧 Pi 5 兼容入口
│   │   │   └── configure_rpi5_rt_isolation.sh  # 旧 Pi 5 兼容入口
│   │   ├── tests/                     # 单元测试与集成验收测试（含 GPU 训练、采集导出与安全回归）
│   │   └── artifacts/acceptance/      # CLI 12 场景回放 trace（JSONL/CSV）与 metrics.json 证据
│   │
│   ├── exo_hardware/                  # 树莓派 4B（Ubuntu 24.04 + ROS 2 Jazzy）无头硬件包（Pi 4B arm64 68/68 PASS）
│   │   ├── pyproject.toml
│   │   ├── README.md                  # 树莓派 4B 无头配置、协议保真说明与使用指南
│   │   ├── config/                    # imu.yaml / torque_control.yaml
│   │   ├── udev/                      # 99-mti670-canable2.rules
│   │   ├── scripts/
│   │   │   ├── start_rpi4b_headless.sh # Pi 4B 主入口，支持 monitor 只读反馈与 control 模式
│   │   │   ├── start_rpi5_headless.sh  # 旧 Pi 5 兼容入口
│   │   │   └── setup_mti670_can_permission.sh # CANable2 串口权限与稳定别名
│   │   ├── exo_hardware/
│   │   │   ├── can/                   # socketcan.py / slcan.py / usb_can.py
│   │   │   │   └── diagnostics.py     # CAN 诊断与被动帧解码
│   │   │   ├── motor/                 # rs01_protocol.py / torque_logic.py / torque_driver.py
│   │   │   │   └── feedback_monitor.py # 只读电机反馈监视器
│   │   │   ├── imu/                   # exo_imu_protocol.py / exo_imu_transport.py / exo_imu_node.py / mti670_can.py
│   │   │   ├── gamepad/               # joy_axes_bridge.py / stick_to_torque.py / pitch_to_torque.py
│   │   │   └── recorder/              # headless_recorder.py
│   │   └── tests/                     # 协议、安全边界、Pi 4B 监视/诊断与 AST 零 GUI 静态检查测试
│   │
│   ├── exo_hud/                       # Rokid Toast / 自定义 HUD、Ubuntu / 终端状态提示
│   │   ├── pyproject.toml
│   │   ├── README.md
│   │   └── exo_hud/                   # CLI、状态模型、UDP/ROS/文件输入与显示后端
│   │
│   ├── exo_viz/                       # Pi 4B 只读遥测推流 + 笔记本 HTML5 看板
│   │   ├── pyproject.toml
│   │   ├── README.md
│   │   └── exo_viz/                   # raw/ROS/mock 推流、UDP/HTTP 服务、回放与 UI
│   │
│   └── rokid_rpi_bt/                  # 树莓派 Ubuntu 24.04 直连 Rokid 眼镜蓝牙 RFCOMM SDK（38/38 过测）
│       ├── pyproject.toml
│       ├── README.md                  # 配对、BLE 引导与 CLI/Python API 使用说明
│       ├── rokid_rpi_bt/              # Caps v5 编解码、BLE 引导、BlueZ D-Bus/RFCOMM 传输、CXR 1.12 协议
│       ├── scripts/setup_ubuntu24_rpi.sh
│       └── tests/                     # 38 项协议与传输单元测试
│
├── paper/                             # IEEE Transactions 论文工程（已优化表述并扩充完整方法与四层实验协议）
│   ├── main.tex                       # 论文主文档（IEEEtran 双栏：摘要、引言、相关工作、完整方法、四层协议）
│   ├── related_work.tex               # 文献综述与研究定位
│   ├── references.bib                 # 12 篇规范 BibTeX 参考文献
│   ├── figures/model-flow.png         # 系统双速率架构图（已接入 main.tex Fig. 1）
│   └── main.pdf                       # 最新编译的 6 页 IEEEtran 双栏 PDF（Tectonic 0.17.0 编译，零 Overfull 警告，12 篇引用全解析）
│
├── test/                              # 独立设备联调工具与单元回归（分别发现各子目录）
│   ├── README.md
│   ├── rokid_laptop_test.py           # 笔记本 Rokid 联调工具
│   ├── test_rokid_laptop_unit.py      # 顶层 test_rokid*.py 回归入口
│   ├── gamepad/                       # Pi 4B 手柄发现、原始轴/按钮探测与回归
│   ├── can/                           # CAN 检查、隔离环回、被动监听与回归
│   ├── hud/                           # exo_hud 状态/显示回归
│   ├── viz/                           # exo_viz 协议、看板与推流回归
│   └── yolo/                          # Pi 4B USB 相机视觉压测与系统 Python 回归
│
├── docs/                              # 项目核心设计、交接与实验规划文档
│   ├── PROJECT_STRUCTURE.md           # 本文件：整理后的项目结构说明
│   ├── EXPERIMENT_PLAN.md             # 定稿版可执行实验、硬件、数据、训练与边缘落地方案
│   ├── HANDOFF.md                     # 原交接文档（汇总 4 段历史对话上下文）
│   ├── RPI_SETUP_README.md            # Pi 4B 部署与 2026-12-13 实机连接备忘
│   ├── HANDOFF_20261212.md            # Pi 4B 硬件实测交接
│   └── model-flow.png                 # 系统流程图副本
│
└── third_party/                       # 第三方官方参考资料（只读归档）
    └── rokid_sdk_docs/                # Rokid Open Platform 官方示例、Maven AAR 与 RPI_UBUNTU24_SPEC.md
```

---

2026-12-13 已验证 Pi 4B 上 Flydigi Dune Fox 手柄 `/dev/input/js0`，以及手柄 + HZXC 相机的 `exo_viz` raw LAN 推流；MCP2515 12 MHz HAT 待配置 overlay 并重启。完整回归范围及实机状态见[根 README](../README.md#3-已完成的工作与测试证据)。

## 常用验证命令

### 1. 运行完整回归与 12 场景回放验收
```bash
# 本地开发机可先指定：export EXO_PY=/home/lyc/miniconda3/envs/exo-control/bin/python
EXO_PY="${EXO_PY:-python3}"
export PYTHONPATH=src/rokid_rpi_bt:src/exo_hud:src/exo_viz
for suite in src/exo_il/tests src/exo_hardware/tests src/rokid_rpi_bt/tests \
  test/hud test/viz test/gamepad test/can
do
  OMP_NUM_THREADS=2 "$EXO_PY" -m unittest discover -s "$suite" -q
done
OMP_NUM_THREADS=2 "$EXO_PY" -m unittest discover -s test -p 'test_rokid*.py' -q
# YOLO 工具使用已安装 OpenCV 的系统 Python
python3 -m unittest discover -s test/yolo -q

# 12 场景合成回放与验收报告
PYTHONPATH=src/exo_il "$EXO_PY" \
  -m exo_il.cli --output src/exo_il/artifacts/acceptance
```

### 2. 运行 `rokid_rpi_bt` 蓝牙直连 SDK 单元测试
```bash
cd src/rokid_rpi_bt
python3 -m unittest discover -s tests -v
```

### 3. 重新编译 IEEEtran 论文 PDF
本机已在 `~/.local/bin/tectonic` 安装好用户态 `Tectonic 0.17.0`（无需 `sudo`），在 `paper/` 目录直接运行：
```bash
cd paper
http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 ~/.local/bin/tectonic main.tex
```
也可将整个 `paper/` 目录（含 `figures/model-flow.png`）上传 Overleaf 并设 `main.tex` 为主文档。
