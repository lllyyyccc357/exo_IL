# `exo_IL` 项目全量交接文档（Handoff — 2026-12-12）

> **更新时间**：2026-12-12 17:35 (UTC+8)  
> **当前工作空间**：`/home/lyc/Documents/exo_IL`（Ubuntu 笔记本，配备 NVIDIA GeForce GTX 1650 4 GB，Conda 环境 `exo-control`）  
> **目标部署平台**：**树莓派 5（Raspberry Pi 5, 8 GB, Ubuntu Server 24.04 LTS arm64 + ROS 2 Jazzy）** + **独立安全下位机 STM32H7** + **RS01 双侧髋部电机** + **双腿 6 轴有线 IMU** + **USB UVC 前视相机 / Rokid 智能眼镜** + **手柄** + **离线足底 FSR / sEMG**  
> **软件验证状态**：核心三大包 **242 / 242 单元测试与集成回归测试全部通过**，多轮 Codex CLI 与独立子智能体交叉审计均达到 **`AUDIT_STATUS: CLEAN`**。

---

## 一、工作空间资产总览

| 路径 | 状态 | 说明 |
| :--- | :--- | :--- |
| `README.md` | ✅ 已更新 | 项目总入口：树莓派 5 系统配置、目录架构、采集/训练/部署/测试命令与代码规范 |
| `src/exo_il/` | ✅ 154/154 过测（CLEAN） | 核心双速率多模态控制、M1 离线回放、M2 三阶段训练与 GTX 1650 压测、多模态+Rokid 数据采集与导出、STM32/ROS 2/Rokid 适配层与树莓派 5 部署脚本 |
| `src/exo_hardware/` | ✅ 50/50 过测（CLEAN） | 从旧仓重构并全面适配树莓派 5（ROS 2 Jazzy）的无头硬件控制包（RS01 CAN 协议/力矩安全驱动、SocketCAN/SLCAN/USB-CAN、exo_imu/MTi-670、手柄映射、无头 CSV 录制器）；**0 GUI 依赖、0 旧平台（RDK X5/TROS/Humble）残留** |
| `src/rokid_rpi_bt/` | ✅ 38/38 过测 | 树莓派 Ubuntu 24.04 经典蓝牙 RFCOMM 直连 Rokid 智能眼镜 Python SDK（Caps v5 + CXR 1.12） |
| `paper/` | ✅ 已编译 6 页 PDF | IEEEtran 双栏论文草稿（`main.tex`、`related_work.tex`、`references.bib`、`figures/model-flow.png`、`main.pdf`），Tectonic 0.17.0 编译零错误、零 Overfull `\hbox`、12 篇引用全解析 |
| `docs/` | ✅ 已完善 | `EXPERIMENT_PLAN.md`（可执行实验与工程方案定稿）、`PROJECT_STRUCTURE.md`（结构说明）、`HANDOFF.md`（本文件） |
| `test/` | ⚠️ 独立联调脚本 | 笔记本端 Rokid 蓝牙测试脚本（`rokid_laptop_test.py`）与树莓派 YOLO 单元测试（`yolo/`） |
| `third_party/rokid_sdk_docs/` | ✅ 只读归档 | Rokid 官方示例工程、Maven AAR 与 `RPI_UBUNTU24_SPEC.md` |

---

## 二、已经完成的工作（Done）

### 1. 架构定稿与论文升级
- 与 Codex CLI 完成多轮评审，收敛出紧扣 *Knowing When to Assist* 的 **3 项核心贡献**：
  1. 可撤销助力适用性建模（`Prepare–Confirm–Withdraw–Recover` 显式状态机 + 同楼梯四结局匹配协议）；
  2. 就绪时间因果对齐与带有效期的双速率（10 Hz / 100 Hz）左右双候选执行；
  3. 受限边缘设备上的 IMUDINO 掩码感知蒸馏学生（1–3M）+ 门控模板/有界残差解码（及预注册准入的 CFM 对比）+ 独立安全隔离。
- 完成 [docs/EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)：锁定 24 人×8 楼梯（4,680 主试次 / 5,760 完整试次 + 240 先导试次）的数据规模、统计功效、GTX 1650 三阶段训练配比、硬件 BOM、树莓派 5 核隔离实时预算与 STM32 分级看门狗规则。
- 扩充并优化 [paper/main.tex](../paper/main.tex)、[paper/related_work.tex](../paper/related_work.tex) 与 [paper/references.bib](../paper/references.bib)；在用户态安装 `~/.local/bin/tectonic`（Tectonic 0.17.0），编译出 **6 页 `paper/main.pdf`**，并逐页渲染修复全部表格与公式溢出（最终零 Overfull 警告）。

### 2. `src/exo_il/` 核心算法、训练、采集与边缘适配（154/154 过测，AUDIT_STATUS: CLEAN）
- **Milestone 1 核心契约与回放**：
  - `contracts.py`、`timing/`（`ClockMapper` + `ReadinessLedger`）、`models/`（`FastGaitTCN` `<0.3M`、`TinyIMUStudent` `~0.94M`、`IMUDINOTeacherAdapter`、`LightweightVisionEncoder`、`CausalMultimodalFusion`、`DualCandidateRegressionHead`、`ConditionalFlowMatchingHead`）；
  - `control/`（C¹ 周期样条模板、门控有界残差解码 `tau_j = g_j * [template + rho_j * tanh(r_j)]`、6 状态 `OrderedDict` 严格有界 FSM、独立安全层）；
  - `replay/engine.py` + `evaluation/metrics.py` + `cli.py`：12 场景确定性离线流式回放 78/78 项验收通过。
- **Milestone 2 三阶段训练管线与 GTX 1650 压测**：
  - `training/augmentations.py`（SO(3) 3D 安装旋转、噪声、双端点安全速度缩放+标签重映射、结构化 IMU 丢包、视觉延迟）；
  - `training/dataset.py`、`train_fast.py`、`distill.py`、`train_fusion.py`、`benchmark.py`：实现 Stage 1–3 训练、无重叠切片泄漏的分组 OOF、全量内容指纹教师缓存、精确有效元素分母加权梯度累积、DataLoader 续训洗牌顺序一致的完整 Checkpoint 恢复、两阶段模板/残差训练及 CFM 同空间物理约束采样；已在 **GTX 1650 CUDA** 上跑通端到端冒烟与延迟/显存实测（单步全模块 P99 均 `< 1.2 ms`，峰值显存 `< 35 MB`）。
- **边缘硬件协议与部署脚本**：
  - `adapters/mcu_protocol.py`（34B/108B 二进制帧、CRC16-CCITT、uint32 回绕、防重放看门狗、失步态 ESTOP 放行、FSR 隔离）；
  - `adapters/ros2_bridge.py`（精确有理数 `Fraction` 逆区间 RTT 时钟同步、乱序安全事件锁存、复位等待确认状态机、慢环/快环异常硬切零、可运行 CLI 入口）；
  - `adapters/log_io.py`（SHA-256 + 递归列表/字典特权标签拦截）与 `adapters/rokid_bench.py`；
  - `scripts/setup_rpi5_ubuntu24_ros2.sh` 与 `scripts/configure_rpi5_rt_isolation.sh`（支持 `--dry-run`、目标用户 venv 联动、systemd 空格转义与内核参数冲突检测）。
- **多模态 + Rokid 眼镜同步数据采集与训练导出（`data_collection/`）**：
  - 支持 `MockSensorSource`、`Ros2JazzySource`（默认话题对齐 `exo_hardware`，支持 CLI `--topic-*` 覆盖）与 `RokidGlassesCollectorSource`（后台独立 `asyncio` 线程非阻塞拍照，超时/断流优雅降级）；
  - `TrialDataCollector` 实现原子写 `rokid_frames/*.webp`、SHA-256 校验、特权标签隔离与异常状态准确记录；
  - `FsrGaitLabeler` 实现离线滞回 HS/TO 检测与步态相位生成；`export.py` 实现防符号链接逃逸校验、零受试者/楼梯泄漏划分清单导出，并已将真实 `phase_valid` / 实测 `toe_off` / 真实相机帧解码 / Stage 3 真实 `handheld_valid` & `age_s` 完整接入 `training/dataset.py`。

### 3. `src/exo_hardware/` 树莓派 5 无头硬件控制包（50/50 过测，AUDIT_STATUS: CLEAN）
- 从 `~/Documents/exo-control_imitation_learning` 迁移全部非图形化手柄、IMU、RS01 电机扭矩控制与无头录制代码，彻底剔除所有 GUI（Tkinter / dashboard / visualizer / camera_viewer），并彻底删除过渡目录 `src/rdkx5_control/`，全面适配树莓派 5（Ubuntu Server 24.04 + ROS 2 Jazzy）。
- 修复全部交叉审计检出项：SLCAN/USB-CAN 有限 `write_timeout`、有界接收排空、读后重取单调时间看门狗、严格无符号十六进制校验、`frame_write_param_f32` 拒绝非有限值、MTi-670 `candump` 管道非阻塞分块读取、`HeadlessRecorder` 构造失败回滚与逐流关闭、`pitch_to_torque`/`joy_axes_bridge` 对 `NaN` 和负轴下标防护。

---

## 三、尚未完成的工作（Not Yet Done / Next Steps）

以下任务均依赖**物理硬件接入、真实受试者采集或外部预训练权重**，尚未执行，建议按优先级顺次推进：

### 优先级 P0：树莓派 5 与硬件真机联调（Milestone 2 实机阶段）
1. **树莓派 5 装机与环境配置**：
   - 刷写 Ubuntu Server 24.04 LTS (arm64)，配置 SSH（当前本机 `~/.ssh/config` 尚未配置树莓派主机）；
   - 在树莓派 5 上运行 `src/exo_il/scripts/setup_rpi5_ubuntu24_ros2.sh` 安装 ROS 2 Jazzy 与相机驱动，运行 `configure_rpi5_rt_isolation.sh --apply` 配置 CPU3 核隔离与 `SCHED_FIFO`。
2. **外设单机与联调验收**：
   - **Rokid 智能眼镜**：在树莓派上运行 `src/rokid_rpi_bt/scripts/setup_ubuntu24_rpi.sh`、`rokid-bt scan/bootstrap`、`bluetoothctl pair/trust`，并运行 `adapters/rokid_bench.py` 实测持续拍照 FPS、帧年龄 P50/P95/P99、丢帧率与转头视差，决定 Rokid 是否进入慢环主视觉或仅作辅助交互/采集；
   - **RS01 电机 + CAN + IMU + 手柄**：在树莓派上配置 USB CANable2（安装 `udev/99-mti670-canable2.rules`）或 CAN HAT `can0`，执行 `src/exo_hardware/scripts/start_rpi5_headless.sh --check` 后先干跑验证 `/exo/imu/left/data`、`/exo/imu/right/data`、`/exo/joint_states`、`/joy` 与 `/exo/motors/status`，再在悬空台架下实测手动使能、10 Nm 硬上限与看门狗停机；
   - **STM32H7 安全下位机固件**：当前仅完成上位机侧 `mcu_protocol.py` 二进制协议与验证器，**STM32H7 下位机 C/C++ 固件**（1 kHz 底层力矩环、CRC16 解包、硬件看门狗、常闭急停切断 `<10 ms`、双腿有线 IMU + 编码器 + 采集期 FSR 统一硬件打时间戳）尚未编写与烧录；
   - **锁定物理本体参数**：实测并锁定外骨骼允许最大力矩 $\tau_{\max}$、最大变化率 $R_{\max}$、断能机械衰减时间及教师控制器来源。

### 优先级 P1：先导采集、正式采集与真机模型训练（Milestone 3）
3. **先导采集（Pilot）**：
   - 使用 `python -m exo_il.data_collection record --source ros2 [--with-rokid]` 完成 **4 人 × 2 楼梯 × 30 次 = 240 次**先导采集，用 `validate` 检查同步误差（目标 $<10\text{ ms}$）、Rokid 帧率与 FSR 标注一致性（双人复核 $\ge 10\%$）。
4. **IMUDINO-85M 真实权重下载与特征缓存**：
   - 从官方仓库 `Cambrian-yzt/IMUDINO-Release` 下载预训练权重，接入 `IMUDINOTeacherAdapter`（当前无权重时按契约显式报错），并在树莓派 5 上实测 `TinyIMUStudent`（ONNX Runtime / NCNN）与视觉分支的真实 P50/P95/P99 延迟与温控降频曲线（验证是否满足慢环 P95 $\le 60\text{ ms}$、快环 P99 $\le 5\text{ ms}$ 预算）。
5. **正式离线数据集采集与三阶段训练**：
   - 完成 **24 人 × 8 处独立楼梯（主数据 4,680 次 / 完整 5,760 次）** 采集，跑通 `export` 生成零泄漏训练清单；
   - 依次执行 `train_fast.py`（Stage 1 + 分组 OOF）→ `distill.py`（Stage 2 真实 IMUDINO 蒸馏）→ `train_fusion.py`（Stage 3 融合 + 双候选回归 vs CFM 预注册对比），在锁定测试集上产出四组消融结果（门控 / 表征与边缘效率 / 模态权限 / 回归 vs CFM）。

### 优先级 P2：HIL 台架、受约束 DAgger、真机穿戴与论文定稿（Milestone 4）
6. **HIL 台架压力测试与 3 轮受约束 DAgger**：
   - 在台架上完成力矩跟踪 RMSE、$|d\tau/dt|_{\max}$、超时看门狗平滑退让与硬件急停实测；
   - 通过 HIL 后，在训练受试者上执行 3 轮受约束 DAgger（每轮 6 人 × 20 短试次），由教师重标学生访问状态以缓解闭环分布偏移；
   - 如树莓派 Python 快环无法满足 P99 $\le 5\text{ ms}$，将快环 TCN + 状态机 + 解码器导出为 **C++ + ONNX Runtime/NCNN**。
7. **真机穿戴闭环评估**：
   - 对比 Zero-Torque / 规则基线 / Proposed（工程可行性 8–12 人；若主张显著 sEMG 降幅建议 20–24 人），采集双侧 sEMG（股直肌 + 臀大肌/股二头肌，分开统计首步与稳态）、正负机械功与盲测主观评分（Likert / NASA-TLX）。
8. **论文最终定稿（`paper/`）**：
   - 将 [paper/figures/model-flow.png](../paper/figures/model-flow.png) 替换为**英文标注版高清架构图**（当前为中文标签）；
   - 将离线四结局对比、四组消融、树莓派 5 实测尾延迟、HIL 与真机穿戴 sEMG/机械功结果（含人员/场景聚类置信区间）回填至 `paper/main.tex` 的 `Abstract`、`Results`、`Discussion` 与 `Conclusion`，用 `tectonic main.tex` 重新编译最终投稿 PDF。

---

## 四、接手速查：本地环境与一键验证命令

- **Python 训练/测试环境**：`/home/lyc/miniconda3/envs/exo-control/bin/python`（Python 3.10.20, NumPy 2.2.6, PyTorch 2.14.1+cu126, CUDA GTX 1650 可用）
- **本地网络代理（Codex CLI / Tectonic 拉包用）**：`http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 ALL_PROXY=http://127.0.0.1:7890`
- **一键运行全仓 242 项测试（仓库根目录执行，无需 `PYTHONPATH`）**：
  ```bash
  /home/lyc/miniconda3/envs/exo-control/bin/python -m unittest discover -s src/exo_il/tests -q
  /home/lyc/miniconda3/envs/exo-control/bin/python -m unittest discover -s src/exo_hardware/tests -q
  (cd src/rokid_rpi_bt && python3 -m unittest discover -s tests -q)
  ```
- **一键编译最新论文 PDF**：
  ```bash
  cd paper && http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 ~/.local/bin/tectonic main.tex
  ```
