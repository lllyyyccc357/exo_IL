# exo_IL 交接记录 · 2026-12-13 · Codex 1

**本轮完成了 4B 采集方案整理、视频与传感器分开存储、校验及训练读取。新采集器已在开发机验证，尚未部署到树莓派 4B 实测。** 下一步先在 4B 上用 HZXC 相机做 25 秒无助力试录，再接入其他设备，完成 5 分钟并发录制。

## 1. 已确认的硬件与范围

- 机载计算只用树莓派 4B（8 GB，Ubuntu Server 24.04.5 arm64）。现有 32 GB microSD 同时存系统和试次，分批复制到笔记本备份。当前不要求购买 SSD。笔记本负责开发、离线回放与训练。
- 用户没有 STM32 和足底压力设备。当前方案由 4B 经 CAN 适配器直连设备，采用第三视角视频离线标注。历史协议和旧数据读取代码仍保留，接手时以[当前 README](../README.md)为准。
- 主视觉选 HZXC USB Camera，USB ID `0edc:2050`，先用 MJPG 640×480 @ 30 fps。Rokid 仅作提示和按需抓拍，主采集默认不开启眼镜。
- 双腿 IMU 优先选择支持 MI1 CAN 的有线六轴模块，具体型号和实物尚未确认。目标每腿 200 Hz，保留原始消息，另取 100 Hz 同步快照。电机方案为双侧 RS01。手柄、CAN 适配器、参考相机及实物连接均需现场核对。

## 2. 本轮完成的改动

| 范围 | 实现与入口 |
| --- | --- |
| 方案与平台 | 重写 [README](../README.md)，整理选型、测试顺序、试次配额、标注和命令。[试次元数据](../src/exo_il/exo_il/data_collection/schema.py)默认写入 `rpi4b_ubuntu24_jazzy`，保留历史平台记录的读取能力。 |
| 视频 | [ROS 采集源](../src/exo_il/exo_il/data_collection/sources.py)按图像回调送帧。[编码器](../src/exo_il/exo_il/data_collection/camera.py)用 PyAV 和 libx264 后台写入 `camera.mp4`，每个入队帧只写一次。`camera_timestamps.csv` 保存帧号、主机单调接收时间、ROS 消息时间。100 Hz 的 `samples.jsonl` 只引用 `uvc_frame_id`，不再重复写入整帧 Base64。 |
| 原始传感器 | [CSV 写入器](../src/exo_il/exo_il/data_collection/sensor_csv.py)逐消息写入 `imu_left.csv`、`imu_right.csv`、`motors.csv` 和 `gamepad.csv`，保留快照之间的更新。无消息时对应文件只有表头。 |
| 收尾与校验 | [采集器](../src/exo_il/exo_il/data_collection/collector.py)记录状态、计数和 SHA-256。ROS 录制时约每秒检查一次剩余空间，低于 1 GiB 时报错并尝试收尾。编码队列上限 8 帧，满时丢弃新帧并计数。传感器队列溢出会报错。 |
| 离线读取 | [导出器](../src/exo_il/exo_il/data_collection/export.py)校验文件哈希、视频帧数、索引与快照引用。[训练数据集](../src/exo_il/exo_il/training/dataset.py)按帧号顺序解码，重复引用复用已缩放图像。支持旧版内嵌图像，双视觉同时存在时优先使用 UVC 视频。 |

## 3. 验证结果及适用范围

**本轮开发机模拟**使用加速时钟、模拟 ROS 消息和真实 H.264 编码器。5 分钟等长数据总计约 **260 MB**，包括约 226 MB 视频、24 MB 同步快照及约 10 MB 的 CSV、索引和元数据。未包含第三视角视频。原先的 36.9 GB 是按 100 Hz 重复写满原始彩色帧推算的理论值。

| 项目 | 本轮结果 |
| --- | --- |
| 视频与快照 | 640×480，9,000 帧，30,000 条快照，逐条核对帧号通过。另一次回放验证了全部 30,000 条快照的训练图像读取。 |
| 原始流 | 左右 IMU 各 60,000 条，电机与手柄各 15,000 条。完整试次通过 `validate`。 |
| 核心回归 | 157 项中 153 项通过、4 项因 CUDA 不可用跳过、0 失败。[新增测试](../src/exo_il/tests/test_camera_recording.py)覆盖帧与快照对齐、CSV 采样率、文件损坏、编码失败和磁盘空间不足。 |
| 其他检查 | 本轮早期运行硬件包 50 项、蓝牙 SDK 38 项、笔记本工具 16 项、YOLO 工具 6 项均通过。12 个合成场景离线回放通过。 |

模拟时限制了送帧速度，零队列丢帧不能证明 4B 可以实时编码。临时压测脚本和大文件已清理，仓库保留短时集成测试。普通 `--source mock` 不会复现这组 5 分钟视频压测。

**此前 4B 实测**见 [12 月 12 日交接](HANDOFF_20261212.md)。HZXC 在 640×480 下约 29.66 fps，Rokid 连续单拍仅 0.07–0.14 fps。[YOLO11n 基准](../test/yolo/output/rpi_yolo_metrics.json)为 7.52 fps，推理 P95 约 124.84 ms。这些数据只覆盖旧的独立测试，尚未验证新录制器并发写卡或 10 Hz 慢环。

## 4. 待完成工作，按优先级排列

### P0 · 在 4B 上验证录制

1. 参考 [4B 环境记录](RPI_SETUP_README.md)确认系统、可用空间和相机设备号。同步新源码，安装或核对 ROS 2 Jazzy、相机节点及 PyAV。开发机 `exo-control` 已安装 PyAV 16.1.0，4B 端仍需验证 `libx264` 可用。按 [README 第 5.2 节](../README.md#52-在-4b-上录制到-microsd)执行。
2. 先只接相机试录 25 秒。相机节点需发布 `/camera/image_raw` 的 `sensor_msgs/Image`，推荐 `rgb8` 或 `bgr8`。检查约 750 帧、2,500 条快照、视频可播放、颜色正常、帧号可追溯。逐步接入其余设备，再录 300 秒，最后进行 30 分钟持续写卡测试。
3. 核对 `user_metadata.status`、`camera_frame_count`、`camera_fps`、`camera_dropped_frames`、`sensor_counts` 和各路最大间隔。同步记录 CPU、温度、降频、写入量与剩余容量。队列丢帧计数不含相机或 ROS 上游漏帧。无图像也可能完成录制，需确认视频确实存在。
4. 逐试次复制整个目录到笔记本，复验后再清理卡上副本。当前一次命令只生成一个试次，`--duration-s 300` 表示录制一次 5 分钟。连续自动分段、自动回传和自动清卡均未实现。

### P1 · 补齐真实传感器和标注

- **IMU 与同步**　核对左右节点 ID、轴向、单位、实际更新率和源时间。当前 CSV 保存接收时间及 ROS 消息头时间，尚未单独采集设备的 `sample_time_us`。用双侧同步摆动、首尾同步灯等测试偏移与漂移。双侧采样差目标 <2 ms，跨传感器同步目标 <10 ms，均待实测。
- **关节与手柄**　核实 RS01 未使能时能否上报，补齐只读接收程序。[现有驱动](../src/exo_hardware/exo_hardware/motor/torque_driver.py)真实启动会写入模式及上报配置，`dry_run` 不收实物反馈。单独确认手柄按钮映射，避免采集和力矩调节同时占用相同按键。
- **视频标注**　参考相机目标 ≥60 fps，拍全双脚与首级台阶。需实现人工标注导入，记录左右触地、离地、先行腿、首级落脚、停转及实际结局。当前导出器仍用试次起点代替上楼首步时间，按场景名推断结局。正式训练前检查 `phase_valid`、`toe_off` 和 `first_step_ns`，不能凭导出成功判定标签可用。
- **数据划分**　采前冻结受试者和楼梯名单。按现有主集规模，[默认划分器](../src/exo_il/exo_il/data/splits.py)会把验证集和测试集对调。需按预定名单生成清单，核对训练 3,360、验证 240、锁定测试 1,080。诊断集独立存放。

### P2 · 实验与控制验证

- 试次配额已写入 README，尚未完成真实采集。先导 4 人 × 2 处 × 30 次，共 240 次。正式主集 4,680 次，加诊断集后共 5,760 次，不含先导。每次保留 25 秒有效信号。
- 完成真实数据三阶段训练、教师权重接入和 4B 部署。评估轻量地形模型、慢环 10 Hz 与快环 100 Hz 的全负载延迟。当前驱动默认命令和报告频率均为 50 Hz。
- 无人台架验证通信中断、进程停顿、硬线急停及独立停机能力。穿戴助力评估、肌电与机械功分析、论文实测结果回填仍待完成。

## 5. 开发机复查命令

在仓库根目录执行。第一条测试命令只跑新采集链路，第二条运行核心库全部测试。

```bash
EXO_PY=/home/lyc/miniconda3/envs/exo-control/bin/python
export PYTHONPATH=src/exo_il
OMP_NUM_THREADS=2 "$EXO_PY" -m unittest discover -s src/exo_il/tests -p test_camera_recording.py -v
OMP_NUM_THREADS=2 "$EXO_PY" -m unittest discover -s src/exo_il/tests -q
```
