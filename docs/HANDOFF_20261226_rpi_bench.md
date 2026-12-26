# 交接文档：树莓派 4B 模型部署与实测（2026-12-26）

> 给接手的 Codex：本文档说明当前进度、环境、要做的任务、验收标准和约束。请按 §4 顺序执行，**先读 §6 约束**。

---

## 1. 背景与目标

`exo_IL` 是双速率外骨骼控制项目：
- **快环**：100 Hz，预算 10 ms，模型 `FastGaitTCN`
- **慢环**：10 Hz，预算 100 ms，模型为视觉编码器、IMU 编码器、多模态融合和动作头

目前已在笔记本完成离线对比实验（`test/offline_bench/`），并做过 `IMUDINO-85M` 可行性分析。结论是：85M 在树莓派 4B 上大概率无法满足 10 Hz，应部署蒸馏后的 `TinyIMUStudent`（0.94M 参数）。**这个结论还缺树莓派实机数据**，本次任务就是补上。

**本次目标**：把 ONNX 模型部署到树莓派 4B，用 ONNX Runtime 实测各模型的延迟，用实机数据验证或推翻上面的结论，产出可用于汇报的报告，最后提交到 GitHub。

---

## 2. 当前状态

### 2.1 已完成（未提交）
`git status` 显示两个未跟踪目录，**均未 commit**：

| 目录 | 内容 | 状态 |
| --- | --- | --- |
| `test/offline_bench/` | 3 组笔记本离线实验，每组含脚本、`results.json` 和 `REPORT.md`：`fast_models`、`vision_fusion`、`distill_replay` | 已在 GTX 1650 + CPU 上跑通；独立审核结论为 `PASS_WITH_CAVEATS` |
| `test/rpi_bench/` | ONNX 导出、树莓派测速、部署脚本和单测，共 4 个文件 | 3/3 单测通过，`--check` 通过；**尚未在树莓派上跑过** |

`test/rpi_bench/` 文件说明：
- `export_onnx_models.py`：在笔记本运行。导出 13 个模型，加上 `--skip-85m` 未设置时额外导出的 IMUDINO-85M FP32 和 INT8。opset 17，`dynamo=False`。每个模型都与 PyTorch 输出比对：FP32 误差要求 `<1e-4`，INT8 记录实际误差。结果写入 `manifest.json`。
- `bench_rpi_onnx.py`：在树莓派运行，**只依赖 stdlib、numpy 和 onnxruntime，不导入 torch**。分别以 1 线程和 4 线程测速，并采集温度和降频状态（`vcgencmd`）。输出 `rpi4b_results.json` 和 `RPI4B_REPORT.md`。
- `deploy_and_run_rpi.sh`：一键流程：本机导出 → rsync 到树莓派 → 远程运行 → 拉回结果到 `test/rpi_bench/output/`。支持参数 `--host --user --ssh-key --remote-repo --remote-python --skip-export --skip-85m --threads --iters --check`。
- `test_rpi_bench_unit.py`：单测。

已知数据：笔记本 ORT 上 85M FP32 的误差为 `2.86e-6`，INT8 量化误差为 `0.0785`，INT8 文件约 81.6 MiB。

### 2.2 本机（Ubuntu 笔记本）环境
- 仓库：`/home/lyc/Documents/exo_IL`，远端 `origin` 为 https://github.com/lllyyyccc357/exo_IL（公开），分支 `main`，HEAD 为 `5929242`
- Python：`/home/lyc/miniconda3/envs/exo-control/bin/python`（3.10，torch 2.14.1+cu126，onnx 1.23.2，onnxruntime 1.23.2，numpy 2.2.6）
- 运行前设置 `PYTHONPATH=src/exo_il`
- 硬件：Ryzen 5 5600H、GTX 1650 4 GB
- 访问外网（git push、gh、pip）必须带代理：`http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890`

### 2.3 树莓派 4B 环境（2026-12-26 实测）
- SSH：`lycraspi@lycraspi.local`，密钥 `~/.ssh/id_ed25519_rdk_x5`（使用 BatchMode 免密）
- **IP 由 DHCP 分配，会变化**：今天是 `192.168.1.105`，之前出现过 `.102`、`.104`、`.106`。mDNS 解析失败时，扫描 `192.168.1.0/24` 的 22 端口，或在 ARP 表中查找 MAC `d8:3a:dd:89:85:f1`。
- 系统：Ubuntu 24.04 aarch64，8 GB 内存，空闲时 34 °C，`throttled=0x0`
- **推理用 Python**：`~/yolo_bench/.venv/bin/python`（3.12.3，onnxruntime 1.32.0，numpy 2.5.5，cv2 5.1.0，**没有 torch**）
- 远程仓库目录：`~/exo_il_rpi`
- `sudo` 需要密码。**密码不得写进任何文件或提交**，需要时向用户索取。
- 已有硬件配置（不要改动）：
  - `/boot/firmware/config.txt` 中已有 `dtoverlay=mcp2515-can0,oscillator=12000000,interrupt=25`
  - `/etc/systemd/network/80-can.network` 配置 `can0` 为 1 Mbps
  - CAN 总线上实测有两台 **AK10-9（Servo 模式）**，ID 1 对应左侧，ID 2 对应右侧

---

## 3. 参考结论（待实机验证）

下表来自笔记本测量和理论推算，**树莓派实测结果应覆盖这些估计值**：

| 模型 | 参数量 | 体积 | 计算量 | 笔记本 CPU（1 线程 P50） | 树莓派 4B 估计 |
| --- | ---: | ---: | ---: | ---: | --- |
| IMUDINO-85M FP32 | 85.14M | 324.8 MiB | 2045 MMACs | 88.2 ms | 理论下限 ≥92.8 ms（受内存带宽限制），预估 250–700 ms |
| IMUDINO-85M INT8 | 85.14M | 约 81.6 MiB（ORT） | 2045 MMACs | 46.9 ms（torch） | 预估 100–250 ms |
| TinyIMUStudent FP32 | 0.94M | 3.58 MiB | 15 MMACs | 1.25 ms | 预估 8–20 ms |
| 已有实测：YOLO11n 320px | — | — | — | — | 实测 7.52 fps，P95 124.84 ms（超出慢环预算） |

---

## 4. 待办任务（按顺序）

### T1：部署前检查
```bash
cd /home/lyc/Documents/exo_IL
EXO_PY=/home/lyc/miniconda3/envs/exo-control/bin/python
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il "$EXO_PY" -m unittest discover -s test/rpi_bench -p 'test_rpi_bench_unit.py' -v
bash test/rpi_bench/deploy_and_run_rpi.sh --check
ssh -o BatchMode=yes -o ConnectTimeout=5 -i ~/.ssh/id_ed25519_rdk_x5 lycraspi@lycraspi.local 'hostname; uname -m; free -m; vcgencmd measure_temp; vcgencmd get_throttled; ~/yolo_bench/.venv/bin/python -c "import onnxruntime,numpy;print(onnxruntime.__version__,numpy.__version__)"'
```
如果 mDNS 不通，按 §2.3 找到 IP，后续都用 `--host <IP>`。

### T2：先跑轻量模型（不含 85M）
```bash
bash test/rpi_bench/deploy_and_run_rpi.sh --skip-85m --threads 1,4 --iters 30
```
通过条件：
- `test/rpi_bench/output/rpi4b_results.json` 和 `RPI4B_REPORT.md` 已拉回本机
- JSON 中没有 NaN 或 Inf
- `machine` 字段为 `aarch64`

### T3：跑完整测试（含 IMUDINO-85M FP32 和 INT8）
```bash
bash test/rpi_bench/deploy_and_run_rpi.sh --threads 1,4 --iters 30
```
- 85M 的 FP32 文件约 325 MB，rsync 较慢，属正常现象。重型模型默认预热 2 次、测量 6 次。
- 记录开始和结束时的温度与 `throttled` 值。如果出现降频（`throttled≠0x0`），必须在报告中注明。
- 如果 85M 导致内存不足或超时，在报告中如实记录失败原因，**不要伪造数据**。

### T4：稳定性补测（建议做）
- 用 `--threads 4 --iters 200` 复测快环（`fast_gait_tcn_t32`）和蒸馏慢环链路，得到更可信的 P99。
- 可选：连续运行 5 分钟，观察温度上升和降频曲线。可以在 `bench_rpi_onnx.py` 中增加 `--duration-s` 参数，必须同步补充单测。

### T5：生成汇报报告
新建 `test/rpi_bench/RPI4B_SUMMARY.md`，中英双语，包括：
1. 每个模型在 1 线程和 4 线程下的 P50、P95、P99 延迟，以及对应的预算判断（PASS 或 FAIL）
2. 三条链路的部件延迟求和估计，并与预算比较：快环 vs 10 ms、蒸馏慢环 vs 100 ms、85M 慢环 vs 100 ms
3. 与 §3 估计值的对比：哪些被证实，哪些被推翻
4. 推荐的部署方案
5. 局限性，必须写明以下几点：
   - 使用随机权重，结果只反映延迟，不反映精度
   - 延迟是部件求和的微基准，不是端到端测量（未包含相机采集、预处理、CAN 通信和控制）
   - INT8 有精度损失（85M INT8 误差 0.0785）
   - 样本量较小时，P99 存在噪声

### T6：提交与推送
1. 在 `.gitignore` 中加入 `test/rpi_bench/exported_onnx/`（**85M 的 ONNX 约 325 MB，严禁提交**）。同时确认没有误提交任何 `*.onnx` 文件，或体积超过 1 MB 的二进制文件。
2. 运行密钥扫描，以下命令必须无输出：
   ```bash
   git grep -nE "BEGIN (OPENSSH|RSA|EC) PRIVATE KEY|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}" -- test/ docs/
   ```
   同时人工确认没有写入 sudo 密码。
3. 提交：
   ```bash
   git add .gitignore test/offline_bench test/rpi_bench docs/HANDOFF_20261226_rpi_bench.md
   git commit -m "test(bench): add offline model benchmarks and RPi 4B ONNX Runtime deployment suite with on-device results"
   http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 git push origin main
   ```
4. 可选：在 `README.md` 的文档索引中加入 `test/offline_bench/` 和 `test/rpi_bench/` 的链接，并说明复现命令。

---

## 5. 验收标准
- [ ] `test/rpi_bench` 单测全部通过，`--check` 通过
- [ ] 树莓派实测 JSON 中 `machine=aarch64`，所有数值有限，同时记录了温度和降频状态
- [ ] 两类结果都齐全：不含 85M 的轻量模型；85M 的 FP32 和 INT8（成功的结果，或如实记录的失败原因）
- [ ] `RPI4B_SUMMARY.md` 包含延迟表、预算判断、与估计值的对比和局限性
- [ ] 提交中没有 `.onnx` 文件、没有密钥或密码；`git status` 干净；已推送到 `origin/main`
- [ ] 原有回归测试未被破坏。可抽查以下命令：
  ```bash
  PYTHONPATH=src/exo_il "$EXO_PY" -m unittest discover -s src/exo_il/tests -q
  ```

---

## 6. 约束（必须遵守）
1. **只做推理测速，不碰电机**：不得发送任何使能、力矩或零位 CAN 帧，不得启动 `exo_viz stream` 或电机驱动，不得修改 `/boot/firmware/config.txt` 或 CAN 配置。
2. **只修改** `test/rpi_bench/`、`test/offline_bench/`、`.gitignore`、`docs/`，以及 README 中的索引部分。**不要修改 `src/` 下的业务代码**。
3. 树莓派上**不要安装 torch**，只用现有的 `~/yolo_bench/.venv`。如果确实需要新增包，先询问用户。
4. 所有数据必须来自实际运行，**禁止编造**。测试失败时如实记录。
5. 不在任何文件中写入密码或私钥。需要 `sudo` 时向用户索取，并通过 stdin 传入，不落盘。
6. 结束后不要在树莓派上留下后台进程，用 `ps aux | grep bench_rpi` 确认。

---

## 7. 相关文件
- 离线实验报告：[fast_models/REPORT.md](../test/offline_bench/fast_models/REPORT.md) · [vision_fusion/REPORT.md](../test/offline_bench/vision_fusion/REPORT.md) · [distill_replay/REPORT.md](../test/offline_bench/distill_replay/REPORT.md)
- 树莓派测试套件：[test/rpi_bench/](../test/rpi_bench/)
- 模型源码：[src/exo_il/exo_il/models/](../src/exo_il/exo_il/models/)，其中 `imu_teacher.py` 为 IMUDINO 适配器，`tiny_student.py` 为 TinyIMUStudent
- 已有树莓派 YOLO 实测数据：[test/yolo/output/rpi_yolo_metrics.json](../test/yolo/output/rpi_yolo_metrics.json)
- 树莓派配置说明：[docs/RPI_SETUP_README.md](RPI_SETUP_README.md) · 前一份交接文档：[docs/HANDOFF_20261212.md](HANDOFF_20261212.md)
