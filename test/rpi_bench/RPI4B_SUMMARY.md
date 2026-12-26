# Raspberry Pi 4B 双速率推理实测 / Dual-rate inference benchmark

2026-12-26 · Raspberry Pi 4 Model B Rev 1.5 · 8 GB · aarch64 · ONNX Runtime 1.32.0 CPU · batch 1

**推荐将 FastGaitTCN T32 与 FP32 TinyIMUStudent 用作整机联调候选，85M 留在离线端。** 在 4 线程完整轮中，蒸馏慢环各部件的平均耗时合计 12.90 ms。换成 85M INT8 后合计 125.44 ms，仅编码器就需 116.05 ms，已超过整个慢环的 100 ms 预算。

**Use T32 and the FP32 student for integration tests. Keep the 85M teacher offline.** With four threads, the distilled path sums to 12.90 ms on average. The INT8 teacher alone averages 116.05 ms against a 100 ms deadline. Start with one thread per loop to limit contention, then measure concurrent execution on trained models.

## 完整轮 / Full run

单位均为 ms。用单模型 P99 或链路各部件 P99 之和与预算比较，≤ 预算记为 PASS。单模型通过仅说明它独占整个环路预算时符合要求。快环预算 10 ms，其余模型按慢环 100 ms 筛选。

All values are in ms. PASS means P99 (or the sum of component P99s) fits the loop budget. Each component gets the entire budget for this screening step. Fixed inputs, one validation run, then 8 warmups and 30 timed calls per configuration (2 and 6 for 85M).

| 模型 / Model | 预算 / Budget | 1T P50 / P95 / P99 | 1T | 4T P50 / P95 / P99 | 4T |
|---|---:|---:|---|---:|---|
| `fast_gait_tcn_t32` | 10 | 1.741 / 1.834 / 1.845 | PASS | 1.332 / 1.400 / 1.414 | PASS |
| `fast_gait_tcn_t128` | 10 | 6.101 / 6.147 / 6.178 | PASS | 3.428 / 3.520 / 3.552 | PASS |
| `causal_cnn_gru_t128` | 10 | 1.180 / 1.241 / 1.267 | PASS | 1.002 / 1.032 / 1.140 | PASS |
| `causal_mini_transformer_t128` | 10 | 7.148 / 7.213 / 7.245 | PASS | 4.250 / 4.376 / 4.524 | PASS |
| `tiny_imu_student_fp32` | 100 | 5.201 / 5.273 / 5.284 | PASS | 3.499 / 3.632 / 3.672 | PASS |
| `tiny_imu_student_int8` | 100 | 4.913 / 4.971 / 5.003 | PASS | 3.135 / 3.233 / 3.257 | PASS |
| `vision_encoder_160` | 100 | 10.749 / 10.954 / 10.969 | PASS | 4.625 / 4.731 / 4.756 | PASS |
| `vision_encoder_224` | 100 | 21.193 / 21.279 / 21.286 | PASS | 8.475 / 8.661 / 8.693 | PASS |
| `shufflenet_v2_160` | 100 | 3.916 / 4.014 / 4.018 | PASS | 2.777 / 3.245 / 3.451 | PASS |
| `causal_multimodal_fusion` | 100 | 8.094 / 8.132 / 8.142 | PASS | 4.646 / 4.726 / 4.753 | PASS |
| `dual_regression_head` | 100 | 0.097 / 0.115 / 0.120 | PASS | 0.101 / 0.123 / 0.126 | PASS |
| `flow_matching_head_steps2` | 100 | 0.170 / 0.205 / 0.210 | PASS | 0.175 / 0.211 / 0.221 | PASS |
| `flow_matching_head_steps4` | 100 | 0.295 / 0.331 / 0.388 | PASS | 0.302 / 0.332 / 0.392 | PASS |
| `imudino_85m_fp32` | 100 | 450.263 / 450.744 / 450.804 | FAIL | 204.293 / 206.407 / 206.589 | FAIL |
| `imudino_85m_int8` | 100 | 377.273 / 378.474 / 378.634 | FAIL | 115.917 / 116.772 / 116.942 | FAIL |

### 链路预算 / Loop budgets

快环仅计 T32。慢环依次计入 160×160 视觉编码器、所列 IMU 编码器、多模态融合与双候选回归头。各列按同一线程数求和。

The fast path uses T32. Slow paths sum vision at 160 px, the indicated IMU encoder, causal fusion and dual regression. Timing covers synchronous session.run including output allocation.

| 链路 / Loop | 线程 / Threads | Σ Mean | Σ P95 | Σ P99 | 预算 / Budget | 余量 / Budget − Σ P99 | 判断 / Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Fast loop / 快环 | 1 | 1.759 | 1.834 | 1.845 | 10 | +8.155 | PASS |
| Slow distilled / 蒸馏慢环 | 1 | 24.150 | 24.474 | 24.514 | 100 | +75.486 | PASS |
| Slow IMUDINO FP32 / 慢环 | 1 | 469.279 | 469.945 | 470.034 | 100 | -370.034 | FAIL |
| Slow IMUDINO INT8 / 慢环 | 1 | 396.397 | 397.675 | 397.864 | 100 | -297.864 | FAIL |
| Fast loop / 快环 | 4 | 1.337 | 1.400 | 1.414 | 10 | +8.586 | PASS |
| Slow distilled / 蒸馏慢环 | 4 | 12.899 | 13.212 | 13.307 | 100 | +86.693 | PASS |
| Slow IMUDINO FP32 / 慢环 | 4 | 213.246 | 215.987 | 216.225 | 100 | -116.225 | FAIL |
| Slow IMUDINO INT8 / 慢环 | 4 | 125.435 | 126.352 | 126.577 | 100 | -26.577 | FAIL |

### 4 线程补测 / Four-thread repeat

轻量模型各 200 次，85M 各 30 次，独立统计。Light models have 200 timed calls each and 85M variants have 30 each. Samples are separate from the full run.

| 链路 / Loop | 线程 / Threads | Σ Mean | Σ P95 | Σ P99 | 预算 / Budget | 余量 / Budget − Σ P99 | 判断 / Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Fast loop / 快环 | 4 | 1.334 | 1.412 | 1.420 | 10 | +8.580 | PASS |
| Slow distilled / 蒸馏慢环 | 4 | 12.862 | 13.205 | 13.712 | 100 | +86.288 | PASS |
| Slow IMUDINO FP32 / 慢环 | 4 | 204.141 | 207.148 | 208.390 | 100 | -108.390 | FAIL |
| Slow IMUDINO INT8 / 慢环 | 4 | 125.409 | 126.210 | 126.531 | 100 | -26.531 | FAIL |

补测中 T32 最慢 1.442 ms，85M INT8 最快 115.444 ms，30 次均超时。The slowest T32 call took 1.442 ms. Even the fastest INT8 teacher call took 115.444 ms, so all 30 missed the deadline.

## 与交接预估对比 / Prior estimates vs full-run P50

| 模型 / Model | 预估 / Prior ms | 1T / 4T ms | 结论 / Finding |
|---|---:|---:|---|
| 85M FP32 | 250–700 | 450.263 / 204.293 | 单线程符合，4 线程更快，仍超时 / 1T in range, 4T faster, both late |
| 85M INT8 | 100–250 | 377.273 / 115.917 | 单线程更慢，4 线程符合，仍超时 / 1T slower, 4T in range, both late |
| Student FP32 | 8–20 | 5.201 / 3.499 | 两种均快于预估 / Both faster than expected |

[交接文档 §3](../../docs/HANDOFF_20261226_rpi_bench.md) 未指定预估线程数。YOLO11n 是既有独立实测，本轮未复测。Prior estimates did not specify thread counts. The earlier YOLO11n test was separate.

建议先用快慢环各 1 线程做并发验证，减少 CPU 争用，实测训练权重下的整机尾延迟再调线程数。学生 INT8 在 4 线程下平均仅节省约 0.37 ms，优先保留 FP32。The INT8 student saves only about 0.37 ms on average with four threads, so prefer FP32 pending accuracy evaluation.

## 测试边界 / Limitations

- 随机权重、合成输入。85M 是按结构实现的负载，未加载外部预训练模型。学生三层初值相同，ONNX 复用了相同权重，FP32 文件仅 1.36 MiB，训练后需重测。Random weights and synthetic inputs measure latency only. The teacher is an architecture proxy. Identical initial student weights are deduplicated in ONNX, so trained size and timing may differ.
- 各组件独立串行测速，分位数之和不能代表端到端分位数。未计相机采集、预处理、历史拼接、调度、CAN 通信、控制和教师 768→128 投影。Sums of isolated percentiles do not measure end-to-end latency. Camera capture, preprocessing, history assembly, scheduling, CAN, control and teacher projection are excluded.
- INT8 动态量化有数值精度损失。相对 PyTorch 的最大绝对误差为 85M 0.07864（交接记录 0.0785）、学生 1.44433。Dynamic QUInt8 changes outputs. These export errors do not quantify task accuracy loss.
- 小样本 P99 波动大，尤其是完整轮 85M 每组仅 6 次。P99 is noisy with small samples, especially six calls per teacher configuration. No sustained thermal soak was performed.

## 数据与复现 / Evidence and reproduction

| 轮次 / Run | 原始数据 / Raw | 温度 / °C | throttled |
|---|---|---:|---|
| [轻量 / Light](output/light/RPI4B_REPORT.md) | [JSON](output/light/rpi4b_results.json) | 41.8 → 45.7 | 0x0 → 0x0 |
| [完整 / Full](output/RPI4B_REPORT.md) | [JSON](output/rpi4b_results.json) | 44.8 → 52.5 | 0x0 → 0x0 |
| [补测 / Repeat](output/stability/RPI4B_REPORT.md) | [JSON](output/stability/rpi4b_results.json) | 46.7 → 57.9 | 0x0 → 0x0 |

笔记本仓库根目录执行。每轮都会覆盖 output 根目录的两个结果文件，先归档再跑下一轮。Run from the laptop repository root and archive each pair of outputs before rerunning. For the repeat, use the deployed full set on the Pi.

```bash
# Laptop
export PYTHONPATH=src/exo_il
bash test/rpi_bench/deploy_and_run_rpi.sh --skip-85m --threads 1,4 --iters 30
bash test/rpi_bench/deploy_and_run_rpi.sh --threads 1,4 --iters 30

# Pi
cd ~/exo_il_rpi/test/rpi_bench && ~/yolo_bench/.venv/bin/python bench_rpi_onnx.py --threads 4 --iters 200 --iters-heavy 30 --out-dir output/stability
```
