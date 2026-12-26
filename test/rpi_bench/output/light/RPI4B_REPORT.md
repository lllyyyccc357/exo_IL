# Raspberry Pi 4B ONNX benchmark / 性能报告

UTC: 2026-12-26T10:57:14.791309+00:00

## Environment / 环境

```json
{
  "machine": "aarch64",
  "cpu_model": "Raspberry Pi 4 Model B Rev 1.5",
  "memory_total_mb": 7802.05859375,
  "memory_available_mb": 7353.2578125,
  "onnxruntime_version": "1.32.0",
  "numpy_version": "2.5.5",
  "python": "3.12.3",
  "platform": "Linux-6.8.0-1068-raspi-aarch64-with-glibc2.39"
}
```

Start / 开始: `{'temperature': "temp=41.8'C", 'throttled': 'throttled=0x0'}`

End / 结束: `{'temperature': "temp=45.7'C", 'throttled': 'throttled=0x0'}`

## Method / 测试方法

CPUExecutionProvider; batch=1; fixed shapes; inter-op=1. Random weights and synthetic inputs. Session creation, file loading and input generation are excluded; synchronous session.run includes output allocation. 模型为随机权重，仅用于运行成本评估。Heavy threshold: actual model size >20,000 KiB.

Configuration / 配置: `{'models_dir': '/home/lycraspi/exo_il_rpi/test/rpi_bench/exported_onnx', 'out_dir': '/home/lycraspi/exo_il_rpi/test/rpi_bench/output', 'threads': [1, 4], 'warmup': 8, 'iters': 30, 'warmup_heavy': 2, 'iters_heavy': 6}`

## Latency / 单模型时延

| Model | Threads | KiB | Warmup / N | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast_gait_tcn_t32 | 1 | 225.5 | 8 / 30 | 1.744 | 1.730 | 1.803 | 1.818 |
| fast_gait_tcn_t32 | 4 | 225.5 | 8 / 30 | 1.361 | 1.337 | 1.564 | 1.720 |
| fast_gait_tcn_t128 | 1 | 232.2 | 8 / 30 | 6.498 | 6.482 | 6.619 | 6.631 |
| fast_gait_tcn_t128 | 4 | 232.2 | 8 / 30 | 3.433 | 3.434 | 3.504 | 3.523 |
| causal_cnn_gru_t128 | 1 | 38.4 | 8 / 30 | 1.184 | 1.171 | 1.248 | 1.258 |
| causal_cnn_gru_t128 | 4 | 38.4 | 8 / 30 | 1.087 | 1.041 | 1.253 | 1.642 |
| causal_mini_transformer_t128 | 1 | 87.8 | 8 / 30 | 6.856 | 6.868 | 6.912 | 6.964 |
| causal_mini_transformer_t128 | 4 | 87.8 | 8 / 30 | 4.286 | 4.261 | 4.411 | 4.441 |
| tiny_imu_student_fp32 | 1 | 1396.2 | 8 / 30 | 5.194 | 5.215 | 5.290 | 5.298 |
| tiny_imu_student_fp32 | 4 | 1396.2 | 8 / 30 | 3.615 | 3.504 | 4.201 | 4.429 |
| tiny_imu_student_int8 | 1 | 1587.7 | 8 / 30 | 4.933 | 4.926 | 5.034 | 5.095 |
| tiny_imu_student_int8 | 4 | 1587.7 | 8 / 30 | 3.132 | 3.124 | 3.213 | 3.224 |
| vision_encoder_160 | 1 | 163.7 | 8 / 30 | 10.715 | 10.711 | 10.763 | 10.821 |
| vision_encoder_160 | 4 | 163.7 | 8 / 30 | 4.510 | 4.499 | 4.612 | 4.624 |
| vision_encoder_224 | 1 | 163.7 | 8 / 30 | 21.085 | 21.083 | 21.164 | 21.202 |
| vision_encoder_224 | 4 | 163.7 | 8 / 30 | 8.465 | 8.452 | 8.640 | 9.181 |
| shufflenet_v2_160 | 1 | 146.3 | 8 / 30 | 3.862 | 3.838 | 3.925 | 3.930 |
| shufflenet_v2_160 | 4 | 146.3 | 8 / 30 | 2.705 | 2.686 | 2.808 | 2.945 |
| causal_multimodal_fusion | 1 | 1287.9 | 8 / 30 | 8.194 | 8.202 | 8.250 | 8.274 |
| causal_multimodal_fusion | 4 | 1287.9 | 8 / 30 | 4.654 | 4.651 | 4.726 | 4.748 |
| dual_regression_head | 1 | 100.0 | 8 / 30 | 0.100 | 0.097 | 0.119 | 0.127 |
| dual_regression_head | 4 | 100.0 | 8 / 30 | 0.104 | 0.100 | 0.124 | 0.132 |
| flow_matching_head_steps2 | 1 | 344.3 | 8 / 30 | 0.206 | 0.196 | 0.232 | 0.287 |
| flow_matching_head_steps2 | 4 | 344.3 | 8 / 30 | 0.184 | 0.176 | 0.213 | 0.223 |
| flow_matching_head_steps4 | 1 | 349.9 | 8 / 30 | 0.317 | 0.309 | 0.344 | 0.403 |
| flow_matching_head_steps4 | 4 | 349.9 | 8 / 30 | 0.304 | 0.300 | 0.327 | 0.331 |

## Loop estimates / 环路估算

**Sum-of-parts microbenchmark / 分项微基准求和，非实测端到端时延。** P95 sums are sums of individual percentiles, not an end-to-end P95. Sensor I/O, preprocessing, transfers, history assembly, pooling, scheduling and actuation are excluded. IMUDINO outputs 768-D tokens: its required 768→128 adapter is NOT included; therefore teacher totals are incomplete lower-bound estimates. 未包含教师特征投影等集成开销，不能作为实时性保证。

| Loop | Threads | Sum mean ms | Sum P95 ms | Budget ms | Mean margin ms |
|---|---:|---:|---:|---:|---:|
| Fast loop / 快环 | 1 | 1.744 | 1.803 | 10 | 8.256 |
| Slow distilled / 蒸馏慢环 | 1 | 24.204 | 24.422 | 100 | 75.796 |
| Slow IMUDINO FP32 / 慢环 | 1 | N/A (missing/failed components) | — | 100 | — |
| Slow IMUDINO INT8 / 慢环 | 1 | N/A (missing/failed components) | — | 100 | — |
| Fast loop / 快环 | 4 | 1.361 | 1.564 | 10 | 8.639 |
| Slow distilled / 蒸馏慢环 | 4 | 12.884 | 13.663 | 100 | 87.116 |
| Slow IMUDINO FP32 / 慢环 | 4 | N/A (missing/failed components) | — | 100 | — |
| Slow IMUDINO INT8 / 慢环 | 4 | N/A (missing/failed components) | — | 100 | — |

Few heavy-model samples yield noisy percentiles; execution time depends on cooling, clock and CPU contention. Heavy iteration limits do not guarantee completion within seconds. 小样本分位数仅供参考；请结合温度与降频状态评估。

## Export validation / 导出校验

FP32 tolerance <1e-4; QUInt8 differences are measured lossy quantization errors, not FP32 parity failures.

| Model | Precision | Max absolute difference vs PyTorch |
|---|---|---:|
| fast_gait_tcn_t32 | fp32 | 1.4305115e-06 |
| fast_gait_tcn_t128 | fp32 | 7.1525574e-07 |
| causal_cnn_gru_t128 | fp32 | 1.7881393e-07 |
| causal_mini_transformer_t128 | fp32 | 2.3841858e-07 |
| tiny_imu_student_fp32 | fp32 | 1.3113022e-06 |
| tiny_imu_student_int8 | quint8 | 1.4443328 |
| vision_encoder_160 | fp32 | 1.4901161e-08 |
| vision_encoder_224 | fp32 | 1.4901161e-08 |
| shufflenet_v2_160 | fp32 | 5.9604645e-08 |
| causal_multimodal_fusion | fp32 | 1.1920929e-06 |
| dual_regression_head | fp32 | 9.5367432e-07 |
| flow_matching_head_steps2 | fp32 | 1.1920929e-07 |
| flow_matching_head_steps4 | fp32 | 1.1920929e-07 |
