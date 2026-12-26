# Raspberry Pi 4B ONNX benchmark / 性能报告

UTC: 2026-12-26T10:59:22.433262+00:00

## Environment / 环境

```json
{
  "machine": "aarch64",
  "cpu_model": "Raspberry Pi 4 Model B Rev 1.5",
  "memory_total_mb": 7802.05859375,
  "memory_available_mb": 7344.37890625,
  "onnxruntime_version": "1.32.0",
  "numpy_version": "2.5.5",
  "python": "3.12.3",
  "platform": "Linux-6.8.0-1068-raspi-aarch64-with-glibc2.39"
}
```

Start / 开始: `{'temperature': "temp=46.7'C", 'throttled': 'throttled=0x0'}`

End / 结束: `{'temperature': "temp=57.9'C", 'throttled': 'throttled=0x0'}`

## Method / 测试方法

CPUExecutionProvider; batch=1; fixed shapes; inter-op=1. Random weights and synthetic inputs. Session creation, file loading and input generation are excluded; synchronous session.run includes output allocation. 模型为随机权重，仅用于运行成本评估。Heavy threshold: actual model size >20,000 KiB.

Configuration / 配置: `{'models_dir': '/home/lycraspi/exo_il_rpi/test/rpi_bench/exported_onnx', 'out_dir': 'output/stability', 'threads': [4], 'warmup': 8, 'iters': 200, 'warmup_heavy': 2, 'iters_heavy': 30}`

## Latency / 单模型时延

| Model | Threads | KiB | Warmup / N | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast_gait_tcn_t32 | 4 | 225.5 | 8 / 200 | 1.334 | 1.326 | 1.412 | 1.420 |
| fast_gait_tcn_t128 | 4 | 232.2 | 8 / 200 | 3.384 | 3.369 | 3.483 | 3.664 |
| causal_cnn_gru_t128 | 4 | 38.4 | 8 / 200 | 1.024 | 1.018 | 1.053 | 1.155 |
| causal_mini_transformer_t128 | 4 | 87.8 | 8 / 200 | 4.275 | 4.254 | 4.396 | 4.464 |
| tiny_imu_student_fp32 | 4 | 1396.2 | 8 / 200 | 3.486 | 3.467 | 3.595 | 3.982 |
| tiny_imu_student_int8 | 4 | 1587.7 | 8 / 200 | 3.163 | 3.150 | 3.247 | 3.282 |
| vision_encoder_160 | 4 | 163.7 | 8 / 200 | 4.602 | 4.586 | 4.729 | 4.795 |
| vision_encoder_224 | 4 | 163.7 | 8 / 200 | 8.441 | 8.432 | 8.653 | 8.763 |
| shufflenet_v2_160 | 4 | 146.3 | 8 / 200 | 2.741 | 2.728 | 2.857 | 2.884 |
| causal_multimodal_fusion | 4 | 1287.9 | 8 / 200 | 4.672 | 4.664 | 4.763 | 4.801 |
| dual_regression_head | 4 | 100.0 | 8 / 200 | 0.102 | 0.098 | 0.118 | 0.134 |
| flow_matching_head_steps2 | 4 | 344.3 | 8 / 200 | 0.171 | 0.165 | 0.202 | 0.216 |
| flow_matching_head_steps4 | 4 | 349.9 | 8 / 200 | 0.302 | 0.296 | 0.332 | 0.378 |
| imudino_85m_fp32 | 4 | 332457.8 | 2 / 30 | 194.765 | 194.627 | 197.538 | 198.660 |
| imudino_85m_int8 | 4 | 83520.1 | 2 / 30 | 116.033 | 116.027 | 116.600 | 116.802 |

## Loop estimates / 环路估算

**Sum-of-parts microbenchmark / 分项微基准求和，非实测端到端时延。** P95 sums are sums of individual percentiles, not an end-to-end P95. Sensor I/O, preprocessing, transfers, history assembly, pooling, scheduling and actuation are excluded. IMUDINO outputs 768-D tokens: its required 768→128 adapter is NOT included; therefore teacher totals are incomplete lower-bound estimates. 未包含教师特征投影等集成开销，不能作为实时性保证。

| Loop | Threads | Sum mean ms | Sum P95 ms | Budget ms | Mean margin ms |
|---|---:|---:|---:|---:|---:|
| Fast loop / 快环 | 4 | 1.334 | 1.412 | 10 | 8.666 |
| Slow distilled / 蒸馏慢环 | 4 | 12.862 | 13.205 | 100 | 87.138 |
| Slow IMUDINO FP32 / 慢环 | 4 | 204.141 | 207.148 | 100 | -104.141 |
| Slow IMUDINO INT8 / 慢环 | 4 | 125.409 | 126.210 | 100 | -25.409 |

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
| imudino_85m_fp32 | fp32 | 3.054738e-06 |
| imudino_85m_int8 | quint8 | 0.078642249 |
