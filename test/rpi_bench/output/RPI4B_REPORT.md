# Raspberry Pi 4B ONNX benchmark / 性能报告

UTC: 2026-12-26T10:58:40.254237+00:00

## Environment / 环境

```json
{
  "machine": "aarch64",
  "cpu_model": "Raspberry Pi 4 Model B Rev 1.5",
  "memory_total_mb": 7802.05859375,
  "memory_available_mb": 7325.0546875,
  "onnxruntime_version": "1.32.0",
  "numpy_version": "2.5.5",
  "python": "3.12.3",
  "platform": "Linux-6.8.0-1068-raspi-aarch64-with-glibc2.39"
}
```

Start / 开始: `{'temperature': "temp=44.8'C", 'throttled': 'throttled=0x0'}`

End / 结束: `{'temperature': "temp=52.5'C", 'throttled': 'throttled=0x0'}`

## Method / 测试方法

CPUExecutionProvider; batch=1; fixed shapes; inter-op=1. Random weights and synthetic inputs. Session creation, file loading and input generation are excluded; synchronous session.run includes output allocation. 模型为随机权重，仅用于运行成本评估。Heavy threshold: actual model size >20,000 KiB.

Configuration / 配置: `{'models_dir': '/home/lycraspi/exo_il_rpi/test/rpi_bench/exported_onnx', 'out_dir': '/home/lycraspi/exo_il_rpi/test/rpi_bench/output', 'threads': [1, 4], 'warmup': 8, 'iters': 30, 'warmup_heavy': 2, 'iters_heavy': 6}`

## Latency / 单模型时延

| Model | Threads | KiB | Warmup / N | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast_gait_tcn_t32 | 1 | 225.5 | 8 / 30 | 1.759 | 1.741 | 1.834 | 1.845 |
| fast_gait_tcn_t32 | 4 | 225.5 | 8 / 30 | 1.337 | 1.332 | 1.400 | 1.414 |
| fast_gait_tcn_t128 | 1 | 232.2 | 8 / 30 | 6.084 | 6.101 | 6.147 | 6.178 |
| fast_gait_tcn_t128 | 4 | 232.2 | 8 / 30 | 3.428 | 3.428 | 3.520 | 3.552 |
| causal_cnn_gru_t128 | 1 | 38.4 | 8 / 30 | 1.189 | 1.180 | 1.241 | 1.267 |
| causal_cnn_gru_t128 | 4 | 38.4 | 8 / 30 | 1.009 | 1.002 | 1.032 | 1.140 |
| causal_mini_transformer_t128 | 1 | 87.8 | 8 / 30 | 7.134 | 7.148 | 7.213 | 7.245 |
| causal_mini_transformer_t128 | 4 | 87.8 | 8 / 30 | 4.276 | 4.250 | 4.376 | 4.524 |
| tiny_imu_student_fp32 | 1 | 1396.2 | 8 / 30 | 5.191 | 5.201 | 5.273 | 5.284 |
| tiny_imu_student_fp32 | 4 | 1396.2 | 8 / 30 | 3.517 | 3.499 | 3.632 | 3.672 |
| tiny_imu_student_int8 | 1 | 1587.7 | 8 / 30 | 4.918 | 4.913 | 4.971 | 5.003 |
| tiny_imu_student_int8 | 4 | 1587.7 | 8 / 30 | 3.145 | 3.135 | 3.233 | 3.257 |
| vision_encoder_160 | 1 | 163.7 | 8 / 30 | 10.779 | 10.749 | 10.954 | 10.969 |
| vision_encoder_160 | 4 | 163.7 | 8 / 30 | 4.624 | 4.625 | 4.731 | 4.756 |
| vision_encoder_224 | 1 | 163.7 | 8 / 30 | 21.202 | 21.193 | 21.279 | 21.286 |
| vision_encoder_224 | 4 | 163.7 | 8 / 30 | 8.470 | 8.475 | 8.661 | 8.693 |
| shufflenet_v2_160 | 1 | 146.3 | 8 / 30 | 3.936 | 3.916 | 4.014 | 4.018 |
| shufflenet_v2_160 | 4 | 146.3 | 8 / 30 | 2.823 | 2.777 | 3.245 | 3.451 |
| causal_multimodal_fusion | 1 | 1287.9 | 8 / 30 | 8.081 | 8.094 | 8.132 | 8.142 |
| causal_multimodal_fusion | 4 | 1287.9 | 8 / 30 | 4.653 | 4.646 | 4.726 | 4.753 |
| dual_regression_head | 1 | 100.0 | 8 / 30 | 0.100 | 0.097 | 0.115 | 0.120 |
| dual_regression_head | 4 | 100.0 | 8 / 30 | 0.106 | 0.101 | 0.123 | 0.126 |
| flow_matching_head_steps2 | 1 | 344.3 | 8 / 30 | 0.178 | 0.170 | 0.205 | 0.210 |
| flow_matching_head_steps2 | 4 | 344.3 | 8 / 30 | 0.182 | 0.175 | 0.211 | 0.221 |
| flow_matching_head_steps4 | 1 | 349.9 | 8 / 30 | 0.302 | 0.295 | 0.331 | 0.388 |
| flow_matching_head_steps4 | 4 | 349.9 | 8 / 30 | 0.307 | 0.302 | 0.332 | 0.392 |
| imudino_85m_fp32 | 1 | 332457.8 | 2 / 6 | 450.319 | 450.263 | 450.744 | 450.804 |
| imudino_85m_fp32 | 4 | 332457.8 | 2 / 6 | 203.864 | 204.293 | 206.407 | 206.589 |
| imudino_85m_int8 | 1 | 83520.1 | 2 / 6 | 377.437 | 377.273 | 378.474 | 378.634 |
| imudino_85m_int8 | 4 | 83520.1 | 2 / 6 | 116.053 | 115.917 | 116.772 | 116.942 |

## Loop estimates / 环路估算

**Sum-of-parts microbenchmark / 分项微基准求和，非实测端到端时延。** P95 sums are sums of individual percentiles, not an end-to-end P95. Sensor I/O, preprocessing, transfers, history assembly, pooling, scheduling and actuation are excluded. IMUDINO outputs 768-D tokens: its required 768→128 adapter is NOT included; therefore teacher totals are incomplete lower-bound estimates. 未包含教师特征投影等集成开销，不能作为实时性保证。

| Loop | Threads | Sum mean ms | Sum P95 ms | Budget ms | Mean margin ms |
|---|---:|---:|---:|---:|---:|
| Fast loop / 快环 | 1 | 1.759 | 1.834 | 10 | 8.241 |
| Slow distilled / 蒸馏慢环 | 1 | 24.150 | 24.474 | 100 | 75.850 |
| Slow IMUDINO FP32 / 慢环 | 1 | 469.279 | 469.945 | 100 | -369.279 |
| Slow IMUDINO INT8 / 慢环 | 1 | 396.397 | 397.675 | 100 | -296.397 |
| Fast loop / 快环 | 4 | 1.337 | 1.400 | 10 | 8.663 |
| Slow distilled / 蒸馏慢环 | 4 | 12.899 | 13.212 | 100 | 87.101 |
| Slow IMUDINO FP32 / 慢环 | 4 | 213.246 | 215.987 | 100 | -113.246 |
| Slow IMUDINO INT8 / 慢环 | 4 | 125.435 | 126.352 | 100 | -25.435 |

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
