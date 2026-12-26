# Fast-loop benchmark / 快环模型离线对比

Seed 42 · device `cuda` · runtime 19.70 s · 3 epochs/model.

## Protocol / 公平性与边界

- All five models receive the exact same cached repository synthetic data and target tensors. All 12 original scenarios, seed=42, 100 Hz, no augmented or invented episodes.
- Split entire scenarios/episodes before windowing using SubjectSceneSplitter (ratios 0.6/0.2/0.2); assert disjoint scenario, episode, sample ID and snapshot hashes. No human subject IDs exist: this is not cross-subject validation.
- Shared 128-sample (1.28 s) trailing window, stride=8; early history is left-padded with zero/invalid samples. Controller inputs only: bilateral IMU, validity and age; targets use the repository evaluation extractor. No vision or labels enter the models.
- No fitted normalization, augmentation, distillation or pretrained weights. AdamW lr=0.001, weight_decay=0.0001, batch=16, gradient clipping=1, 3 epochs, identical seeded minibatch orders. Loss is repository fast_loss (cosine phase + toe BCE + motion CE), with repository validity masks. Choose minimum validation loss checkpoint; test is evaluated once afterward.
- **TinyIMUStudent is actually a 3-layer, width-192 patch Transformer**, not an ultra-compact fast prediction head. The unchanged encoder is wrapped with phase/toe/motion heads and a current-validity/age projection. Bidirectional attention sees only the already-observed window: strictly causal for the current endpoint, NOT causal for retrospective intermediate patch predictions. All latency and metrics use endpoint inference.
- CausalGRU: shared-leg 2×32 GRU. CNNGRU: left-padded kernel-5 CNN(32) + GRU(32). MiniTransformer: 2 layers, width 32, 4 heads, FFN 64, triangular attention mask. The latter two are JBHI/QDTPformer-paradigm-inspired generic baselines, not verified paper implementations.

## Split / 数据划分

| Split | Episodes / scenarios | Windows | Valid motion support [flat, stair, stop, turn, pass] |
|---|---|---:|---|
| train | visual_freeze, handheld_withdraw, withdraw_recover, left_turn, right_turn, left_lead_stair | 228 | [78, 75, 25, 50, 0] |
| validation | pass_by, visual_occlusion, right_lead_stair | 114 | [39, 50, 0, 0, 25] |
| test | emergency_stop, slow_timeout, imu_dropout | 114 | [39, 31, 25, 0, 0] |

## Held-out accuracy / 测试集精度

| Model | Phase RMSE ° ↓ | Toe F1 ↑ | Toe acc ↑ | Motion acc ↑ | Macro F1 (5) ↑ | Params | FP32 KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FastGaitTCN | 103.67 | 0.000 | 0.921 | 0.737 | 0.351 | 51,336 | 200.5 |
| TinyIMUStudent | 96.85 | 0.000 | 0.921 | 0.716 | 0.381 | 937,864 | 3663.5 |
| CausalGRU | 101.34 | 0.000 | 0.921 | 0.389 | 0.157 | 10,792 | 42.2 |
| CausalCNNGRU | 98.38 | 0.000 | 0.921 | 0.737 | 0.351 | 8,072 | 31.5 |
| CausalMiniTransformer | 96.07 | 0.000 | 0.921 | 0.737 | 0.397 | 21,896 | 85.5 |

Phase error is the wrapped signed angle in [-π, π]. Toe threshold=0.5; F1 is binary positive-class F1. Motion macro-F1 always averages all five classes, zero_division=0. Missing test classes therefore contribute zero. JSON also records present-class macro-F1, class support and confusion matrices. FP32 KiB=parameters×4/1024, excluding buffers/activations.

## CPU latency / 100 Hz 时延预算

| Model | Threads | P50 ms | P95 ms | P99 ms | P99 ≤10 ms | >10 ms /100 |
|---|---:|---:|---:|---:|---|---:|
| FastGaitTCN | 1 | 1.288 | 1.350 | 1.368 | PASS | 0 |
| FastGaitTCN | 4 | 1.186 | 1.635 | 1.817 | PASS | 0 |
| TinyIMUStudent | 1 | 1.240 | 1.580 | 1.639 | PASS | 0 |
| TinyIMUStudent | 4 | 0.968 | 1.152 | 1.215 | PASS | 0 |
| CausalGRU | 1 | 3.289 | 3.442 | 3.755 | PASS | 0 |
| CausalGRU | 4 | 3.654 | 6.021 | 7.651 | PASS | 0 |
| CausalCNNGRU | 1 | 1.900 | 2.020 | 2.236 | PASS | 0 |
| CausalCNNGRU | 4 | 2.162 | 3.617 | 4.037 | PASS | 0 |
| CausalMiniTransformer | 1 | 2.000 | 2.116 | 2.360 | PASS | 0 |
| CausalMiniTransformer | 4 | 1.045 | 1.182 | 1.207 | PASS | 0 |

Warmup=20, timed iterations=100 per model/thread count; eval + inference_mode, FP32, batch=1. One current-step prediction recomputes the full 128-sample history (no hidden-state/KV cache). Timing includes Python/model call, excludes input construction, sensor I/O, scheduling, controller and actuator work. No hardware is controlled. P99 from only 100 observations is noisy; this is not a real-time guarantee.

## Presentation takeaways / 汇报要点

- **仅为短训练合成数据基准，不能推断临床精度或真实步态泛化。** 生成器本身不是生物力学仿真器，静止片段也具有持续变化的相位标签。
- 严格按场景隔离意味着类别覆盖不全：训练集没有 pass，测试集没有 turn/pass。不可将五类 macro-F1 当作完整五类泛化结论；应结合类别支持数解读。
- Toe-off 正例稀疏，准确率可能被负类主导，应优先同时查看 F1 与混淆矩阵。所有模型训练预算相同，但未保证收敛或参数量相同。
- Tiny 的真实参数量与运行成本以表格为准；不能根据类名认定其比 TCN 更轻。严格因果指当前时刻仅依赖过去及当前输入。
- 100 Hz 要求整个控制周期 ≤10 ms；这里的 PASS 仅表示本次 CPU 模型调用 P99 达标，仍需为其他控制环节预留时间。
- 本次测试相位 RMSE 最低：**CausalMiniTransformer**；单线程 P50 最低：**TinyIMUStudent**。这是本次短训练结果，不是模型优劣定论。

## Reproduce / 复现

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/fast_models/bench_fast_models.py
```

Environment: `{'python': '3.10.20', 'torch': '2.14.1+cu126', 'numpy': '2.2.6', 'device': 'cuda', 'cpu': 'AMD Ryzen 5 5600H with Radeon Graphics', 'gpu': 'NVIDIA GeForce GTX 1650', 'cuda_fallback_reason': None}`

Seeds, deterministic algorithms, dataset hashes, source hashes, exact sample IDs, validation losses, audit results and raw latency samples are saved in results.json. Timing can vary with CPU contention; numerical reproducibility is scoped to the same software/device.
