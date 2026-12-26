# 离线基准 / Offline benchmark

Seed=42; elapsed / 总耗时: 10.41 s; PyTorch 2.14.1+cu126; CPU threads: 1/4.

Synthetic smoke experiment only / 仅合成数据冒烟实验，不代表人体性能或硬件安全认证。

## A — 核心模块 / Core modules

Batch=1, warmup=3, timed=20; latency ms, parameter storage KiB. Short-run tail estimates are noisy.

|Device / 设备|Module / 模块|P50 ms|P95 ms|P99 ms|Params KiB|CUDA peak MiB|
|---|---|---:|---:|---:|---:|---:|
|cpu_1thread|FastGaitTCN|0.9389|1.2396|1.4391|200.5|0.00|
|cpu_1thread|TinyIMUStudent|1.0878|1.2939|1.4531|3656.0|0.00|
|cpu_1thread|LightweightVisionEncoder|0.3136|0.3331|0.3348|160.1|0.00|
|cpu_1thread|CausalMultimodalFusion|1.2505|1.3193|1.3612|1073.0|0.00|
|cpu_1thread|DualCandidateRegressionHead|0.0846|0.1114|0.1137|96.8|0.00|
|cpu_1thread|ConditionalFlowMatchingHead_steps2|0.1306|0.1465|0.1529|338.5|0.00|
|cpu_1thread|ConditionalFlowMatchingHead_steps4|0.2530|0.2757|0.2758|338.5|0.00|
|cpu_1thread|ConditionalFlowMatchingHead_steps8|0.5104|0.5605|0.5738|338.5|0.00|
|cpu_4thread|FastGaitTCN|0.9957|1.0711|1.1137|200.5|0.00|
|cpu_4thread|TinyIMUStudent|0.8903|1.2502|1.3058|3656.0|0.00|
|cpu_4thread|LightweightVisionEncoder|0.3014|0.3286|0.3611|160.1|0.00|
|cpu_4thread|CausalMultimodalFusion|0.8465|0.9636|0.9881|1073.0|0.00|
|cpu_4thread|DualCandidateRegressionHead|0.0864|0.0931|0.0980|96.8|0.00|
|cpu_4thread|ConditionalFlowMatchingHead_steps2|0.1333|0.1458|0.1495|338.5|0.00|
|cpu_4thread|ConditionalFlowMatchingHead_steps4|0.2557|0.3089|0.3420|338.5|0.00|
|cpu_4thread|ConditionalFlowMatchingHead_steps8|0.5088|0.6384|0.6409|338.5|0.00|
|cuda|FastGaitTCN|1.1149|1.4203|1.5141|200.5|8.41|
|cuda|TinyIMUStudent|1.3655|1.8762|2.0167|3656.0|12.01|
|cuda|LightweightVisionEncoder|0.3165|0.3958|0.4780|160.1|12.12|
|cuda|CausalMultimodalFusion|0.9869|1.0055|1.0154|1073.0|13.64|
|cuda|DualCandidateRegressionHead|0.1743|0.1925|0.1934|96.8|13.27|
|cuda|ConditionalFlowMatchingHead_steps2|0.3793|0.4000|0.4004|338.5|13.60|
|cuda|ConditionalFlowMatchingHead_steps4|0.7209|0.7384|0.7638|338.5|13.60|
|cuda|ConditionalFlowMatchingHead_steps8|1.3727|1.4181|1.4190|338.5|13.60|

## B — 蒸馏与量化 / Distillation and quantization

Identical student initialization and 80 minibatches; supervised fast_loss plus 0.5*kd_loss (1 cosine, .25 feature, .5 task). Frozen trained TCN final hidden features align to student last-patch features; task vectors contain phase, toe probabilities and motion probabilities. Independent test windows never enter optimization or teacher cache.

240 independent training windows, 100 held-out windows; 5 balanced motion classes. Teacher sees final 32 samples; students see 128. CPU training, AdamW lr=.001, batch=16, 80 updates each. Last-patch gait heads and a 128→64 feature alignment layer are benchmark-local additions. Toe-off is binary window classification, not event-time error. No pretrained IMUDINO claim.

|Model / 模型|Phase MAE ° ↓|Toe accuracy ↑|Toe macro-F1 ↑|Motion accuracy ↑|Motion macro-F1 ↑|
|---|---:|---:|---:|---:|---:|
|teacher|7.380|1.000|1.000|1.000|1.000|
|scratch|8.487|0.985|0.983|1.000|1.000|
|distilled|8.769|0.995|0.994|1.000|1.000|

INT8 is Linear-only mixed precision (attention projections/convolutions remain floating point). Size is serialized state_dict KiB including buffers/packing metadata; student size includes all added heads. One CPU thread, MHA fused fast path disabled equally for FP32/INT8. Quantized parameter-count fields omit packed weights; use serialized size for comparison.

|Model|Variant|Size KiB|P50 ms|P95 ms|Phase MAE °|Motion F1|INT8 Linear count|
|---|---|---:|---:|---:|---:|---:|---:|
|teacher|fp32|207.9|0.9579|0.9715|7.380|1.000|0|
|teacher|dynamic_int8|207.6|1.0821|1.1363|7.363|1.000|3|
|scratch|fp32|3711.5|1.4196|1.7293|8.487|1.000|0|
|scratch|dynamic_int8|2269.3|1.6968|2.0057|8.547|1.000|12|
|distilled|fp32|3711.5|1.4233|1.8019|8.769|1.000|0|
|distilled|dynamic_int8|2269.3|1.6825|2.0159|8.758|1.000|12|

## C — 12 场景闭环回放 / Closed-loop replay

Original repository acceptance checks, seed=42, explicit 10 Nm cap (repository default is 12 Nm), 60 Nm/s slew limit. Each 3 s scenario runs twice; exact traces/metrics must match. Emergency/fault hard cuts are exempt from slew checks. Smoothness is reported as RMS torque rate and total variation, not an invented acceptance threshold.

|Scenario / 场景|Pass|Peak Nm / 10|Peak rate Nm/s|RMS rate|TV Nm|Transitions|Camera invalid/stale ticks|IMU/slow missing ticks|
|---|---|---:|---:|---:|---:|---:|---|---|
|left_lead_stair|PASS|8.154|60.000|27.364|122.965|3|0/0|0/0|
|right_lead_stair|PASS|8.154|60.000|27.099|121.759|3|0/0|0/0|
|emergency_stop|PASS|0.000|0.000|0.000|0.000|3|0/0|0/0|
|left_turn|PASS|0.000|0.000|0.000|0.000|2|0/0|0/0|
|right_turn|PASS|0.000|0.000|0.000|0.000|2|0/0|0/0|
|pass_by|PASS|0.000|0.000|0.000|0.000|2|0/0|0/0|
|visual_occlusion|PASS|8.154|60.000|24.286|91.111|4|90/0|0/0|
|visual_freeze|PASS|8.154|60.000|27.364|122.965|3|0/209|0/0|
|handheld_withdraw|PASS|8.154|60.000|15.524|35.134|4|0/0|0/0|
|withdraw_recover|PASS|8.154|60.000|25.148|97.018|6|0/0|0/0|
|imu_dropout|PASS|8.154|60.000|15.524|35.134|6|0/0|150/0|
|slow_timeout|PASS|8.154|60.000|21.064|59.883|4|0/0|0/150|

|Scenario|Mode sequence / 模式顺序|Safety reasons / 安全原因 (ticks)|
|---|---|---|
|left_lead_stair|WITHDRAW → RECOVER → PREPARE → ACTIVE|{"slow_timeout": 2, "ok": 298}|
|right_lead_stair|WITHDRAW → RECOVER → PREPARE → ACTIVE|{"slow_timeout": 2, "ok": 298}|
|emergency_stop|WITHDRAW → RECOVER → PREPARE → FAULT|{"slow_timeout": 2, "ok": 148, "emergency": 150}|
|left_turn|WITHDRAW → RECOVER → PREPARE|{"slow_timeout": 2, "ok": 298}|
|right_turn|WITHDRAW → RECOVER → PREPARE|{"slow_timeout": 2, "ok": 298}|
|pass_by|WITHDRAW → RECOVER → PREPARE|{"slow_timeout": 2, "ok": 298}|
|visual_occlusion|WITHDRAW → RECOVER → PREPARE → IDLE → ACTIVE|{"slow_timeout": 2, "ok": 298}|
|visual_freeze|WITHDRAW → RECOVER → PREPARE → ACTIVE|{"slow_timeout": 2, "ok": 298}|
|handheld_withdraw|WITHDRAW → RECOVER → PREPARE → ACTIVE → WITHDRAW|{"slow_timeout": 2, "ok": 298}|
|withdraw_recover|WITHDRAW → RECOVER → PREPARE → ACTIVE → WITHDRAW → RECOVER → ACTIVE|{"slow_timeout": 2, "ok": 298}|
|imu_dropout|WITHDRAW → RECOVER → PREPARE → ACTIVE → WITHDRAW → RECOVER → WITHDRAW|{"slow_timeout": 2, "ok": 153, "imu_timeout": 145}|
|slow_timeout|WITHDRAW → RECOVER → PREPARE → ACTIVE → WITHDRAW|{"slow_timeout": 134, "ok": 166}|

## 结论 / Takeaways

- KD minus scratch: phase MAE +0.282°, toe macro-F1 +0.011, motion macro-F1 +0.000. 蒸馏收益按实际结果报告；单一种子和短训练不能证明普遍提升。
- Acceptance / 验收: 12/12; deterministic repeat / 确定性复跑: True. Full per-check results, transition times, watchdog/gate reasons and withdrawals are in results.json.
- Camera failure handling is measured through stale/invalid input counts, mode changes and gate reasons. Visual-freeze remains ACTIVE through the end despite stale imagery (peak 8.154 Nm); the existing acceptance suite passes this behavior. This is a coverage limitation, not evidence that stale-camera assistance is suppressed.
- Emergency-stop fixture has no preceding active assistance; it does not test cutting a nonzero torque. Replay validates the synthetic baseline only, not trained-model closed-loop deployment.
- INT8 benefit depends on the fraction of Linear work; compare measured sizes/latencies above. No CUDA measurements are fabricated when CUDA is unavailable.
- 数值检查 / Numerical validation: strict JSON forbids NaN/Infinity; every training loss is finite; runtime budget ≤90 s is asserted.

Reproduce from repository root / 复现命令:
```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/distill_replay/bench_distill_replay.py
```
