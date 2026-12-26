# Vision & Fusion 离线基准 / Offline benchmark

Seed=42; PyTorch 2.14.1+cu126; CPU: AMD Ryzen 5 5600H with Radeon Graphics; CUDA: NVIDIA GeForce GTX 1650. Runtime=8.19s (<90s).

## A — 视觉骨干 / Vision backbones

FP32、batch=1，均输出 [1,2,128]。Style 模型是本地小型结构，不是官方模型或预训练权重。KB=1024 bytes，仅参数；MACs 统计 Conv/Linear，FLOPs=2×MACs，不含激活、归一化、池化、内存移动。

| Model | Size | Params | FP32 KiB | MMACs / MFLOPs | CPU 4t P50/P95 ms | CPU 1t P50/P95 ms | CUDA P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightweightVisionEncoder | 160 | 40992 | 160.1 | 22.44/44.88 | 0.533/0.625 | 0.957/0.981 | 0.212/0.229 |
| LightweightVisionEncoder | 224 | 40992 | 160.1 | 43.97/87.94 | 0.705/0.821 | 1.581/1.696 | 0.284/0.296 |
| MobileNetV3SmallStyle | 160 | 103726 | 405.2 | 26.43/52.86 | 2.733/3.165 | 3.127/4.211 | 1.882/2.178 |
| MobileNetV3SmallStyle | 224 | 103726 | 405.2 | 51.76/103.52 | 5.583/6.808 | 8.574/9.572 | 1.906/2.030 |
| ShuffleNetV2Style | 160 | 34420 | 134.5 | 6.12/12.23 | 1.379/1.563 | 1.726/1.847 | 1.131/1.174 |
| ShuffleNetV2Style | 224 | 34420 | 134.5 | 11.96/23.93 | 1.839/2.173 | 2.432/3.035 | 1.150/1.187 |
| TinyConvNeXtStyle | 160 | 155536 | 607.6 | 30.97/61.93 | 1.303/1.559 | 1.831/2.076 | 0.617/0.647 |
| TinyConvNeXtStyle | 224 | 155536 | 607.6 | 60.67/121.34 | 1.794/2.210 | 2.941/3.264 | 0.779/0.795 |

真实 RPi 4B YOLO11n (320px, 4 threads, 60 frames): 7.52 fps，inference P95=124.84 ms，超出 100 ms 预算 24.84 ms；持续帧周期 133.00 ms。未达到 10 Hz。

本机 CPU/CUDA 是模型前向微基准，不含摄像头、预处理、传输、检测后处理。不能据此宣称 RPi 加速比或端到端达标；骨干输出 token，YOLO 输出检测框，任务不同。

## B — 模态消融 / Modality ablation

训练 264 / 测试 132 windows；完整 trial 按独立 seed 分割：train=[42,1042], test=[2042]。所有 12 个场景均出现，测试是新噪声 realization，不是新场景泛化。测试正类比例=0.538。

输入只来自 controller_inputs；IMU 为四个历史块，每块过去 8 帧×双腿，共 16 tokens。视觉为 score+age，经可训练线性层得到 2 tokens；不使用 RGB，handheld token 始终无效。IMU 保留原始缺失标记；clean camera 是新鲜有效的反事实对照。单模态使用最后块 masked mean；融合使用原版两层 CausalMultimodalFusion。故对比也包含架构容量差异。

60 Adam updates/model, batch=12, lr=.002；监督为 stair_motion 分类和明确构造的动作代理：(w,a,d,r)=(0.1+0.8m,1+5m,0,0)，广播到两候选×4 knots×2 joints。不是生物力学标签，也不是完整 Stage3 两阶段训练。Normalized RMSE 按 [1,10,.25,1] 缩放；r 为原始无量纲输出。

| Model / condition | Accuracy | Norm RMSE | Amplitude MAE N·m | CPU 4t P50/P95 | CPU 1t P50/P95 | CUDA P50/P95 |
|---|---:|---:|---:|---:|---:|---:|
| imu | 0.879 | 0.1141 | 0.6564 | 0.171/0.224 | 0.135/0.165 | 0.280/0.296 |
| vision | 0.538 | 0.2356 | 2.4760 | 0.148/0.168 | 0.126/0.137 | 0.231/0.243 |
| fusion | 1.000 | 0.0167 | 0.0885 | 1.028/1.293 | 1.397/1.539 | 1.257/1.286 |
| camera_dropout_50pct | 1.000 | 0.0336 | 0.2025 | 1.030/1.189 | 1.400/1.499 | 1.269/1.327 |
| stale_500ms_50pct_masked | 1.000 | 0.0336 | 0.2025 | 1.014/1.126 | 1.393/1.691 | 1.261/1.318 |
| stale_500ms_50pct_unmasked | 1.000 | 0.0167 | 0.0936 | 1.203/1.312 | 1.403/1.765 | 1.269/1.309 |

退化仅作用于测试集，同一个 clean-trained fusion 不重训；seed=42 精确抽取 50% camera blocks。Dropout 标记无效；stale 使用过去 500 ms 的 score 与 age=.5，分别测试时间戳拒绝 (masked) 和未拒绝 (unmasked)。融合延迟包含输入投影、融合和回归头，不含分类头/数据组装。

## Heads — 回归 vs 流匹配

同一冻结 clean-fusion context，独立训练两个原版 head，各 160 Adam updates, batch=48, lr=.002。Flow 使用默认 64-D，对 w/a/d 做逆 sigmoid/tanh 潜空间映射，r 保持原值；随机高斯起点与随机路径时间训练。2/4/8 steps 共用同一已训练模型和同一测试高斯起点，每样本仅一次采样。延迟仅 head（含物理量映射），不含 fusion；不是 Stage3 的 per-lead 24-D flow + 独立 residual 配置。

| Head | Steps | Params | Norm RMSE | Amplitude MAE N·m | CPU 4t P50/P95 | CPU 1t P50/P95 | CUDA P50/P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| regression | 0 | 24768 | 0.0035 | 0.0203 | 0.091/0.123 | 0.075/0.090 | 0.152/0.168 |
| flow | 2 | 86656 | 0.4098 | 1.1693 | 0.188/0.207 | 0.154/0.166 | 0.422/0.440 |
| flow | 4 | 86656 | 0.4159 | 1.1714 | 0.300/0.446 | 0.268/0.288 | 0.720/0.745 |
| flow | 8 | 86656 | 0.4192 | 1.1735 | 0.497/0.630 | 0.508/0.557 | 1.309/1.352 |

## Takeaways / 结论

- 本次动作代理任务最低误差：regression (0 steps), normalized RMSE=0.0035。短程单种子训练不能作为收敛后的模型排名。
- 合成视觉分数在多数场景相同，无法可靠区分楼梯和转弯/路过；stale score 往往不变，因此退化影响有限不代表真实相机鲁棒。
- 回归任务报告 RMSE/各通道 MAE；分类 accuracy 仅用于模态探针，不能直接解释为控制安全性。
- 100 ms 是完整慢环预算。本机视觉/融合的剩余预算见 JSON；仍需在目标 RPi 上测整条流水线，不能相加 P95 推断端到端 P95。
- 每项预热 5 次、测量 30 次；CPU perf_counter，CUDA 若可用则同步计时（包含 dispatch，不含传输）。P95 样本量小、线程和系统调度会引入抖动；seed 保证数据/初始化/训练顺序，不能保证计时完全相同。
- CUDA 结果为当前 GPU 实测，非 RPi。

## Reproduce / 复现

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/vision_fusion/bench_vision_fusion.py
```

脚本使用 allow_nan=False 保存 JSON，并检查所有预测/训练损失及数值结果有限，运行超过 90s 会失败。输出仅写入本目录。
