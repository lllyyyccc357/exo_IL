#!/usr/bin/env python3
"""Offline, seeded CPU/CUDA microbenchmark; writes only beside this script.
Run: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il \
 /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/vision_fusion/bench_vision_fusion.py
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import copy
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from exo_il.models.vision import LightweightVisionEncoder
from exo_il.models.fusion import CausalMultimodalFusion
from exo_il.models.heads import DualCandidateRegressionHead
from exo_il.models.flow import ConditionalFlowMatchingHead
from exo_il.data.synthetic import SyntheticTrialGenerator

SEED = 42
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def conv(a, b, k=3, s=1, groups=1):
    return nn.Sequential(nn.Conv2d(a, b, k, s, k//2, groups=groups, bias=False),
                         nn.BatchNorm2d(b), nn.Hardswish())


class SE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, max(8, c//4), 1),
                                 nn.ReLU(), nn.Conv2d(max(8, c//4), c, 1), nn.Hardsigmoid())
    def forward(self, x):
        return x * self.net(x)


class InvertedResidual(nn.Module):
    def __init__(self, a, b, s):
        super().__init__()
        h = a*3
        self.skip = a == b and s == 1
        self.net = nn.Sequential(conv(a, h, 1), conv(h, h, 3, s, h), SE(h),
                                 nn.Conv2d(h, b, 1, bias=False), nn.BatchNorm2d(b))
    def forward(self, x):
        y = self.net(x)
        return x+y if self.skip else y


class TokenBackbone(nn.Module):
    def forward(self, x):
        return self.head(self.net(x).mean((-2, -1))).reshape(-1, 2, 128)


class MobileNetV3SmallStyle(TokenBackbone):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 16, 3, 2), InvertedResidual(16, 24, 2),
                                 InvertedResidual(24, 24, 1), InvertedResidual(24, 40, 2),
                                 InvertedResidual(40, 64, 2), InvertedResidual(64, 64, 1))
        self.head = nn.Linear(64, 256)


class ShuffleBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c//2
        self.branch = nn.Sequential(conv(h, h, 1), conv(h, h, 3, 1, h), conv(h, h, 1))
    def forward(self, x):
        a, b = x.chunk(2, 1)
        y = torch.cat((a, self.branch(b)), 1)
        n, c, h, w = y.shape
        return y.reshape(n, 2, c//2, h, w).transpose(1, 2).contiguous().reshape(n, c, h, w)


class ShuffleNetV2Style(TokenBackbone):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 24, 3, 2), nn.AvgPool2d(2), ShuffleBlock(24),
                                 conv(24, 48, 3, 2, 24), ShuffleBlock(48),
                                 conv(48, 96, 3, 2, 48), ShuffleBlock(96))
        self.head = nn.Linear(96, 256)


class NextBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.LayerNorm(c)
        self.up, self.down = nn.Linear(c, c*4), nn.Linear(c*4, c)
    def forward(self, x):
        y = self.dw(x).permute(0, 2, 3, 1)
        return x + self.down(F.gelu(self.up(self.norm(y)))).permute(0, 3, 1, 2)


class TinyConvNeXtStyle(TokenBackbone):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 24, 4, 4), NextBlock(24),
                                 nn.Conv2d(24, 48, 2, 2), NextBlock(48),
                                 nn.Conv2d(48, 96, 2, 2), NextBlock(96))
        self.head = nn.Linear(96, 256)


@torch.inference_mode()
def latency(fn, device, warmup=5, repeats=30):
    for _ in range(warmup):
        fn()
    if device == 'cuda':
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        t = time.perf_counter_ns()
        y = fn()
        if device == 'cuda':
            torch.cuda.synchronize()
        samples.append((time.perf_counter_ns()-t)/1e6)
    assert torch.isfinite(y).all(), 'nonfinite benchmark output'
    return {'p50_ms': float(np.percentile(samples, 50)), 'p95_ms': float(np.percentile(samples, 95)),
            'repeats': repeats, 'warmup': warmup}


def timings(model, inputs, call=None):
    out = {}
    for dev, threads in [('cpu', 4), ('cpu', 1), ('cuda', 1)]:
        key = f'cpu_{threads}t' if dev == 'cpu' else 'cuda'
        if dev == 'cuda' and not torch.cuda.is_available():
            out[key] = None
            continue
        torch.set_num_threads(threads)
        m = copy.deepcopy(model).eval().to(dev)
        args = [x.to(dev) for x in inputs]
        fn = (lambda: m(*args)) if call is None else (lambda: call(m, *args))
        out[key] = latency(fn, dev)
    torch.set_num_threads(1)
    return out


@torch.inference_mode()
def complexity(model, x):
    macs = 0
    def hook(m, args, y):
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            macs += y.numel()*(m.in_channels//m.groups)*np.prod(m.kernel_size)
        else:
            macs += y.numel()*m.in_features
    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    y = model(x)
    assert y.shape == (1, 2, 128) and torch.isfinite(y).all()
    for h in hooks:
        h.remove()
    p = sum(v.numel() for v in model.parameters())
    return {'param_count': p, 'fp32_kb': p*4/1024, 'estimated_mmacs': float(macs/1e6),
            'estimated_mflops': float(2*macs/1e6)}


def dataset(seeds):
    """Entire independently seeded trials in each split, never random window splitting."""
    xs, vs, masks, ys, actions, ids = [], [], [], [], [], []
    for trial_seed in seeds:
        for trial in SyntheticTrialGenerator(seed=trial_seed).all():
            for end in range(80, 300, 20):
                imu, vis, valid = [], [], []
                for ti in [end-30, end-20, end-10, end]:
                    hist = trial.snapshots[ti-7:ti+1]
                    imu.append(np.stack([s.controller_inputs['imu'] for s in hist]).reshape(16, 6))
                    c = trial.snapshots[ti].controller_inputs
                    # Counterfactual fresh camera; no target or scenario label enters inputs.
                    vis.append([c['vision_stair_score'], 0.0])
                    valid.append([s.controller_inputs['imu_valid'] for s in hist for _ in range(2)])
                moving = float(trial.snapshots[end].evaluation_labels['stair_motion'])
                # Explicit benchmark proxy, not biomechanical / Stage3 ground truth.
                action = np.zeros((2, 4, 2, 4), np.float32)
                action[..., 0] = .1 + .8*moving
                action[..., 1] = 1 + 5*moving
                action[..., 2] = 0
                action[..., 3] = 0
                xs.append(imu); vs.append(vis); masks.append(valid); ys.append(moving)
                actions.append(action); ids.append(f'{trial_seed}:{trial.name}:{end}')
    x = torch.tensor(np.asarray(xs), dtype=torch.float32)
    x[..., 2] -= 9.81
    x /= 3.0
    return (x, torch.tensor(vs), torch.tensor(masks, dtype=torch.bool),
            torch.tensor(ys), torch.tensor(np.asarray(actions)), ids)


class FusionProbe(nn.Module):
    def __init__(self, modality):
        super().__init__()
        self.modality = modality
        self.imu = nn.Linear(6, 128)
        self.vision = nn.Linear(2, 256)
        self.fusion = CausalMultimodalFusion() if modality == 'fusion' else None
        self.classifier = nn.Linear(128, 1)
        self.head = DualCandidateRegressionHead()
    def context(self, x, v, mask, camera):
        it = self.imu(x)
        vt = self.vision(v).reshape(-1, 4, 2, 128)
        if self.modality == 'imu':
            return (it[:, -1]*mask[:, -1, :, None]).sum(1)/mask[:, -1].sum(1, keepdim=True).clamp_min(1)
        if self.modality == 'vision':
            return vt[:, -1].mean(1)*camera[:, -1, None]
        tokens = torch.cat((it, vt, torch.zeros_like(vt[:, :, :1])), 2)
        valid = torch.cat((mask, camera[:, :, None].expand(-1, -1, 2), torch.zeros_like(camera[:, :, None])), 2)
        z = self.fusion(tokens, valid)
        return (z[:, -1]*valid[:, -1, :, None]).sum(1)/valid[:, -1].sum(1, keepdim=True).clamp_min(1)
    def forward(self, x, v, mask, camera):
        z = self.context(x, v, mask, camera)
        return self.head(z)


SCALE = torch.tensor([1., 10., .25, 1.])


def errors(pred, target):
    assert torch.isfinite(pred).all()
    d = (pred-target).detach().cpu()
    return {'normalized_rmse': float(((d/SCALE)**2).mean().sqrt()),
            'mae_w': float(d[..., 0].abs().mean()), 'mae_amplitude_nm': float(d[..., 1].abs().mean()),
            'mae_phase_cycles': float(d[..., 2].abs().mean()), 'mae_raw_residual': float(d[..., 3].abs().mean())}


def to_latent(y):
    return torch.stack((torch.logit(y[..., 0].clamp(1e-4, 1-1e-4)),
                        torch.logit((y[..., 1]/10).clamp(1e-4, 1-1e-4)),
                        torch.atanh((y[..., 2]/.25).clamp(-.9999, .9999)), y[..., 3]), -1).flatten(1)


def from_latent(z):
    z = z.reshape(-1, 2, 4, 2, 4)
    return torch.stack((z[..., 0].sigmoid(), z[..., 1].sigmoid()*10,
                        z[..., 2].tanh()*.25, z[..., 3]), -1)


def part_b():
    train, test = dataset([42, 1042]), dataset([2042])
    assert not set(train[-1]) & set(test[-1])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tx, tv, tm, ty, ta = [a.to(dev) for a in train[:-1]]
    ex, ev, em, ey, ea = [a.to(dev) for a in test[:-1]]
    tc, ec = torch.ones_like(ty[:, None].expand(-1, 4), dtype=torch.bool), torch.ones_like(ey[:, None].expand(-1, 4), dtype=torch.bool)
    rows, fused = [], None
    for modality in ['imu', 'vision', 'fusion']:
        seed()
        model = FusionProbe(modality).to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        gen = torch.Generator().manual_seed(SEED)
        for step in range(60):
            idx = torch.randint(len(tx), (12,), generator=gen).to(dev)
            z = model.context(tx[idx], tv[idx], tm[idx], tc[idx])
            loss = F.binary_cross_entropy_with_logits(model.classifier(z).squeeze(-1), ty[idx])
            loss = loss + (((model.head(z)-ta[idx])/SCALE.to(dev))**2).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            z = model.context(ex, ev, em, ec)
            row = {'name': modality, 'accuracy': float(((model.classifier(z).squeeze(-1)>0)==ey.bool()).float().mean()),
                   **errors(model.head(z), ea)}
        row['latency'] = timings(model, [ex[:1], ev[:1], em[:1], ec[:1]])
        rows.append(row)
        if modality == 'fusion':
            fused = model
    # Exact 50% of test camera blocks, fixed and shared across corruptions.
    g = torch.Generator().manual_seed(SEED)
    selected = torch.zeros(ec.numel(), dtype=torch.bool)
    selected[torch.randperm(ec.numel(), generator=g)[:ec.numel()//2]] = True
    selected = selected.reshape(ec.shape).to(dev)
    for name in ['camera_dropout_50pct', 'stale_500ms_50pct_masked', 'stale_500ms_50pct_unmasked']:
        v, c = ev.clone(), ec.clone()
        if name == 'camera_dropout_50pct':
            v[selected] = 0; c[selected] = False
        else:
            # Original score switches at 0.3s: reconstruct only past controller score.
            for i, uid in enumerate(test[-1]):
                end = int(uid.rsplit(':', 1)[1])
                for block, ti in enumerate([end-30, end-20, end-10, end]):
                    if selected[i, block]:
                        v[i, block, 0] = .95 if ti-50 >= 30 else .1
                        v[i, block, 1] = .5
            if name.endswith('_masked'):
                c[selected] = False
        with torch.no_grad():
            z = fused.context(ex, v, em, c)
            rows.append({'name': name, 'accuracy': float(((fused.classifier(z).squeeze(-1)>0)==ey.bool()).float().mean()),
                         **errors(fused.head(z), ea), 'latency': timings(fused, [ex[:1], v[:1], em[:1], c[:1]])})
    with torch.no_grad():
        train_z = fused.context(tx, tv, tm, tc).detach()
        test_z = fused.context(ex, ev, em, ec).detach()
    # Identical frozen clean-fusion context for both separately trained heads.
    heads = []
    for kind in ['regression', 'flow']:
        seed()
        head = (DualCandidateRegressionHead() if kind == 'regression' else ConditionalFlowMatchingHead()).to(dev)
        opt = torch.optim.Adam(head.parameters(), lr=.002)
        targets = to_latent(ta)
        for step in range(160):
            idx = torch.randint(len(tx), (48,), device=dev)
            if kind == 'regression':
                loss = (((head(train_z[idx])-ta[idx])/SCALE.to(dev))**2).mean()
            else:
                x0 = torch.randn_like(targets[idx]); s = torch.rand(len(idx), device=dev)
                xt, velocity = head.path(x0, targets[idx], s)
                loss = F.mse_loss(head(xt, s, train_z[idx]), velocity)
            assert torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        # One shared Gaussian initial draw for all Euler counts; no best-of-N selection.
        noise = torch.randn(len(test_z), 64, generator=torch.Generator().manual_seed(SEED)).to(dev)
        for steps in ([0] if kind == 'regression' else [2, 4, 8]):
            with torch.no_grad():
                pred = head(test_z) if kind == 'regression' else from_latent(head.sample(test_z, x0=noise, steps=steps))
            call = None if kind == 'regression' else lambda m, z, n, s=steps: from_latent(m.sample(z, x0=n, steps=s))
            inputs = [test_z[:1]] if kind == 'regression' else [test_z[:1], noise[:1]]
            heads.append({'name': kind, 'euler_steps': steps, 'param_count': sum(p.numel() for p in head.parameters()),
                          **errors(pred, ea), 'latency': timings(head, inputs, call)})
    return {'train_samples': len(tx), 'test_samples': len(ex), 'train_trial_seeds': [42, 1042],
            'test_trial_seeds': [2042], 'training_device': dev, 'probe_updates': 60, 'head_updates': 160,
            'protocol': {'probe_batch': 12, 'head_batch': 48, 'lr': .002,
                         'window_end_indices': list(range(80, 300, 20)),
                         'target': '(w,a,d,r)=(0.1+0.8*stair_motion,1+5*stair_motion,0,0)',
                         'error_scales': [1, 10, .25, 1],
                         'head_context': 'shared frozen clean-trained fusion',
                         'stale_age_seconds': .5, 'vision_source': 'controller score and age, no RGB'},
            'corrupted_blocks': int(selected.sum()), 'total_test_blocks': ec.numel(),
            'positive_test_fraction': float(ey.mean()), 'modalities': rows, 'heads': heads}


def report(r):
    def lat(row, key):
        d = row['latency'][key]
        return 'N/A' if d is None else f"{d['p50_ms']:.3f}/{d['p95_ms']:.3f}"
    lines = ['# Vision & Fusion 离线基准 / Offline benchmark', '',
             f"Seed=42; PyTorch {r['environment']['torch']}; CPU: {r['environment']['cpu']}; CUDA: {r['environment']['cuda_device']}. Runtime={r['runtime_s']:.2f}s (<90s).", '',
             '## A — 视觉骨干 / Vision backbones', '',
             'FP32、batch=1，均输出 [1,2,128]。Style 模型是本地小型结构，不是官方模型或预训练权重。KB=1024 bytes，仅参数；MACs 统计 Conv/Linear，FLOPs=2×MACs，不含激活、归一化、池化、内存移动。', '',
             '| Model | Size | Params | FP32 KiB | MMACs / MFLOPs | CPU 4t P50/P95 ms | CPU 1t P50/P95 ms | CUDA P50/P95 ms |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in r['vision']:
        lines.append(f"| {a['name']} | {a['size']} | {a['param_count']} | {a['fp32_kb']:.1f} | {a['estimated_mmacs']:.2f}/{a['estimated_mflops']:.2f} | {lat(a,'cpu_4t')} | {lat(a,'cpu_1t')} | {lat(a,'cuda')} |")
    b = r['rpi_baseline']
    lines += ['', f"真实 RPi 4B YOLO11n (320px, 4 threads, 60 frames): {b['sustained_fps']:.2f} fps，inference P95={b['inference_p95_ms']:.2f} ms，超出 100 ms 预算 {b['over_budget_ms']:.2f} ms；持续帧周期 {1000/b['sustained_fps']:.2f} ms。未达到 10 Hz。",
              '', '本机 CPU/CUDA 是模型前向微基准，不含摄像头、预处理、传输、检测后处理。不能据此宣称 RPi 加速比或端到端达标；骨干输出 token，YOLO 输出检测框，任务不同。', '',
              '## B — 模态消融 / Modality ablation', '',
              f"训练 {r['fusion']['train_samples']} / 测试 {r['fusion']['test_samples']} windows；完整 trial 按独立 seed 分割：train=[42,1042], test=[2042]。所有 12 个场景均出现，测试是新噪声 realization，不是新场景泛化。测试正类比例={r['fusion']['positive_test_fraction']:.3f}。",
              '', '输入只来自 controller_inputs；IMU 为四个历史块，每块过去 8 帧×双腿，共 16 tokens。视觉为 score+age，经可训练线性层得到 2 tokens；不使用 RGB，handheld token 始终无效。IMU 保留原始缺失标记；clean camera 是新鲜有效的反事实对照。单模态使用最后块 masked mean；融合使用原版两层 CausalMultimodalFusion。故对比也包含架构容量差异。', '',
              '60 Adam updates/model, batch=12, lr=.002；监督为 stair_motion 分类和明确构造的动作代理：(w,a,d,r)=(0.1+0.8m,1+5m,0,0)，广播到两候选×4 knots×2 joints。不是生物力学标签，也不是完整 Stage3 两阶段训练。Normalized RMSE 按 [1,10,.25,1] 缩放；r 为原始无量纲输出。', '',
              '| Model / condition | Accuracy | Norm RMSE | Amplitude MAE N·m | CPU 4t P50/P95 | CPU 1t P50/P95 | CUDA P50/P95 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for a in r['fusion']['modalities']:
        lines.append(f"| {a['name']} | {a['accuracy']:.3f} | {a['normalized_rmse']:.4f} | {a['mae_amplitude_nm']:.4f} | {lat(a,'cpu_4t')} | {lat(a,'cpu_1t')} | {lat(a,'cuda')} |")
    lines += ['', '退化仅作用于测试集，同一个 clean-trained fusion 不重训；seed=42 精确抽取 50% camera blocks。Dropout 标记无效；stale 使用过去 500 ms 的 score 与 age=.5，分别测试时间戳拒绝 (masked) 和未拒绝 (unmasked)。融合延迟包含输入投影、融合和回归头，不含分类头/数据组装。', '',
              '## Heads — 回归 vs 流匹配', '',
              '同一冻结 clean-fusion context，独立训练两个原版 head，各 160 Adam updates, batch=48, lr=.002。Flow 使用默认 64-D，对 w/a/d 做逆 sigmoid/tanh 潜空间映射，r 保持原值；随机高斯起点与随机路径时间训练。2/4/8 steps 共用同一已训练模型和同一测试高斯起点，每样本仅一次采样。延迟仅 head（含物理量映射），不含 fusion；不是 Stage3 的 per-lead 24-D flow + 独立 residual 配置。', '',
              '| Head | Steps | Params | Norm RMSE | Amplitude MAE N·m | CPU 4t P50/P95 | CPU 1t P50/P95 | CUDA P50/P95 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in r['fusion']['heads']:
        lines.append(f"| {a['name']} | {a['euler_steps']} | {a['param_count']} | {a['normalized_rmse']:.4f} | {a['mae_amplitude_nm']:.4f} | {lat(a,'cpu_4t')} | {lat(a,'cpu_1t')} | {lat(a,'cuda')} |")
    best = min(r['fusion']['heads'], key=lambda x:x['normalized_rmse'])
    lines += ['', '## Takeaways / 结论', '',
              f"- 本次动作代理任务最低误差：{best['name']} ({best['euler_steps']} steps), normalized RMSE={best['normalized_rmse']:.4f}。短程单种子训练不能作为收敛后的模型排名。",
              '- 合成视觉分数在多数场景相同，无法可靠区分楼梯和转弯/路过；stale score 往往不变，因此退化影响有限不代表真实相机鲁棒。',
              '- 回归任务报告 RMSE/各通道 MAE；分类 accuracy 仅用于模态探针，不能直接解释为控制安全性。',
              '- 100 ms 是完整慢环预算。本机视觉/融合的剩余预算见 JSON；仍需在目标 RPi 上测整条流水线，不能相加 P95 推断端到端 P95。',
              '- 每项预热 5 次、测量 30 次；CPU perf_counter，CUDA 若可用则同步计时（包含 dispatch，不含传输）。P95 样本量小、线程和系统调度会引入抖动；seed 保证数据/初始化/训练顺序，不能保证计时完全相同。',
              '- CUDA unavailable 时结果为 JSON null / N/A；本次没有 CUDA 实测。' if not r['environment']['cuda_available'] else '- CUDA 结果为当前 GPU 实测，非 RPi。', '',
              '## Reproduce / 复现', '', '```bash',
              'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/vision_fusion/bench_vision_fusion.py', '```', '',
              '脚本使用 allow_nan=False 保存 JSON，并检查所有预测/训练损失及数值结果有限，运行超过 90s 会失败。输出仅写入本目录。']
    return '\n'.join(lines)+'\n'


def main():
    start = time.perf_counter()
    seed(); torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    baseline = json.loads((ROOT/'test/yolo/output/rpi_yolo_metrics.json').read_text())
    cpu = next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')), platform.processor())
    r = {'seed': SEED, 'environment': {'torch': torch.__version__, 'python': platform.python_version(),
         'cpu': cpu, 'cuda_available': torch.cuda.is_available(), 'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'},
         'rpi_baseline': {'source': 'test/yolo/output/rpi_yolo_metrics.json', 'sustained_fps': baseline['sustained_fps'],
         'inference_p95_ms': baseline['timings_ms']['inference']['p95'], 'over_budget_ms': baseline['timings_ms']['inference']['p95']-100}, 'vision': []}
    for cls in [LightweightVisionEncoder, MobileNetV3SmallStyle, ShuffleNetV2Style, TinyConvNeXtStyle]:
        seed(); model = cls().eval()
        for size in [160, 224]:
            x = torch.rand(1, 3, size, size)
            r['vision'].append({'name': cls.__name__, 'size': size, **complexity(model, x), 'latency': timings(model, [x])})
        print(f'A: {cls.__name__} complete', flush=True)
    r['fusion'] = part_b()
    for a in r['vision'] + r['fusion']['modalities']:
        a['slow_loop_budget'] = {k: None if v is None else {'p95_within_100ms': v['p95_ms']<=100,
            'remaining_ms': 100-v['p95_ms']} for k, v in a['latency'].items()}
    r['runtime_s'] = time.perf_counter()-start
    r['validation'] = {'finite_outputs_and_losses': True, 'disjoint_trial_splits': True, 'within_90s': r['runtime_s']<=90}
    payload = json.dumps(r, indent=2, allow_nan=False)
    assert r['runtime_s'] <= 90, f"runtime {r['runtime_s']:.2f}s exceeds 90s"
    (OUT/'results.json').write_text(payload+'\n')
    (OUT/'REPORT.md').write_text(report(r))
    print(f"PASS: finite results, runtime={r['runtime_s']:.2f}s; wrote {OUT}")


if __name__ == '__main__':
    main()
