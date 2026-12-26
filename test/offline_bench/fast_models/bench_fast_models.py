#!/usr/bin/env python3
"""Offline, past-only endpoint benchmark; no downloads, devices or source edits.
Run from repository root:
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il \
/home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/fast_models/bench_fast_models.py

TinyIMUStudent is the real repository feature encoder, with endpoint heads added.
Its bidirectional attention is confined to an already observed history window.
It must NOT be used to emit retrospective predictions at earlier patch timestamps.
CNNGRU / MiniTransformer are paradigm-inspired baselines, not paper reproductions.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

START = time.perf_counter()
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from exo_il.data.synthetic import SyntheticTrialGenerator
from exo_il.data.splits import SubjectSceneSplitter, TrialKey
from exo_il.training.dataset import (_extract_controller_series, _extract_evaluation_series,
                                    snapshot_fingerprint, trial_identity)
from exo_il.training.losses import fast_loss
from exo_il.models.fast_tcn import FastGaitTCN
from exo_il.models.tiny_student import TinyIMUStudent

SEED, WINDOW, STRIDE, EPOCHS, BATCH = 42, 128, 8, 3, 16
NAMES = ['flat', 'stair', 'stop', 'turn', 'pass']
OUT = Path(__file__).resolve().parent


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def features(imu, valid, age):
    b, _, t, _ = imu.shape
    clean = torch.where(valid[..., None], imu, 0.)
    return torch.cat((clean, valid[..., None].to(imu.dtype), age[..., None]), -1).reshape(b*2, t, 8)


class Heads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.phase = nn.Linear(width, 2)
        self.toe = nn.Linear(width, 1)
        self.motion = nn.Linear(width*2, 5)

    def forward(self, h):
        raw = self.phase(h)
        norm = raw.norm(dim=-1, keepdim=True)
        fallback = torch.zeros_like(raw)
        fallback[..., 0] = 1
        return {'phase_unit': torch.where(norm > 1e-8, raw/norm.clamp_min(1e-8), fallback),
                'toe_off_probability': self.toe(h).sigmoid().squeeze(-1),
                'motion_logits': self.motion(h.flatten(1))}


class CausalGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(8, 32, num_layers=2, batch_first=True)
        self.heads = Heads(32)

    def forward(self, imu, valid, age):
        h, _ = self.gru(features(imu, valid, age))
        return self.heads(h[:, -1].reshape(imu.shape[0], 2, 32))


class CausalCNNGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(8, 32, 5)
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.heads = Heads(32)

    def forward(self, imu, valid, age):
        x = features(imu, valid, age).transpose(1, 2)
        x = F.gelu(self.conv(F.pad(x, (4, 0)))).transpose(1, 2)
        h, _ = self.gru(x)
        return self.heads(h[:, -1].reshape(imu.shape[0], 2, 32))


class CausalMiniTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, 32)
        self.position = nn.Parameter(torch.zeros(1, WINDOW, 32))
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.register_buffer('causal', torch.ones(WINDOW, WINDOW, dtype=torch.bool).triu(1))
        self.heads = Heads(32)

    def forward(self, imu, valid, age):
        x = features(imu, valid, age)
        t = x.shape[1]
        x = self.project(x) + self.position[:, :t]
        # Missing samples are zeroed and explicitly encoded by valid+age.
        # No key-padding mask: avoids NaN softmax in all-missing prefixes.
        h = self.encoder(x, mask=self.causal[:t, :t])
        return self.heads(h[:, -1].reshape(imu.shape[0], 2, 32))


class TinyEndpointAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TinyIMUStudent()
        self.mask_age = nn.Linear(2, 128, bias=False)
        self.heads = Heads(128)

    def forward(self, imu, valid, age):
        h = self.encoder(imu, valid)['projected'][:, :, -1]
        # Preserve original encoder; explicitly include current validity and age.
        aux = torch.stack((valid[:, :, -1].to(imu.dtype), age[:, :, -1]), -1)
        return self.heads(h + self.mask_age(aux))


def window_at(imu, valid, age, end):
    """Only samples <= end may enter any model, including Tiny's patch encoder."""
    start = max(0, end-WINDOW+1)
    pad = WINDOW-(end-start+1)
    return (F.pad(imu[:, start:end+1], (0, 0, pad, 0)),
            F.pad(valid[:, start:end+1], (pad, 0)),
            F.pad(age[:, start:end+1], (pad, 0)))


def make_data():
    trials = SyntheticTrialGenerator(seed=SEED).all()
    # Synthetic data has no actual subject IDs. The subject keys here only
    # represent independent episodes; do not claim cross-human validation.
    keys = [TrialKey(trial_identity(t), t.name, trial_identity(t)) for t in trials]
    splits = SubjectSceneSplitter().split(keys, seed=SEED)
    SubjectSceneSplitter.validate(splits)
    lookup = {trial_identity(t): t for t in trials}
    tensors, manifest, fingerprints = {}, {}, {}
    for split, keys in splits.items():
        rows, ids, snap_hashes = [], [], set()
        for key in keys:
            trial = lookup[key.trial]
            snap_hashes.update(snapshot_fingerprint(s) for s in trial.snapshots)
            ctrl = _extract_controller_series(trial, image_size=1)
            target = _extract_evaluation_series(trial)
            imu = torch.from_numpy(ctrl['imu'])
            valid = torch.from_numpy(ctrl['imu_valid'])
            age = torch.from_numpy(ctrl['imu_age'])
            for end in range(0, imu.shape[1], STRIDE):
                x, v, a = window_at(imu, valid, age, end)
                label_valid = valid[:, end] & torch.from_numpy(target['phase_valid'][:, end])
                rows.append((x, v, a, torch.from_numpy(target['phase_unit'][:, end]),
                             torch.from_numpy(target['toe_off'][:, end]),
                             torch.tensor(target['motion_class'][end]), label_valid,
                             valid[:, end].any()))
                ids.append(f'{key.trial}@{int(ctrl["t_ns"][end])}')
        tensors[split] = tuple(torch.stack(list(col)) for col in zip(*rows))
        d = tensors[split]
        digest = hashlib.sha256()
        for col in d:
            digest.update(col.numpy().tobytes())
        manifest[split] = {'scenarios': [k.scene for k in keys], 'episodes': [k.trial for k in keys],
                           'windows': len(rows), 'sample_ids': ids,
                           'tensor_sha256': digest.hexdigest(),
                           'motion_support': torch.bincount(d[5][d[7]], minlength=5).tolist(),
                           'valid_leg_labels': int(d[6].sum()),
                           'toe_positive_labels': int(d[4][d[6]].sum())}
        fingerprints[split] = snap_hashes
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert not fingerprints[a] & fingerprints[b], 'overlapping snapshots'
        assert not set(manifest[a]['sample_ids']) & set(manifest[b]['sample_ids'])
    return tensors, manifest


def batches(data, order=None):
    if order is None:
        order = torch.arange(len(data[0]), device=data[0].device)
    for ix in order.split(BATCH):
        yield tuple(x[ix] for x in data)


def loss(model, b):
    out = model(*b[:3])
    target = dict(zip(('phase_unit', 'toe_off_probability', 'motion_class'), b[3:6]))
    return fast_loss(out, target, valid=b[6], motion_valid=b[7])


@torch.inference_mode()
def evaluate(model, data):
    outs = [model(*b[:3]) for b in batches(data)]
    out = {k: torch.cat([x[k] for x in outs]).cpu() for k in outs[0]}
    d = tuple(x.cpu() for x in data)
    mask, mv = d[6], d[7]
    p, target = out['phase_unit'][mask], d[3][mask]
    angle = torch.atan2(p[:, 1]*target[:, 0]-p[:, 0]*target[:, 1], (p*target).sum(-1))
    pred, truth = out['toe_off_probability'][mask] >= .5, d[4][mask] >= .5
    tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
    motion, labels = out['motion_logits'][mv].argmax(-1), d[5][mv]
    cm = torch.bincount(labels*5+motion, minlength=25).reshape(5, 5)
    f1 = 2*cm.diag().float()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    support = cm.sum(1)
    return {'phase_angular_rmse_deg': float(angle.square().mean().sqrt()*180/math.pi),
            'toe_off_f1': 2*tp/max(2*tp+fp+fn, 1),
            'toe_off_accuracy': float((pred == truth).float().mean()),
            'toe_off_confusion': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': int((~pred & ~truth).sum())},
            'motion_accuracy': float((motion == labels).float().mean()),
            'motion_macro_f1_5class': float(f1.mean()),
            'motion_macro_f1_present_classes': float(f1[support > 0].mean()),
            'motion_per_class_f1': f1.tolist(), 'motion_support': support.tolist(),
            'motion_confusion_matrix': cm.tolist()}


@torch.inference_mode()
def audit(model):
    """Metamorphic online causality/masking/finite-output checks, on CPU."""
    g = torch.Generator().manual_seed(SEED+999)
    imu = torch.randn(2, 160, 6, generator=g)
    valid = torch.ones(2, 160, dtype=torch.bool)
    age = torch.zeros(2, 160)
    def at(x, v, a, end):
        return model(*(z[None] for z in window_at(x, v, a, end)))
    errors = []
    for end in (0, 47, 127):
        expected = at(imu, valid, age, end)
        changed = imu.clone(); changed[:, end+1:] = 1234
        changed_v = valid.clone(); changed_v[:, end+1:] = False
        changed_a = age.clone(); changed_a[:, end+1:] = 999
        actual = at(changed, changed_v, changed_a, end)
        errors.extend(float((expected[k]-actual[k]).abs().max()) for k in expected)
    valid[:, 80:100] = False
    hidden = imu.clone(); hidden[:, 80:100] = float('nan')
    a, b = at(imu, valid, age, 127), at(hidden, valid, age, 127)
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), 'invalid IMU leaked'
    missing = at(hidden, torch.zeros_like(valid), age, 127)
    assert all(torch.isfinite(v).all() for v in missing.values())
    assert max(errors) == 0
    return {'future_perturbation_max_abs': max(errors), 'invalid_imu_invariance': True,
            'all_missing_finite': True, 'scope': 'rolling-window endpoint only; not retrospective token outputs'}


@torch.inference_mode()
def latency(model, inputs):
    results = {}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for _ in range(20):
            model(*inputs)
        durations = []
        for _ in range(100):
            t = time.perf_counter_ns()
            model(*inputs)
            durations.append((time.perf_counter_ns()-t)/1e6)
        p50, p95, p99 = np.percentile(durations, [50, 95, 99]).tolist()
        results[str(threads)] = {'p50_ms': p50, 'p95_ms': p95, 'p99_ms': p99,
                                 'p99_within_10ms': p99 <= 10.,
                                 'over_10ms_count': sum(t > 10 for t in durations),
                                 'raw_ms': durations}
    torch.set_num_threads(1)
    return results


def report(result):
    lines = ['# Fast-loop benchmark / 快环模型离线对比', '',
             f"Seed 42 · device `{result['environment']['device']}` · runtime {result['runtime_seconds']:.2f} s · 3 epochs/model.", '',
             '## Protocol / 公平性与边界', '',
             '- All five models receive the exact same cached repository synthetic data and target tensors. '
             'All 12 original scenarios, seed=42, 100 Hz, no augmented or invented episodes.',
             '- Split entire scenarios/episodes before windowing using SubjectSceneSplitter (ratios 0.6/0.2/0.2); '
             'assert disjoint scenario, episode, sample ID and snapshot hashes. No human subject IDs exist: this is not cross-subject validation.',
             '- Shared 128-sample (1.28 s) trailing window, stride=8; early history is left-padded with zero/invalid samples. '
             'Controller inputs only: bilateral IMU, validity and age; targets use the repository evaluation extractor. No vision or labels enter the models.',
             '- No fitted normalization, augmentation, distillation or pretrained weights. AdamW lr=0.001, weight_decay=0.0001, '
             'batch=16, gradient clipping=1, 3 epochs, identical seeded minibatch orders. '
             'Loss is repository fast_loss (cosine phase + toe BCE + motion CE), with repository validity masks. '
             'Choose minimum validation loss checkpoint; test is evaluated once afterward.',
             '- **TinyIMUStudent is actually a 3-layer, width-192 patch Transformer**, not an ultra-compact fast prediction head. '
             'The unchanged encoder is wrapped with phase/toe/motion heads and a current-validity/age projection. '
             'Bidirectional attention sees only the already-observed window: strictly causal for the current endpoint, '
             'NOT causal for retrospective intermediate patch predictions. All latency and metrics use endpoint inference.',
             '- CausalGRU: shared-leg 2×32 GRU. CNNGRU: left-padded kernel-5 CNN(32) + GRU(32). '
             'MiniTransformer: 2 layers, width 32, 4 heads, FFN 64, triangular attention mask. '
             'The latter two are JBHI/QDTPformer-paradigm-inspired generic baselines, not verified paper implementations.', '',
             '## Split / 数据划分', '',
             '| Split | Episodes / scenarios | Windows | Valid motion support [flat, stair, stop, turn, pass] |',
             '|---|---|---:|---|']
    for split, m in result['dataset'].items():
        lines.append(f"| {split} | {', '.join(m['scenarios'])} | {m['windows']} | {m['motion_support']} |")
    lines += ['', '## Held-out accuracy / 测试集精度', '',
              '| Model | Phase RMSE ° ↓ | Toe F1 ↑ | Toe acc ↑ | Motion acc ↑ | Macro F1 (5) ↑ | Params | FP32 KiB |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in result['models'].items():
        m = r['test']
        lines.append(f"| {name} | {m['phase_angular_rmse_deg']:.2f} | {m['toe_off_f1']:.3f} | {m['toe_off_accuracy']:.3f} | {m['motion_accuracy']:.3f} | {m['motion_macro_f1_5class']:.3f} | {r['param_count']:,} | {r['fp32_kb']:.1f} |")
    lines += ['', 'Phase error is the wrapped signed angle in [-π, π]. Toe threshold=0.5; F1 is binary positive-class F1. '
              'Motion macro-F1 always averages all five classes, zero_division=0. Missing test classes therefore contribute zero. '
              'JSON also records present-class macro-F1, class support and confusion matrices. FP32 KiB=parameters×4/1024, excluding buffers/activations.', '',
              '## CPU latency / 100 Hz 时延预算', '',
              '| Model | Threads | P50 ms | P95 ms | P99 ms | P99 ≤10 ms | >10 ms /100 |',
              '|---|---:|---:|---:|---:|---|---:|']
    for name, r in result['models'].items():
        for th, m in r['cpu_latency'].items():
            lines.append(f"| {name} | {th} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['p99_ms']:.3f} | {'PASS' if m['p99_within_10ms'] else 'FAIL'} | {m['over_10ms_count']} |")
    lines += ['', 'Warmup=20, timed iterations=100 per model/thread count; eval + inference_mode, FP32, batch=1. '
              'One current-step prediction recomputes the full 128-sample history (no hidden-state/KV cache). '
              'Timing includes Python/model call, excludes input construction, sensor I/O, scheduling, controller and actuator work. '
              'No hardware is controlled. P99 from only 100 observations is noisy; this is not a real-time guarantee.', '',
              '## Presentation takeaways / 汇报要点', '',
              '- **仅为短训练合成数据基准，不能推断临床精度或真实步态泛化。** 生成器本身不是生物力学仿真器，静止片段也具有持续变化的相位标签。',
              '- 严格按场景隔离意味着类别覆盖不全：训练集没有 pass，测试集没有 turn/pass。不可将五类 macro-F1 当作完整五类泛化结论；应结合类别支持数解读。',
              '- Toe-off 正例稀疏，准确率可能被负类主导，应优先同时查看 F1 与混淆矩阵。所有模型训练预算相同，但未保证收敛或参数量相同。',
              '- Tiny 的真实参数量与运行成本以表格为准；不能根据类名认定其比 TCN 更轻。严格因果指当前时刻仅依赖过去及当前输入。',
              '- 100 Hz 要求整个控制周期 ≤10 ms；这里的 PASS 仅表示本次 CPU 模型调用 P99 达标，仍需为其他控制环节预留时间。']
    best = min(result['models'], key=lambda n: result['models'][n]['test']['phase_angular_rmse_deg'])
    fastest = min(result['models'], key=lambda n: result['models'][n]['cpu_latency']['1']['p50_ms'])
    lines += [f'- 本次测试相位 RMSE 最低：**{best}**；单线程 P50 最低：**{fastest}**。这是本次短训练结果，不是模型优劣定论。', '',
              '## Reproduce / 复现', '', '```bash',
              'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/fast_models/bench_fast_models.py',
              '```', '', f"Environment: `{result['environment']}`", '',
              'Seeds, deterministic algorithms, dataset hashes, source hashes, exact sample IDs, validation losses, audit results and raw latency samples are saved in results.json. '
              'Timing can vary with CPU contention; numerical reproducibility is scoped to the same software/device.']
    return '\n'.join(lines)+'\n'


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    seed_all()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fallback = None
    if device.type == 'cuda':
        try:
            torch.ones(1, device=device).add_(1)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            fallback = str(exc)
            device = torch.device('cpu')
    data, manifest = make_data()
    on_device = {s: tuple(t.to(device) for t in d) for s, d in data.items()}
    try:
        cpu_model = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError, StopIteration):
        cpu_model = platform.processor()
    result = {'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                               'numpy': np.__version__, 'device': str(device), 'cpu': cpu_model,
                               'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
                               'cuda_fallback_reason': fallback},
              'config': {'seed': SEED, 'window': WINDOW, 'stride': STRIDE, 'epochs': EPOCHS,
                         'batch_size': BATCH, 'optimizer': 'AdamW', 'lr': .001, 'weight_decay': .0001,
                         'loss': 'exo_il.training.losses.fast_loss', 'grad_clip': 1.,
                         'warmup': 20, 'latency_iters': 100, 'cpu_threads': [1, 4],
                         'budget_ms': 10., 'class_names': NAMES, 'fp32_kb_unit': 'KiB (1024 bytes)',
                         'checkpoint_selection': 'minimum validation loss', 'training_threads': 1},
              'dataset': manifest, 'models': {}}
    factories = [('FastGaitTCN', FastGaitTCN), ('TinyIMUStudent', TinyEndpointAdapter),
                 ('CausalGRU', CausalGRU), ('CausalCNNGRU', CausalCNNGRU),
                 ('CausalMiniTransformer', CausalMiniTransformer)]
    for name, factory in factories:
        seed_all()
        model = factory().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        generator = torch.Generator().manual_seed(SEED)
        history, best_loss, state, best_epoch = [], math.inf, None, 0
        t0 = time.perf_counter()
        for epoch in range(EPOCHS):
            model.train()
            total = 0.
            order = torch.randperm(len(data['train'][0]), generator=generator).to(device)
            for b in batches(on_device['train'], order):
                optimizer.zero_grad(set_to_none=True)
                value = loss(model, b)
                assert torch.isfinite(value)
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total += float(value.detach())*len(b[0])
            model.eval()
            with torch.inference_mode():
                val = sum(float(loss(model, b))*len(b[0]) for b in batches(on_device['validation'])) / len(data['validation'][0])
            history.append({'epoch': epoch+1, 'train_loss': total/len(data['train'][0]), 'validation_loss': val})
            if val < best_loss:
                best_loss, best_epoch = val, epoch+1
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        model.eval()
        metrics = evaluate(model, on_device['test'])
        elapsed = time.perf_counter()-t0
        model.cpu()
        audit_result = audit(model)
        params = sum(p.numel() for p in model.parameters())
        times = latency(model, tuple(x[:1] for x in data['test'][:3]))
        result['models'][name] = {'param_count': params, 'fp32_kb': params*4/1024,
                                  'selected_epoch': best_epoch, 'history': history,
                                  'train_val_test_seconds': elapsed, 'test': metrics,
                                  'causality_audit': audit_result, 'cpu_latency': times}
        print(f'{name}: phase={metrics["phase_angular_rmse_deg"]:.2f} deg; train/eval={elapsed:.2f}s', flush=True)
        del model, optimizer, state
    sources = ['models/fast_tcn.py', 'models/tiny_student.py', 'data/synthetic.py', 'data/splits.py',
               'training/dataset.py', 'training/train_fast.py', 'training/losses.py']
    import exo_il
    root = Path(exo_il.__file__).parent
    result['source_sha256'] = {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}
    result['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['runtime_seconds'] = time.perf_counter()-START
    result['within_90_seconds'] = result['runtime_seconds'] <= 90
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    OUT.joinpath('results.json').write_text(encoded+'\n', encoding='utf-8')
    OUT.joinpath('REPORT.md').write_text(report(result), encoding='utf-8')
    assert len(json.loads(encoded)['models']) == 5
    assert result['within_90_seconds'], f'Runtime budget exceeded: {result["runtime_seconds"]:.2f}s'
    print(f'PASS: five models, finite JSON, causal audits; runtime={result["runtime_seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    main()
