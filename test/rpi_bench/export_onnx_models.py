#!/usr/bin/env python3
"""Deterministic, fixed-shape CPU exports. Random weights: latency, not accuracy.

Run with /home/lyc/miniconda3/envs/exo-control/bin/python. No downloads.
FP32 parity is <1e-4; QUInt8 error is measured separately (lossy quantization).
"""
import sys
sys.dont_write_bytecode = True
import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src/exo_il'))
from exo_il.models.fast_tcn import FastGaitTCN
from exo_il.models.tiny_student import TinyIMUStudent
from exo_il.models.vision import LightweightVisionEncoder
from exo_il.models.fusion import CausalMultimodalFusion
from exo_il.models.heads import DualCandidateRegressionHead
from exo_il.models.flow import ConditionalFlowMatchingHead


class EndpointHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.phase, self.toe, self.motion = nn.Linear(32, 2), nn.Linear(32, 1), nn.Linear(64, 5)

    def forward(self, h):
        p = self.phase(h)
        norm = p.norm(dim=-1, keepdim=True)
        fallback = torch.cat((torch.ones_like(p[..., :1]), torch.zeros_like(p[..., :1])), -1)
        return (torch.where(norm > 1e-8, p / norm.clamp_min(1e-8), fallback),
                self.toe(h).sigmoid().squeeze(-1), self.motion(h.flatten(1)))


class CausalBaseline(nn.Module):
    """CNNGRU: 8,072 params; Transformer: 21,896 params; shared bilateral weights."""
    def __init__(self, transformer=False):
        super().__init__()
        self.transformer = transformer
        self.heads = EndpointHeads()
        if transformer:
            self.project = nn.Linear(8, 32)
            self.position = nn.Parameter(torch.zeros(1, 128, 32))
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                32, 4, 64, dropout=0, batch_first=True), 2, enable_nested_tensor=False)
            self.register_buffer('causal', torch.ones(128, 128, dtype=torch.bool).triu(1))
        else:
            self.conv = nn.Conv1d(8, 32, 5)
            self.gru = nn.GRU(32, 32, batch_first=True)

    def forward(self, imu, valid, age):
        x = torch.cat((torch.where(valid[..., None], imu, 0.), valid[..., None].float(),
                       age[..., None]), -1).reshape(2, 128, 8)
        if self.transformer:
            h = self.encoder(self.project(x) + self.position, mask=self.causal)
        else:
            x = F.gelu(self.conv(F.pad(x.transpose(1, 2), (4, 0)))).transpose(1, 2)
            h, _ = self.gru(x)
        return self.heads(h[:, -1].reshape(1, 2, 32))


def conv(a, b, k=3, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(a, b, k, stride, k//2, groups=groups), nn.ReLU())


class ShuffleBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c//2
        self.branch = nn.Sequential(conv(h, h, 1), conv(h, h, 3, groups=h), conv(h, h, 1))

    def forward(self, x):
        a, b = x.chunk(2, 1)
        y = torch.cat((a, self.branch(b)), 1)
        n, c, h, w = y.shape
        return y.reshape(n, 2, c//2, h, w).transpose(1, 2).reshape(n, c, h, w)


class ShuffleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 24, stride=2), nn.AvgPool2d(2), ShuffleBlock(24),
                                 conv(24, 48, stride=2, groups=24), ShuffleBlock(48),
                                 conv(48, 96, stride=2, groups=48), ShuffleBlock(96),
                                 nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(96, 256)

    def forward(self, image):
        return self.head(self.net(image).flatten(1)).reshape(1, 2, 128)


class FlowSteps(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.head = ConditionalFlowMatchingHead(steps=steps)
        self.steps = steps

    def forward(self, context, z0):
        return self.head.sample(context, x0=z0, steps=self.steps)


class IMUDINO85M(nn.Module):
    """Specified architecture workload, not a pretrained external implementation.
    12 pre-norm GELU blocks, d=768, 24 heads, FFN=3072, four register
    tokens, eight 16x6 patches per leg; shared weights and final LayerNorm.
    """
    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(96, 768)
        self.registers = nn.Parameter(torch.randn(1, 4, 768) * .02)
        self.position = nn.Parameter(torch.randn(1, 12, 768) * .02)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            768, 24, 3072, dropout=0, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(12)])
        self.norm = nn.LayerNorm(768)

    def forward(self, imu):
        x = self.patch(imu.reshape(2, 8, 96))
        x = torch.cat((self.registers.expand(2, -1, -1), x), 1) + self.position
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)[:, 4:].reshape(1, 2, 8, 768)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def flatten(output):
    return list(output.values()) if isinstance(output, dict) else list(output) if isinstance(output, tuple) else [output]


def variants(args):
    yield args
    if any(x.dtype == torch.bool for x in args):
        for value in (False, True):
            yield tuple(torch.full_like(x, value) if x.dtype == torch.bool else x for x in args)


def verify(path, model, args, names):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
    worst = 0.
    for case in variants(args):
        with torch.no_grad():
            expected = [x.numpy() for x in flatten(model(*case))]
        actual = session.run(None, dict(zip(names, [x.numpy() for x in case])))
        if len(actual) != len(expected):
            raise RuntimeError('Output count mismatch')
        for a, b in zip(actual, expected):
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise RuntimeError(f'Invalid output: {path}')
            worst = max(worst, float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))))
    return worst


def export_one(out, name, category, model, args, names, quantize=False):
    model.eval()
    path = out / (name + '.onnx')
    with torch.no_grad():
        outputs = flatten(model(*args))
    torch.onnx.export(model, args, str(path), opset_version=17, dynamo=False,
                      input_names=names, output_names=[f'output_{i}' for i in range(len(outputs))])
    onnx.checker.check_model(str(path))
    error = verify(path, model, args, names)
    if error >= 1e-4:
        raise RuntimeError(f'{name}: FP32 parity failed: {error}')
    def entry(p, diff, precision):
        return dict(name=p.stem, category=category, filename=p.name,
                    param_count=sum(p.numel() for p in model.parameters()), size_kib=p.stat().st_size/1024,
                    inputs=[dict(name=n, shape=list(a.shape), dtype=str(a.numpy().dtype)) for n, a in zip(names, args)],
                    outputs=[dict(shape=list(a.shape), dtype=str(a.numpy().dtype)) for a in outputs],
                    max_abs_diff_vs_torch=diff, precision=precision,
                    sha256=sha256(p))
    entries = [entry(path, error, 'fp32')]
    if quantize:
        qpath = out / (name.replace('_fp32', '_int8') + '.onnx')
        quantize_dynamic(str(path), str(qpath), weight_type=QuantType.QUInt8)
        onnx.checker.check_model(str(qpath))
        entries.append(entry(qpath, verify(qpath, model, args, names), 'quint8'))
    print(f'{name}: params={entries[0]["param_count"]:,}, FP32 max_abs_diff={error:.3g}', flush=True)
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent/'exported_onnx')
    parser.add_argument('--skip-85m', action='store_true')
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # A failed export must never leave a previous manifest claiming success.
    (args.out_dir/'manifest.json').unlink(missing_ok=True)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(42)
    rows = []
    def add(name, category, model, inputs, names, quantize=False):
        rows.extend(export_one(args.out_dir, name, category, model, inputs, names, quantize))
        gc.collect()
    def imu(t):
        return (torch.randn(1, 2, t, 6), torch.rand(1, 2, t) > .2, torch.rand(1, 2, t)*.1)
    for t in (32, 128):
        add(f'fast_gait_tcn_t{t}', 'fast', FastGaitTCN(), imu(t), ['imu', 'valid', 'age'])
    for name, transformer in [('causal_cnn_gru_t128', False), ('causal_mini_transformer_t128', True)]:
        add(name, 'fast', CausalBaseline(transformer), imu(128), ['imu', 'valid', 'age'])
    add('tiny_imu_student_fp32', 'slow', TinyIMUStudent(), imu(128)[:2], ['imu', 'mask'], True)
    for size in (160, 224):
        add(f'vision_encoder_{size}', 'slow', LightweightVisionEncoder(), (torch.rand(1, 3, size, size),), ['image'])
    add('shufflenet_v2_160', 'slow', ShuffleEncoder(), (torch.rand(1, 3, 160, 160),), ['image'])
    add('causal_multimodal_fusion', 'slow', CausalMultimodalFusion(),
        (torch.randn(1, 4, 19, 128), torch.rand(1, 4, 19) > .2), ['tokens', 'valid'])
    add('dual_regression_head', 'slow', DualCandidateRegressionHead(), (torch.randn(1, 128),), ['context'])
    for steps in (2, 4):
        add(f'flow_matching_head_steps{steps}', 'slow', FlowSteps(steps),
            (torch.randn(1, 128), torch.randn(1, 64)), ['context', 'z0'])
    if not args.skip_85m:
        add('imudino_85m_fp32', 'imudino', IMUDINO85M(), (torch.randn(1, 2, 128, 6),), ['imu'], True)
    manifest = dict(schema_version=1, seed=42, weights='random initialization; no pretrained accuracy claim',
                    opset=17, torch_version=torch.__version__, onnx_version=onnx.__version__,
                    ort_version=ort.__version__, validation='mixed/all-false/all-true masks; FP32 <1e-4; INT8 measured lossy error', models=rows)
    tmp = args.out_dir/'manifest.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    tmp.replace(args.out_dir/'manifest.json')


if __name__ == '__main__':
    main()
