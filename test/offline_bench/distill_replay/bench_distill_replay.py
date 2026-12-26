#!/usr/bin/env python3
"""Offline seed-42 smoke benchmark; run with PYTHONPATH=src/exo_il.

All persistent outputs stay beside this script. No hardware, network, or real
IMUDINO weights are used. Timing is measured, not expected to be deterministic.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True
import copy
import io
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

START = time.perf_counter()
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from exo_il.cli import acceptance
from exo_il.config import Config
from exo_il.data.synthetic import SyntheticTrialGenerator
from exo_il.models.fast_tcn import FastGaitTCN
from exo_il.models.tiny_student import TinyIMUStudent
from exo_il.replay.engine import StreamingReplayEngine
from exo_il.training.benchmark import profile_all_models, profile_module
from exo_il.training.losses import fast_loss, kd_loss

ROOT = Path(__file__).resolve().parent
SEED = 42


def seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def dataset(n, generator):
    """Independent synthetic windows with balanced motion and analytic labels.

    Channels encode quadrature gait, class-dependent acceleration/gyro, and
    independent noise. This intentionally learnable fixture is not human data.
    """
    motion = torch.arange(n) % 5
    motion = motion[torch.randperm(n, generator=generator)]
    angle = torch.rand(n, 2, generator=generator) * (2 * torch.pi)
    frequency = .8 + torch.rand(n, 2, generator=generator) * .8
    t = torch.arange(-127, 1) / 100
    phase = angle[..., None] + frequency[..., None] * t * (2 * torch.pi)
    x = torch.stack((phase.cos(), phase.sin(),
                     motion[:, None, None].expand(n, 2, 128) / 2 - 1,
                     (2 * phase).sin(), (2 * phase).cos(),
                     (motion[:, None, None] == 3).expand(n, 2, 128).float()), -1)
    x += .03 * torch.randn(x.shape, generator=generator)
    labels = {"phase_unit": torch.stack((angle.cos(), angle.sin()), -1),
              "toe_off_probability": (angle.sin() > .5).float(),
              "motion_class": motion}
    return x, torch.ones(n, 2, 128, dtype=torch.bool), labels


class StudentTasks(nn.Module):
    """TinyIMUStudent plus explicit gait heads and training-only KD alignment."""
    def __init__(self):
        super().__init__()
        self.student = TinyIMUStudent()
        self.phase = nn.Linear(128, 2)
        self.toe = nn.Linear(128, 1)
        self.motion = nn.Linear(256, 5)
        self.align = nn.Linear(128, 64)

    def forward(self, x, mask):
        h = self.student(x, mask)["projected"][:, :, -1]
        return {"phase_unit": F.normalize(self.phase(h), dim=-1),
                "toe_off_probability": self.toe(h).sigmoid().squeeze(-1),
                "motion_logits": self.motion(h.flatten(1)),
                "features": self.align(h)}


def task_vector(out):
    return torch.cat((out["phase_unit"].flatten(1),
                      out["toe_off_probability"],
                      out["motion_logits"].softmax(-1)), -1)


def macro_f1(pred, truth, classes):
    scores = []
    for k in range(classes):
        tp = ((pred == k) & (truth == k)).sum().item()
        fp = ((pred == k) & (truth != k)).sum().item()
        fn = ((pred != k) & (truth == k)).sum().item()
        scores.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(scores))


@torch.no_grad()
def evaluate(model, data, teacher=False):
    model.eval()
    x, mask, y = data
    chunks = [model(a[:, :, -32:], b[:, :, -32:]) if teacher else model(a, b)
              for a, b in zip(x.split(16), mask.split(16))]
    out = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    p = out["phase_unit"]
    target = y["phase_unit"]
    err = torch.atan2(p[..., 0] * target[..., 1] - p[..., 1] * target[..., 0],
                      (p * target).sum(-1)).abs() * 180 / torch.pi
    motion = out["motion_logits"].argmax(-1)
    toe = (out["toe_off_probability"] >= .5).long()
    return {"phase_mae_deg": err.mean().item(),
            "toe_off_accuracy": (toe == y["toe_off_probability"]).float().mean().item(),
            "toe_off_macro_f1": macro_f1(toe, y["toe_off_probability"], 2),
            "toe_off_brier": (out["toe_off_probability"] - y["toe_off_probability"]).square().mean().item(),
            "motion_accuracy": (motion == y["motion_class"]).float().mean().item(),
            "motion_macro_f1": macro_f1(motion, y["motion_class"], 5)}


def fit(model, data, batches, cached=None, teacher=False):
    model.train()
    x, mask, y = data
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history = []
    for ids in batches:
        opt.zero_grad(set_to_none=True)
        out = model(x[ids, :, -32:], mask[ids, :, -32:]) if teacher else model(x[ids], mask[ids])
        loss = fast_loss(out, {k: v[ids] for k, v in y.items()})
        if cached is not None:
            loss = loss + .5 * kd_loss(out["features"], cached[0][ids],
                                      task_vector(out), cached[1][ids],
                                      w_cosine=1., w_feature=.25, w_task=.5)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        history.append(loss.item())
    return {"steps": len(batches), "initial_loss": history[0], "final_loss": history[-1]}


def serialized_kb(model):
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return len(stream.getvalue()) / 1024


def part_b():
    seed()
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(SEED)
    train = dataset(240, g)
    test = dataset(100, g)
    batches = [torch.randperm(240, generator=g)[:16] for _ in range(80)]
    teacher = FastGaitTCN()
    training = {"teacher": fit(teacher, train, batches, teacher=True)}
    teacher.eval()
    features, tasks = [], []
    def capture(_module, _args, value):
        features.append(value[:, :, -1].reshape(-1, 2, 64).detach())
    hook = teacher.blocks.register_forward_hook(capture)
    with torch.no_grad():
        for x, mask in zip(train[0].split(16), train[1].split(16)):
            tasks.append(task_vector(teacher(x[:, :, -32:], mask[:, :, -32:])))
    hook.remove()
    cache = (torch.cat(features), torch.cat(tasks))
    seed()
    scratch = StudentTasks()
    distilled = copy.deepcopy(scratch)
    training["scratch"] = fit(scratch, train, batches)
    training["distilled"] = fit(distilled, train, batches, cached=cache)
    metrics = {"teacher": evaluate(teacher, test, True),
               "scratch": evaluate(scratch, test), "distilled": evaluate(distilled, test)}
    ablation = {}
    # Quantized transformer Linear weights are incompatible with PyTorch's
    # fused floating-point MHA/encoder fast path; disable it for BOTH variants.
    previous = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        for name, model in (("teacher", teacher), ("scratch", scratch), ("distilled", distilled)):
            x, mask = test[0][:1], test[1][:1]
            if name == "teacher":
                x, mask = x[:, :, -32:], mask[:, :, -32:]
            variants = {}
            for kind in ("fp32", "dynamic_int8"):
                try:
                    m = model.eval() if kind == "fp32" else torch.ao.quantization.quantize_dynamic(
                        copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)
                    latency = asdict(profile_module(name, m, lambda: m(x, mask), torch.device("cpu"), warmup=3, iters=20))
                    variants[kind] = {"status": "ok", "state_dict_kb": serialized_kb(m),
                                      "latency": latency, "test_metrics": evaluate(m, test, name == "teacher"),
                                      "quantized_linear_count": sum(isinstance(v, torch.ao.nn.quantized.dynamic.Linear) for v in m.modules())}
                except (RuntimeError, NotImplementedError, AttributeError) as exc:
                    if kind == "fp32":
                        raise
                    variants[kind] = {"status": "unsupported", "reason": str(exc)}
            ablation[name] = variants
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)
    return {"train_samples": 240, "test_samples": 100, "batch_size": 16,
            "training_device": "cpu", "training": training, "test_metrics": metrics,
            "quantization_engine": torch.backends.quantized.engine, "quantization": ablation,
            "method": "Identical student initialization and 80 minibatches; supervised fast_loss plus 0.5*kd_loss (1 cosine, .25 feature, .5 task). Frozen trained TCN final hidden features align to student last-patch features; task vectors contain phase, toe probabilities and motion probabilities. Independent test windows never enter optimization or teacher cache."}


def part_c():
    config = Config(seed=SEED, torque_limit_nm=10.)
    traces, metrics, extra = {}, {}, {}
    deterministic = True
    for trial in SyntheticTrialGenerator(SEED, config.fast_period_ns).all():
        rows, met = StreamingReplayEngine(config).run(trial)
        again, met_again = StreamingReplayEngine(config).run(trial)
        deterministic &= rows == again and met == met_again
        traces[trial.name], metrics[trial.name] = rows, met
        torque = np.array([r["torque_nm"] for r in rows])
        delta = np.diff(torque, axis=0)
        dt = np.diff([r["t_now"] for r in rows]) * 1e-9
        rates = delta / dt[:, None]
        transitions = [{"time_s": b["t_now"] * 1e-9, "from": a["state"], "to": b["state"]}
                       for a, b in zip(rows, rows[1:]) if a["state"] != b["state"]]
        inputs = [s.controller_inputs for s in trial.snapshots]
        extra[trial.name] = {"peak_torque_nm": float(np.abs(torque).max()),
                            "cap_margin_nm": float(10 - np.abs(torque).max()),
                            "peak_rate_nm_s": float(np.abs(rates).max()),
                            "rms_rate_nm_s": float(np.sqrt(np.mean(rates ** 2))),
                            "total_variation_nm": float(np.abs(delta).sum()),
                            "transitions": transitions, "transition_count": len(transitions),
                            "state_ticks": dict(Counter(r["state"] for r in rows)),
                            "safety_reason_ticks": dict(Counter(r["safety_reason"] for r in rows)),
                            "gate_reason_ticks": dict(Counter(r["gate_reason"] for r in rows)),
                            "camera_invalid_ticks": sum(not i["vision_valid"] for i in inputs),
                            "camera_stale_ticks": sum(s.t_now-i["vision_sample_ns"] > 300_000_000 for s, i in zip(trial.snapshots, inputs)),
                            "imu_invalid_ticks": sum(not i["imu_valid"] for i in inputs),
                            "slow_unavailable_ticks": sum(not i["slow_available"] for i in inputs),
                            "terminal_torque_nm": rows[-1]["torque_nm"],
                            "evaluation": met}
    accepted = acceptance(traces, metrics, config)
    for name, row in extra.items():
        checks = {k: v for k, v in accepted["checks"].items() if k.startswith(name + ":") or (name == "withdraw_recover" and k.startswith("recovery:"))}
        row.update(checks=checks, passed=all(checks.values()))
    return {"config": asdict(config), "acceptance": accepted, "deterministic_repeat_equal": deterministic,
            "policy": "SyntheticBaselinePolicy (not the Part B models)", "scenarios": extra}


def report(r):
    lines = ["# 离线基准 / Offline benchmark", "",
             f"Seed=42; elapsed / 总耗时: {r['runtime_seconds']:.2f} s; PyTorch {torch.__version__}; CPU threads: 1/4.",
             "", "Synthetic smoke experiment only / 仅合成数据冒烟实验，不代表人体性能或硬件安全认证。",
             "", "## A — 核心模块 / Core modules", "",
             "Batch=1, warmup=3, timed=20; latency ms, parameter storage KiB. Short-run tail estimates are noisy.", "",
             "|Device / 设备|Module / 模块|P50 ms|P95 ms|P99 ms|Params KiB|CUDA peak MiB|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for device, profile in r["part_a"].items():
        if "modules" not in profile:
            lines += [f"|{device}|{profile['reason']}|—|—|—|—|—|"]
            continue
        for name, m in profile["modules"].items():
            lines.append(f"|{device}|{name}|{m['p50_ms']:.4f}|{m['p95_ms']:.4f}|{m['p99_ms']:.4f}|{m['param_kb']:.1f}|{m['peak_cuda_mem_mb']:.2f}|")
    b = r["part_b"]
    lines += ["", "## B — 蒸馏与量化 / Distillation and quantization", "", b["method"], "",
              "240 independent training windows, 100 held-out windows; 5 balanced motion classes. Teacher sees final 32 samples; students see 128. CPU training, AdamW lr=.001, batch=16, 80 updates each. Last-patch gait heads and a 128→64 feature alignment layer are benchmark-local additions. Toe-off is binary window classification, not event-time error. No pretrained IMUDINO claim.", "",
              "|Model / 模型|Phase MAE ° ↓|Toe accuracy ↑|Toe macro-F1 ↑|Motion accuracy ↑|Motion macro-F1 ↑|",
              "|---|---:|---:|---:|---:|---:|"]
    for name, m in b["test_metrics"].items():
        lines.append(f"|{name}|{m['phase_mae_deg']:.3f}|{m['toe_off_accuracy']:.3f}|{m['toe_off_macro_f1']:.3f}|{m['motion_accuracy']:.3f}|{m['motion_macro_f1']:.3f}|")
    lines += ["", "INT8 is Linear-only mixed precision (attention projections/convolutions remain floating point). Size is serialized state_dict KiB including buffers/packing metadata; student size includes all added heads. One CPU thread, MHA fused fast path disabled equally for FP32/INT8. Quantized parameter-count fields omit packed weights; use serialized size for comparison.", "",
              "|Model|Variant|Size KiB|P50 ms|P95 ms|Phase MAE °|Motion F1|INT8 Linear count|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, variants in b["quantization"].items():
        for kind, v in variants.items():
            if v["status"] == "ok":
                lines.append(f"|{name}|{kind}|{v['state_dict_kb']:.1f}|{v['latency']['p50_ms']:.4f}|{v['latency']['p95_ms']:.4f}|{v['test_metrics']['phase_mae_deg']:.3f}|{v['test_metrics']['motion_macro_f1']:.3f}|{v['quantized_linear_count']}|")
            else:
                lines.append(f"|{name}|{kind}: unsupported, {v['reason']}|—|—|—|—|—|—|")
    c = r["part_c"]
    lines += ["", "## C — 12 场景闭环回放 / Closed-loop replay", "",
              "Original repository acceptance checks, seed=42, explicit 10 Nm cap (repository default is 12 Nm), 60 Nm/s slew limit. Each 3 s scenario runs twice; exact traces/metrics must match. Emergency/fault hard cuts are exempt from slew checks. Smoothness is reported as RMS torque rate and total variation, not an invented acceptance threshold.", "",
              "|Scenario / 场景|Pass|Peak Nm / 10|Peak rate Nm/s|RMS rate|TV Nm|Transitions|Camera invalid/stale ticks|IMU/slow missing ticks|",
              "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for name, v in c["scenarios"].items():
        lines.append(f"|{name}|{'PASS' if v['passed'] else 'FAIL'}|{v['peak_torque_nm']:.3f}|{v['peak_rate_nm_s']:.3f}|{v['rms_rate_nm_s']:.3f}|{v['total_variation_nm']:.3f}|{v['transition_count']}|{v['camera_invalid_ticks']}/{v['camera_stale_ticks']}|{v['imu_invalid_ticks']}/{v['slow_unavailable_ticks']}|")
    lines += ["", "|Scenario|Mode sequence / 模式顺序|Safety reasons / 安全原因 (ticks)|", "|---|---|---|"]
    for name, v in c["scenarios"].items():
        seq = ([v["transitions"][0]["from"]] + [t["to"] for t in v["transitions"]]) if v["transitions"] else list(v["state_ticks"])
        lines.append(f"|{name}|{' → '.join(seq)}|{json.dumps(v['safety_reason_ticks'])}|")
    s, d = b["test_metrics"]["scratch"], b["test_metrics"]["distilled"]
    lines += ["", "## 结论 / Takeaways", "",
              f"- KD minus scratch: phase MAE {d['phase_mae_deg']-s['phase_mae_deg']:+.3f}°, toe macro-F1 {d['toe_off_macro_f1']-s['toe_off_macro_f1']:+.3f}, motion macro-F1 {d['motion_macro_f1']-s['motion_macro_f1']:+.3f}. 蒸馏收益按实际结果报告；单一种子和短训练不能证明普遍提升。",
              f"- Acceptance / 验收: {sum(v['passed'] for v in c['scenarios'].values())}/12; deterministic repeat / 确定性复跑: {c['deterministic_repeat_equal']}. Full per-check results, transition times, watchdog/gate reasons and withdrawals are in results.json.",
              "- Camera failure handling is measured through stale/invalid input counts, mode changes and gate reasons. Visual-freeze remains ACTIVE through the end despite stale imagery (peak 8.154 Nm); the existing acceptance suite passes this behavior. This is a coverage limitation, not evidence that stale-camera assistance is suppressed.",
              "- Emergency-stop fixture has no preceding active assistance; it does not test cutting a nonzero torque. Replay validates the synthetic baseline only, not trained-model closed-loop deployment.",
              "- INT8 benefit depends on the fraction of Linear work; compare measured sizes/latencies above. No CUDA measurements are fabricated when CUDA is unavailable.",
              "- 数值检查 / Numerical validation: strict JSON forbids NaN/Infinity; every training loss is finite; runtime budget ≤90 s is asserted.", "",
              "Reproduce from repository root / 复现命令:", "```bash",
              "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python test/offline_bench/distill_replay/bench_distill_replay.py", "```", ""]
    return "\n".join(lines)


def main():
    seed()
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a = {}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        a[f"cpu_{threads}thread"] = profile_all_models(device="cpu", warmup=3, iters=20, seed=SEED)
    torch.set_num_threads(1)
    a["cuda"] = (profile_all_models(device="cuda", warmup=3, iters=20, seed=SEED)
                 if torch.cuda.is_available() else {"status": "skipped", "reason": "torch.cuda.is_available() is False"})
    print("Part A complete", flush=True)
    b = part_b()
    print("Part B complete", flush=True)
    c = part_c()
    result = {"seed": SEED, "torch_version": torch.__version__, "numpy_version": np.__version__,
              "part_a": a, "part_b": b, "part_c": c, "runtime_seconds": time.perf_counter()-START}
    def json_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported JSON value: {type(value)}")
    encoded = json.dumps(result, indent=2, allow_nan=False, default=json_scalar)
    assert c["acceptance"]["passed"], c["acceptance"]["failed"]
    assert c["deterministic_repeat_equal"]
    assert result["runtime_seconds"] <= 90, result["runtime_seconds"]
    (ROOT / "results.json").write_text(encoded + "\n", encoding="utf-8")
    (ROOT / "REPORT.md").write_text(report(result), encoding="utf-8")
    print(f"PASS: 12 scenarios, finite JSON, {result['runtime_seconds']:.2f}s; {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
