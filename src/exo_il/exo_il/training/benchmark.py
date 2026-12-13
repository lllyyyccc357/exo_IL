"""Real PyTorch CPU/CUDA latency & memory profiler for exo_il models.

Measures P50/P95/P99 latency (ms), parameter counts, and peak CUDA memory for:
- ``FastGaitTCN``
- ``TinyIMUStudent``
- ``LightweightVisionEncoder``
- ``CausalMultimodalFusion``
- ``DualCandidateRegressionHead``
- ``ConditionalFlowMatchingHead`` (2 / 4 / 8 Euler steps)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence
import numpy as np
import torch
from torch import nn

from ..models.fast_tcn import FastGaitTCN
from ..models.flow import ConditionalFlowMatchingHead
from ..models.fusion import CausalMultimodalFusion
from ..models.heads import DualCandidateRegressionHead
from ..models.tiny_student import TinyIMUStudent
from ..models.vision import LightweightVisionEncoder
from .train_fast import resolve_device


@dataclass(frozen=True)
class ProfileResult:
    name: str
    device: str
    batch_size: int
    param_count: int
    param_kb: float
    warmup_iters: int
    timed_iters: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    peak_cuda_mem_mb: float


def count_parameters(module: nn.Module) -> tuple[int, float]:
    count = sum(p.numel() for p in module.parameters())
    nbytes = sum(p.numel() * p.element_size() for p in module.parameters())
    return int(count), round(nbytes / 1024.0, 3)


@torch.no_grad()
def profile_module(
    name: str,
    module: nn.Module,
    fn: Callable[[], Any],
    device: torch.device,
    batch_size: int = 1,
    warmup: int = 10,
    iters: int = 50,
) -> ProfileResult:
    """Profile a PyTorch module with proper CUDA synchronization and peak memory tracking."""
    module.eval()
    is_cuda = device.type == "cuda"
    param_count, param_kb = count_parameters(module)

    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms = np.empty((iters,), dtype=np.float64)
    for i in range(iters):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter_ns()
        fn()
        if is_cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter_ns()
        latencies_ms[i] = (t1 - t0) * 1e-6

    peak_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if is_cuda
        else 0.0
    )
    return ProfileResult(
        name=name,
        device=str(device),
        batch_size=int(batch_size),
        param_count=param_count,
        param_kb=param_kb,
        warmup_iters=int(warmup),
        timed_iters=int(iters),
        mean_ms=round(float(np.mean(latencies_ms)), 4),
        p50_ms=round(float(np.percentile(latencies_ms, 50)), 4),
        p95_ms=round(float(np.percentile(latencies_ms, 95)), 4),
        p99_ms=round(float(np.percentile(latencies_ms, 99)), 4),
        peak_cuda_mem_mb=round(peak_mb, 4),
    )


def profile_all_models(
    device: str = "auto",
    batch_size: int = 1,
    warmup: int = 10,
    iters: int = 50,
    flow_steps: Sequence[int] = (2, 4, 8),
    seed: int = 7,
) -> dict[str, Any]:
    """Benchmark all core exo_il modules on the requested device."""
    dev = resolve_device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    results: list[ProfileResult] = []

    # 1. FastGaitTCN
    fast_tcn = FastGaitTCN().to(dev).eval()
    imu_fast = torch.randn(batch_size, 2, 32, 6, device=dev)
    valid_fast = torch.ones(batch_size, 2, 32, dtype=torch.bool, device=dev)
    age_fast = torch.zeros(batch_size, 2, 32, device=dev)
    results.append(
        profile_module(
            "FastGaitTCN",
            fast_tcn,
            lambda: fast_tcn(imu_fast, valid_fast, age_fast),
            dev,
            batch_size=batch_size,
            warmup=warmup,
            iters=iters,
        )
    )

    # 2. TinyIMUStudent
    student = TinyIMUStudent().to(dev).eval()
    imu_slow = torch.randn(batch_size, 2, 128, 6, device=dev)
    mask_slow = torch.ones(batch_size, 2, 128, dtype=torch.bool, device=dev)
    results.append(
        profile_module(
            "TinyIMUStudent",
            student,
            lambda: student(imu_slow, mask_slow),
            dev,
            batch_size=batch_size,
            warmup=warmup,
            iters=iters,
        )
    )

    # 3. LightweightVisionEncoder
    vision = LightweightVisionEncoder().to(dev).eval()
    image = torch.rand(batch_size, 3, 32, 32, device=dev)
    v_valid = torch.ones(batch_size, dtype=torch.bool, device=dev)
    results.append(
        profile_module(
            "LightweightVisionEncoder",
            vision,
            lambda: vision(image, v_valid),
            dev,
            batch_size=batch_size,
            warmup=warmup,
            iters=iters,
        )
    )

    # 4. CausalMultimodalFusion
    fusion = CausalMultimodalFusion().to(dev).eval()
    tokens = torch.randn(batch_size, 4, 19, 128, device=dev)
    tok_valid = torch.ones(batch_size, 4, 19, dtype=torch.bool, device=dev)
    results.append(
        profile_module(
            "CausalMultimodalFusion",
            fusion,
            lambda: fusion(tokens, tok_valid),
            dev,
            batch_size=batch_size,
            warmup=warmup,
            iters=iters,
        )
    )

    # 5. DualCandidateRegressionHead
    reg_head = DualCandidateRegressionHead(input_dim=128).to(dev).eval()
    context = torch.randn(batch_size, 128, device=dev)
    results.append(
        profile_module(
            "DualCandidateRegressionHead",
            reg_head,
            lambda: reg_head(context),
            dev,
            batch_size=batch_size,
            warmup=warmup,
            iters=iters,
        )
    )

    # 6. ConditionalFlowMatchingHead (2 / 4 / 8 Euler steps)
    flow_head = ConditionalFlowMatchingHead(condition_dim=128, action_dim=64, steps=8).to(dev).eval()
    x0 = torch.randn(batch_size, 64, device=dev)
    for steps in flow_steps:
        steps_int = int(steps)
        results.append(
            profile_module(
                f"ConditionalFlowMatchingHead_steps{steps_int}",
                flow_head,
                lambda s=steps_int: flow_head.sample(context, x0=x0, steps=s),
                dev,
                batch_size=batch_size,
                warmup=warmup,
                iters=iters,
            )
        )

    return {
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "batch_size": int(batch_size),
        "warmup_iters": int(warmup),
        "timed_iters": int(iters),
        "modules": {r.name: asdict(r) for r in results},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark exo_il neural models on CPU/CUDA.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(argv)

    report = profile_all_models(
        device=args.device,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iters=args.iters,
    )
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
