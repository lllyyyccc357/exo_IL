"""Async benchmark harness for Rokid Glasses ``take_photo`` slow-loop viability.

Wraps ``rokid_rpi_bt.RokidGlassesClient`` in live mode and provides a
deterministic ``MockRokidGlassesClient`` loopback mode for unit testing.
Measures sustained ``take_photo`` FPS, capture-to-ready age P50/P95/P99, and
dropout/error rate to decide whether Rokid Glasses can enter the 10 Hz slow loop.
"""
from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Protocol

import numpy as np


class PhotoClient(Protocol):
    async def take_photo(
        self,
        width: int = 1280,
        height: int = 720,
        quality: int = 80,
        timeout: float = 15.0,
    ) -> bytes: ...


@dataclass(frozen=True)
class RokidBenchConfig:
    num_frames: int = 30
    width: int = 640
    height: int = 480
    quality: int = 70
    timeout_s: float = 2.0
    min_sustained_fps: float = 5.0
    max_age_p95_ms: float = 200.0
    max_dropout_rate: float = 0.05

    def __post_init__(self) -> None:
        if self.num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if not 1 <= self.quality <= 100:
            raise ValueError("quality must be in [1, 100]")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")


@dataclass(frozen=True)
class RokidFrameSample:
    index: int
    t_request_ns: int
    t_ready_ns: int
    age_ms: float
    size_bytes: int
    ok: bool
    error: str | None = None


@dataclass(frozen=True)
class RokidBenchReport:
    total_requests: int
    succeeded: int
    failed: int
    elapsed_s: float
    sustained_fps: float
    dropout_rate: float
    age_p50_ms: float | None
    age_p95_ms: float | None
    age_p99_ms: float | None
    mean_bytes: float
    meets_slow_loop_budget: bool
    samples: tuple[RokidFrameSample, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "elapsed_s": self.elapsed_s,
            "sustained_fps": self.sustained_fps,
            "dropout_rate": self.dropout_rate,
            "age_p50_ms": self.age_p50_ms,
            "age_p95_ms": self.age_p95_ms,
            "age_p99_ms": self.age_p99_ms,
            "mean_bytes": self.mean_bytes,
            "meets_slow_loop_budget": self.meets_slow_loop_budget,
            "samples": [asdict(s) for s in self.samples],
        }


class MockRokidGlassesClient:
    """Deterministic async loopback mock matching ``RokidGlassesClient.take_photo``."""

    def __init__(
        self,
        *,
        latencies_ms: Sequence[float] = (40.0, 50.0, 60.0),
        fail_indices: set[int] | frozenset[int] = frozenset(),
        payload_bytes: int = 16_384,
        simulate_sleep: bool = True,
    ) -> None:
        if not latencies_ms:
            raise ValueError("latencies_ms must be non-empty")
        self.latencies_ms = [float(x) for x in latencies_ms]
        self.fail_indices = set(fail_indices)
        self.payload_bytes = max(4, int(payload_bytes))
        self.simulate_sleep = bool(simulate_sleep)
        self._call_index = 0

    async def take_photo(
        self,
        width: int = 1280,
        height: int = 720,
        quality: int = 80,
        timeout: float = 15.0,
    ) -> bytes:
        idx = self._call_index
        self._call_index += 1
        latency_s = self.latencies_ms[idx % len(self.latencies_ms)] * 1e-3
        if idx in self.fail_indices:
            if self.simulate_sleep:
                await asyncio.sleep(min(latency_s, timeout))
            raise asyncio.TimeoutError(f"mock dropout at frame {idx}")
        if latency_s > timeout:
            if self.simulate_sleep:
                await asyncio.sleep(timeout)
            raise asyncio.TimeoutError(f"mock photo exceeded timeout {timeout}s")
        if self.simulate_sleep and latency_s > 0:
            await asyncio.sleep(latency_s)
        # Minimal JPEG SOI/EOI wrapper for realistic payload validation
        body_len = max(0, self.payload_bytes - 4)
        return b"\xff\xd8" + (b"\x00" * body_len) + b"\xff\xd9"


async def benchmark_rokid_client(
    client: PhotoClient,
    config: RokidBenchConfig | None = None,
) -> RokidBenchReport:
    """Run sustained ``take_photo`` benchmark against a live or mock client."""
    cfg = config or RokidBenchConfig()
    samples: list[RokidFrameSample] = []
    t_start_ns = time.monotonic_ns()

    for idx in range(cfg.num_frames):
        t_req = time.monotonic_ns()
        try:
            payload = await asyncio.wait_for(
                client.take_photo(
                    width=cfg.width,
                    height=cfg.height,
                    quality=cfg.quality,
                    timeout=cfg.timeout_s,
                ),
                timeout=cfg.timeout_s + 0.25,
            )
            t_ready = time.monotonic_ns()
            age_ms = (t_ready - t_req) * 1e-6
            if not payload:
                samples.append(
                    RokidFrameSample(
                        index=idx,
                        t_request_ns=t_req,
                        t_ready_ns=t_ready,
                        age_ms=age_ms,
                        size_bytes=0,
                        ok=False,
                        error="empty_payload",
                    )
                )
            else:
                samples.append(
                    RokidFrameSample(
                        index=idx,
                        t_request_ns=t_req,
                        t_ready_ns=t_ready,
                        age_ms=age_ms,
                        size_bytes=len(payload),
                        ok=True,
                        error=None,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - capture any transport/timeout dropout
            t_ready = time.monotonic_ns()
            samples.append(
                RokidFrameSample(
                    index=idx,
                    t_request_ns=t_req,
                    t_ready_ns=t_ready,
                    age_ms=(t_ready - t_req) * 1e-6,
                    size_bytes=0,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    elapsed_s = max((time.monotonic_ns() - t_start_ns) * 1e-9, 1e-9)
    ok_samples = [s for s in samples if s.ok]
    succeeded = len(ok_samples)
    failed = len(samples) - succeeded
    dropout_rate = failed / len(samples)
    sustained_fps = succeeded / elapsed_s

    if ok_samples:
        ages = np.array([s.age_ms for s in ok_samples], dtype=float)
        age_p50 = float(np.percentile(ages, 50))
        age_p95 = float(np.percentile(ages, 95))
        age_p99 = float(np.percentile(ages, 99))
        mean_bytes = float(np.mean([s.size_bytes for s in ok_samples]))
    else:
        age_p50 = age_p95 = age_p99 = None
        mean_bytes = 0.0

    meets_budget = bool(
        succeeded > 0
        and sustained_fps >= cfg.min_sustained_fps
        and age_p95 is not None
        and age_p95 <= cfg.max_age_p95_ms
        and dropout_rate <= cfg.max_dropout_rate
    )

    return RokidBenchReport(
        total_requests=len(samples),
        succeeded=succeeded,
        failed=failed,
        elapsed_s=elapsed_s,
        sustained_fps=sustained_fps,
        dropout_rate=dropout_rate,
        age_p50_ms=age_p50,
        age_p95_ms=age_p95,
        age_p99_ms=age_p99,
        mean_bytes=mean_bytes,
        meets_slow_loop_budget=meets_budget,
        samples=tuple(samples),
    )


def _import_rokid_client_cls() -> Any:
    """Import ``RokidGlassesClient`` from installed package or sibling ``src/rokid_rpi_bt``."""
    try:
        from rokid_rpi_bt import RokidGlassesClient  # type: ignore[import-not-found]

        return RokidGlassesClient
    except ImportError:
        repo_sibling = Path(__file__).resolve().parents[3] / "rokid_rpi_bt"
        if repo_sibling.is_dir() and str(repo_sibling) not in sys.path:
            sys.path.insert(0, str(repo_sibling))
        from rokid_rpi_bt import RokidGlassesClient  # type: ignore[import-not-found]

        return RokidGlassesClient


async def run_live_benchmark(
    *,
    ble_mac: str | None = None,
    classic_mac: str | None = None,
    socket_uuid: str | None = None,
    config: RokidBenchConfig | None = None,
) -> RokidBenchReport:
    """Connect to live Rokid Glasses over Bluetooth on Raspberry Pi 5 and benchmark."""
    if not ble_mac and not (classic_mac and socket_uuid):
        raise ValueError("specify either ble_mac or both classic_mac and socket_uuid")
    client_cls = _import_rokid_client_cls()
    client = client_cls()
    try:
        if ble_mac:
            await client.connect_via_ble(ble_mac)
        else:
            await client.connect_direct(classic_mac, socket_uuid)
        return await benchmark_rokid_client(client, config=config)
    finally:
        await client.disconnect()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Rokid Glasses take_photo throughput and latency."
    )
    parser.add_argument("--mock", action="store_true", help="Run loopback mock benchmark")
    parser.add_argument("--ble-mac", default=None, help="Rokid BLE MAC address")
    parser.add_argument("--classic-mac", default=None, help="Rokid Classic BT MAC address")
    parser.add_argument("--socket-uuid", default=None, help="Rokid RFCOMM service UUID")
    parser.add_argument("--frames", type=int, default=20, help="Number of frames to capture")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--quality", type=int, default=70)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    cfg = RokidBenchConfig(
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        quality=args.quality,
        timeout_s=args.timeout,
    )
    if args.mock:
        client = MockRokidGlassesClient(latencies_ms=(20.0, 25.0, 30.0))
        report = asyncio.run(benchmark_rokid_client(client, cfg))
    else:
        report = asyncio.run(
            run_live_benchmark(
                ble_mac=args.ble_mac,
                classic_mac=args.classic_mac,
                socket_uuid=args.socket_uuid,
                config=cfg,
            )
        )

    payload = json.dumps(report.to_dict(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if report.meets_slow_loop_budget else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
