#!/usr/bin/env python3
"""Standalone ARM64/x86 CPU benchmark: standard library + numpy + onnxruntime.

Inputs/session creation excluded from timing; session.run and output allocation
included. Heavy models use fewer iterations, not a promised wall-clock limit.
"""
import argparse
import gc
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import onnxruntime as ort


def read_proc(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ''


def telemetry():
    result = {}
    for key, command in [('temperature', 'measure_temp'), ('throttled', 'get_throttled')]:
        try:
            result[key] = subprocess.check_output(['vcgencmd', command], text=True,
                                                  stderr=subprocess.DEVNULL, timeout=3).strip()
        except (OSError, subprocess.SubprocessError):
            result[key] = 'N/A'
    return result


def environment():
    cpu = dict(line.split(':', 1) for line in read_proc('/proc/cpuinfo').splitlines() if ':' in line)
    cpu = {k.strip(): v.strip() for k, v in cpu.items()}
    mem = dict(line.split(':', 1) for line in read_proc('/proc/meminfo').splitlines() if ':' in line)
    return dict(machine=platform.machine(), cpu_model=cpu.get('Model', cpu.get('model name', cpu.get('Hardware', 'N/A'))),
                memory_total_mb=float(mem['MemTotal'].split()[0])/1024 if 'MemTotal' in mem else None,
                memory_available_mb=float(mem['MemAvailable'].split()[0])/1024 if 'MemAvailable' in mem else None,
                onnxruntime_version=ort.__version__, numpy_version=np.__version__, python=platform.python_version(),
                platform=platform.platform())


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return n


def thread_counts(value):
    try:
        values = list(dict.fromkeys(positive(x.strip()) for x in value.split(',')))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected comma-separated positive integers') from exc
    return values


def make_feed(session, specs, rng):
    metadata = session.get_inputs()
    if [x.name for x in metadata] != [x['name'] for x in specs]:
        raise ValueError('Manifest input names do not match ONNX')
    feed = {}
    for meta, spec in zip(metadata, specs):
        shape, dtype = spec['shape'], spec['dtype']
        if meta.shape != shape or dtype not in ('float32', 'bool'):
            raise ValueError('Invalid fixed-shape input metadata')
        if meta.type != {'float32': 'tensor(float)', 'bool': 'tensor(bool)'}[dtype]:
            raise ValueError('Manifest input dtype does not match ONNX')
        if dtype == 'bool':
            value = rng.random(shape) > .2
        elif spec['name'] in ('age', 'image'):
            value = rng.random(shape).astype(np.float32)
        else:
            value = rng.standard_normal(shape).astype(np.float32)
        feed[spec['name']] = value
    return feed


def estimates(rows, threads):
    specs = [('Fast loop / 快环', ['fast_gait_tcn_t32'], 10),
             ('Slow distilled / 蒸馏慢环', ['vision_encoder_160', 'tiny_imu_student_fp32', 'causal_multimodal_fusion', 'dual_regression_head'], 100),
             ('Slow IMUDINO FP32 / 慢环', ['vision_encoder_160', 'imudino_85m_fp32', 'causal_multimodal_fusion', 'dual_regression_head'], 100),
             ('Slow IMUDINO INT8 / 慢环', ['vision_encoder_160', 'imudino_85m_int8', 'causal_multimodal_fusion', 'dual_regression_head'], 100)]
    result = []
    for t in threads:
        index = {r['name']: r for r in rows if r['threads'] == t}
        for label, parts, budget in specs:
            missing = [p for p in parts if p not in index or index[p]['status'] != 'ok']
            row = dict(name=label, threads=t, parts=parts, budget_ms=budget, missing=missing,
                       method='sum-of-parts microbenchmark; not measured integrated end-to-end latency')
            if not missing:
                mean = sum(index[p]['mean_ms'] for p in parts)
                row.update(sum_mean_ms=mean, sum_p95_ms=sum(index[p]['p95_ms'] for p in parts),
                           mean_within_budget=mean <= budget, mean_margin_ms=budget-mean)
            result.append(row)
    return result


def report(data):
    lines = ['# Raspberry Pi 4B ONNX benchmark / 性能报告', '',
             f"UTC: {data['timestamp_utc']}", '',
             '## Environment / 环境', '', '```json', json.dumps(data['environment'], ensure_ascii=False, indent=2), '```', '',
             f"Start / 开始: `{data['telemetry_start']}`", "", f"End / 结束: `{data['telemetry_end']}`", '',
             '## Method / 测试方法', '',
             'CPUExecutionProvider; batch=1; fixed shapes; inter-op=1. Random weights and synthetic inputs. '
             'Session creation, file loading and input generation are excluded; synchronous session.run includes output allocation. '
             '模型为随机权重，仅用于运行成本评估。Heavy threshold: actual model size >20,000 KiB.', '',
             f"Configuration / 配置: `{data['config']}`", '',
             '## Latency / 单模型时延', '',
             '| Model | Threads | KiB | Warmup / N | Mean ms | P50 ms | P95 ms | P99 ms |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in data['models']:
        if r['status'] == 'ok':
            lines.append(f"| {r['name']} | {r['threads']} | {r['size_kib']:.1f} | {r['warmup']} / {r['iterations']} | {r['mean_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} |")
        else:
            lines.append(f"| {r['name']} | {r['threads']} | — | — | ERROR | — | — | — |")
    lines += ['', '## Loop estimates / 环路估算', '',
              '**Sum-of-parts microbenchmark / 分项微基准求和，非实测端到端时延。** '
              'P95 sums are sums of individual percentiles, not an end-to-end P95. '
              'Sensor I/O, preprocessing, transfers, history assembly, pooling, scheduling and actuation are excluded. '
              'IMUDINO outputs 768-D tokens: its required 768→128 adapter is NOT included; '
              'therefore teacher totals are incomplete lower-bound estimates. '
              '未包含教师特征投影等集成开销，不能作为实时性保证。', '',
              '| Loop | Threads | Sum mean ms | Sum P95 ms | Budget ms | Mean margin ms |',
              '|---|---:|---:|---:|---:|---:|']
    for r in data['loop_estimates']:
        if r['missing']:
            lines.append(f"| {r['name']} | {r['threads']} | N/A (missing/failed components) | — | {r['budget_ms']} | — |")
        else:
            lines.append(f"| {r['name']} | {r['threads']} | {r['sum_mean_ms']:.3f} | {r['sum_p95_ms']:.3f} | {r['budget_ms']} | {r['mean_margin_ms']:.3f} |")
    lines += ['', 'Few heavy-model samples yield noisy percentiles; execution time depends on cooling, clock and CPU contention. '
              'Heavy iteration limits do not guarantee completion within seconds. '
              '小样本分位数仅供参考；请结合温度与降频状态评估。', '',
              '## Export validation / 导出校验', '',
              'FP32 tolerance <1e-4; QUInt8 differences are measured lossy quantization errors, not FP32 parity failures.', '',
              '| Model | Precision | Max absolute difference vs PyTorch |', '|---|---|---:|']
    for m in data['export_manifest']['models']:
        lines.append(f"| {m['name']} | {m['precision']} | {m['max_abs_diff_vs_torch']:.8g} |")
    errors = [r for r in data['models'] if r['status'] != 'ok']
    if errors:
        lines += ['', '## Errors / 错误', '', '```json', json.dumps(errors, ensure_ascii=False, indent=2), '```']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=Path(__file__).parent/'exported_onnx')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent/'output')
    parser.add_argument('--threads', type=thread_counts, default=thread_counts('1,4'))
    parser.add_argument('--warmup', type=nonnegative, default=8)
    parser.add_argument('--iters', type=positive, default=30)
    parser.add_argument('--warmup-heavy', type=nonnegative, default=2)
    parser.add_argument('--iters-heavy', type=positive, default=6)
    args = parser.parse_args(argv)
    def reject_constant(value):
        raise ValueError(f'Nonfinite JSON: {value}')
    manifest = json.loads((args.models_dir/'manifest.json').read_text(), parse_constant=reject_constant)
    if manifest.get('schema_version') != 1 or not manifest.get('models'):
        raise ValueError('Unsupported or empty manifest')
    names = [m['name'] for m in manifest['models']]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model names')
    data = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), environment=environment(),
                config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                telemetry_start=telemetry(), export_manifest=manifest, models=[])
    # Manifest is authoritative; stale unlisted exports are explicitly recorded.
    listed = {m['filename'] for m in manifest['models']}
    data['unlisted_onnx_files'] = sorted(p.name for p in args.models_dir.glob('*.onnx') if p.name not in listed)
    for model in manifest['models']:
        path = args.models_dir/model['filename']
        if Path(model['filename']).name != model['filename'] or path.suffix != '.onnx':
            raise ValueError('Model filename must be a local .onnx basename')
        for threads in args.threads:
            row = dict(name=model['name'], threads=threads, status='error')
            session = None
            try:
                with path.open('rb') as f:
                    hasher = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1024 * 1024), b''):
                        hasher.update(chunk)
                    digest = hasher.hexdigest()
                if digest != model['sha256']:
                    raise ValueError('Model SHA256 mismatch; re-export or redeploy')
                size = path.stat().st_size/1024
                heavy = size > 20000
                warmup = args.warmup_heavy if heavy else args.warmup
                count = args.iters_heavy if heavy else args.iters
                opts = ort.SessionOptions()
                opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
                feed = make_feed(session, model['inputs'], np.random.default_rng(42))
                for output in session.run(None, feed):
                    if not np.isfinite(output).all():
                        raise ValueError('Nonfinite inference output')
                for _ in range(warmup):
                    session.run(None, feed)
                samples = []
                for _ in range(count):
                    start = time.perf_counter_ns()
                    session.run(None, feed)
                    samples.append((time.perf_counter_ns()-start)/1e6)
                p50, p95, p99 = np.percentile(samples, [50, 95, 99]).tolist()
                row.update(status='ok', size_kib=size, heavy=heavy, warmup=warmup, iterations=count,
                           validation_runs=1, mean_ms=float(np.mean(samples)), p50_ms=p50, p95_ms=p95,
                           p99_ms=p99, min_ms=min(samples), max_ms=max(samples), raw_ms=samples)
                print(f'{model["name"]}: threads={threads}, mean={row["mean_ms"]:.3f} ms', flush=True)
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
                print(f'{model["name"]}: {row["error"]}', flush=True)
            finally:
                del session
                gc.collect()
            data['models'].append(row)
    data['telemetry_end'] = telemetry()
    data['loop_estimates'] = estimates(data['models'], args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in [('rpi4b_results.json', json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n'),
                              ('RPI4B_REPORT.md', report(data))]:
        tmp = args.out_dir/(filename+'.tmp')
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(args.out_dir/filename)
    return int(any(r['status'] != 'ok' for r in data['models']))


if __name__ == '__main__':
    raise SystemExit(main())
