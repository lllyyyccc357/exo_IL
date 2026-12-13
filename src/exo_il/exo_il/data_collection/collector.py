"""Crash-safe synchronized collection and artifact statistics."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
import shutil
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from ..adapters.log_io import SynchronizedTrialLogger
from .schema import OFFLINE_KEYS, RawSyncSample, TrialCollectionMeta
from .camera import CameraRecorder, INDEX, VIDEO
from .sensor_csv import SensorCsv
from .sources import Ros2JazzySource, SensorSource


def sha256_file(path: Path) -> str:
    """Hash a file with bounded memory."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sample_statistics(samples: Sequence[RawSyncSample],
                      frame_times: Sequence[int]) -> dict[str, Any]:
    """Compute rates from elapsed timestamps, not nominal configuration."""
    n = len(samples)
    elapsed = ((samples[-1].t_sample_ns - samples[0].t_sample_ns) * 1e-9
               if n > 1 else 0.0)
    ages = [float(s.controller_inputs['rokid']['frame_age_s'])
            for s in samples
            if 'frame_age_s' in s.controller_inputs.get('rokid', {})]
    missing = {}
    for name in ('imu', 'vision', 'rokid'):
        present = sum(bool(s.controller_inputs.get('rokid', {}).get(
                          'valid', False))
                      if name == 'rokid' else
                      bool(s.controller_inputs.get(f'{name}_valid', False))
                      for s in samples)
        missing[f'{name}_missing_rate'] = 1 - present / n if n else 1.0
    frame_elapsed = ((max(frame_times) - min(frame_times)) * 1e-9
                     if len(frame_times) > 1 else 0.0)
    return dict(
        sample_count=n, sample_rate_hz=(n - 1) / elapsed if elapsed else 0.0,
        **missing,
        rokid_frame_age_s={
            f'p{p}': float(np.percentile(ages, p)) if ages else None
            for p in (50, 95, 99)
        },
        rokid_fps=((len(frame_times) - 1) / frame_elapsed
                   if frame_elapsed else 0.0),
        rokid_frame_count=len(frame_times),
        rokid_dropped_frames=max((
            int(s.controller_inputs.get('rokid', {}).get('dropped_frames', 0))
            for s in samples
        ), default=0),
    )


class TrialDataCollector:
    """Record one trial; never overwrite an existing trial directory.

    KeyboardInterrupt/SIGINT and exceptions propagate after finalization with
    a checksum-valid partial trial with status and error metadata.
    """

    def __init__(self, out_dir: str | Path, metadata: TrialCollectionMeta,
                 source: SensorSource,
                 rokid_source: SensorSource | None = None) -> None:
        self.metadata, self.source = metadata, source
        self.rokid_source = rokid_source
        if rokid_source is not None and not metadata.with_rokid:
            raise ValueError('Rokid source requires with_rokid metadata')
        self.trial_dir = (Path(out_dir) / metadata.subject_id
                          / metadata.stair_id / metadata.trial_id)

    def record(self, duration_s: float) -> Path:
        """Acquire for a finite duration and finalize every owned resource."""
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('duration_s must be positive finite')
        self.trial_dir.mkdir(parents=True, exist_ok=False)
        logger = SynchronizedTrialLogger(
            self.trial_dir, trial_id=self.metadata.trial_id,
            metadata=asdict(self.metadata), extra_forbidden_keys=OFFLINE_KEYS,
        )
        samples: list[RawSyncSample] = []
        frame_times: list[int] = []
        frame_ids: set[str] = set()
        sources = [self.source] + ([self.rokid_source]
                                   if self.rokid_source is not None else [])
        index = None
        camera = None
        sensor_csv = None
        status, error = 'complete', ''
        original_error = None

        def drain() -> None:
            """Persist artifacts before samples can reference their IDs."""
            for source in sources:
                for frame, payload in source.drain_frames():
                    if not self.metadata.with_rokid:
                        raise ValueError('unexpected Rokid frames')
                    if frame.frame_id in frame_ids:
                        raise ValueError('duplicate frame ID')
                    digest = hashlib.sha256(payload).hexdigest()
                    if (len(payload) != frame.byte_size
                            or digest != frame.sha256):
                        raise ValueError('frame content mismatch')
                    path = self.trial_dir / frame.rel_path
                    temporary = path.with_suffix('.tmp')
                    committed = False
                    offset = index.tell()
                    try:
                        temporary.write_bytes(payload)
                        os.replace(temporary, path)
                        committed = True
                        index.write(json.dumps(asdict(frame), allow_nan=False) + '\n')
                        index.flush()
                    except BaseException:
                        temporary.unlink(missing_ok=True)
                        if committed:
                            path.unlink(missing_ok=True)
                        index.seek(offset)
                        index.truncate()
                        raise
                    frame_ids.add(frame.frame_id)
                    frame_times.append(frame.t_arrival_ns)

        try:
            if isinstance(self.source, Ros2JazzySource):
                camera = CameraRecorder(self.trial_dir)
                self.source.camera = camera
                sensor_csv = SensorCsv(self.trial_dir)
                self.source.sensor_csv = sensor_csv
            if self.metadata.with_rokid:
                (self.trial_dir / 'rokid_frames').mkdir()
                index = (self.trial_dir / 'rokid_index.jsonl').open('w')
            for source in sources:
                source.start()
            realtime = self.source.realtime or self.rokid_source is not None
            origin = time.monotonic_ns() if realtime else 0
            period = round(1e9 / self.metadata.sample_rate_hz)
            count = int(np.ceil(duration_s * self.metadata.sample_rate_hz))
            for tick in range(count):
                if camera is not None and tick % max(1, round(self.metadata.sample_rate_hz)) == 0:
                    if shutil.disk_usage(self.trial_dir).free < 1024**3:
                        raise OSError('less than 1 GiB free, stopping recording')
                scheduled = origin + tick * period
                if realtime:
                    delay = (scheduled - time.monotonic_ns()) * 1e-9
                    if delay > 0:
                        time.sleep(delay)
                    stamp = time.monotonic_ns()
                else:
                    stamp = scheduled
                sample = self.source.sample(stamp)
                if self.rokid_source is not None:
                    glasses = self.rokid_source.sample(stamp)
                    sample = RawSyncSample(
                        sample.t_sample_ns,
                        max(sample.t_arrival_ns, glasses.t_arrival_ns),
                        dict(sample.controller_inputs,
                             **glasses.controller_inputs),
                        sample.evaluation_labels,
                    )
                drain()
                logger.record(sample.t_arrival_ns, sample.controller_inputs,
                              sample.evaluation_labels,
                              stream_timestamps_ns={
                                  'sample': sample.t_sample_ns,
                              })
                # Keep scalar statistics only, never retain camera payloads.
                summary = {
                    key: sample.controller_inputs.get(key, False)
                    for key in ('imu_valid', 'vision_valid')
                }
                glasses = sample.controller_inputs.get('rokid', {})
                summary['rokid'] = {
                    key: glasses[key] for key in ('valid', 'frame_age_s',
                                                'dropped_frames')
                    if key in glasses
                }
                samples.append(RawSyncSample(
                    sample.t_sample_ns, sample.t_arrival_ns, summary,
                ))
        except KeyboardInterrupt as exc:
            original_error = exc
            status, error = 'interrupted', f'{type(exc).__name__}: {exc}'
            raise
        except BaseException as exc:
            original_error = exc
            status, error = 'failed', f'{type(exc).__name__}: {exc}'
            raise
        finally:
            try:
                for source in sources:
                    try:
                        source.close()
                    except Exception as exc:
                        if status == 'complete':
                            status = 'failed'
                        close_err = f'close: {exc}'
                        error = f'{error}; {close_err}' if error else close_err
                try:
                    try:
                        if camera is not None:
                            camera.close()
                    finally:
                        if sensor_csv is not None:
                            sensor_csv.close()
                    if sensor_csv is not None:
                        logger.extra_metadata['sensor_counts'] = sensor_csv.counts
                        logger.extra_metadata['sensor_sha256'] = {
                            name: sha256_file(self.trial_dir / name)
                            for name in sensor_csv.counts
                        }
                    if camera is not None:
                        logger.extra_metadata.update(
                            camera_frame_count=camera.count,
                            camera_dropped_frames=camera.dropped,
                        )
                        if camera.count:
                            for name in (VIDEO, INDEX):
                                logger.extra_metadata[name + '_sha256'] = sha256_file(
                                    self.trial_dir / name)
                    drain()
                except BaseException as exc:
                    status = 'failed'
                    error = f'{type(exc).__name__}: {exc}'
                    if original_error is not None:
                        error = f'{type(original_error).__name__}: {original_error}; drain: {error}'
                    else:
                        raise
            finally:
                if index is not None:
                    index.close()
                logger.extra_metadata.update(
                    status=status, error=error,
                    statistics=sample_statistics(samples, frame_times),
                )
                if self.metadata.with_rokid:
                    index_path = self.trial_dir / 'rokid_index.jsonl'
                    if index_path.exists():
                        logger.extra_metadata['rokid_index_sha256'] = (
                            sha256_file(index_path)
                        )
                logger.close()
                metadata_path = self.trial_dir / 'metadata.json'
                (self.trial_dir / 'metadata.sha256').write_text(
                    sha256_file(metadata_path) + '\n', encoding='ascii',
                )
        return self.trial_dir
