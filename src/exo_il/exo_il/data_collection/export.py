"""Integrity validation, offline labeling and leakage-free manifest export."""
from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..adapters.log_io import TrialLogReader
from ..contracts import ObservationSnapshot, freeze
from ..data.splits import SubjectSceneSplitter, TrialKey
from .camera import CameraVideo
from .sensor_csv import STREAMS
from .collector import sample_statistics, sha256_file
from .labeler import FsrGaitLabeler
from .schema import (OFFLINE_KEYS, RawSyncSample, RokidFrameRecord,
                     TrialCollectionMeta)


@dataclass(frozen=True)
class RecordedTrial:
    """Immutable identity and snapshots compatible with all three stages."""

    trial_id: str
    subject_id: str
    stair_id: str
    name: str
    snapshots: tuple[ObservationSnapshot, ...]
    duration_ns: int
    labels: Mapping[str, Any]
    rokid_frames: tuple[RokidFrameRecord, ...]
    statistics: Mapping[str, Any]
    camera: CameraVideo | None = None


def load_recorded_trial(trial_dir: str | Path) -> RecordedTrial:
    """Verify every artifact and reference before generating offline labels."""
    root = Path(trial_dir)
    reader = TrialLogReader(root, extra_forbidden_keys=OFFLINE_KEYS)
    if not reader.verify_integrity():
        raise ValueError(f'samples SHA-256 mismatch: {root}')
    if (root / 'metadata.sha256').read_text().strip() != sha256_file(
        root / 'metadata.json'
    ):
        raise ValueError('metadata SHA-256 mismatch')
    meta = reader.read_metadata()
    user = meta['user_metadata']
    protocol = TrialCollectionMeta(**{
        field.name: user[field.name] for field in fields(TrialCollectionMeta)
    })
    if meta['trial_id'] != protocol.trial_id:
        raise ValueError('trial identity mismatch')
    camera = CameraVideo.verify(root, user)
    if 'sensor_sha256' in user:
        for name, _ in STREAMS.values():
            path = root / name
            if path.is_symlink() or sha256_file(path) != user['sensor_sha256'].get(name):
                raise ValueError(f'{name} SHA-256 mismatch')
    last_camera_id = -1
    frames = []
    if protocol.with_rokid:
        frames_dir = root / 'rokid_frames'
        if frames_dir.is_symlink():
            raise ValueError('unsafe frame directory')
        index = root / 'rokid_index.jsonl'
        if sha256_file(index) != user['rokid_index_sha256']:
            raise ValueError('Rokid index SHA-256 mismatch')
        with index.open() as handle:
            for line in handle:
                frame = RokidFrameRecord(**json.loads(line))
                path = root / frame.rel_path
                resolved_frame = path.resolve()
                if (path.is_symlink()
                        or not resolved_frame.is_relative_to(root.resolve())
                        or resolved_frame.parent != frames_dir.resolve()):
                    raise ValueError('unsafe frame path')
                if (path.stat().st_size != frame.byte_size
                        or sha256_file(path) != frame.sha256):
                    raise ValueError('Rokid frame SHA-256 mismatch')
                frames.append(frame)
        actual = {p.name for p in (root / 'rokid_frames').iterdir()}
        if actual != {f'{f.frame_id}.webp' for f in frames}:
            raise ValueError('unindexed Rokid artifact')
    by_id = {f.frame_id: f for f in frames}
    if len(by_id) != len(frames):
        raise ValueError('duplicate frame ID')
    if any(b.t_arrival_ns <= a.t_arrival_ns
           for a, b in zip(frames, frames[1:])):
        raise ValueError('nonmonotonic frame arrivals')
    samples = []
    for rec in reader.iter_records():
        sample = RawSyncSample(rec.stream_timestamps_ns['sample'],
                               rec.t_arrival_ns, rec.controller_inputs,
                               rec.evaluation_labels)
        if rec.seq != len(samples):
            raise ValueError('noncontiguous sequence')
        ci = sample.controller_inputs
        if 'uvc_frame_id' in ci:
            fid = ci['uvc_frame_id']
            if (camera is None or type(fid) is not int
                    or not 0 <= fid < len(camera.receipts) or fid < last_camera_id
                    or camera.receipts[fid] != ci.get('vision_sample_ns')
                    or camera.receipts[fid] != ci['stream_receipt_ns']['image']
                    or camera.receipts[fid] > sample.t_arrival_ns):
                raise ValueError('invalid or noncausal camera reference')
            last_camera_id = fid
        elif camera is not None and ci.get('vision_valid'):
            raise ValueError('missing camera reference')
        if samples and (sample.t_arrival_ns <= samples[-1].t_arrival_ns
                        or sample.t_sample_ns <= samples[-1].t_sample_ns):
            raise ValueError('nonmonotonic sample/arrival timestamps')
        glasses = sample.controller_inputs.get('rokid', {})
        if 'frame_id' in glasses:
            frame = by_id.get(glasses['frame_id'])
            if frame is None or frame.t_arrival_ns > sample.t_arrival_ns:
                raise ValueError('missing or noncausal Rokid reference')
            for key in ('sha256', 'rel_path', 't_sample_ns', 't_arrival_ns'):
                if glasses.get(key) != getattr(frame, key):
                    raise ValueError('Rokid reference does not match index')
            age = (sample.t_arrival_ns - frame.t_sample_ns) * 1e-9
            if abs(glasses.get('frame_age_s', -1) - age) > 1e-6:
                raise ValueError('incorrect Rokid frame age')
        elif glasses.get('valid', False):
            raise ValueError('valid Rokid observation without a frame')
        samples.append(sample)
    if len(samples) != meta['sample_count']:
        raise ValueError('sample count mismatch')
    sidecar = root / 'offline_fsr.json'
    expected_fsr = user.get('offline_fsr_sha256')
    if sidecar.exists() or expected_fsr is not None:
        if not expected_fsr or sha256_file(sidecar) != expected_fsr:
            raise ValueError('offline FSR SHA-256 mismatch')
        payload = json.loads(sidecar.read_text())
        times = np.asarray(payload['timestamps_ns'], dtype=np.int64)
        forces = np.asarray(payload['forces_newton'], dtype=float)
        offset = payload['max_offset_ns']
        if (times.ndim != 1 or not len(times)
                or (np.diff(times) <= 0).any() or (times < 0).any()
                or forces.shape != (len(times), 4)
                or not np.isfinite(forces).all() or (forces < 0).any()
                or type(offset) is not int or offset < 0):
            raise ValueError('invalid offline FSR sidecar')
        aligned = []
        for sample in samples:
            position = int(np.searchsorted(times, sample.t_sample_ns))
            candidates = {max(0, position - 1), min(len(times) - 1, position)}
            nearest = min(
                candidates,
                key=lambda i: abs(int(times[i]) - sample.t_sample_ns),
            )
            labels = dict(sample.evaluation_labels)
            labels.pop('fsr_newton', None)
            if abs(int(times[nearest]) - sample.t_sample_ns) <= offset:
                labels['fsr_newton'] = forces[nearest]
            aligned.append(RawSyncSample(sample.t_sample_ns,
                                         sample.t_arrival_ns,
                                         sample.controller_inputs, labels))
        samples = aligned
    labeled = FsrGaitLabeler().label(samples)
    is_stair = protocol.scenario in ('left_lead_stair', 'right_lead_stair')
    snapshots = []
    decoded_frames = {}
    for sample in labeled:
        labels = dict(sample.evaluation_labels)
        labels.setdefault('stair_motion', is_stair)
        ctrl = dict(sample.controller_inputs, source_kind='recorded')
        glasses = ctrl.get('rokid', {})
        if camera is None and 'frame_id' in glasses and glasses.get('valid', True):
            from .images import decode_webp
            frame_id = glasses['frame_id']
            if frame_id not in decoded_frames:
                decoded_frames[frame_id] = decode_webp(root / by_id[frame_id].rel_path)
            ctrl['vision_image'] = decoded_frames[frame_id]
            ctrl['vision_valid'] = True
            ctrl['vision_sample_ns'] = glasses['t_sample_ns']
        snapshots.append(ObservationSnapshot(
            sample.t_arrival_ns, ctrl, labels,
        ))
    start = samples[0].t_arrival_ns if samples else 0
    end = samples[-1].t_arrival_ns if samples else start
    scenario = {'approach_turn_left': 'left_turn',
                'approach_turn_right': 'right_turn'}.get(protocol.scenario,
                                                       protocol.scenario)
    labels = {
        'scenario': scenario, 'is_stair': is_stair,
        'lead': {'left': 0, 'right': 1, 'none': None}[protocol.lead_leg],
        'first_step_ns': start if is_stair else None,
        'stop_turn_intervals_ns': ([[start, end + 1]] if protocol.scenario in (
            'approach_stop', 'approach_turn_left',
            'approach_turn_right', 'pass_by'
        ) else []),
    }
    stats = sample_statistics(samples, [f.t_arrival_ns for f in frames])
    if 'sensor_counts' in user:
        stats['sensor_counts'] = user['sensor_counts']
    if 'camera_frame_count' in user:
        times = camera.receipts if camera else ()
        stats.update(camera_frame_count=len(times),
                     camera_dropped_frames=user['camera_dropped_frames'],
                     camera_fps=((len(times) - 1) * 1e9 / (times[-1] - times[0])
                                 if len(times) > 1 else 0.0))
    return RecordedTrial(protocol.trial_id, protocol.subject_id,
                         protocol.stair_id, protocol.scenario,
                         tuple(snapshots), end - start, freeze(labels),
                         tuple(frames), freeze(stats), camera)


def discover_trials(dataset_root: str | Path) -> list[Path]:
    """Find complete or interrupted trial metadata deterministically."""
    root = Path(dataset_root)
    paths = sorted(p.parent for p in root.rglob('metadata.json'))
    if not paths:
        raise ValueError(f'no trials found: {root}')
    return paths


def export_training_manifest(dataset_root: str | Path,
                             out_manifest_path: str | Path) -> dict[str, Any]:
    """Validate, label and split connected subject/scene groups.

    No split is invented when fewer than three independent components exist.
    Trial IDs must be globally unique for distinct training/cache identities.
    """
    root = Path(dataset_root).resolve()
    entries = {}
    keys = []
    for path in discover_trials(root):
        trial = load_recorded_trial(path)
        if trial.trial_id in entries:
            raise ValueError('trial_id must be globally unique for training')
        key = TrialKey(trial.subject_id, trial.stair_id, trial.trial_id)
        keys.append(key)
        entries[trial.trial_id] = {
            'trial_id': trial.trial_id, 'subject_id': trial.subject_id,
            'stair_id': trial.stair_id, 'path': str(path.relative_to(root)),
            'samples_sha256': sha256_file(path / 'samples.jsonl'),
            'metadata_sha256': sha256_file(path / 'metadata.json'),
            'sample_count': len(trial.snapshots),
            'phase_valid_count': int(sum(
                sum(s.evaluation_labels['phase_valid'])
                for s in trial.snapshots
            )),
        }
    splits = SubjectSceneSplitter().split(keys)
    SubjectSceneSplitter.validate(splits)
    manifest = {
        'schema_version': 'exo_il.collection_manifest.v1',
        'dataset_root': str(root),
        'labeler': {'on_newton': 40, 'off_newton': 20},
        'training_contract_note': (
            'Stage1/3 preserve measured toe-off and combine phase_valid with '
            'IMU validity for phase-dependent supervision.'
        ),
        'splits': {('val' if name == 'validation' else name):
                   [entries[key.trial] for key in values]
                   for name, values in splits.items()},
    }
    output = Path(out_manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest
