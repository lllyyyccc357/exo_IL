"""Offline bilateral Schmitt-trigger contact and gait phase annotation."""
from __future__ import annotations

from typing import Sequence
import numpy as np

from .schema import RawSyncSample


class FsrGaitLabeler:
    """Sum heel/toe force per foot; interpolate only complete observed cycles.

    Initial contact is unknown, not an artificial heel strike. Missing FSR
    resets contact state and prevents interpolation across the missing region.
    """

    def __init__(self, on_newton: float = 40.0,
                 off_newton: float = 20.0) -> None:
        if not np.isfinite([on_newton, off_newton]).all() or not (
            0 <= off_newton < on_newton
        ):
            raise ValueError('require 0 <= off < on')
        self.on_newton = on_newton
        self.off_newton = off_newton

    def label(self, samples: Sequence[RawSyncSample]) -> list[RawSyncSample]:
        """Return new samples with offline events, phase and validity."""
        n = len(samples)
        times = np.array([s.t_sample_ns for s in samples], dtype=np.int64)
        if n > 1 and (np.diff(times) <= 0).any():
            raise ValueError('sample timestamps must strictly increase')
        phase = np.zeros((n, 2))
        valid = np.zeros((n, 2), dtype=bool)
        hs = np.zeros((n, 2), dtype=bool)
        to = np.zeros((n, 2), dtype=bool)
        state: list[bool | None] = [None, None]
        previous: list[int | None] = [None, None]
        for i, sample in enumerate(samples):
            fsr = sample.evaluation_labels.get('fsr_newton')
            if fsr is None:
                state = [None, None]
                previous = [None, None]
                continue
            forces = np.asarray(fsr).reshape(2, 2).sum(axis=1)
            for leg in range(2):
                contact = state[leg]
                if contact is None:
                    state[leg] = bool(forces[leg] >= self.on_newton)
                elif not contact and forces[leg] >= self.on_newton:
                    hs[i, leg] = True
                    start = previous[leg]
                    if start is not None:
                        phase[start:i, leg] = (
                            (times[start:i] - times[start])
                            / (times[i] - times[start])
                        )
                        valid[start:i, leg] = True
                    previous[leg] = i
                    state[leg] = True
                elif contact and forces[leg] <= self.off_newton:
                    to[i, leg] = True
                    state[leg] = False
        result = []
        for i, sample in enumerate(samples):
            labels = dict(sample.evaluation_labels)
            labels.update(phase=phase[i], phase_valid=valid[i],
                          heel_strike=hs[i], toe_off=to[i])
            result.append(RawSyncSample(
                sample.t_sample_ns, sample.t_arrival_ns,
                sample.controller_inputs, labels,
            ))
        return result


def attach_offline_fsr(trial_dir: str, timestamps_ns: Sequence[int],
                       forces_newton: Sequence[Sequence[float]],
                       max_offset_ns: int = 5_000_000) -> None:
    """Attach calibrated FSR in the trial's host monotonic clock domain.

    This is an offline operation. Nearest timestamp matching is bounded by
    max_offset_ns; unmatched samples remain unlabeled. The sidecar is bound
    into metadata by SHA-256 and never changes recorded controller inputs.
    Call only after acquisition has closed the trial.
    """
    import json
    from pathlib import Path
    from .collector import sha256_file
    from .export import load_recorded_trial
    from .schema import timestamp

    root = Path(trial_dir)
    load_recorded_trial(root)
    for stamp in timestamps_ns:
        timestamp(stamp)
    timestamp(max_offset_ns)
    times = np.asarray(timestamps_ns, dtype=np.int64)
    forces = np.asarray(forces_newton, dtype=float)
    if (times.ndim != 1 or not len(times)
            or forces.shape != (len(times), 4)
            or not np.isfinite(forces).all() or (forces < 0).any()
            or (np.diff(times) <= 0).any()):
        raise ValueError('expected increasing timestamps and finite [N,4] FSR')
    sidecar = root / 'offline_fsr.json'
    if sidecar.exists():
        raise FileExistsError('offline FSR already attached')
    sidecar.write_text(json.dumps({
        'timestamps_ns': times.tolist(), 'forces_newton': forces.tolist(),
        'max_offset_ns': max_offset_ns,
    }, allow_nan=False) + '\n')
    metadata_path = root / 'metadata.json'
    meta = json.loads(metadata_path.read_text())
    meta['user_metadata']['offline_fsr_sha256'] = sha256_file(sidecar)
    temporary = root / 'metadata.json.tmp'
    temporary.write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
    temporary.replace(metadata_path)
    (root / 'metadata.sha256').write_text(sha256_file(metadata_path) + '\n')
