"""Collection contracts: monotonic ns, m/s², rad/s, radians and N m."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any
import re
import json

import numpy as np

from ..contracts import freeze, ns
from ..adapters.log_io import _assert_clean_controller_inputs, _to_jsonable

SCENARIO_TYPES = (
    'left_lead_stair', 'right_lead_stair', 'approach_stop',
    'approach_turn_left', 'approach_turn_right', 'pass_by',
    'occlusion_perturbation', 'handheld_revoke_recover', 'level_walk',
)
OFFLINE_KEYS = frozenset({
    'phase', 'phase_valid', 'heel_strike', 'toe_off', 'teacher',
    'reference_video_frame_id', 'stair_motion',
})


def identifier(value: str) -> None:
    """Reject unsafe or ambiguous path components."""
    if (not isinstance(value, str)
            or not re.fullmatch(r'[A-Za-z0-9_-]+', value)):
        raise ValueError('IDs must contain only ASCII letters, digits, _ or -')


def timestamp(value: int) -> None:
    """Require nonnegative signed int64 nanoseconds."""
    if ns(value) < 0:
        raise ValueError('negative monotonic timestamp')


@dataclass(frozen=True)
class TrialCollectionMeta:
    """Immutable collection protocol and participant identifiers."""

    subject_id: str
    stair_id: str
    trial_id: str
    scenario: str
    lead_leg: str = 'none'
    sample_rate_hz: float = 100.0
    platform: str = 'rpi4b_ubuntu24_jazzy'
    with_rokid: bool = False
    notes: str = ''

    def __post_init__(self) -> None:
        for value in (self.subject_id, self.stair_id, self.trial_id):
            identifier(value)
        if self.scenario not in SCENARIO_TYPES:
            raise ValueError('unknown scenario')
        if self.lead_leg not in ('left', 'right', 'none'):
            raise ValueError('lead_leg must be left, right or none')
        expected = {'left_lead_stair': 'left', 'right_lead_stair': 'right'}
        if (self.scenario in expected
                and self.lead_leg != expected[self.scenario]):
            raise ValueError('scenario and lead_leg disagree')
        if (isinstance(self.sample_rate_hz, bool)
                or not np.isfinite(self.sample_rate_hz)
                or not 0 < self.sample_rate_hz <= 1000):
            raise ValueError('sample rate must be finite in (0, 1000]')
        # Keep existing trial metadata readable without rewriting its checksums.
        if self.platform not in ('rpi4b_ubuntu24_jazzy', 'rpi5_ubuntu24_jazzy'):
            raise ValueError('unsupported platform')
        if (not isinstance(self.notes, str)
                or type(self.with_rokid) is not bool):
            raise TypeError('notes must be str and with_rokid must be bool')


@dataclass(frozen=True)
class RokidFrameRecord:
    """WebP artifact with conservative host request-time sample estimate."""

    frame_id: str
    t_request_ns: int
    t_sample_ns: int
    t_arrival_ns: int
    width: int
    height: int
    byte_size: int
    rel_path: str
    sha256: str
    valid: bool = True
    device_battery_pct: float | None = None
    sample_time_basis: str = 'host_request_estimate'

    def __post_init__(self) -> None:
        identifier(self.frame_id)
        for value in (self.t_request_ns, self.t_sample_ns, self.t_arrival_ns):
            timestamp(value)
        if max(self.t_request_ns, self.t_sample_ns) > self.t_arrival_ns:
            raise ValueError('frame timestamp exceeds arrival')
        for value in (self.width, self.height, self.byte_size):
            if type(value) is not int or value <= 0:
                raise ValueError('dimensions/byte_size need positive ints')
        if self.rel_path != f'rokid_frames/{self.frame_id}.webp':
            raise ValueError('invalid frame relative path')
        if not re.fullmatch('[0-9a-f]{64}', self.sha256):
            raise ValueError('invalid SHA-256')
        if type(self.valid) is not bool:
            raise TypeError('valid must be bool')
        if self.device_battery_pct is not None and not (
            np.isfinite(self.device_battery_pct)
            and 0 <= self.device_battery_pct <= 100
        ):
            raise ValueError('invalid battery percentage')


@dataclass(frozen=True)
class RawSyncSample:
    """Isolated sample; IMU [left,right] × [ax,ay,az,gx,gy,gz]."""

    t_sample_ns: int
    t_arrival_ns: int
    controller_inputs: Mapping[str, Any]
    evaluation_labels: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        timestamp(self.t_sample_ns)
        timestamp(self.t_arrival_ns)
        if self.t_sample_ns > self.t_arrival_ns:
            raise ValueError('sample exceeds arrival')
        if not isinstance(self.controller_inputs, Mapping) or not isinstance(
            self.evaluation_labels, Mapping
        ):
            raise TypeError('sample payloads must be mappings')
        _assert_clean_controller_inputs(self.controller_inputs)
        _assert_clean_controller_inputs(self.controller_inputs, OFFLINE_KEYS)
        for values in (self.controller_inputs, self.evaluation_labels):
            json.dumps(_to_jsonable(values), allow_nan=False)
        if 'vision_sample_ns' in self.controller_inputs:
            visual_time = self.controller_inputs['vision_sample_ns']
            timestamp(visual_time)
            if visual_time > self.t_arrival_ns:
                raise ValueError('vision sample exceeds arrival')
        for key, shape in (('imu', (2, 6)), ('encoder_rad', (2,)),
                           ('torque_nm', (2,))):
            if key in self.controller_inputs:
                arr = np.asarray(self.controller_inputs[key], dtype=float)
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ValueError(f'invalid {key}: expected finite {shape}')
        if 'fsr_newton' in self.evaluation_labels:
            fsr = np.asarray(self.evaluation_labels['fsr_newton'], dtype=float)
            if (fsr.shape != (4,) or not np.isfinite(fsr).all()
                    or (fsr < 0).any()):
                raise ValueError('FSR needs four nonnegative newton values')
        for key in ('controller_inputs', 'evaluation_labels'):
            object.__setattr__(self, key, freeze(getattr(self, key)))
