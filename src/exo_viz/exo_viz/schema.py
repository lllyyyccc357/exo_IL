"""Wire contract: SI units, monotonic host nanoseconds, JSON only.

Unknown nested fields are preserved for forward-compatible diagnostics. Missing
channels stay explicitly invalid. Sender clocks need not match the laptop clock.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
import threading
import time


def imu_defaults():
    return dict(acc_mps2=[0., 0., 0.], gyro_rads=[0., 0., 0.], pitch_deg=0.,
                roll_deg=0., hz=0., age_ms=0., valid=False)


def motor_defaults():
    return dict(pos_rad=0., vel_rads=0., torque_nm=0., temp_c=0., fault=0,
                mode='unknown', valid=False, age_ms=0., temp_valid=False, fault_valid=False)


def _merge(default, incoming):
    if not isinstance(incoming, dict):
        raise ValueError('channel must be a JSON object')
    result = deepcopy(default)
    for key, value in incoming.items():
        result[key] = (_merge(result[key], value) if isinstance(result.get(key), dict)
                       else deepcopy(value))
    return result


MAX_JSON_DEPTH = 16
MAX_NUMBER = float.fromhex('0x1.fffffffffffffp+1023')


def _finite(value):
    # Bound depth before dataclass conversion or copying can recurse.
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, (dict, list, tuple)):
            if depth >= MAX_JSON_DEPTH:
                raise ValueError('JSON nesting exceeds 16 levels')
            if isinstance(item, dict):
                if any(not isinstance(k, str) for k in item):
                    raise ValueError('JSON object keys must be strings')
                item = item.values()
            pending.extend((v, depth + 1) for v in item)
        elif type(item) in (int, float):
            if not -MAX_NUMBER <= item <= MAX_NUMBER:
                raise ValueError('nonfinite or out-of-range telemetry value')


def safe_json_loads(text):
    try:
        if isinstance(text, (bytes, bytearray)):
            text = text.decode('utf-8')
        depth, quoted, escaped = 0, False, False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif ord(char) == 92:
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in '[{':
                depth += 1
                if depth > MAX_JSON_DEPTH:
                    raise ValueError('JSON nesting exceeds 16 levels')
            elif char in ']}':
                depth -= 1
        value = json.loads(text)
        _finite(value)
        return value
    except (OverflowError, RecursionError, ValueError, TypeError) as exc:
        raise ValueError('invalid telemetry JSON: ' + str(exc)) from exc


@dataclass
class TelemetryPacket:
    seq: int = 0
    t_host_ns: int = 0
    source_host: str = 'unknown'
    mode: str = 'live'
    imu_left: dict = field(default_factory=imu_defaults)
    imu_right: dict = field(default_factory=imu_defaults)
    motors: dict = field(default_factory=lambda: dict(left=motor_defaults(), right=motor_defaults(),
                                                      can_iface='can0', can_rx_fps=0., can_errors=0, motor_type='rs01'))
    gamepad: dict = field(default_factory=lambda: dict(axes=[], buttons=[], request=False,
                         revoke=False, estop=False, connected=False, device_name='', age_ms=0.))
    camera: dict = field(default_factory=lambda: dict(enabled=True, fps=0., width=0, height=0, frame_id=-1,
                                                     dropped=0, age_ms=0.))
    hud: dict = field(default_factory=lambda: dict(state='UNKNOWN', lead_leg='none',
                  stair_score=0., prompt_title='Waiting for telemetry', prompt_text='', alert_level='info'))

    recording: dict = field(default_factory=lambda: dict(active=False, trial_id='', duration_s=0., frames=0, event='', event_seq=0, event_trial_id=''))

    def __post_init__(self):
        for name in ('seq', 't_host_ns'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(name + ' must be a nonnegative integer')
        if not isinstance(self.source_host, str) or not self.source_host:
            raise ValueError('source_host must be nonempty')
        if self.mode not in ('live', 'mock', 'raw', 'ros2', 'replay'):
            raise ValueError('unsupported telemetry mode')
        _finite(vars(self))
        # Normalize partial channels while preserving extension fields.
        defaults = {f.name: f.default_factory() for f in self.__dataclass_fields__.values()
                    if f.name in ('imu_left', 'imu_right', 'motors', 'gamepad', 'camera', 'hud', 'recording')}
        for name, default in defaults.items():
            setattr(self, name, _merge(default, getattr(self, name)))
        self.validate()

    def validate(self):
        if any(type(v) is not int or v < 0 for v in (self.seq, self.t_host_ns)):
            raise ValueError('seq and t_host_ns must be nonnegative integers')
        if self.mode not in ('live', 'mock', 'raw', 'ros2', 'replay'):
            raise ValueError('unsupported telemetry mode')
        if not isinstance(self.source_host, str) or not self.source_host:
            raise ValueError('source_host must be nonempty')
        _finite(vars(self))
        data = asdict(self)
        _finite(data)
        def number(value):
            return type(value) in (int, float) and math.isfinite(value)
        def check_fields(values, fields):
            for key in fields:
                if not number(values[key]):
                    raise ValueError('invalid numeric field ' + key)
        for imu in (self.imu_left, self.imu_right):
            for key in ('acc_mps2', 'gyro_rads'):
                v = imu[key]
                if not isinstance(v, list) or len(v) != 3 or not all(map(number, v)):
                    raise ValueError(key + ' needs three finite numbers')
            check_fields(imu, ('pitch_deg', 'roll_deg', 'hz', 'age_ms'))
            if type(imu['valid']) is not bool or min(imu['hz'], imu['age_ms']) < 0:
                raise ValueError('invalid IMU status')
        for side in ('left', 'right'):
            m = self.motors[side]
            check_fields(m, ('pos_rad', 'vel_rads', 'torque_nm', 'temp_c', 'fault', 'age_ms'))
            if type(m['valid']) is not bool or m['age_ms'] < 0:
                raise ValueError('invalid motor validity')
        if not isinstance(self.motors['motor_type'], str):
            raise ValueError('invalid motor_type')
        r = self.recording
        if (type(r['active']) is not bool or type(r['frames']) is not int or r['frames'] < 0
                or not number(r['duration_s']) or r['duration_s'] < 0
                or type(r['event_seq']) is not int or r['event_seq'] < 0
                or not isinstance(r['event_trial_id'], str)
                or not isinstance(r['trial_id'], str) or not isinstance(r['event'], str)):
            raise ValueError('invalid recording status')
        check_fields(self.motors, ('can_rx_fps', 'can_errors'))
        if not isinstance(self.gamepad['axes'], list) or not all(map(number, self.gamepad['axes'])):
            raise ValueError('invalid axes')
        if not isinstance(self.gamepad['buttons'], list) or any(type(v) not in (int, bool) for v in self.gamepad['buttons']):
            raise ValueError('invalid buttons')
        for key in ('request', 'revoke', 'estop', 'connected'):
            if type(self.gamepad[key]) is not bool:
                raise ValueError('invalid gamepad flag')
        if type(self.camera['enabled']) is not bool:
            raise ValueError('invalid camera enabled')
        check_fields(self.camera, ('fps', 'width', 'height', 'frame_id', 'dropped', 'age_ms'))
        for key in ('width', 'height', 'dropped'):
            if type(self.camera[key]) is not int or self.camera[key] < 0:
                raise ValueError('invalid camera ' + key)
        if type(self.camera['frame_id']) is not int or self.camera['frame_id'] < -1 or self.camera['fps'] < 0:
            raise ValueError('invalid camera frame/fps')
        if min(self.motors['can_rx_fps'], self.motors['can_errors']) < 0:
            raise ValueError('invalid CAN metrics')
        for values in (self.camera, self.gamepad):
            if not number(values['age_ms']) or values['age_ms'] < 0:
                raise ValueError('invalid age')
        for key in ('state', 'lead_leg', 'prompt_title', 'prompt_text', 'alert_level'):
            if not isinstance(self.hud[key], str):
                raise ValueError('invalid HUD text')
        check_fields(self.hud, ('stair_score',))
        if 'jpeg_b64' in self.camera and not isinstance(self.camera['jpeg_b64'], str):
            raise ValueError('jpeg_b64 must be base64 text')
        self.hud['alert_level'] = self.hud['alert_level'].lower()
        json.dumps(data, allow_nan=False)
        return self

    def to_dict(self):
        self.validate()
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), separators=(',', ':'), allow_nan=False)

    @classmethod
    def from_dict(cls, data):
        try:
            _finite(data)
        except (OverflowError, RecursionError, ValueError, TypeError) as exc:
            raise ValueError('invalid telemetry values') from exc
        if not isinstance(data, dict):
            raise ValueError('packet must be an object')
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError('unknown packet fields: ' + ', '.join(sorted(unknown)))
        try:
            return cls(**data)
        except (OverflowError, RecursionError, ValueError, TypeError) as exc:
            raise ValueError('invalid telemetry packet: ' + str(exc)) from exc

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(safe_json_loads(text))


class TelemetryHistory:
    """Bounded, thread-safe snapshots; freshness uses local receipt age + source age."""
    def __init__(self, max_points=600, stale_ms=500.):
        if max_points < 2 or not math.isfinite(stale_ms) or stale_ms <= 0:
            raise ValueError('invalid history configuration')
        self.max_points, self.stale_ms = max_points, stale_ms
        self._points = deque(maxlen=max_points)
        self._receipts = deque(maxlen=max_points)
        self._lock = threading.RLock()
        self.total = 0
        self.generation = 0
        self.epoch = 0

    def append(self, packet, received_ns=None):
        data = packet.to_dict() if isinstance(packet, TelemetryPacket) else TelemetryPacket.from_dict(packet).to_dict()
        with self._lock:
            self._points.append(data)
            self._receipts.append(time.monotonic_ns() if received_ns is None else received_ns)
            self.total += 1
            self.generation += 1

    def clear(self):
        with self._lock:
            self.epoch += 1
            self._points.clear()
            self._receipts.clear()
            self.generation += 1

    @property
    def latest(self):
        with self._lock:
            return deepcopy(self._points[-1]) if self._points else None

    def snapshot(self):
        with self._lock:
            return deepcopy(list(self._points))

    def stats(self, now_ns=None, recorded=False):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self._lock:
            times = ([p['t_host_ns'] for p in self._points] if recorded else list(self._receipts))
            if recorded and times:
                now_ns = times[-1]
            latest = self._points[-1] if self._points else None
            gaps = [(b-a)/1e6 for a, b in zip(times, times[1:])]
            age = max(0., (now_ns-times[-1])/1e6) if times else None
            # Include silence in the rate calculation, so an unplugged sender decays.
            span = (max(now_ns, times[-1])-times[0])/1e9 if times else 0
            rate = (len(times)-1)/span if span > 0 and len(times) > 1 else 0.
            channels = {}
            if latest:
                values = {'imu_left': latest['imu_left'], 'imu_right': latest['imu_right'],
                          'motor_left': latest['motors']['left'], 'motor_right': latest['motors']['right'],
                          'gamepad': latest['gamepad'], 'camera': latest['camera']}
                for key, value in values.items():
                    valid = value.get('valid', value.get('connected', value.get('enabled', True) and value.get('frame_id', -1) >= 0))
                    source_age = value.get('age_ms', 0.) + age
                    channels[key] = dict(age_ms=source_age, valid=valid,
                                         stale=not valid or source_age > self.stale_ms)
            return dict(packet_hz=rate, max_gap_ms=max(gaps + ([age] if age is not None else [0.])),
                        latest_age_ms=age, stale=age is None or age > self.stale_ms,
                        count=len(times), total=self.total, channels=channels,
                        source_host=latest['source_host'] if latest else None,
                        mode=latest['mode'] if latest else 'waiting')
