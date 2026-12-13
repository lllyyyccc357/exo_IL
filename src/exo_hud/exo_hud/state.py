"""Validated display snapshot. This package never sends motor commands."""
from dataclasses import asdict, dataclass, fields, field
import math
import time
from typing import Mapping

STATES = {'IDLE', 'PREPARE', 'CONFIRM', 'ACTIVE', 'ASSIST', 'WITHDRAW', 'RECOVER', 'FAULT', 'ESTOP'}
STATE_ALIASES = {
    'STAIR_CLIMB': 'ASSIST', 'ARMED': 'CONFIRM', 'UNKNOWN': 'IDLE', 'WAITING': 'IDLE',
    'WALK': 'IDLE', 'LEVEL_WALK': 'IDLE', 'REVOKED': 'WITHDRAW', 'DISABLED': 'IDLE',
    'APPROACH': 'PREPARE', 'STAIR_APPROACH': 'PREPARE',
}
ACQUISITION_MODES = {'MOCK', 'RAW', 'ROS2', 'LIVE'}


def _state_name(value):
    if not isinstance(value, str):
        raise ValueError('state must be str')
    name = value.upper()
    return STATE_ALIASES.get(name, name)


@dataclass(frozen=True)
class ExoHudState:
    mode: str = 'IDLE'
    gate_state: str = 'IDLE'
    lead_leg: str = 'NONE'
    stair_score: float = 0.0
    intent_label: str = 'UNKNOWN'
    prompt_title: str = '待机 / Standby'
    prompt_text: str = '等待状态 / Waiting for status'
    alert_level: str = 'INFO'
    speak_tts: bool = False
    imu_left_pitch_deg: float = 0.0
    imu_right_pitch_deg: float = 0.0
    imu_ok: bool = False
    motor_left_torque_nm: float = 0.0
    motor_right_torque_nm: float = 0.0
    motor_left_pos_rad: float = 0.0
    motor_right_pos_rad: float = 0.0
    motors_enabled: bool = False
    can_ok: bool = False
    gamepad_request: bool = False
    gamepad_revoke: bool = False
    gamepad_estop: bool = False
    gamepad_connected: bool = False
    camera_fps: float = 0.0
    battery_pct: int | None = None
    timestamp_ns: int = field(default_factory=time.time_ns)
    source: str = 'unknown'
    recording: bool = False
    recording_trial_id: str = ''
    recording_duration_s: float = 0.0
    recording_frames: int = 0
    motor_type: str = ''

    def __post_init__(self):
        for name in ('mode', 'gate_state'):
            if getattr(self, name) not in STATES:
                raise ValueError(f'{name}: unsupported state')
        if self.lead_leg not in {'LEFT', 'RIGHT', 'NONE'}:
            raise ValueError('invalid lead_leg')
        if self.alert_level not in {'INFO', 'WARN', 'CRITICAL'}:
            raise ValueError('invalid alert_level')
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type is bool and type(value) is not bool:
                raise ValueError(f'{f.name} must be bool')
            if f.type is str and not isinstance(value, str):
                raise ValueError(f'{f.name} must be str')
            if f.type is float and (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)):
                raise ValueError(f'{f.name} must be finite numeric')
        if not 0 <= self.stair_score <= 1 or self.camera_fps < 0:
            raise ValueError('score must be 0..1 and fps nonnegative')
        if self.recording_duration_s < 0:
            raise ValueError('recording_duration_s must be nonnegative')
        if type(self.recording_frames) is not int or self.recording_frames < 0:
            raise ValueError('recording_frames must be nonnegative int')
        if type(self.timestamp_ns) is not int or not 0 <= self.timestamp_ns < 2**63:
            raise ValueError('timestamp_ns must be nonnegative int64')
        if self.battery_pct is not None and (type(self.battery_pct) is not int or not 0 <= self.battery_pct <= 100):
            raise ValueError('battery_pct must be integer 0..100 or null')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Normalize display enums; ARMED means CONFIRM, not active assistance.

        A mirror's ``state`` takes precedence over its acquisition ``mode``.
        Acquisition modes alone carry no controller state and display IDLE.
        Other unknown fields and unsupported enum values remain errors.
        """
        if not isinstance(data, Mapping):
            raise ValueError('HUD state must be an object')
        data = dict(data)
        state = data.pop('state', None)
        if state is not None:
            data['mode'] = _state_name(state)
            data.setdefault('gate_state', data['mode'])
        elif isinstance(data.get('mode'), str) and data['mode'].upper() in ACQUISITION_MODES:
            data['mode'] = data.get('gate_state', 'IDLE')
        for name in ('mode', 'gate_state'):
            if name in data:
                data[name] = _state_name(data[name])
        for name in ('lead_leg', 'alert_level'):
            if isinstance(data.get(name), str):
                data[name] = data[name].upper()
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'unknown HUD fields: {sorted(unknown)}')
        return cls(**data)

    @classmethod
    def from_telemetry_packet(cls, packet):
        """Accept flat mirrors, exo_viz hud envelopes or state/telemetry/data wrappers.

        Recognizes nested imu/motors/gamepad/vision and common gate aliases.
        Unknown telemetry metadata is ignored; recognized values are validated.
        """
        if not isinstance(packet, Mapping):
            raise ValueError('telemetry must be an object')
        data = packet
        for key in ('state', 'telemetry', 'data'):
            if isinstance(packet.get(key), Mapping):
                data = packet[key]
                break
        # exo_viz wire schema separates acquisition mode from HUD gate state.
        if 'hud' in data and isinstance(data['hud'], Mapping):
            hud = data['hud']
            state_name = _state_name(hud.get('state', hud.get('mode', 'IDLE')))
            out = {k: v for k, v in hud.items() if k in {f.name for f in fields(cls)}}
            out.update(mode=state_name,
                       gate_state=hud.get('gate_state', state_name),
                       lead_leg=str(hud.get('lead_leg', 'NONE')).upper(),
                       alert_level=str(hud.get('alert_level', 'INFO')).upper(),
                       timestamp_ns=data.get('t_host_ns', time.time_ns()),
                       source=data.get('source_host', 'exo_viz'))
            if isinstance(hud.get('state'), str) and hud['state'].upper() == 'UNKNOWN':
                out.update(prompt_title='等待 / Waiting', prompt_text='控制状态未知 / Controller state unknown')
            imus = [data.get('imu_' + side, {}) for side in ('left', 'right')]
            out['imu_ok'] = all(i.get('valid', False) and i.get('age_ms', 0) < 2000 for i in imus)
            for side, imu in zip(('left', 'right'), imus):
                out['imu_' + side + '_pitch_deg'] = imu.get('pitch_deg', 0.0)
            motors = data.get('motors', {})
            for side in ('left', 'right'):
                m = motors.get(side, {})
                for metric in ('torque_nm', 'pos_rad'):
                    out['motor_' + side + '_' + metric] = m.get(metric, 0.0)
            out['can_ok'] = (all(motors.get(side, {}).get('valid', False) and motors.get(side, {}).get('age_ms', 0) < 2000 for side in ('left', 'right')) and motors.get('can_errors', 0) == 0)
            out['motors_enabled'] = motors.get('enabled', False)
            out['motor_type'] = motors.get('motor_type', '')
            cls._recording_fields(data, out)
            for key in ('request', 'revoke', 'estop', 'connected'):
                out['gamepad_' + key] = data.get('gamepad', {}).get(key, False)
            out['camera_fps'] = data.get('camera', {}).get('fps', 0.0)
            return cls.from_dict(out)
        known = {f.name for f in fields(cls)}
        out = {k: v for k, v in data.items() if k in known}
        if 'state' in data:
            out['state'] = data['state']
        for old, new in {'t_ns': 'timestamp_ns', 't_now': 'timestamp_ns', 'gate': 'gate_state', 'intent': 'intent_label'}.items():
            if old in data and new not in out:
                out[new] = data[old]
        if 'gate_state' in out and 'mode' not in out:
            out['mode'] = out['gate_state']
        for group, mapping in {
            'imu': {'left_pitch_deg': 'imu_left_pitch_deg', 'right_pitch_deg': 'imu_right_pitch_deg', 'ok': 'imu_ok'},
            'motors': {'left_torque_nm': 'motor_left_torque_nm', 'right_torque_nm': 'motor_right_torque_nm', 'left_pos_rad': 'motor_left_pos_rad', 'right_pos_rad': 'motor_right_pos_rad', 'enabled': 'motors_enabled', 'can_ok': 'can_ok', 'motor_type': 'motor_type'},
            'gamepad': {k: 'gamepad_' + k for k in ('request', 'revoke', 'estop', 'connected')},
            'vision': {'stair_score': 'stair_score', 'camera_fps': 'camera_fps'},
        }.items():
            nested = data.get(group, {})
            if isinstance(nested, Mapping):
                out.update({new: nested[old] for old, new in mapping.items() if old in nested and new not in out})
        if 't_host_ns' in data and 'timestamp_ns' not in out:
            out['timestamp_ns'] = data['t_host_ns']
        out.setdefault('source', data.get('source_host', packet.get('source', 'telemetry')))
        cls._recording_fields(data, out)
        return cls.from_dict(out)

    @classmethod
    def _recording_fields(cls, data, out):
        recording = data.get('recording')
        if not isinstance(recording, Mapping):
            return
        # A wire recording object must not leak into the flat boolean field.
        out.pop('recording', None)
        # Copy only display fields; event_seq and other wire metadata are optional.
        for key, field_name in (('active', 'recording'), ('trial_id', 'recording_trial_id'),
                                ('duration_s', 'recording_duration_s'), ('frames', 'recording_frames')):
            if key in recording:
                out[field_name] = recording[key]
        event = recording.get('event', '')
        generic_titles = {'', '待机 / Standby', '等待 / Waiting', '状态 / Status', 'Waiting for telemetry'}
        generic_texts = {'', '等待状态 / Waiting for status', '控制状态未知 / Controller state unknown'}
        generic = (out.get('prompt_title', '') in generic_titles and
                   out.get('prompt_text', '') in generic_texts)
        # Use the same state/alias/acquisition-mode resolution as the final snapshot.
        resolved = cls.from_dict(out)
        if (event in ('started', 'stopped') and generic and
                resolved.mode not in ('ESTOP', 'FAULT') and
                resolved.alert_level == 'INFO'):
            message = '开始采集 / REC STARTED' if event == 'started' else '停止采集 / REC STOPPED'
            out.update(prompt_title=message, prompt_text=message, speak_tts=True)

    def format_recording_duration(self):
        minutes, seconds = divmod(int(self.recording_duration_s), 60)
        return f'{minutes:02d}:{seconds:02d}'

    def format_recording_badge(self):
        if not self.recording:
            return '⏸ STANDBY'
        trial = f' · {self.recording_trial_id}' if self.recording_trial_id else ''
        return f'● REC {self.format_recording_duration()}{trial}'

    def format_hud_lines(self):
        battery = '--' if self.battery_pct is None else str(self.battery_pct)
        recording = f'● REC {self.format_recording_duration()}' if self.recording else '⏸ IDLE'
        return [
            f'{recording} | {self.alert_level} | Bat {battery}%',
            f'{self.mode} / {self.gate_state} | 先行/Lead {self.lead_leg} | 楼梯/Stair {self.stair_score:.0%}',
            self.prompt_title if self.prompt_title == self.prompt_text else f'{self.prompt_title}: {self.prompt_text}',
            f'IMU L/R {self.imu_left_pitch_deg:+.1f}/{self.imu_right_pitch_deg:+.1f}° | 力矩/Tq {self.motor_left_torque_nm:+.1f}/{self.motor_right_torque_nm:+.1f} Nm',
            f'CAN {"OK" if self.can_ok else "--"} | PAD {"OK" if self.gamepad_connected else "--"} | 急停/E-stop {"ON" if self.gamepad_estop else "--"}',
        ]

    def format_toast_message(self):
        prompt = self.format_hud_lines()[2]
        status = f'REC {self.format_recording_duration()}' if self.recording else 'IDLE'
        return f'[{self.alert_level}] {self.mode} | {status} | {prompt}'


def format_hud_lines(state):
    return state.format_hud_lines()


def format_toast_message(state):
    return state.format_toast_message()
