"""Receive-only hardware adapters and bounded LAN telemetry sender."""
from __future__ import annotations

import base64
from collections import deque
from copy import deepcopy
import json
import logging
import math
import os
from pathlib import Path
import socket
import signal
import struct
import threading
import time
from urllib.request import Request, urlopen

from .schema import TelemetryPacket, safe_json_loads

LOG = logging.getLogger(__name__)


VALID_REFRESH_SENSORS = ("imu", "imu_left", "imu_right", "motors", "can", "gamepad", "camera", "all")


def validate_refresh_sensor(sensor):
    if not isinstance(sensor, str) or sensor not in VALID_REFRESH_SENSORS:
        raise ValueError('unknown sensor: '+str(sensor))
    return sensor


def sensor_snapshot(packet, sensor='all', errors=()):
    validate_refresh_sensor(sensor)
    def channel(value):
        age = value.get('age_ms', 0.)
        valid = bool(value.get('valid', value.get('connected', value.get('enabled', True) and value.get('frame_id', -1) >= 0)))
        fresh = age < 500
        return dict(valid=valid, fresh=fresh, age_ms=age, ok=valid and fresh)
    statuses = {key: channel(getattr(packet, key)) for key in ('imu_left', 'imu_right', 'gamepad', 'camera')}
    motors = {side: channel(packet.motors[side]) for side in ('left', 'right')}
    statuses['motors'] = dict(motors, ok=all(v['ok'] for v in motors.values()))
    statuses['can'] = dict(iface=packet.motors['can_iface'], ok=packet.motors['can_rx_fps'] > 0,
                           detail='receive activity; hardware binding unknown')
    statuses['gamepad'].update(connected=packet.gamepad['connected'], device_name=packet.gamepad['device_name'],
                               detail='connected' if statuses['gamepad']['ok'] else 'stale/disconnected')
    statuses['camera']['enabled'] = packet.camera['enabled']
    if not packet.camera['enabled']:
        statuses['camera'].update(ok=True, detail='OFF')
    return sensor_result(sensor, statuses, errors)


def sensor_result(sensor, statuses, errors=()):
    keys = list(statuses) if sensor == 'all' else ['imu_left', 'imu_right'] if sensor == 'imu' else [sensor]
    detail = '; '.join(key+': '+statuses[key].get('detail', 'ready' if statuses[key]['ok'] else 'stale/disconnected') for key in keys)
    return dict(sensor=sensor, ok=all(statuses[key]['ok'] for key in keys), statuses=statuses,
                detail=detail, errors=list(errors), refreshed_at_ns=time.monotonic_ns())


def angles(acc, quat=None):
    if quat is not None:
        w, x, y, z = quat
        return (math.degrees(math.asin(max(-1., min(1., 2*(w*y-z*x))))),
                math.degrees(math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))))
    x, y, z = acc
    return math.degrees(math.atan2(-x, math.hypot(y, z))), math.degrees(math.atan2(y, z))


def set_imu(packet, side, acc, gyro, quat=None):
    pitch, roll = angles(acc, quat)
    getattr(packet, 'imu_' + side).update(acc_mps2=list(acc), gyro_rads=list(gyro),
                                        pitch_deg=pitch, roll_deg=roll, valid=True)


def set_gamepad(packet, axes, buttons, name=''):
    b = list(buttons)
    packet.gamepad.update(axes=list(axes), buttons=b, connected=True, device_name=name,
                          request=bool(b and b[0]), revoke=bool(len(b)>1 and b[1]),
                          estop=bool(len(b)>2 and b[2]))


class MockSource:
    """Deterministic walking → stairs → revoke cycle; no optional imports."""
    def __init__(self):
        self.origin = time.monotonic()
        self.lock = threading.RLock()
        self.camera_enabled = True

    def sensor_status(self, sensor='all'):
        with self.lock:
            return sensor_snapshot(self.sample(), sensor)

    def refresh_sensor(self, sensor: str) -> dict:
        return self.sensor_status(sensor)

    def camera_status(self):
        with self.lock:
            return dict(enabled=self.camera_enabled, device='mock', available=self.camera_enabled)

    def set_camera_enabled(self, enabled: bool) -> dict:
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        with self.lock:
            self.camera_enabled = enabled
            return self.camera_status()

    def sample(self, seq=0, elapsed=None):
        t = time.monotonic()-self.origin if elapsed is None else elapsed
        phase = t % 12
        stair, revoke = 3 <= phase < 9, 9 <= phase < 10.5
        p = TelemetryPacket(seq=seq, t_host_ns=time.monotonic_ns(),
                            source_host=socket.gethostname(), mode='mock')
        for side, offset in [('left', 0), ('right', math.pi)]:
            a = t*2*math.pi + offset
            set_imu(p, side, [1.7*math.sin(a), .3*math.cos(a), 9.81+1.2*math.sin(a)],
                    [.2*math.sin(a), 1.3*math.cos(a), .1*math.sin(a)])
            getattr(p, 'imu_'+side).update(pitch_deg=22*math.sin(a), roll_deg=3*math.cos(a), hz=200.)
            p.motors[side].update(pos_rad=.5*math.sin(a), vel_rads=math.pi*math.cos(a),
                      torque_nm=(5 if stair else 1)*max(0, math.sin(a)) if not revoke else 0.,
                      temp_c=34+2*math.sin(t/15+offset), fault=0, mode='monitor', valid=True, temp_valid=True, fault_valid=True)
        p.motors.update(can_rx_fps=900., can_errors=0)
        set_gamepad(p, [.7*math.sin(t), .5*math.cos(t), -1.0,
                        .4*math.cos(t*.7), .4*math.sin(t*.7), -1.0],
                    [int(stair), int(revoke), 0]+[0]*9, 'Synthetic USB gamepad')
        p.camera.update(fps=30., width=640, height=480, frame_id=int(t*30), dropped=int(t//35))
        with self.lock:
            p.camera['enabled'] = self.camera_enabled
            if not self.camera_enabled:
                p.camera.update(fps=0., age_ms=1e9, frame_id=-1)
        p.hud.update(state='REVOKED' if revoke else ('STAIR_CLIMB' if stair else 'WALK'),
                  lead_leg='left' if stair else 'none', stair_score=.88 if stair else .12,
                  prompt_title='Assist revoked' if revoke else ('Stairs ahead' if stair else 'Level walking'),
                  prompt_text='Synthetic telemetry · no hardware connected',
                  alert_level='warning' if revoke else 'info')
        return p

    def close(self):
        pass


def decode_js_event(frame):
    """Decode Linux js_event (including JS_EVENT_INIT); normalized signed axes."""
    if len(frame) != 8:
        raise ValueError('js_event must be exactly 8 bytes')
    stamp, value, kind, number = struct.unpack('<IhBB', frame)
    kind &= 0x7f
    if kind not in (1, 2):
        raise ValueError('unsupported joystick event type')
    return dict(time_ms=stamp, kind='button' if kind == 1 else 'axis', index=number,
                value=int(bool(value)) if kind == 1 else max(-1., value/32767.))


def decode_rs01(can_id, data):
    """Minimal RS01 type 2/24 decoder matching exo_hardware's SI ranges."""
    if (can_id >> 24) & 31 not in (2, 24) or len(data) != 8:
        return None
    values = struct.unpack('>4H', data)
    flags = (can_id >> 8) & 65535
    return flags & 255, dict(pos_rad=values[0]/65535*25.14-12.57,
        vel_rads=values[1]/65535*88-44, torque_nm=values[2]/65535*34-17,
        temp_c=values[3]/10, fault=(flags >> 8) & 63, mode=(flags >> 14) & 3, valid=True, temp_valid=True, fault_valid=True)


def decode_ak_servo(can_id, extended, data, kt_output=1.68):
    """AK10-9 V3 servo feedback: deci-degrees, tens of ERPM, centi-amps."""
    if not extended or can_id >> 8 != 0x29 or len(data) != 8:
        return None
    pos, speed, current, temp, error = struct.unpack('>hhhbB', data)
    return can_id & 255, dict(pos_rad=math.radians(pos*.1),
        vel_rads=speed*10/21/9*2*math.pi/60, torque_nm=current*.01*kt_output,
        temp_c=temp, fault=error, mode='servo', valid=True, temp_valid=True, fault_valid=True)


def decode_ak_mit(can_id, extended, data, id_mode='standard', temp_offset_c=40., p_max=12.5, v_max=50., t_max=65.):
    """AK10-9 MIT feedback, SI ranges ±12.5 rad, ±50 rad/s, ±65 Nm."""
    if id_mode != 'standard':
        raise ValueError('extended MIT mode requires a verified Unified V3 codec')
    if len(data) not in (6, 8) or extended:
        return None
    node = data[0]
    if can_id not in (0, node):
        return None
    pos = (data[1] << 8) | data[2]
    speed = (data[3] << 4) | (data[4] >> 4)
    torque = ((data[4] & 15) << 8) | data[5]
    return node, dict(pos_rad=pos/65535*2*p_max-p_max, vel_rads=speed/4095*2*v_max-v_max,
        torque_nm=torque/4095*2*t_max-t_max, temp_c=float(data[6])-temp_offset_c if len(data) == 8 else 0.,
        temp_raw=int(data[6]) if len(data) == 8 else 0,
        fault=data[7] if len(data) == 8 else 0, mode='mit', valid=True,
        temp_valid=len(data) == 8, fault_valid=len(data) == 8)


class GamepadRecordingControl:
    """Queued input edges, shared debounce, and acknowledged session transitions."""
    def __init__(self, manager, toggle_btn=7, start_btn=-1, stop_btn=-1, debounce_s=.5):
        self.manager = manager
        self.buttons = (toggle_btn, start_btn, stop_btn)
        self.previous = []
        self.last_action = -math.inf
        self.debounce_s = debounce_s
        self.lock = threading.RLock()
        self.pending = deque()

    def input(self, current, now=None):
        """Capture edges at input arrival, independent of network/sample timing."""
        now = time.monotonic() if now is None else now
        with self.lock:
            def pressed(values, index):
                return 0 <= index < len(values) and values[index] == 1
            edges = [pressed(current, i) and not pressed(self.previous, i) for i in self.buttons]
            self.previous = list(current)
            if any(edges) and now-self.last_action >= self.debounce_s:
                self.last_action = now
                self.pending.append('stop' if edges[2] else 'start' if edges[1] else 'toggle')

    def update(self, packet, now=None, capture=True):
        if capture:
            self.input(packet.gamepad['buttons'] if packet.gamepad['connected'] else [], now)
        with self.lock:
            while self.pending:
                action = self.pending.popleft()
                if action == 'stop':
                    self.manager.stop()
                elif action == 'start':
                    if not self.manager.status()['active']:
                        self.manager.start(scenario='gamepad')
                else:
                    self.manager.toggle(scenario='gamepad')
        packet.recording = self.manager.packet_status()
        event = packet.recording['event']
        if (event and packet.hud['state'] not in ('ESTOP', 'FAULT')
                and str(packet.hud['alert_level']).lower() not in ('critical', 'warn', 'warning')):
            packet.hud.update(prompt_title='Recording '+event,
                              prompt_text=packet.recording['event_trial_id'], alert_level='info')
        return packet


def decode_mi1(node, can_id, extended, data):
    """CANopen/J1939 MI1 six-axis and wxyz quaternion fields."""
    if extended:
        if can_id & 255 != node:
            return None
        field = {0xff34:'acc', 0xff37:'gyro', 0xff46:'quat'}.get((can_id >> 8) & 0x1ffff)
        acc_scale, gyro_scale = .00048828*9.80665, math.radians(.061035)
    else:
        field = {0x180+node:'acc', 0x280+node:'gyro', 0x480+node:'quat'}.get(can_id)
        acc_scale, gyro_scale = .001*9.80665, math.radians(.1)
    if field is None or len(data) not in (6, 8) or (field == 'quat' and len(data) != 8):
        return None
    n = 4 if field == 'quat' else 3
    scale = .0001 if field == 'quat' else acc_scale if field == 'acc' else gyro_scale
    return field, [v*scale for v in struct.unpack('<'+'h'*n, data[:n*2])]


class SensorState:
    def __init__(self, mode):
        self.packet = TelemetryPacket(source_host=socket.gethostname(), mode=mode)
        self.lock = threading.RLock()
        self.times, self.previous, self.rates = {}, {}, {}
        self.stop = threading.Event()
        self.errors = deque(maxlen=32)
        self.recording_control = None

    def sensor_status(self, sensor='all'):
        with self.lock:
            return sensor_snapshot(self.sample(), sensor, self.errors)

    def refresh_sensor(self, sensor: str) -> dict:
        validate_refresh_sensor(sensor)
        with self.lock:
            self.errors.clear()
            return self.sensor_status(sensor)

    def camera_status(self) -> dict:
        with self.lock:
            return dict(enabled=self.packet.camera['enabled'], device='/camera/image_raw',
                        available=self.packet.camera['enabled'] and 'camera' in self.times)

    def set_camera_enabled(self, enabled: bool) -> dict:
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        with self.lock:
            self.packet.camera['enabled'] = enabled
            if not enabled:
                self.packet.camera.pop('jpeg_b64', None)
                self.packet.camera.update(fps=0., age_ms=1e9)
                self.times.pop('camera', None)
                self.rates.pop('camera', None)
            return self.camera_status()

    def touch(self, key):
        now = time.monotonic_ns()
        previous = self.times.get(key)
        if previous and now > previous:
            self.rates[key] = 1e9/(now-previous)
        self.times[key] = now

    def sample(self, seq=0):
        now = time.monotonic_ns()
        with self.lock:
            p = deepcopy(self.packet)
            p.seq, p.t_host_ns = seq, now
            for key, value in [('imu_left', p.imu_left), ('imu_right', p.imu_right),
                               ('motor_left', p.motors['left']), ('motor_right', p.motors['right']),
                               ('gamepad', p.gamepad), ('camera', p.camera)]:
                age = (now-self.times[key])/1e6 if key in self.times else 1e9
                value['age_ms'] = age
                if key.startswith('imu'):
                    value['hz'] = self.rates.get(key, 0.)
                if 'valid' in value:
                    value['valid'] = bool(value['valid'] and age < 500)
                if key == 'gamepad':
                    # Joysticks emit events only on change; connection is fd health.
                    value['connected'] = self.packet.gamepad['connected']
                    if value['connected']:
                        value['age_ms'] = 0.
            p.hud.setdefault('diagnostics', [])
            p.hud['diagnostics'] = list(self.errors)[-8:]
            return p

    def close(self):
        self.stop.set()

    def camera_frame(self, frame, cv2):
        h, w = frame.shape[:2]
        # Small JPEG keeps a whole UDP packet below 60 KB; ~5 Hz encoding.
        image = cv2.resize(frame, (min(w, 320), max(1, round(h*min(w, 320)/w))))
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 45])
        with self.lock:
            self.touch('camera')
            c = self.packet.camera
            c.update(width=w, height=h, frame_id=c['frame_id']+1,
                     fps=self.rates.get('camera', 0.))
            if ok and len(encoded) < 36000:
                c['jpeg_b64'] = base64.b64encode(encoded).decode('ascii')
            else:
                c['dropped'] += 1


class RawSource(SensorState):
    """Linux joystick + receive-only SocketCAN; devices are independent/optional."""
    def __init__(self, joystick='/dev/input/js0', can_iface='can0', camera='/dev/video0',
                 imu_ids=(1, 2), motor_ids=(1, 2), motor_signs=(-1., 1.), motor_type='rs01', ak_kt_output=1.68, ak_mit_id_mode='standard', temp_offset_c=40., p_max=12.5, v_max=50., t_max=65., recording_control=None, camera_enabled=True):
        if len(motor_signs) != 2 or any(sign not in (-1., 1.) for sign in motor_signs):
            raise ValueError('motor signs must be +1 or -1')
        if motor_type not in ('rs01', 'ak10_9_servo', 'ak10_9_mit'):
            raise ValueError('invalid motor type')
        if not math.isfinite(ak_kt_output) or ak_kt_output <= 0:
            raise ValueError('ak_kt_output must be positive and finite')
        if ak_mit_id_mode != 'standard':
            raise ValueError('extended MIT mode requires a verified Unified V3 codec')
        if any(not math.isfinite(v) or v <= 0 for v in (p_max, v_max, t_max)) or not math.isfinite(temp_offset_c):
            raise ValueError('MIT scales must be positive and finite; offset must be finite')
        self.mit_params = (temp_offset_c, p_max, v_max, t_max)
        self.motor_type, self.ak_kt_output, self.ak_mit_id_mode = motor_type, ak_kt_output, ak_mit_id_mode
        self.motor_signs = tuple(motor_signs)
        super().__init__('raw')
        self.camera_dev = camera or 'none'
        self._camera_lock = threading.RLock()
        self._capture = None
        self.packet.camera['enabled'] = bool(camera_enabled and self.camera_dev != 'none')
        self.recording_control = recording_control
        self.js_dev, self.can_iface = joystick, can_iface
        self._can_lock = threading.RLock()
        self.js_fd, self.can_socket = None, None
        self.imu_ids, self.motor_ids = imu_ids, motor_ids
        self.imu_fields = {'left': {}, 'right': {}}
        self.imu_wire = {}
        self.threads = []
        self.packet.motors.update(can_iface=can_iface, motor_type=motor_type)
        try:
            self.js_fd = os.open(joystick, os.O_RDONLY | os.O_NONBLOCK)
            self.packet.gamepad.update(connected=True, device_name=joystick)
        except OSError as exc:
            self.errors.append('joystick: '+str(exc))
        try:
            self.can_socket = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            # Request CAN error frames too, never transmit configuration or commands.
            self.can_socket.setsockopt(socket.SOL_CAN_RAW, 2, struct.pack('=I', 0x1fffffff))
            self.can_socket.bind((can_iface,))
            self.can_socket.setblocking(False)
        except (OSError, AttributeError) as exc:
            self.errors.append('CAN: '+str(exc))
            if self.can_socket:
                self.can_socket.close()
            self.can_socket = None
        self.can_count, self.can_start = 0, time.monotonic()
        self.can_times = deque(maxlen=8192)
        self._thread(self._read_loop)
        if camera and camera != 'none':
            self._thread(lambda: self._camera_loop(camera))

    def _clear_errors(self, prefix):
        self.errors = deque((e for e in self.errors if not e.lower().startswith(prefix.lower())), maxlen=32)

    def _can_state(self):
        path = Path('/sys/class/net') / self.can_iface
        if not path.exists():
            return False, 'missing'
        try:
            # IFF_UP works for CAN devices whose operstate is "unknown".
            up = bool(int((path / 'flags').read_text().strip(), 16) & 1)
            return up, 'UP' if up else 'down'
        except OSError as exc:
            return False, str(exc)

    def sensor_status(self, sensor='all'):
        with self._camera_lock, self._can_lock, self.lock:
            result = super().sensor_status(sensor)
            statuses = result['statuses']
            up, detail = self._can_state()
            bound = self.can_socket is not None
            statuses['can'].update(up=up, bound=bound, ok=up and bound,
                                   detail=self.can_iface+' '+detail+(' · bound' if bound else ' · unbound'))
            for key, prefix in [('can', 'CAN:'), ('gamepad', 'joystick:'), ('camera', 'camera:')]:
                errors = [e for e in self.errors if e.startswith(prefix)]
                if errors:
                    statuses[key].update(error=errors[-1], detail=errors[-1])
            statuses['camera'].update(self.camera_status())
            return sensor_result(sensor, statuses, self.errors)

    def refresh_sensor(self, sensor: str) -> dict:
        validate_refresh_sensor(sensor)
        # Same lock order as status, capture and receive paths; no CAN writes.
        with self._camera_lock, self._can_lock, self.lock:
            if sensor in ('gamepad', 'all'):
                self._clear_errors('joystick:')
                self._clear_errors('gamepad:')
                if self.js_fd is not None:
                    try:
                        os.close(self.js_fd)
                    except OSError:
                        # A disconnected/already-closed descriptor must not block reopen.
                        pass
                    self.js_fd = None
                self.packet.gamepad.update(connected=False, device_name=self.js_dev,
                                           axes=[], buttons=[], request=False, revoke=False, estop=False)
                try:
                    self.js_fd = os.open(self.js_dev, os.O_RDONLY | os.O_NONBLOCK)
                    self.packet.gamepad['connected'] = True
                    for _ in range(256):
                        try:
                            frame = os.read(self.js_fd, 8)
                        except BlockingIOError:
                            break
                        if not frame:
                            raise OSError('joystick disconnected')
                        self.feed_js(frame)
                except (OSError, ValueError) as exc:
                    if self.js_fd is not None:
                        os.close(self.js_fd)
                        self.js_fd = None
                    self.packet.gamepad['connected'] = False
                    self.errors.append('joystick: '+('not found' if isinstance(exc, FileNotFoundError) else str(exc)))
            if sensor in ('can', 'motors', 'imu', 'imu_left', 'imu_right', 'all'):
                self._clear_errors('CAN:')
                if self.can_socket is not None:
                    self.can_socket.close()
                    self.can_socket = None
                self.packet.motors['can_iface'] = self.can_iface
                up, detail = self._can_state()
                try:
                    if not up:
                        raise OSError(self.can_iface+' '+detail)
                    self.can_socket = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
                    self.can_socket.setsockopt(socket.SOL_CAN_RAW, 2, struct.pack('=I', 0x1fffffff))
                    self.can_socket.bind((self.can_iface,))
                    self.can_socket.setblocking(False)
                except (OSError, AttributeError) as exc:
                    if self.can_socket is not None:
                        self.can_socket.close()
                        self.can_socket = None
                    self.errors.append('CAN: '+str(exc))
            if sensor in ('camera', 'all'):
                self._clear_errors('camera:')
                if self._capture is not None:
                    self._capture.release()
                    self._capture = None
                self.times.pop('camera', None)
                self.packet.camera.pop('jpeg_b64', None)
                self.packet.camera.update(frame_id=-1, fps=0., age_ms=1e9)
                if self.packet.camera['enabled'] and self.camera_dev != 'none':
                    try:
                        import cv2
                        self._capture_frame(cv2)
                    except Exception as exc:
                        self.errors.append('camera: '+str(exc))
            return self.sensor_status(sensor)

    def _thread(self, target):
        thread = threading.Thread(target=target, daemon=True)
        self.threads.append(thread)
        thread.start()

    def _read_loop(self):
        while not self.stop.is_set():
            with self._can_lock, self.lock:
                if self.js_fd is not None:
                    for _ in range(256):
                        try:
                            frame = os.read(self.js_fd, 8)
                            if not frame:
                                raise OSError('joystick disconnected')
                            self.feed_js(frame)
                        except BlockingIOError:
                            break
                        except (OSError, ValueError) as exc:
                            self.errors.append('joystick: '+str(exc))
                            os.close(self.js_fd)
                            self.js_fd = None
                            self.packet.gamepad['connected'] = False
                            break
                if self.can_socket:
                    for _ in range(1024):
                        try:
                            frame = self.can_socket.recv(16)
                            self.feed_can(frame)
                        except BlockingIOError:
                            break
                        except OSError as exc:
                            self.errors.append('CAN: '+str(exc))
                            self.can_socket.close()
                            self.can_socket = None
                            break
            self.stop.wait(.002)

    def feed_js(self, frame):
        with self.lock:
            e = decode_js_event(frame)
            key = 'axes' if e['kind'] == 'axis' else 'buttons'
            values = self.packet.gamepad[key]
            while len(values) <= e['index']:
                values.append(0)
            values[e['index']] = e['value']
            set_gamepad(self.packet, self.packet.gamepad['axes'], self.packet.gamepad['buttons'],
                        self.packet.gamepad['device_name'])
            if self.recording_control is not None:
                self.recording_control.input(self.packet.gamepad['buttons'])
            self.touch('gamepad')

    def feed_can(self, frame):
        if len(frame) != 16:
            return
        raw_id, length, data = struct.unpack('=IB3x8s', frame)
        if raw_id & 0x20000000:
            self.packet.motors['can_errors'] += 1
            return
        if raw_id & 0x40000000:  # RTR
            return
        extended, can_id = bool(raw_id & 0x80000000), raw_id & 0x1fffffff
        if length > 8:
            return
        data = data[:length]
        self.can_count += 1
        self.can_times.append(time.monotonic())
        self.packet.motors['can_rx_fps'] = self.can_count/max(.001, time.monotonic()-self.can_start)
        motor_type = getattr(self, 'motor_type', 'rs01')
        if motor_type == 'rs01':
            motor = decode_rs01(can_id, data) if extended else None
        elif motor_type == 'ak10_9_servo':
            motor = decode_ak_servo(can_id, extended, data, self.ak_kt_output)
        else:
            motor = decode_ak_mit(can_id, extended, data, self.ak_mit_id_mode, *getattr(self, 'mit_params', (40., 12.5, 50., 65.)))
        self.packet.motors['motor_type'] = motor_type
        if motor and motor[0] in self.motor_ids:
            side = ('left', 'right')[self.motor_ids.index(motor[0])]
            feedback = dict(motor[1])
            sign = self.motor_signs[self.motor_ids.index(motor[0])]
            for field in ('pos_rad', 'vel_rads', 'torque_nm'):
                feedback[field] *= sign
            self.packet.motors[side].update(feedback)
            self.touch('motor_'+side)
        for side, node in zip(('left', 'right'), self.imu_ids):
            decoded = decode_mi1(node, can_id, extended, data)
            if not decoded:
                continue
            if side in self.imu_wire and self.imu_wire[side] != extended:
                continue
            self.imu_wire[side] = extended
            field, value = decoded
            fields = self.imu_fields[side]
            fields[field] = (value, time.monotonic())
            if 'acc' in fields and 'gyro' in fields:
                if abs(fields['acc'][1]-fields['gyro'][1]) <= .03:
                    q = fields.get('quat')
                    quat = q[0] if q and time.monotonic()-q[1] < .15 else None
                    set_imu(self.packet, side, fields['acc'][0], fields['gyro'][0], quat)
                    self.touch('imu_'+side)
                    # Require fresh acceleration and gyro for the next sample.
                    del fields['acc'], fields['gyro']

    def sample(self, seq=0):
        with self.lock:
            now = time.monotonic()
            while self.can_times and self.can_times[0] < now-1.:
                self.can_times.popleft()
            self.packet.motors['can_rx_fps'] = len(self.can_times)/max(.001, min(1., now-self.can_start))
            return super().sample(seq)

    def camera_status(self) -> dict:
        with self._camera_lock, self.lock:
            return dict(enabled=self.packet.camera['enabled'], device=self.camera_dev,
                        available=self._capture is not None and self._capture.isOpened())

    def set_camera_enabled(self, enabled: bool) -> dict:
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        # Serialize against the in-flight read: no frame can be published after OFF.
        with self._camera_lock:
            super().set_camera_enabled(enabled and self.camera_dev != 'none' and not self.stop.is_set())
            if not self.packet.camera['enabled'] and self._capture is not None:
                self._capture.release()
                self._capture = None
            return self.camera_status()

    def _capture_frame(self, cv2):
        with self._camera_lock:
            if self.stop.is_set() or not self.packet.camera['enabled']:
                return
            try:
                if self._capture is None:
                    self._capture = cv2.VideoCapture(self.camera_dev, cv2.CAP_V4L2)
                    self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not self._capture.isOpened():
                    raise RuntimeError('camera could not open '+self.camera_dev)
                ok, frame = self._capture.read()
                if not ok:
                    raise RuntimeError('camera read failed')
                self.camera_frame(frame, cv2)
            except Exception:
                if self._capture is not None:
                    self._capture.release()
                    self._capture = None
                with self.lock:
                    self.packet.camera.pop('jpeg_b64', None)
                    self.packet.camera.update(fps=0., age_ms=1e9)
                    self.times.pop('camera', None)
                raise

    def _camera_loop(self, device):
        while not self.stop.is_set():
            delay = .2
            try:
                if self.packet.camera['enabled']:
                    import cv2
                    self._capture_frame(cv2)
            except Exception as exc:
                with self.lock:
                    self.errors.append('camera: '+str(exc))
                delay = 1.
            self.stop.wait(delay)

    def close(self):
        super().close()
        self.set_camera_enabled(False)
        for thread in self.threads:
            thread.join(timeout=1.)
        with self._can_lock, self.lock:
            if self.js_fd is not None:
                os.close(self.js_fd)
                self.js_fd = None
            if self.can_socket:
                self.can_socket.close()
                self.can_socket = None


class Ros2Source(SensorState):
    def __init__(self, recording_control=None):
        super().__init__('ros2')
        self.recording_control = recording_control
        self.node = self.context = self.executor = self.thread = None
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Imu, JointState, Joy, Image
            from std_msgs.msg import Float32, String
        except ImportError:
            self.errors.append('ROS 2 unavailable: source Jazzy setup on the Pi; channels remain invalid')
            return
        self.context = Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node('exo_viz_telemetry', context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.preview_at = 0.
        for key, topic, cls in [('left','/exo/imu/left/data',Imu), ('right','/exo/imu/right/data',Imu),
                               ('joints','/exo/joint_states',JointState), ('status','/exo/motors/status',String),
                               ('joy','/joy',Joy), ('image','/camera/image_raw',Image),
                               ('score','/vision/stair_score',Float32), ('hud','/exo/hud',String)]:
            self.node.create_subscription(cls, topic, lambda msg, key=key: self.receive(key, msg),
                                          qos_profile_sensor_data)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def sensor_status(self, sensor='all'):
        with self.lock:
            result = super().sensor_status(sensor)
            statuses = result['statuses']
            fresh = any(statuses[key]['ok'] for key in ('imu_left', 'imu_right', 'motors'))
            statuses['can'].update(ok=fresh, fresh=fresh, bound=None,
                                   detail='ROS topics '+('fresh' if fresh else 'stale/unavailable')+'; binding not controlled')
            return sensor_result(sensor, statuses, self.errors)

    def refresh_sensor(self, sensor: str) -> dict:
        return super().refresh_sensor(sensor)

    def receive(self, key, msg):
        with self.lock:
            p = self.packet
            if key in ('left','right'):
                a, g, q = msg.linear_acceleration, msg.angular_velocity, msg.orientation
                quat = [q.w,q.x,q.y,q.z] if getattr(msg, 'orientation_covariance', [-1])[0] != -1 and q.w*q.w+q.x*q.x+q.y*q.y+q.z*q.z > .1 else None
                set_imu(p, key, [a.x,a.y,a.z], [g.x,g.y,g.z], quat)
                self.touch('imu_'+key)
            elif key == 'joints':
                for i, side in enumerate(('left', 'right')):
                    valid = all(len(v)>i for v in (msg.position, msg.velocity, msg.effort))
                    for attr, wire in [('pos_rad','position'), ('vel_rads','velocity'), ('torque_nm','effort')]:
                        values = getattr(msg, wire)
                        if len(values)>i:
                            p.motors[side][attr] = float(values[i])
                    p.motors[side]['valid'] = valid
                    self.touch('motor_'+side)
            elif key in ('status','hud'):
                try:
                    data = safe_json_loads(msg.data)
                    if not isinstance(data, dict):
                        raise ValueError('status must be object')
                    if key == 'hud':
                        p.hud.update({k:v for k,v in data.items() if k in p.hud})
                    else:
                        if data.get('motor_type') in ('rs01', 'ak10_9_servo', 'ak10_9_mit'):
                            p.motors['motor_type'] = data['motor_type']
                        p.motors['driver_status'] = data
                        self.touch('status')
                        enabled = data.get('enabled', False)
                        if 'enabled' not in data and 'armed' in data:
                            enabled = (data['armed'] is True and data.get('enabled_requested') is True
                                       and data.get('dry_run') is False and data.get('state') == 'armed')
                        p.motors['enabled'] = enabled if type(enabled) is bool else False
                        channels = data.get('motors', data)
                        if not isinstance(channels, dict):
                            raise ValueError('motors status must be object')
                        for side in ('left', 'right'):
                            feedback = channels.get(side, {})
                            if not isinstance(feedback, dict):
                                raise ValueError('motor status must be object')
                            target = p.motors[side]
                            target['enabled'] = p.motors['enabled']
                            fresh = feedback.get('fresh', True) is True
                            target['status_fresh'] = fresh
                            for field, flag in (('temp_c', 'temp_valid'), ('fault', 'fault_valid')):
                                value = feedback.get(field)
                                valid = (fresh and feedback.get(flag, True) is True and
                                         type(value) in (int, float) and math.isfinite(value))
                                target[flag] = valid
                                if valid:
                                    target[field] = value
                            if feedback.get('mode') is not None:
                                target['mode'] = feedback['mode']
                            if type(feedback.get('enabled')) is bool:
                                target['enabled'] = feedback['enabled']
                        state = str(data.get('state', 'UNKNOWN')).lower()
                        p.hud['state'] = {'armed':'ACTIVE', 'enabled':'ACTIVE', 'active':'ACTIVE',
                                          'fault':'FAULT', 'estop':'ESTOP', 'disabled':'IDLE'}.get(state, 'UNKNOWN')
                        if state == 'estop' or state in ('invalid_command', 'invalid_or_stale_command') or any(token in state for token in ('fault', 'error', 'timeout')):
                            p.hud.update(state='ESTOP' if state == 'estop' else 'FAULT', alert_level='critical')
                    p.hud['alert_level'] = str(p.hud['alert_level']).lower()
                except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                    self.errors.append(str(exc))
            elif key == 'joy':
                if self.recording_control is not None:
                    self.recording_control.input(msg.buttons)
                set_gamepad(p, msg.axes, msg.buttons, 'ROS /joy')
                self.touch('gamepad')
            elif key == 'score':
                p.hud['stair_score'] = float(msg.data)
            elif key == 'image':
                if not p.camera['enabled']:
                    return
                self.touch('camera')
                p.camera.update(width=msg.width, height=msg.height, frame_id=p.camera['frame_id']+1,
                                fps=self.rates.get('camera', 0.))
                if time.monotonic() >= self.preview_at:
                    self.preview_at = time.monotonic()+.2
                    try:
                        import cv2
                        import numpy as np
                        if msg.encoding not in ('rgb8','bgr8','mono8'):
                            return
                        channels = 1 if msg.encoding == 'mono8' else 3
                        # Respect row padding rather than assuming tightly packed data.
                        rows = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
                        frame = rows[:, :msg.width*channels].reshape(msg.height, msg.width, channels)
                        if msg.encoding == 'rgb8':
                            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        before = dict(p.camera)
                        self.camera_frame(frame, cv2)
                        p.camera.update({k:v for k,v in before.items() if k != 'jpeg_b64'})
                    except (ImportError, ValueError):
                        pass

    def sample(self, seq=0):
        p = super().sample(seq)
        status_age = (time.monotonic_ns()-self.times.get('status', 0))/1e6
        if 'status' not in self.times or status_age >= 500:
            p.motors['enabled'] = False
            p.motors.pop('driver_status', None)
            for side in ('left', 'right'):
                p.motors[side].update(enabled=False, temp_valid=False, fault_valid=False,
                                      status_fresh=False, mode='unknown')
            if 'status' in self.times:
                p.hud['state'] = 'UNKNOWN'
        # Unlike /dev/input/js*, ROS Joy should keep publishing at a configured autorepeat rate.
        if p.gamepad['connected'] and 'gamepad' in self.times:
            age = (time.monotonic_ns()-self.times['gamepad'])/1e6
            p.gamepad.update(age_ms=age, connected=age < 1000)
        return p

    def close(self):
        super().close()
        if self.executor:
            self.executor.shutdown(timeout_sec=2.)
        if self.thread:
            self.thread.join(2.)
        if self.node:
            self.node.destroy_node()
        if self.context:
            self.context.try_shutdown()


class TelemetrySender:
    def __init__(self, host, port=9870, http_url=None, also_hud_port=None, also_hud_host='127.0.0.1'):
        self.address = host, port
        self.hud_host = also_hud_host
        self.http_url, self.hud_port = http_url, also_hud_port
        ipv6 = ':' in host
        self.socket = socket.socket(socket.AF_INET6 if ipv6 else socket.AF_INET, socket.SOCK_DGRAM)
        if ipv6 and also_hud_host == '127.0.0.1':
            self.hud_host = '::ffff:127.0.0.1'

    def send(self, packet):
        data = packet.to_json().encode()
        # UDP max is 65507; leave room for network limits and oversized images.
        if len(data) > 60000:
            packet = deepcopy(packet)
            packet.camera.pop('jpeg_b64', None)
            packet.camera['dropped'] += 1
            data = packet.to_json().encode()
        if len(data) > 60000:
            raise ValueError('telemetry exceeds 60 KB')
        if self.http_url:
            # Explicit HTTP transport: UDP offers no acknowledgement, so failure cannot be detected reliably.
            req = Request(self.http_url, data=data, headers={'Content-Type':'application/json'}, method='POST')
            with urlopen(req, timeout=2.) as response:
                response.read()
        else:
            self.socket.sendto(data, self.address)
        if self.hud_port:
            hud = packet.to_dict()
            hud['camera'].pop('jpeg_b64', None)
            self.socket.sendto(json.dumps(hud, allow_nan=False).encode(), (self.hud_host, self.hud_port))

    def close(self):
        self.socket.close()


def run_stream(args):
    if not math.isfinite(args.rate_hz) or args.rate_hz <= 0 or args.rate_hz > 200:
        raise ValueError('--rate-hz must be in (0, 200]')
    from .recorder_ctl import RecordingManager, PiControlServer
    manager = RecordingManager(Path(args.recordings_dir or '~/exo_recordings'))
    controls = GamepadRecordingControl(manager, args.record_toggle_btn, args.record_start_btn, args.record_stop_btn)
    source = sender = control_server = None
    stopping = threading.Event()
    previous_sigterm = None
    def stop_on_sigterm(signum, frame):
        stopping.set()

    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.signal(signal.SIGTERM, stop_on_sigterm)
    try:
        source = (MockSource() if args.source == 'mock' else Ros2Source(controls) if args.source == 'ros2' else
                  RawSource(args.joystick, args.can_iface, args.camera, tuple(args.imu_ids), tuple(args.motor_ids),
                            tuple(args.motor_signs), args.motor_type, args.ak_kt_output, args.ak_mit_id_mode,
                            args.ak_mit_temp_offset, args.ak_mit_p_max, args.ak_mit_v_max, args.ak_mit_t_max, controls, camera_enabled=not args.camera_off))
        if args.camera_off:
            source.set_camera_enabled(False)
        sender = TelemetrySender(args.target_host, args.target_port, args.http_url, args.also_hud_port, args.also_hud_host)
        control_server = None
        if args.control_port:
            control_server = PiControlServer(manager, host=args.control_host, port=args.control_port, allowed_hosts=args.control_allowed_hosts, camera_controller=source).start()
        LOG.info('Streaming %s to %s', args.source, args.http_url or sender.address)
        seq, deadline = 0, time.monotonic()
        while not stopping.is_set():
            try:
                packet = controls.update(source.sample(seq), capture=args.source == 'mock')
                manager.record_packet(packet)
                sender.send(packet)
                manager.acknowledge(packet.recording['event_seq'])
            except (OSError, ValueError, RuntimeError) as exc:
                LOG.warning('Stream/record failed: %s', exc)
            seq += 1
            deadline += 1/args.rate_hz
            delay = deadline-time.monotonic()
            if delay > 0:
                stopping.wait(delay)
            else:
                deadline = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        # Keep repeated SIGTERM requests harmless while finalizing all resources.
        try:
            for cleanup in (control_server.close if control_server else None,
                            manager.stop, source.close if source else None,
                            sender.close if sender else None):
                if cleanup is not None:
                    try:
                        cleanup()
                    except Exception:
                        LOG.exception('Stream cleanup failed')
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
