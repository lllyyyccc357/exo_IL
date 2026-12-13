"""Causal trial conversion and wall-clock-independent interactive playback."""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import csv
import io
import json
import math
from pathlib import Path
import threading
import time

from .schema import TelemetryPacket
from .rpi_streamer import set_imu, set_gamepad


def _jsonl(path):
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{line_no}: {exc}') from exc


def _csv(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda r: int(r['t_receipt_ns']))


def permitted_path(path, roots):
    resolved = Path(path).expanduser().resolve()
    if not any(resolved.is_relative_to(root) for root in roots):
        raise PermissionError('replay path is outside permitted roots')
    return resolved


def load_replay(path, roots=None):
    """Load telemetry JSONL or exo_il trial, retaining causal CSV updates.

    Does not import exo_il/numpy. Raw CSV rows newer than a snapshot are never
    applied. A missing recording channel remains invalid instead of synthetic.
    """
    path = Path(path).expanduser().resolve()
    if roots is not None:
        permitted_path(path, roots)
        # Check recording members too: a permitted directory can contain escaping links.
        if path.is_dir():
            for name in ('telemetry.jsonl', 'metadata.json', 'samples.jsonl', 'imu_left.csv',
                         'imu_right.csv', 'motors.csv', 'gamepad.csv', 'camera_timestamps.csv', 'camera.mp4'):
                permitted_path(path/name, roots)
    if path.is_file():
        packets = [TelemetryPacket.from_dict(r) for r in _jsonl(path)]
    elif path.is_dir() and (path/'telemetry.jsonl').exists():
        return load_replay(path/'telemetry.jsonl', roots=roots)
    elif path.is_dir():
        meta = json.loads((path/'metadata.json').read_text()) if (path/'metadata.json').exists() else {}
        user_meta = meta.get('user_metadata', {})
        rows = list(_jsonl(path/'samples.jsonl')) if (path/'samples.jsonl').exists() else []
        streams = {name: _csv(path/(name+'.csv')) for name in
                   ('imu_left', 'imu_right', 'motors', 'gamepad', 'camera_timestamps')}
        if not rows:
            stamps = sorted({int(r['t_receipt_ns']) for values in streams.values() for r in values})
            rows = [dict(t_arrival_ns=t, controller_inputs={}) for t in stamps]
        rows.sort(key=lambda r: int(r.get('t_host_ns', r.get('t_arrival_ns', r.get('t_sample_ns', 0)))))
        indices = dict.fromkeys(streams, 0)
        latest = {}
        packets = []
        for i, row in enumerate(rows):
            t = int(row.get('t_host_ns', row.get('t_arrival_ns', row.get('t_sample_ns', 0))))
            p = TelemetryPacket(seq=i, t_host_ns=t, source_host=str(meta.get('platform', user_meta.get('platform', 'recorded-trial'))), mode='replay')
            c = row.get('controller_inputs', {})
            receipts = c.get('stream_receipt_ns', row.get('stream_timestamps_ns', {}))
            seen = {}
            for j, side in enumerate(('left', 'right')):
                key = 'imu_'+side
                if 'imu' in c:
                    set_imu(p, side, c['imu'][j][:3], c['imu'][j][3:6])
                    getattr(p, key)['valid'] = bool(c.get('imu_leg_valid', [c.get('imu_valid', False)]*2)[j])
                    seen[key] = int(receipts.get(side, t))
                m = p.motors[side]
                for field, source in [('pos_rad','encoder_rad'), ('vel_rads','velocity_rads'), ('torque_nm','torque_nm')]:
                    if source in c:
                        m[field] = float(c[source][j])
                        m['valid'] = bool(c.get('motor_valid', False))
                        seen['motor_'+side] = int(receipts.get('joints', t))
            p.gamepad.update(request=bool(c.get('handheld_enable', False)), revoke=bool(c.get('withdraw', False)),
                              estop=bool(c.get('emergency', False)), connected=bool(c.get('handheld_valid', False)))
            if c.get('handheld_valid'):
                seen['gamepad'] = int(receipts.get('joy', t))
            if 'uvc_frame_id' in c:
                p.camera['frame_id'] = c['uvc_frame_id']
                seen['camera'] = int(receipts.get('image', c.get('vision_sample_ns', t)))
            p.camera['dropped'] = int(user_meta.get('camera_dropped_frames', 0))
            p.hud.update(stair_score=float(c.get('vision_stair_score', 0)),
                         state=str(c.get('state', 'RECORDED')),
                         lead_leg=str(meta.get('lead_leg', meta.get('user_metadata', {}).get('lead_leg', 'none'))),
                         prompt_title='Recorded trial', prompt_text=path.name)
            if isinstance(c.get('hud'), dict):
                p.hud.update(c['hud'])
            for name, values in streams.items():
                index = indices[name]
                while index < len(values) and int(values[index]['t_receipt_ns']) <= t:
                    latest[name] = values[index]
                    index += 1
                indices[name] = index
                r = latest.get(name)
                if r is None:
                    continue
                stamp = int(r['t_receipt_ns'])
                if name.startswith('imu_'):
                    if stamp < seen.get(name, -1):
                        continue
                    side = name[4:]
                    set_imu(p, side, [float(r[k]) for k in ('ax','ay','az')],
                            [float(r[k]) for k in ('gx','gy','gz')])
                    seen[name] = stamp
                    getattr(p, name)['hz'] = (1e9/(stamp-int(values[index-2]['t_receipt_ns']))
                                              if index >= 2 and stamp > int(values[index-2]['t_receipt_ns']) else 0.)
                elif name == 'motors':
                    pos, vel, torque = (json.loads(r.get(k) or '[]') for k in ('position_rad','velocity_rad_s','effort_nm'))
                    for j, side in enumerate(('left','right')):
                        key = 'motor_'+side
                        if stamp < seen.get(key, -1):
                            continue
                        for field, array in [('pos_rad',pos),('vel_rads',vel),('torque_nm',torque)]:
                            if len(array)>j:
                                p.motors[side][field] = float(array[j])
                        p.motors[side]['valid'] = len(pos)>j and len(torque)>j
                        seen[key] = stamp
                elif name == 'gamepad':
                    if stamp >= seen.get('gamepad', -1):
                        set_gamepad(p, json.loads(r['axes']), json.loads(r['buttons']), 'Recorded /joy')
                        seen['gamepad'] = stamp
                elif name == 'camera_timestamps' and stamp >= seen.get('camera', -1):
                    p.camera['frame_id'] = int(r['frame_id'])
                    seen['camera'] = stamp
                    if index >= 2:
                        dt = stamp-int(values[index-2]['t_receipt_ns'])
                        p.camera['fps'] = 1e9/dt if dt > 0 else 0.
            for key, value in [('imu_left',p.imu_left), ('imu_right',p.imu_right),
                               ('motor_left',p.motors['left']), ('motor_right',p.motors['right']),
                               ('gamepad',p.gamepad), ('camera',p.camera)]:
                value['age_ms'] = max(0, (t-seen[key])/1e6) if key in seen else 1e9
                if 'valid' in value:
                    value['valid'] = bool(value['valid'] and value['age_ms'] <= 500)
                if key == 'gamepad':
                    value['connected'] = value['connected'] and value['age_ms'] <= 1000
            p.validate()
            packets.append(p)
    else:
        raise FileNotFoundError(path)
    if not packets:
        raise ValueError('replay contains no packets')
    packets.sort(key=lambda p: p.t_host_ns)
    for p in packets:
        p.mode = 'replay'
    return packets


class VideoPreview:
    """Optional random access by recorded frame index, with bounded memory.

    Seeking in compressed video by PTS can be imprecise; scan from the start on
    backwards seeks for exact frame-index correspondence with recorder CSV.
    """
    def __init__(self, path):
        self.path = Path(path)/'camera.mp4'
        self.container = None
        self.decoder = None
        self.index = -1
        self.cached = None
        self.error = ''
        self.width = self.height = 0

    def jpeg(self, frame_id):
        if not self.path.exists() or frame_id < 0:
            return None
        try:
            import av
            import base64
            if self.container is None or frame_id < self.index:
                self.close()
                self.container = av.open(str(self.path))
                self.decoder = iter(self.container.decode(video=0))
                self.index = -1
            while self.index < frame_id:
                frame = next(self.decoder)
                self.index += 1
                if self.index == frame_id:
                    # PyAV's to_image uses optional Pillow; metrics still work without it.
                    self.width, self.height = frame.width, frame.height
                    image = frame.to_image()
                    image.thumbnail((320,240))
                    buf = io.BytesIO()
                    image.save(buf, format='JPEG', quality=50)
                    self.cached = base64.b64encode(buf.getvalue()).decode()
            return self.cached
        except (ImportError, OSError, ValueError, StopIteration) as exc:
            self.error = str(exc) or type(exc).__name__
            return None

    def close(self):
        if self.container:
            self.container.close()
        self.container = self.decoder = None
        self.index = -1


class ReplayController:
    def __init__(self, history, replay_root=None):
        roots = [Path.cwd()] if replay_root is None else (
            [replay_root] if isinstance(replay_root, (str, Path)) else replay_root)
        self.replay_roots = tuple(Path(root).expanduser().resolve() for root in roots)
        self.history = history
        self.lock = threading.RLock()
        self.packets, self.times = [], []
        self.path, self.video = '', None
        self.playing, self.speed, self.position_s = False, 1., 0.
        self.active = False
        self.index, self.anchor = -1, time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def load(self, path):
        path = permitted_path(path, self.replay_roots)
        packets = load_replay(path, roots=self.replay_roots)  # Failed loads leave current playback untouched.
        with self.lock:
            if self.video:
                self.video.close()
            self.video = VideoPreview(path) if Path(path).is_dir() else None
            self.packets = packets
            origin = packets[0].t_host_ns
            self.times = [(p.t_host_ns-origin)/1e9 for p in packets]
            self.path = str(path)
            self.active, self.playing = True, False
            self.position_s, self.index = 0., -1
            self.history.clear()
            self._publish(0)
            return self.status()

    def status(self):
        with self.lock:
            return dict(active=self.active, playing=self.playing, speed=self.speed,
                        position_s=self.position_s, duration_s=self.times[-1] if self.times else 0.,
                        frames=len(self.packets), path=self.path,
                        video_error=self.video.error if self.video else '')

    def _publish(self, index):
        p = deepcopy(self.packets[index])
        if self.video:
            # Decode only the latest display frame, not intermediate sensor packets.
            jpeg = self.video.jpeg(int(p.camera['frame_id']))
            if jpeg:
                p.camera['jpeg_b64'] = jpeg
                p.camera.update(width=self.video.width, height=self.video.height)
        self.history.append(p)
        self.index = index

    def _advance(self):
        now = time.monotonic()
        if self.playing:
            self.position_s = min(self.times[-1], self.position_s+(now-self.anchor)*self.speed)
            index = max(0, bisect_right(self.times, self.position_s)-1)
            # Retain intermediate sensor samples for plots, decode only latest video.
            for j in range(self.index+1, index):
                self.history.append(self.packets[j])
            if index != self.index:
                self._publish(index)
            if self.position_s >= self.times[-1]:
                self.playing = False
        self.anchor = now

    def control(self, action=None, seek_s=None, speed=None):
        with self.lock:
            if action not in (None, 'play','pause','seek','live'):
                raise ValueError('action must be play, pause, seek or live')
            if speed is not None and speed not in (.25,.5,1.,2.):
                raise ValueError('speed must be 0.25, 0.5, 1 or 2')
            if seek_s is not None and (type(seek_s) not in (int,float) or not math.isfinite(seek_s)):
                raise ValueError('seek_s must be finite')
            if action == 'live':
                self.active = self.playing = False
                self.history.clear()
                return self.status()
            if not self.packets:
                raise ValueError('load a replay first')
            self._advance()
            if speed is not None:
                self.speed = float(speed)
            if seek_s is not None:
                self.position_s = max(0., min(float(seek_s), self.times[-1]))
                index = max(0, bisect_right(self.times, self.position_s)-1)
                self.history.clear()
                for p in self.packets[max(0,index-self.history.max_points+1):index]:
                    self.history.append(p)
                self._publish(index)
            if action in ('play','pause'):
                self.active = True
                self.playing = action == 'play'
                if self.playing and self.position_s >= self.times[-1]:
                    self.position_s, self.index = 0., -1
                    self.history.clear()
            self.anchor = time.monotonic()
            return self.status()

    def _run(self):
        while not self.stop.wait(.05):
            with self.lock:
                if self.active and self.playing:
                    self._advance()

    def close(self):
        self.stop.set()
        self.thread.join(3.)
        if self.video:
            self.video.close()
