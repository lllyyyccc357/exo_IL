"""Thread-safe recording sessions and contained, identifier-only archive access."""
from __future__ import annotations

from collections import deque
import ipaddress
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import socket
import threading
import time
from urllib.parse import unquote, urlsplit

from .schema import TelemetryPacket, safe_json_loads

MAX_BODY = 1_000_000


def validate_trial_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9._-]+', value) or '..' in value or value == '.':
        raise ValueError('invalid trial id')
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class RecordingManager:
    def __init__(self, recordings_dir: Path):
        self.root = Path(recordings_dir).expanduser().resolve()
        self.lock = threading.RLock()
        self._file = None
        self._info = dict(active=False, trial_id='', duration_s=0., frames=0)
        self._event = ''
        self._event_seq = 0
        self._event_trial_id = ''
        self._pending = deque(maxlen=256)
        self._origin = 0.
        self._motor_type = 'rs01'

    def _safe(self, path, exists=True):
        # Reject links at every member, including links that currently point inward.
        if not path.is_relative_to(self.root):
            raise PermissionError('recording outside archive')
        member = path
        while member != self.root:
            if member.is_symlink():
                raise PermissionError('symlinked recording member')
            member = member.parent
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise PermissionError('recording outside archive')
        if exists and not resolved.exists():
            raise FileNotFoundError(path.name)
        return resolved

    def start(self, trial_id: str | None = None, scenario: str = 'live') -> dict:
        with self.lock:
            if self._file is not None:
                raise RuntimeError('recording already active')
            if not isinstance(scenario, str):
                raise ValueError('scenario must be text')
            base = validate_trial_id(trial_id if trial_id is not None else datetime.now().strftime('rec_%Y%m%d_%H%M%S'))
            self.root.mkdir(parents=True, exist_ok=True)
            candidate, suffix = base, 0
            while True:
                folder = self._safe(self.root/candidate, exists=False)
                try:
                    folder.mkdir()
                    break
                except FileExistsError:
                    suffix += 1
                    candidate = f'{base}_{suffix}'
            self._file = (folder/'telemetry.jsonl').open('x', encoding='utf-8')
            self._origin = time.monotonic()
            self._motor_type = 'rs01'
            self._info = dict(active=True, trial_id=candidate, duration_s=0., frames=0,
                              scenario=scenario, started_at=utc_now())
            self._transition('started')
            return self.status()

    def record_packet(self, packet: TelemetryPacket) -> None:
        with self.lock:
            if self._file is None:
                return
            full = packet.to_dict()
            data = {k: full[k] for k in ('seq', 't_host_ns', 'source_host', 'mode')}
            for key in ('imu_left', 'imu_right'):
                if full[key]['valid']:
                    data[key] = full[key]
            motors = full['motors']
            active = {side: motors[side] for side in ('left', 'right') if motors[side]['valid']}
            if active or motors['can_rx_fps'] or motors['can_errors']:
                active['motor_type'] = motors['motor_type']
                for key in ('can_rx_fps', 'can_errors'):
                    if motors[key]:
                        active[key] = motors[key]
                data['motors'] = active
            if full['gamepad']['connected']:
                data['gamepad'] = full['gamepad']
            camera = full['camera']
            if camera['enabled'] and camera['frame_id'] > 0:
                data['camera'] = {k: camera[k] for k in ('fps', 'width', 'height', 'frame_id', 'dropped')}
            hud = full['hud']
            if (hud['state'] != 'UNKNOWN' or hud['alert_level'] != 'info'
                    or hud['prompt_text'] or hud['prompt_title'] not in ('', 'UNKNOWN', 'Waiting for telemetry')
                    or hud['lead_leg'] != 'none' or hud['stair_score'] or hud.get('diagnostics')):
                data['hud'] = hud
            self._file.write(json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False)+'\n')
            self._file.flush()
            self._motor_type = motors['motor_type']
            self._info['frames'] += 1
            self._info['duration_s'] = max(0., time.monotonic()-self._origin)

    def stop(self) -> dict:
        with self.lock:
            if self._file is None:
                return self.status()
            self._info['duration_s'] = max(0., time.monotonic()-self._origin)
            self._file.flush()
            self._file.close()
            self._file = None
            self._info['active'] = False
            meta = {k: v for k, v in self._info.items() if k != 'active'}
            meta.update(stopped_at=utc_now(), motor_type=self._motor_type, status='complete')
            folder = self.resolve_recording(self._info['trial_id'])
            if self._info['frames'] == 0:
                self._safe(folder/'telemetry.jsonl').unlink()
                folder.rmdir()
                self._info['discarded_empty'] = True
                self._transition('stopped')
                return self.status()
            target = self._safe(folder/'metadata.json', exists=False)
            with target.open('x', encoding='utf-8') as handle:
                json.dump(meta, handle, allow_nan=False)
            self._transition('stopped')
            return self.status()

    def toggle(self, scenario: str = 'gamepad') -> tuple[str, dict]:
        with self.lock:
            return ('stopped', self.stop()) if self._file is not None else ('started', self.start(scenario=scenario))

    def status(self) -> dict:
        with self.lock:
            info = dict(self._info)
            if self._file is not None:
                info['duration_s'] = max(0., time.monotonic()-self._origin)
            return dict(info, recordings_dir=str(self.root), event=self._event,
                        event_seq=self._event_seq, event_trial_id=self._event_trial_id)

    def _transition(self, event):
        self._event_seq += 1
        self._event = event
        self._event_trial_id = self._info['trial_id']
        self._pending.append(dict(event=event, event_seq=self._event_seq,
                                  event_trial_id=self._event_trial_id))

    def packet_status(self):
        """Peek a transition; retain it until a successful send acknowledges it."""
        with self.lock:
            info = self.status()
            result = {k: info[k] for k in ('active', 'trial_id', 'duration_s', 'frames')}
            result.update(self._pending[0] if self._pending else
                          dict(event='', event_seq=self._event_seq,
                               event_trial_id=self._event_trial_id))
            return result

    def acknowledge(self, event_seq):
        with self.lock:
            while self._pending and self._pending[0]['event_seq'] <= event_seq:
                self._pending.popleft()

    def resolve_recording(self, trial_id: str) -> Path:
        with self.lock:
            name = validate_trial_id(trial_id)
            path = self.root/name
            if not path.exists() and not path.is_symlink() and not name.endswith('.jsonl'):
                path = self.root/(name+'.jsonl')
            path = self._safe(path)
            if not path.is_dir() and not (path.is_file() and path.suffix == '.jsonl'):
                raise ValueError('not a recording')
            return path

    def _jsonl(self, trial_id):
        path = self.resolve_recording(trial_id)
        return self._safe(path/'telemetry.jsonl' if path.is_dir() else path)

    def read_recording_jsonl(self, trial_id: str) -> bytes:
        with self.lock:
            return self._jsonl(trial_id).read_bytes()

    def list_recordings(self) -> list[dict]:
        with self.lock:
            if not self.root.exists():
                return []
            rows = []
            for entry in self.root.iterdir():
                try:
                    path = self.resolve_recording(entry.name)
                    telemetry = self._jsonl(entry.name)
                    meta = {}
                    if path.is_dir() and (path/'metadata.json').exists():
                        meta = safe_json_loads(self._safe(path/'metadata.json').read_bytes())
                    active = self._file is not None and entry.name == self._info['trial_id']
                    if active:
                        meta = self.status()
                    elif not meta:
                        packets = [TelemetryPacket.from_json(line) for line in telemetry.read_bytes().splitlines() if line.strip()]
                        meta = dict(frames=len(packets), duration_s=max(0., (packets[-1].t_host_ns-packets[0].t_host_ns)/1e9) if packets else 0.)
                    stat = telemetry.stat()
                    rows.append(dict(id=entry.name, name=entry.name, path=str(path), size_bytes=stat.st_size,
                                     frames=meta.get('frames', 0), duration_s=meta.get('duration_s', 0.),
                                     mtime=stat.st_mtime, active=active))
                except (OSError, ValueError, TypeError):
                    continue
            return sorted(rows, key=lambda row: row['mtime'], reverse=True)

    def delete_recording(self, trial_id: str) -> dict:
        with self.lock:
            path = self.resolve_recording(trial_id)
            if self._file is not None and path == self.root/self._info['trial_id']:
                raise RuntimeError('cannot delete active recording')
            if path.is_dir():
                for member in path.rglob('*'):
                    self._safe(member)
                shutil.rmtree(path)
            else:
                path.unlink()
            return dict(deleted=True, id=trial_id)


class PiControlServer:
    """Loopback-default HTTP controller with strict authority/origin checks."""
    def __init__(self, manager, host='127.0.0.1', port=9872, allowed_hosts=None, camera_controller=None):
        self.camera_controller = camera_controller
        self.manager = manager
        server_class = ThreadingHTTPServer
        if ':' in host:
            class IPv6HTTPServer(ThreadingHTTPServer):
                address_family = socket.AF_INET6
            server_class = IPv6HTTPServer
        self.http = server_class((host, port), self._handler())
        port = self.http.server_address[1]
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host.lower() == 'localhost'
        names = {'127.0.0.1', 'localhost', '::1'} if loopback or host in ('0.0.0.0', '::') else {host}
        self.allowed_hosts = {f'[{name}]:{port}' if ':' in name else f'{name.lower()}:{port}' for name in names}
        self.allowed_hosts.update(str(h).lower() for h in (allowed_hosts or ()))
        self.http.daemon_threads = True
        self.thread = None

    def camera_status(self):
        controller = getattr(self, 'camera_controller', None)
        return controller.camera_status() if controller else dict(enabled=False, device='none', available=False, controllable=False)

    def sensors(self, sensor='all', refresh=False):
        from .rpi_streamer import RawSource, SensorState, validate_refresh_sensor
        validate_refresh_sensor(sensor)
        controller = self.camera_controller
        if controller is None:
            return dict(SensorState('raw').sensor_status(sensor), controllable=False)
        return dict(controller.refresh_sensor(sensor) if refresh else controller.sensor_status(sensor),
                    controllable=isinstance(controller, RawSource))

    @property
    def http_address(self):
        return self.http.server_address

    def _handler(self):
        manager = self.manager
        app = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send(self, value, status=200):
                raw = isinstance(value, bytes)
                body = value if raw else json.dumps(value, allow_nan=False).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/x-ndjson' if raw else 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def _trusted_request(self):
                host = self.headers.get('Host', '').lower()
                if len(self.headers.get_all('Host', [])) != 1 or host not in app.allowed_hosts:
                    return False
                for name in ('Origin', 'Referer'):
                    values = self.headers.get_all(name, [])
                    if len(values) > 1:
                        return False
                    for value in values:
                        try:
                            parts = urlsplit(value)
                        except ValueError:
                            return False
                        if parts.scheme not in ('http', 'https') or parts.netloc.lower() != host:
                            return False
                return True

            def _dispatch(self):
                if not self._trusted_request():
                    self.close_connection = True
                    return self._send({'error': 'untrusted authority or origin'}, 403)
                try:
                    path = unquote(urlsplit(self.path).path)
                    data = {}
                    if self.command == 'POST':
                        if self.headers.get('Transfer-Encoding'):
                            raise ValueError('transfer encoding unsupported')
                        length = int(self.headers.get('Content-Length', '0'))
                        if not 0 < length <= MAX_BODY:
                            return self._send({'error': 'body must be 1..1000000 bytes'}, 413)
                        self.connection.settimeout(5.)
                        data = safe_json_loads(self.rfile.read(length))
                        if not isinstance(data, dict):
                            raise ValueError('JSON object required')
                    if self.command == 'GET' and path == '/api/sensors/status':
                        return self._send(app.sensors())
                    if self.command == 'POST' and path == '/api/sensors/refresh':
                        return self._send(app.sensors(data.get('sensor', 'all'), refresh=True))
                    if self.command == 'GET' and path == '/api/camera/status':
                        return self._send(app.camera_status())
                    if self.command == 'POST' and path in ('/api/camera/start', '/api/camera/stop'):
                        controller = getattr(app, 'camera_controller', None)
                        if controller is None:
                            return self._send(app.camera_status(), 409)
                        return self._send(controller.set_camera_enabled(path.endswith('/start')))
                    if self.command == 'GET' and path == '/api/record/status':
                        return self._send(dict(manager.status(), camera_enabled=app.camera_status()['enabled']))
                    if self.command == 'POST' and path == '/api/record/start':
                        return self._send(manager.start(data.get('trial_id'), data.get('scenario', 'live')))
                    if self.command == 'POST' and path == '/api/record/stop':
                        return self._send(manager.stop())
                    if self.command == 'GET' and path == '/api/recordings':
                        return self._send(manager.list_recordings())
                    prefix = '/api/recordings/'
                    if path.startswith(prefix):
                        name = path[len(prefix):]
                        if self.command == 'GET' and name.endswith('/jsonl'):
                            return self._send(manager.read_recording_jsonl(name[:-6]))
                        if self.command == 'DELETE':
                            return self._send(manager.delete_recording(name))
                    self._send({'error': 'not found'}, 404)
                except PermissionError as exc:
                    self._send({'error': str(exc)}, 403)
                except RuntimeError as exc:
                    self._send({'error': str(exc)}, 409)
                except (ValueError, TypeError, OSError) as exc:
                    self._send({'error': str(exc)}, 400)

            do_GET = do_POST = do_DELETE = _dispatch
        return Handler

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
            self.thread.start()
        return self

    def close(self):
        if self.thread is not None:
            self.http.shutdown()
            self.thread.join(2.)
            self.thread = None
        self.http.server_close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
