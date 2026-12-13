"""Threaded stdlib HTTP/SSE server and independent UDP receiver.

Bind HTTP to loopback by default. Replay paths are local to the dashboard host.
This trusted-LAN development server has no authentication or TLS.
"""
from __future__ import annotations

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import tempfile
import ipaddress
import socket
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from .pi_launcher import PiLaunchConfig, PiLifecycleManager

from .recorder_ctl import RecordingManager, validate_trial_id

from .schema import TelemetryHistory, TelemetryPacket, safe_json_loads
from .replay import ReplayController
from .static_ui import HTML

MAX_BODY = 1_000_000
LOG = logging.getLogger(__name__)


def plot_packets(packets):
    for p in packets:
        p['camera'].pop('jpeg_b64', None)
    return packets


class ManagedReplayController(ReplayController):
    """Own one downloaded replay; never put downloads in the recording archive."""
    temporary = None

    def _cleanup_download(self):
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None

    def load(self, path):
        with self.lock:
            result = super().load(path)
            self._cleanup_download()
            return result

    def load_download(self, content):
        with self.lock:
            temporary = tempfile.TemporaryDirectory(prefix='exo_replay_')
            path = Path(temporary.name)/'telemetry.jsonl'
            roots = self.replay_roots
            try:
                path.write_bytes(content)
                self.replay_roots = roots + (Path(temporary.name),)
                result = self.load(path)
                self.temporary = temporary
                return result
            except Exception:
                temporary.cleanup()
                raise
            finally:
                self.replay_roots = roots

    def control(self, **kwargs):
        with self.lock:
            result = super().control(**kwargs)
            if kwargs.get('action') == 'live':
                self._cleanup_download()
            return result

    def close(self):
        super().close()
        with self.lock:
            self._cleanup_download()


class DashboardServer:
    """Embeddable server. Pass HTTP/UDP ports 0 for isolated integration tests."""
    def __init__(self, host='127.0.0.1', port=8765, udp_host='0.0.0.0', udp_port=9870,
                 max_points=600, demo=False, replay_root=None, allowed_hosts=None,
                 recordings_dir='./exo_recordings', remote_control_url=None, pi_config=None):
        self.recorder = RecordingManager(Path(recordings_dir))
        self.recordings_dir = self.recorder.root
        self._remote_lock = threading.RLock()
        self.remote_control_url = (remote_control_url or '').rstrip('/')
        self.pi_manager = PiLifecycleManager(pi_config, self.set_remote_control_url)
        if self.remote_control_url:
            parts = urlsplit(self.remote_control_url)
            if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
                raise ValueError('remote control URL must be an HTTP(S) base URL')
        self.history = TelemetryHistory(max_points)
        self.stop = threading.Event()
        self.threads = []
        self.rejected = 0
        self.last_error = ''
        self.replay = None
        self.http = self.udp = None
        self.demo = demo
        try:
            self.http = ThreadingHTTPServer((host, port), self._handler())
            self.http.daemon_threads = True
            bound_port = self.http.server_address[1]
            names = {host}
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = host.lower() == 'localhost'
            if loopback or host in ('0.0.0.0', '::'):
                names = {'127.0.0.1', 'localhost', '::1'}
            self.allowed_hosts = {f'[{name}]:{bound_port}' if ':' in name else
                                  f'{name.lower()}:{bound_port}' for name in names}
            self.allowed_hosts.update(str(h).lower() for h in (allowed_hosts or ()))
            self.udp = socket.socket(socket.AF_INET6 if ':' in udp_host else socket.AF_INET, socket.SOCK_DGRAM)
            self.udp.bind((udp_host, udp_port))
            self.udp.settimeout(.2)
            roots = [self.recordings_dir] if replay_root is None else ([replay_root] if isinstance(replay_root, (str, Path)) else list(replay_root))
            roots.append(self.recorder.root)
            self.replay = ManagedReplayController(self.history, replay_root=roots)
        except Exception:
            if self.http:
                self.http.server_close()
            if self.udp:
                self.udp.close()
            raise

    @property
    def remote_control_url(self):
        with self._remote_lock:
            return self._remote_control_url

    @remote_control_url.setter
    def remote_control_url(self, url):
        self.set_remote_control_url(url)

    def set_remote_control_url(self, url):
        url = (url or '').rstrip('/')
        if url:
            parts = urlsplit(url)
            if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
                raise ValueError('remote control URL must be an HTTP(S) base URL')
        with self._remote_lock:
            self._remote_control_url = url

    @property
    def http_address(self):
        return self.http.server_address

    @property
    def udp_address(self):
        return self.udp.getsockname()

    def status(self):
        return dict(self.history.stats(recorded=self.replay.active), udp_port=self.udp_address[1], rejected=self.rejected,
                    last_error=self.last_error, replay=self.replay.status(), demo=self.demo)

    def ingest(self, packet):
        with self.replay.lock:
            if self.replay.active:
                return False
            if getattr(self, 'recorder', None) is not None:
                packet = deepcopy(packet) if isinstance(packet, TelemetryPacket) else TelemetryPacket.from_dict(packet)
                local = self.recorder.packet_status()
                if local['active'] or local['event']:
                    packet.recording = local
                self.recorder.record_packet(packet)
            self.history.append(packet)
            return True

    def _remote(self, path, method='GET', data=None, raw=False):
        remote_url = self.remote_control_url
        if not remote_url:
            raise ValueError('remote control is not configured')
        body = json.dumps(data).encode() if data is not None else None
        request = Request(remote_url+path, data=body, method=method,
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=5.) as response:
                content = response.read(256*1024*1024+1)
            if len(content) > 256*1024*1024:
                raise ValueError('remote recording exceeds 256 MiB')
            return content if raw else safe_json_loads(content)
        except HTTPError as exc:
            if exc.code == 409:
                raise RuntimeError('remote recording is active or already started') from exc
            raise ValueError('remote controller returned HTTP '+str(exc.code)) from exc

    def sensors(self, sensor='all', refresh=False):
        from .rpi_streamer import sensor_snapshot, validate_refresh_sensor
        validate_refresh_sensor(sensor)
        remote = None
        if self.remote_control_url:
            remote = self._remote('/api/sensors/'+('refresh' if refresh else 'status'),
                                  'POST' if refresh else 'GET', {'sensor': sensor} if refresh else None)
        # stats() is TelemetryHistory's live freshness snapshot API.
        with self.history._lock:
            snapshot = self.history.stats()
            latest = self.history.latest
        packet = TelemetryPacket.from_dict(latest) if latest else TelemetryPacket()
        for key, value in snapshot['channels'].items():
            channel = packet.motors[key[6:]] if key.startswith('motor_') else getattr(packet, key)
            channel['age_ms'] = value['age_ms']
        local = sensor_snapshot(packet, sensor, packet.hud.get('diagnostics', []))
        local['statuses']['can'].update(fresh=not snapshot['stale'],
                                        ok=not snapshot['stale'] and local['statuses']['can']['ok'])
        return dict(remote if remote is not None else dict(local, ok=True, detail='Local freshness snapshot refreshed'),
                    controllable=bool(self.remote_control_url), history=snapshot,
                    channels=snapshot['channels'], local_statuses=local['statuses'])

    def camera_control(self, action='status'):
        if self.remote_control_url:
            return dict(self._remote('/api/camera/'+action,
                                     'GET' if action == 'status' else 'POST',
                                     None if action == 'status' else {}), controllable=True)
        latest = self.history.latest
        return dict(enabled=bool(latest and latest['camera']['enabled']),
                    controllable=False, device='none', available=False)

    def recording_status(self):
        remote = bool(self.remote_control_url)
        info = self._remote('/api/record/status') if remote else self.recorder.status()
        return dict(info, target='remote' if remote else 'local', remote_url=self.remote_control_url)

    def recording_control(self, action, data):
        if self.remote_control_url:
            if action == 'start' and data.get('trial_id') is not None:
                validate_trial_id(data['trial_id'])
            self._remote('/api/record/'+action, 'POST', data)
        elif action == 'start':
            with self.replay.lock:
                self.recorder.start(data.get('trial_id'), data.get('scenario', 'laptop'))
                if self.replay.active:
                    self.replay.control(action='live')
        else:
            self.recorder.stop()
        return self.recording_status()

    def recordings(self):
        rows = [dict(row, source='local') for row in self.recorder.list_recordings()]
        if self.remote_control_url:
            rows.extend(dict(row, source='remote') for row in self._remote('/api/recordings'))
        return sorted(rows, key=lambda row: row['mtime'], reverse=True)

    def archive_action(self, action, data):
        name = validate_trial_id(data.get('id'))
        source = data.get('source', 'local')
        if source not in ('local', 'remote'):
            raise ValueError('source must be local or remote')
        if action == 'delete':
            if source == 'remote':
                return self._remote('/api/recordings/'+name, 'DELETE')
            return self.recorder.delete_recording(name)
        if self.recorder.status()['active']:
            raise RuntimeError('stop local recording before replay')
        if source == 'local':
            # Use checked telemetry member, never an unchecked directory member.
            return self.replay.load(self.recorder._jsonl(name))
        content = self._remote('/api/recordings/'+name+'/jsonl', raw=True)
        return self.replay.load_download(content)

    def _reject(self, exc):
        self.rejected += 1
        self.last_error = str(exc)[:500]

    def _listen(self):
        while not self.stop.is_set():
            try:
                data, _ = self.udp.recvfrom(65535)
                self.ingest(TelemetryPacket.from_json(data))
            except socket.timeout:
                continue
            except (ValueError, TypeError, OverflowError, RecursionError, UnicodeDecodeError, json.JSONDecodeError, KeyError) as exc:
                self._reject(exc)
            except OSError:
                if not self.stop.is_set():
                    LOG.exception('UDP receive failed')
                break

    def _mock(self):
        from .rpi_streamer import MockSource
        source, seq = MockSource(), 0
        while not self.stop.is_set():
            self.ingest(source.sample(seq))
            seq += 1
            self.stop.wait(.05)

    def _handler(self):
        app = self
        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_):
                pass

            def _send(self, payload, status=200, mime='application/json; charset=utf-8'):
                body = payload.encode() if isinstance(payload, str) else json.dumps(payload, allow_nan=False).encode()
                self.send_response(status)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(body)

            def _trusted_request(self):
                host = self.headers.get('Host', '').lower()
                if len(self.headers.get_all('Host', [])) != 1 or host not in app.allowed_hosts:
                    return False
                for name in ('Origin', 'Referer'):
                    if len(self.headers.get_all(name, [])) > 1:
                        return False
                    value = self.headers.get(name)
                    if value is not None:
                        try:
                            parts = urlsplit(value)
                        except ValueError:
                            return False
                        if parts.scheme not in ('http', 'https') or parts.netloc.lower() != host:
                            return False
                return True

            def do_GET(self):
                if not self._trusted_request():
                    self.close_connection = True
                    return self._send({'error':'untrusted authority'}, 403)
                path = urlsplit(self.path).path
                try:
                    if path == '/':
                        return self._send(HTML, mime='text/html; charset=utf-8')
                    if path == '/api/pi/status':
                        return self._send(app.pi_manager.status())
                    if path == '/api/sensors/status':
                        return self._send(app.sensors())
                    if path == '/api/camera/status':
                        return self._send(app.camera_control())
                    if path == '/api/record/status':
                        return self._send(app.recording_status())
                    if path == '/api/recordings':
                        return self._send(app.recordings())
                    if path == '/api/latest':
                        return self._send(app.history.latest)
                    if path == '/api/history':
                        return self._send(plot_packets(app.history.snapshot()))
                    if path == '/api/status':
                        return self._send(app.status())
                    if path == '/api/stream':
                        return self._sse()
                    self._send({'error':'not found'}, 404)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                except PermissionError as exc:
                    self._send({'error': str(exc)}, 403)
                except (ValueError, TypeError, OSError) as exc:
                    self._send({'error': str(exc)}, 400)

            def _sse(self):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.connection.settimeout(3.)
                seen, last = -1, 0.
                while not app.stop.is_set():
                    gen = app.history.generation
                    if seen != gen or time.monotonic()-last >= 1.:
                        # One event carries every intervening sensor sample, latest JPEG only.
                        points = app.history.snapshot()
                        delta = gen-seen if seen >= 0 else len(points)
                        payload = dict(latest=app.history.latest, status=app.status(),
                                       packets=plot_packets(points[-max(1,delta):]) if delta else [],
                                       generation=gen, epoch=app.history.epoch)
                        self.wfile.write(('event: telemetry\ndata: '+json.dumps(payload, separators=(',',':'))+'\n\n').encode())
                        self.wfile.flush()
                        seen, last = gen, time.monotonic()
                    app.stop.wait(.05)

            def do_POST(self):
                try:
                    if not self._trusted_request():
                        self.close_connection = True
                        return self._send({'error':'untrusted authority or origin'}, 403)
                    if self.headers.get('Transfer-Encoding'):
                        raise ValueError('transfer encoding unsupported')
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= MAX_BODY:
                        self.close_connection = True
                        return self._send({'error':'body must be 1..1000000 bytes'}, 413)
                    self.connection.settimeout(5.)
                    data = safe_json_loads(self.rfile.read(size))
                    if not isinstance(data, dict):
                        raise ValueError('JSON object required')
                    path = urlsplit(self.path).path
                    if path.startswith('/api/pi/'):
                        pi_actions = {'/api/pi/probe': app.pi_manager.probe, '/api/pi/start': app.pi_manager.start,
                                      '/api/pi/stop': lambda _: app.pi_manager.stop(),
                                      '/api/pi/hud/start': app.pi_manager.start_hud,
                                      '/api/pi/hud/stop': lambda _: app.pi_manager.stop_hud()}
                        if path in pi_actions:
                            return self._send(pi_actions[path](data))
                    if path == '/api/sensors/refresh':
                        return self._send(app.sensors(data.get('sensor', 'all'), refresh=True))
                    if path in ('/api/camera/start', '/api/camera/stop'):
                        return self._send(app.camera_control(path.rsplit('/', 1)[-1]))
                    if path in ('/api/record/start', '/api/record/stop'):
                        return self._send(app.recording_control(path.rsplit('/', 1)[-1], data))
                    if path in ('/api/recordings/load', '/api/recordings/delete'):
                        return self._send(app.archive_action(path.rsplit('/', 1)[-1], data))
                    if path == '/api/ingest':
                        accepted = app.ingest(TelemetryPacket.from_dict(data))
                        return self._send({'accepted':accepted}, 200 if accepted else 409)
                    if path == '/api/replay/load':
                        if getattr(app, 'recorder', None) and app.recorder.status()['active']:
                            raise RuntimeError('stop local recording before replay')
                        if not isinstance(data.get('path'), str) or not data['path']:
                            raise ValueError('path is required (on dashboard host)')
                        return self._send(app.replay.load(data['path']))
                    if path == '/api/replay/control':
                        return self._send(app.replay.control(**data))
                    self._send({'error':'not found'}, 404)
                except RuntimeError as exc:
                    self._send({'error':str(exc)}, 409)
                except PermissionError as exc:
                    app._reject(exc)
                    self._send({'error':str(exc)}, 403)
                except (ValueError, TypeError, OverflowError, RecursionError, UnicodeDecodeError,
                        json.JSONDecodeError, OSError, KeyError) as exc:
                    app._reject(exc)
                    self._send({'error':str(exc)}, 400)

        return Handler

    def start(self):
        if self.threads:
            return self
        for target in (self.http.serve_forever, self._listen):
            thread = threading.Thread(target=target, daemon=True)
            self.threads.append(thread)
            thread.start()
        if self.demo:
            thread = threading.Thread(target=self._mock, daemon=True)
            self.threads.append(thread)
            thread.start()
        return self

    def close(self):
        self.stop.set()
        self.pi_manager.close()
        self.udp.close()
        self.replay.close()
        self.recorder.stop()
        if self.threads:
            self.http.shutdown()
        self.http.server_close()
        for thread in self.threads:
            thread.join(2.)
        self.threads.clear()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
