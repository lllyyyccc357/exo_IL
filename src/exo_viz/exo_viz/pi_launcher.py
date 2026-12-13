"""Validated, read-only Pi telemetry/HUD lifecycle over non-interactive SSH."""
from collections import deque
from dataclasses import asdict, dataclass, replace
import ipaddress
import math
import os
import re
import shlex
import select
import socket
import subprocess
import threading
import time


def host(value):
    if not isinstance(value, str) or not value or value.startswith('-'):
        raise ValueError('invalid host')
    try:
        ipaddress.ip_address(value)
        if '%' in value:
            raise ValueError('scoped addresses unsupported')
        return value
    except ValueError:
        if len(value) > 253 or not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\.?', value):
            raise ValueError('invalid host')
        if any(not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', part)
               for part in value.rstrip('.').split('.')):
            raise ValueError('invalid hostname')
        if re.fullmatch(r'[0-9.]+', value):
            raise ValueError('invalid IPv4 address')
    return value


def path(value):
    if not isinstance(value, str) or not re.fullmatch(r'[~A-Za-z0-9._/-]+', value) or '..' in value or value.startswith('-'):
        raise ValueError('invalid remote path')
    if '~' in value and not (value == '~' or value.startswith('~/') and '~' not in value[1:]):
        raise ValueError('only ~/ home expansion is supported')
    return value


def quote(value):
    value = str(value)
    return '"$HOME"' + shlex.quote(value[1:]) if value.startswith('~/') else ('"$HOME"' if value == '~' else shlex.quote(value))


def authority(name, port):
    return f'[{name}]:{port}' if ':' in name else f'{name}:{port}'


@dataclass(frozen=True)
class PiLaunchConfig:
    pi_host: str = 'lycraspi.local'
    pi_user: str = 'lycraspi'
    ssh_key: str = ''
    remote_repo: str = '~/exo_il_rpi'
    remote_python: str = '~/yolo_bench/.venv/bin/python'
    remote_hud_python: str = '~/rokid_rpi_bt/.venv/bin/python'
    remote_rokid_repo: str = '~/rokid_rpi_bt'
    source: str = 'raw'
    motor_type: str = 'ak10_9_servo'
    joystick: str = '/dev/input/js0'
    can_iface: str = 'can0'
    camera: str = '/dev/video0'
    camera_off: bool = False
    recordings_dir: str = '~/exo_recordings'
    record_toggle_btn: int = 7
    rate_hz: float = 20.0
    laptop_host: str = ''
    udp_port: int = 9870
    control_port: int = 9872
    hud_port: int = 9871
    start_hud: bool = False
    rokid_mode: str = 'custom_view'
    rokid_mac: str = 'AC:86:D1:54:A4:A9'
    rokid_uuid: str = '6f09b1e1-446d-4fa7-b0f1-1e7e122f6c2d'
    rokid_channel: int = 3

    def __post_init__(self):
        host(self.pi_host)
        if self.laptop_host != '':
            host(self.laptop_host)
        for name, pattern in [('pi_user', r'[A-Za-z0-9._-]+'), ('can_iface', r'[A-Za-z0-9_-]{1,15}'),
                              ('rokid_mac', r'(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}'),
                              ('rokid_uuid', r'[0-9A-Fa-f]{8}-(?:[0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12}')]:
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(pattern, value) or (name == 'pi_user' and value.startswith('-')):
                raise ValueError('invalid '+name)
        if not isinstance(self.ssh_key, str) or self.ssh_key.startswith('-') or any(ord(c) < 32 or ord(c) == 127 for c in self.ssh_key):
            raise ValueError('invalid ssh_key')
        object.__setattr__(self, 'ssh_key', os.path.expanduser(self.ssh_key))
        for name in ('remote_repo', 'remote_python', 'remote_hud_python', 'remote_rokid_repo', 'recordings_dir'):
            path(getattr(self, name))
        for name in ('joystick', 'camera'):
            value = getattr(self, name)
            if value != 'none' and (not isinstance(value, str) or not value.startswith('/dev/') or path(value) != value):
                raise ValueError('invalid '+name)
        for name, choices in [('source', ('raw', 'ros2', 'mock')), ('motor_type', ('rs01', 'ak10_9_servo', 'ak10_9_mit')), ('rokid_mode', ('custom_view', 'toast'))]:
            if getattr(self, name) not in choices:
                raise ValueError('invalid '+name)
        for name, low, high in [('record_toggle_btn', -1, 31), ('udp_port', 1024, 65535), ('control_port', 1024, 65535), ('hud_port', 1024, 65535), ('rokid_channel', 1, 30)]:
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError('invalid '+name)
        if type(self.rate_hz) not in (int, float) or not math.isfinite(self.rate_hz) or not 1 <= self.rate_hz <= 100:
            raise ValueError('invalid rate_hz')
        if type(self.camera_off) is not bool or type(self.start_hud) is not bool:
            raise ValueError('camera_off and start_hud must be booleans')


class PiLifecycleManager:
    def __init__(self, config=None, on_remote_url_change=None, *, popen=None, runner=None):
        self.config = config or PiLaunchConfig()
        self.callback = on_remote_url_change or (lambda url: None)
        self.popen = popen or subprocess.Popen
        self.runner = runner or subprocess.run
        self.lock = threading.RLock()
        self.logs = deque(maxlen=40)
        self.stream = self.hud = None
        self.stream_config = self.hud_config = None
        self.last_error = ''
        self.started_at = None
        self.remote_url = ''
        self.closed = False
        self.readers = {}

    def _config(self, overrides):
        try:
            return replace(self.config, **(overrides or {}))
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    def _ssh(self, cfg, command):
        # Revalidate even when passed a caller-provided configuration.
        cfg = replace(cfg)
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ServerAliveInterval=15', '-o', 'StrictHostKeyChecking=accept-new']
        if cfg.ssh_key:
            argv += ['-i', cfg.ssh_key]
        return argv + ['--', f'{cfg.pi_user}@{cfg.pi_host}', command]

    def _url(self, value):
        self.remote_url = value
        self.callback(value)

    def _poll(self):
        for name in ('stream', 'hud'):
            proc = getattr(self, name)
            if proc is not None and proc.poll() is not None:
                self._join_reader(proc)
                code = proc.returncode
                self.logs.append(f'{name} exited ({code})')
                if code:
                    self.last_error = f'{name} SSH exited ({code})'
                setattr(self, name, None)
                if name == 'stream':
                    self._url('')

    def status(self):
        with self.lock:
            self._poll()
            return dict(running=self.stream is not None, hud_running=self.hud is not None,
                        state='running' if self.stream else ('error' if self.last_error else 'stopped'),
                        config=asdict(self.config), remote_control_url=self.remote_url,
                        stream_pid=self.stream.pid if self.stream else None,
                        hud_pid=self.hud.pid if self.hud else None, last_error=self.last_error,
                        log_tail=list(self.logs), started_at=self.started_at)

    def probe(self, overrides=None):
        with self.lock:
            cfg = self._config(overrides)
            try:
                result = self.runner(self._ssh(cfg, 'true'), shell=False, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5, text=True)
                return dict(reachable=result.returncode == 0, pi_host=cfg.pi_host,
                            detail=str(result.stdout or ('SSH OK' if result.returncode == 0 else 'SSH failed'))[-2000:])
            except (OSError, subprocess.TimeoutExpired) as exc:
                return dict(reachable=False, pi_host=cfg.pi_host, detail=str(exc))

    def _resolve(self, cfg):
        if cfg.laptop_host:
            return cfg
        # UDP connect does not transmit data. Try every IPv4/IPv6 route returned by DNS.
        addresses = socket.getaddrinfo(cfg.pi_host, 9, type=socket.SOCK_DGRAM)
        addresses.sort(key=lambda item: item[0] != socket.AF_INET)
        for family, kind, proto, _, address in addresses:
            try:
                with socket.socket(family, kind, proto) as sock:
                    sock.settimeout(2)
                    sock.connect(address)
                    return replace(cfg, laptop_host=host(sock.getsockname()[0]))
            except OSError:
                continue
        raise ValueError('cannot detect laptop IP; set laptop_host explicitly')

    def _control_host(self, cfg):
        # An auto-detected laptop address reflects the selected route's family.
        if ':' in cfg.laptop_host or ':' in cfg.pi_host:
            return '::'
        try:
            addresses = socket.getaddrinfo(cfg.pi_host, cfg.control_port, type=socket.SOCK_STREAM)
        except OSError:
            return '0.0.0.0'
        return '::' if addresses and all(a[0] == socket.AF_INET6 for a in addresses) else '0.0.0.0'

    def _command(self, cfg, hud=False):
        paths = [cfg.remote_repo+'/src/exo_viz', cfg.remote_repo+'/src/exo_hud', cfg.remote_repo+'/src/exo_hardware', cfg.remote_rokid_repo]
        args = [cfg.remote_hud_python if hud else cfg.remote_python, '-u', '-m', 'exo_hud' if hud else 'exo_viz', 'run' if hud else 'stream']
        if hud:
            args += ['--display', 'rokid', '--transport', 'socket', '--source', 'udp', '--host', '127.0.0.1', '--port', cfg.hud_port,
                     '--mac', cfg.rokid_mac, '--uuid', cfg.rokid_uuid, '--channel', cfg.rokid_channel, '--rokid-mode', cfg.rokid_mode, '--headless']
        else:
            args += ['--source', cfg.source, '--target-host', cfg.laptop_host, '--target-port', cfg.udp_port,
                     '--motor-type', cfg.motor_type, '--joystick', cfg.joystick, '--can-iface', cfg.can_iface,
                     '--camera', cfg.camera, '--recordings-dir', cfg.recordings_dir, '--record-toggle-btn', cfg.record_toggle_btn,
                     '--rate-hz', cfg.rate_hz, '--control-host', self._control_host(cfg),
                     '--control-port', cfg.control_port, '--control-allowed-hosts', authority(cfg.pi_host, cfg.control_port),
                     '--also-hud-port', cfg.hud_port]
            if cfg.camera_off:
                args += ['--camera-off']
        return 'cd '+quote(cfg.remote_repo)+' && exec env '+ 'PYTHONPATH='+':'.join(quote(p) for p in paths)+' '+ ' '.join(quote(a) for a in args)

    def _spawn(self, cfg, hud=False):
        proc = self.popen(self._ssh(cfg, self._command(cfg, hud)), shell=False, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        stopped = threading.Event()
        def read():
            try:
                try:
                    fd = proc.stdout.fileno()
                except (OSError, ValueError):
                    fd = None  # In-memory streams used by injected process factories.
                pending = b''
                while not stopped.is_set():
                    if fd is not None:
                        if not select.select([fd], [], [], .1)[0]:
                            continue
                        data = os.read(fd, 4096)
                    else:
                        data = proc.stdout.readline(4096)
                    if not data:
                        break
                    if isinstance(data, str):
                        data = data.encode('utf-8')
                    pending += data
                    while b'\n' in pending or len(pending) >= 4096:
                        end = min(pending.find(b'\n')+1 or 4096, 4096)
                        line, pending = pending[:end], pending[end:]
                        self.logs.append(('hud: ' if hud else 'stream: ')+line.decode('utf-8', errors='replace').rstrip())
                if pending:
                    self.logs.append(('hud: ' if hud else 'stream: ')+pending.decode('utf-8', errors='replace').rstrip())
            except (OSError, ValueError) as exc:
                self.logs.append('Log reader: '+str(exc))
            finally:
                proc.stdout.close()
        reader = threading.Thread(target=read, daemon=True)
        self.readers[proc] = (reader, stopped)
        reader.start()
        return proc

    def start(self, overrides=None):
        with self.lock:
            cfg = self._config(overrides)
            self._poll()
            if self.closed or self.stream:
                raise RuntimeError('manager closed or stream already running')
            cfg = self._resolve(cfg)
            if self.hud and any(getattr(cfg, k) != getattr(self.hud_config, k) for k in ('pi_host', 'pi_user', 'hud_port')):
                raise RuntimeError('stop HUD before changing stream configuration')
            try:
                self.stream = self._spawn(cfg)
                self.stream_config = self.config = cfg
                self.started_at = time.time()
                self.last_error = ''
                self._url('http://'+authority(cfg.pi_host, cfg.control_port))
                if cfg.start_hud and not self.hud:
                    self.start_hud()
            except Exception as exc:
                self.last_error = str(exc)
                self.stop()
                raise
            return self.status()

    def start_hud(self, overrides=None):
        with self.lock:
            cfg = self._config(overrides)
            self._poll()
            if self.closed or self.hud:
                raise RuntimeError('manager closed or HUD already running')
            if self.stream and any(getattr(cfg, k) != getattr(self.stream_config, k) for k in ('pi_host', 'pi_user', 'hud_port')):
                raise ValueError('HUD must use the running streamer host and UDP port')
            self.hud = self._spawn(cfg, True)
            self.hud_config = cfg
            if not self.stream:
                self.config = cfg
            return self.status()

    def _join_reader(self, proc):
        entry = self.readers.get(proc)
        if entry is not None:
            reader, stopped = entry
            stopped.set()
            reader.join(timeout=.5)
            if not reader.is_alive():
                del self.readers[proc]

    def _terminate(self, name):
        proc = getattr(self, name)
        if proc is not None:
            try:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.logs.append(str(exc))
            self._join_reader(proc)
            setattr(self, name, None)

    def _cleanup_remote(self, cfg, pattern):
        if cfg is None:
            return
        try:
            self.runner(self._ssh(cfg, 'pkill -f '+shlex.quote(pattern)), shell=False,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.logs.append('Remote cleanup: '+str(exc))

    def stop_hud(self):
        with self.lock:
            self._cleanup_remote(self.hud_config, '[e]xo_hud run')
            self._terminate('hud')
            self.hud_config = None
            return self.status()

    def stop(self):
        with self.lock:
            self._cleanup_remote(self.stream_config, '[e]xo_viz stream')
            self._cleanup_remote(self.hud_config, '[e]xo_hud run')
            self._terminate('stream')
            self._terminate('hud')
            self.stream_config = self.hud_config = None
            self._url('')
            return self.status()

    def close(self):
        with self.lock:
            self.closed = True
            self.stop()
