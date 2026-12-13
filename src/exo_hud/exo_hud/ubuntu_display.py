"""Standard-library desktop, terminal and browser mirrors."""
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import sys
import threading
from .state import ExoHudState

COLORS = {'INFO': '#4ade80', 'WARN': '#facc15', 'CRITICAL': '#fb7185'}


class TerminalHudDisplay:
    def __init__(self, stream=None, ansi=None):
        self.stream = stream or sys.stdout
        self.ansi = self.stream.isatty() if ansi is None else ansi
        self.state = ExoHudState()

    def update(self, state):
        self.state = state
        prefix = '\033[2J\033[H' if self.ansi else ''
        badge = state.format_recording_badge()
        if self.ansi:
            badge = ('\033[1;37;41m' if state.recording else '\033[90m') + badge + '\033[0m'
        self.stream.write(prefix + badge + f' | Motor {state.motor_type or "--"}\n' + '\n'.join(state.format_hud_lines()) +
                          f'\n{state.source} | {state.intent_label} | Camera {state.camera_fps:.1f} fps | {state.timestamp_ns}\n')
        self.stream.flush()

    def close(self):
        pass


class UbuntuHudWindow:
    """Tk operations remain on the creating (main) thread. Headless keeps model."""
    def __init__(self, *, headless=False):
        self.state = ExoHudState()
        self.events = deque(maxlen=100)
        self.root = None
        self.closed = False
        self.labels = {}
        if headless or not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            return
        try:
            import tkinter as tk
            root = self.root = tk.Tk()
            root.title('EXO · Glasses HUD + Exoskeleton Status')
            root.geometry('1100x780')
            root.configure(bg='#0b1220')
            root.protocol('WM_DELETE_WINDOW', self.close)
            def label(parent, name, text, size=13):
                item = tk.Label(parent, text=text, font=('DejaVu Sans', size),
                                bg='#111e32', fg='#e2e8f0', justify='left', anchor='w',
                                padx=16, pady=12, wraplength=1000)
                item.pack(fill='x', padx=16, pady=4)
                self.labels[name] = item
            label(root, 'source', 'DEMO / LIVE', 12)
            label(root, 'recording', '⏸ STANDBY', 22)
            label(root, 'mode', 'EXO STATUS', 22)
            label(root, 'prompt', '等待状态 / Waiting for status', 20)
            label(root, 'preview', 'GLASSES HUD PREVIEW', 14)
            cards = tk.Frame(root, bg='#0b1220')
            cards.pack(fill='x')
            for side in ('left', 'right'):
                card = tk.Frame(cards, bg='#111e32')
                card.pack(side='left', fill='both', expand=True)
                label(card, side, side.upper() + ' · IMU + MOTOR', 14)
            label(root, 'health', 'GAMEPAD | CAN | IMU | CAMERA', 13)
            label(root, 'events', 'EVENT LOG', 11)
        except Exception as exc:
            logging.getLogger(__name__).warning('Desktop unavailable; model/headless mode: %s', exc)
            if self.root is not None:
                self.root.destroy()
            self.root = None

    @property
    def headless(self):
        return self.root is None

    @property
    def recording_badge(self):
        return self.state.format_recording_badge()

    def update(self, state):
        old = self.state
        self.state = state
        if (old.mode, old.alert_level, old.prompt_text, old.recording) != (state.mode, state.alert_level, state.prompt_text, state.recording):
            self.events.append(f'{state.timestamp_ns} · {state.mode} · {self.recording_badge} · {state.prompt_text}')
        if self.root is None or self.closed:
            return
        try:
            self.labels['recording'].configure(text=self.recording_badge + f' | Motor {state.motor_type or "--"}',
                                               fg='#ffffff' if state.recording else '#94a3b8',
                                               bg='#b91c1c' if state.recording else '#111e32')
            self.labels['mode'].configure(text=f'{state.mode}  /  {state.gate_state}  ·  {state.alert_level}', fg=COLORS[state.alert_level])
            self.labels['prompt'].configure(text=f'{state.prompt_title}\n{state.prompt_text}', fg=COLORS[state.alert_level])
            self.labels['source'].configure(text=f'{"DEMO / REPLAY" if state.source in ("mock", "file") else "LIVE"} · {state.source} · {state.timestamp_ns} ns · {state.intent_label}')
            self.labels['preview'].configure(text='GLASSES HUD PREVIEW\n' + '\n'.join(state.format_hud_lines()), bg='#000000', fg='#00ff00')
            for side in ('left', 'right'):
                self.labels[side].configure(text=f'{side.upper()} · IMU {getattr(state, "imu_" + side + "_pitch_deg"):+.1f}°\nMotor {getattr(state, "motor_" + side + "_torque_nm"):+.2f} Nm  |  {getattr(state, "motor_" + side + "_pos_rad"):+.2f} rad')
            self.labels['health'].configure(text=f'● GAMEPAD {"OK" if state.gamepad_connected else "OFF"}   ● CAN {"OK" if state.can_ok else "OFF"}   ● IMU {"OK" if state.imu_ok else "OFF"}   ● CAMERA {state.camera_fps:.1f} fps\nMotors {"ENABLED" if state.motors_enabled else "DISABLED"} | Request {state.gamepad_request} | Revoke {state.gamepad_revoke} | E-stop {state.gamepad_estop}')
            self.labels['events'].configure(text='EVENT LOG\n' + '\n'.join(list(self.events)[-4:]))
        except Exception:
            self.close()

    def pump(self):
        if self.root is not None and not self.closed:
            try:
                self.root.update_idletasks()
                self.root.update()
            except Exception:
                self.close()

    def close(self):
        self.closed = True
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None


PAGE = '''<!doctype html><meta charset="utf-8"><title>EXO HUD Mirror</title>
<style>body{background:#0b1220;color:#e2e8f0;font:18px sans-serif;max-width:1050px;margin:40px auto}pre{white-space:pre-wrap;background:#111e32;padding:24px;border-radius:12px}#hud{background:black;color:#0f0}h1{color:#4ade80}#recording{font-size:28px;font-weight:bold;color:#94a3b8;padding:16px}.recording{color:white!important;background:#b91c1c;animation:pulse 1s infinite alternate}@keyframes pulse{to{background:#7f1d1d}}@media(prefers-reduced-motion:reduce){.recording{animation:none}}</style>
<h1>EXO · Glasses HUD Mirror</h1><div id="recording">⏸ STANDBY</div><p id="motor">Motor --</p><pre id="hud">Waiting…</pre><pre id="full"></pre>
<script>async function refresh(){try{let r=await fetch('/state');let s=await r.json();let badge=document.querySelector('#recording');badge.textContent=s.recording_badge;badge.classList.toggle('recording',s.state.recording);document.querySelector('#motor').textContent='Motor '+(s.state.motor_type||'--');document.querySelector('#hud').textContent=s.lines.join('\\n');document.querySelector('#full').textContent=JSON.stringify(s.state,null,2);document.querySelector('h1').style.color=({INFO:'#4ade80',WARN:'#facc15',CRITICAL:'#fb7185'})[s.state.alert_level]}catch(e){document.querySelector('#hud').textContent='Mirror disconnected'} }refresh();setInterval(refresh,500)</script>'''


class WebHudMirror:
    """Localhost by default; use SSH forwarding for remote access."""
    def __init__(self, host='127.0.0.1', port=8765):
        self.state = ExoHudState()
        self._lock = threading.Lock()
        mirror = self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ('/', '/state', '/state.json'):
                    self.send_error(404)
                    return
                if self.path == '/':
                    body, mime = PAGE.encode(), 'text/html; charset=utf-8'
                else:
                    with mirror._lock:
                        state = mirror.state
                    body = json.dumps({'state': state.to_dict(), 'lines': state.format_hud_lines(),
                                       'recording_badge': state.format_recording_badge()}, ensure_ascii=False).encode()
                    mime = 'application/json; charset=utf-8'
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def address(self):
        return self.server.server_address

    def update(self, state):
        with self._lock:
            self.state = state

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
