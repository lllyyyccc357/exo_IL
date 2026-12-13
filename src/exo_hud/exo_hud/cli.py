"""Run with python -m exo_hud or exo-hud."""
import argparse
import asyncio
from dataclasses import replace
import logging
import time
from .bridge import file_states, mock_states, ros2_states, udp_states
from .rokid_display import RokidHudDisplay, DEFAULT_MAC, DEFAULT_UUID
from .state import ExoHudState
from .ubuntu_display import TerminalHudDisplay, UbuntuHudWindow, WebHudMirror


def parser():
    p = argparse.ArgumentParser(description='Read-only exoskeleton HUD: Rokid / Ubuntu / SSH')
    p.add_argument('command', nargs='?', choices=['run', 'send-prompt'], default='run')
    p.add_argument('--display', choices=['rokid', 'ubuntu', 'both', 'terminal'], default='ubuntu')
    p.add_argument('--source', choices=['mock', 'udp', 'ros2', 'file'], default='mock')
    p.add_argument('--file', help='JSONL replay path')
    p.add_argument('--interval', type=float, default=1.5, help='mock/file seconds per state')
    p.add_argument('--once', action='store_true', help='one mock sequence')
    p.add_argument('--duration', type=float, default=0, help='stop after seconds; 0 means unlimited')
    p.add_argument('--host', default='0.0.0.0', help='UDP listen host')
    p.add_argument('--port', type=int, default=9870)
    p.add_argument('--web', action='store_true', help='enable browser mirror')
    p.add_argument('--web-host', default='127.0.0.1')
    p.add_argument('--web-port', type=int, default=8765)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--plain', action='store_true')
    p.add_argument('--mac', default=DEFAULT_MAC)
    p.add_argument('--uuid', default=DEFAULT_UUID)
    p.add_argument('--ble')
    p.add_argument('--transport', choices=['auto', 'dbus', 'bluez', 'socket'], default='socket')
    p.add_argument('--channel', type=int, default=3)
    p.add_argument('--rokid-mode', choices=['custom_view', 'toast'], default='custom_view')
    p.add_argument('--min-update-interval', type=float, default=.5)
    p.add_argument('--title', default='提示 / Prompt')
    p.add_argument('--text', default='请保持稳定 / Keep steady')
    p.add_argument('--alert-level', choices=['INFO', 'WARN', 'CRITICAL'], default='INFO')
    p.add_argument('--tts', action='store_true')
    p.add_argument('--hold', type=float, default=5, help='send-prompt desktop visibility seconds')
    p.add_argument('--joy-buttons', type=int, nargs=3, default=(0, 1, 2), metavar=('REQUEST', 'REVOKE', 'ESTOP'))
    return p


async def run(args):
    displays, window, rokid = [], None, None
    worker = None
    latest = None
    stop = asyncio.Event()
    tasks = []
    try:
        if args.display in ('ubuntu', 'both'):
            window = UbuntuHudWindow(headless=args.headless)
            displays.append(window)
            if window.headless:
                displays.append(TerminalHudDisplay(ansi=False))
        elif args.display == 'terminal':
            displays.append(TerminalHudDisplay(ansi=False if args.plain else None))
        if args.web:
            mirror = WebHudMirror(args.web_host, args.web_port)
            displays.append(mirror)
            logging.getLogger(__name__).warning('HUD mirror: http://%s:%s', *mirror.address)
        if args.display in ('rokid', 'both'):
            rokid = RokidHudDisplay(mac=args.mac, uuid=args.uuid, ble=args.ble,
                                    transport=args.transport, channel=args.channel,
                                    mode='toast' if args.command == 'send-prompt' else args.rokid_mode,
                                    min_update_interval_s=args.min_update_interval)
            async def bluetooth_worker():
                while not stop.is_set():
                    if latest is not None:
                        await rokid.update(latest)
                    await asyncio.sleep(.05)
            worker = asyncio.create_task(bluetooth_worker())
        def publish(state):
            nonlocal latest
            latest = state
            for display in displays:
                display.update(state)
        if args.command == 'send-prompt':
            state = ExoHudState(prompt_title=args.title, prompt_text=args.text,
                                alert_level=args.alert_level, speak_tts=args.tts, source='prompt')
            publish(state)
            if rokid:
                await rokid.ensure_connected(wait=True)
                await rokid.update(state)
                if not rokid.stats['toasts_sent']:
                    raise RuntimeError('Rokid prompt was not sent; see Bluetooth warning')
            deadline = time.monotonic() + (args.hold if window and not window.headless else 0)
            while time.monotonic() < deadline and not (window and window.closed):
                window.pump()
                await asyncio.sleep(.02)
            return
        if args.source == 'mock':
            source = mock_states(args.interval, repeat=not args.once)
        elif args.source == 'file':
            source = file_states(args.file, args.interval)
        elif args.source == 'udp':
            source = udp_states(args.host, args.port)
        else:
            source = ros2_states(args.joy_buttons)
        async def consume():
            try:
                async for state in source:
                    publish(state)
            finally:
                stop.set()
        tasks.append(asyncio.create_task(consume()))
        async def pump():
            last_received = None
            stale_shown = False
            previous = None
            while not stop.is_set():
                nonlocal latest
                if latest is not previous:
                    previous = latest
                    last_received = time.monotonic()
                    stale_shown = False
                if args.source in ('udp', 'ros2') and last_received and not stale_shown and time.monotonic() - last_received > 2:
                    stale_shown = True
                    publish(replace(latest, alert_level='WARN', prompt_title='数据过期 / Stale data', prompt_text='连接无更新，请检查数据源 / No recent telemetry', imu_ok=False, can_ok=False, gamepad_connected=False, motors_enabled=False))
                    previous = latest
                if window:
                    window.pump()
                    if window.closed:
                        stop.set()
                await asyncio.sleep(.02)
        tasks.append(asyncio.create_task(pump()))
        if args.duration:
            try:
                await asyncio.wait_for(stop.wait(), args.duration)
            except asyncio.TimeoutError:
                pass
        else:
            await stop.wait()
        # Propagate data-source errors before cancellation/cleanup.
        if tasks[0].done():
            await tasks[0]
    finally:
        stop.set()
        for task in tasks + ([worker] if worker else []):
            task.cancel()
        await asyncio.gather(*tasks, *([worker] if worker else []), return_exceptions=True)
        if rokid:
            await rokid.close()
        for display in reversed(displays):
            display.close()


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.source == 'file' and not args.file and args.command != 'send-prompt':
        p.error('--source file requires --file')
    if args.interval < 0 or args.duration < 0 or args.hold < 0 or args.min_update_interval < 0:
        p.error('timing values must be nonnegative')
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError) as exc:
        p.exit(1, f'exo-hud: {exc}\n')
