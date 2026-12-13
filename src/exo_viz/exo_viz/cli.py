"""CLI deliberately imports no ROS, numpy or GUI toolkit at startup."""
import argparse
import logging
from pathlib import Path
import time


def parser():
    p = argparse.ArgumentParser(prog='exo_viz', description='Pi telemetry + offline HTML5 sensor dashboard')
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('dashboard', help='Run the laptop HTTP dashboard and UDP listener')
    d.add_argument('--host', default='127.0.0.1')
    d.add_argument('--port', type=int, default=8765)
    d.add_argument('--udp-host', default='0.0.0.0')
    d.add_argument('--udp-port', type=int, default=9870)
    d.add_argument('--replay')
    d.add_argument('--replay-root', action='append', help='Permitted replay root (repeatable; default recordings directory)')
    d.add_argument('--allowed-host', action='append', help='Additional allowed HTTP authority HOST:PORT (repeatable)')
    d.add_argument('--recordings-dir', default='./exo_recordings')
    d.add_argument('--remote-control-url')
    d.add_argument('--demo', action='store_true')
    from .pi_launcher import PiLaunchConfig
    cfg = PiLaunchConfig()
    for flag, field in [('pi-host', 'pi_host'), ('pi-user', 'pi_user'), ('pi-ssh-key', 'ssh_key'),
                        ('pi-repo', 'remote_repo'), ('pi-python', 'remote_python'),
                        ('pi-motor-type', 'motor_type'), ('laptop-host', 'laptop_host')]:
        d.add_argument('--'+flag, default=getattr(cfg, field))
    s = sub.add_parser('stream', help='Stream read-only telemetry from the Pi or mock source')
    s.add_argument('--source', choices=['mock','raw','ros2'], default='mock')
    s.add_argument('--target-host', default='127.0.0.1')
    s.add_argument('--target-port', type=int, default=9870)
    s.add_argument('--rate-hz', type=float, default=20.)
    s.add_argument('--also-hud-port', type=int)
    s.add_argument('--also-hud-host', default='127.0.0.1')
    s.add_argument('--http-url', help='Use HTTP POST transport instead of UDP (e.g. http://LAPTOP:8765/api/ingest)')
    s.add_argument('--joystick', default='/dev/input/js0')
    s.add_argument('--can-iface', default='can0')
    s.add_argument('--camera-off', action='store_true', help='Start with camera disabled; enable via UI/API')
    s.add_argument('--camera', default='/dev/video0', help='V4L2 device or none')
    s.add_argument('--imu-ids', nargs=2, type=int, default=[1,2], metavar=('LEFT','RIGHT'))
    s.add_argument('--motor-ids', nargs=2, type=int, default=[1,2], metavar=('LEFT','RIGHT'))
    s.add_argument('--motor-signs', nargs=2, type=float, choices=(-1., 1.), default=(-1., 1.), metavar=('LEFT','RIGHT'))
    s.add_argument('--record-toggle-btn', type=int, default=7)
    s.add_argument('--record-start-btn', type=int, default=-1)
    s.add_argument('--record-stop-btn', type=int, default=-1)
    s.add_argument('--recordings-dir', default='')
    s.add_argument('--control-host', default='127.0.0.1')
    s.add_argument('--control-allowed-hosts', action='append', help='Allowed HOST:PORT (repeatable)')
    s.add_argument('--control-port', type=int, default=0)
    s.add_argument('--motor-type', choices=('rs01', 'ak10_9_servo', 'ak10_9_mit'), default='rs01')
    s.add_argument('--ak-kt-output', type=float, default=1.68)
    s.add_argument('--ak-mit-id-mode', choices=('standard', 'extended'), default='standard')
    s.add_argument('--ak-mit-temp-offset', type=float, default=40.)
    s.add_argument('--ak-mit-p-max', type=float, default=12.5)
    s.add_argument('--ak-mit-v-max', type=float, default=50.)
    s.add_argument('--ak-mit-t-max', type=float, default=65.)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        if args.command == 'stream':
            from .rpi_streamer import run_stream
            run_stream(args)
        else:
            from .server import DashboardServer
            from .pi_launcher import PiLaunchConfig
            pi_config = PiLaunchConfig(pi_host=args.pi_host, pi_user=args.pi_user, ssh_key=args.pi_ssh_key,
                                       remote_repo=args.pi_repo, remote_python=args.pi_python,
                                       motor_type=args.pi_motor_type, laptop_host=args.laptop_host, udp_port=args.udp_port)
            roots = list(args.replay_root or [])
            if args.replay:
                roots.append(Path(args.replay).expanduser().resolve().parent)
            with DashboardServer(args.host, args.port, args.udp_host, args.udp_port,
                                 demo=args.demo, replay_root=roots, allowed_hosts=args.allowed_host,
                                 recordings_dir=args.recordings_dir, remote_control_url=args.remote_control_url, pi_config=pi_config) as app:
                if args.replay:
                    app.replay.load(args.replay)
                print(f'Dashboard http://{args.host}:{app.http_address[1]} · UDP {app.udp_address}', flush=True)
                try:
                    while not app.stop.wait(.5):
                        pass
                except KeyboardInterrupt:
                    pass
    except (OSError, ValueError) as exc:
        p.error(str(exc))


def console_main(argv=None):
    """Installed exo-console entrypoint opens the laptop control center."""
    import sys
    return main(['dashboard', *(sys.argv[1:] if argv is None else argv)])
