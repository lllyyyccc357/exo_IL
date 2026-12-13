"""Deterministic classic CAN vectors plus mocked SocketCAN I/O and Pi safeguards."""
import json
import os
from pathlib import Path
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/exo_hardware'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rpi_can_test as can


class TestFrames(unittest.TestCase):
    def test_binary_layout(self):
        self.assertEqual(can.FRAME.size, 16)
        packet = can.pack_frame(0x123, b'abc')
        self.assertEqual(struct.unpack('=IB3x8s', packet), (0x123, 3, b'abc' + bytes(5)))

    def test_roundtrip(self):
        for ext, cid in ((False, 0x7FF), (True, 0x1FFFFFFF)):
            for size in range(9):
                frame = can.unpack_frame(can.pack_frame(cid, bytes(range(size)), ext))
                self.assertEqual(frame['can_id'], cid)
                self.assertEqual(frame['extended'], ext)
                self.assertEqual(frame['data'], bytes(range(size)))

    def test_invalid_packets(self):
        for packet in (b'', bytes(15), bytes(17), can.FRAME.pack(0, 9, bytes(8)), can.FRAME.pack(0x800, 0, bytes(8))):
            with self.assertRaises((ValueError, struct.error)):
                can.unpack_frame(packet)
        for cid, data, ext in ((-1, b'', False), (0x800, b'', False), (0x20000000, b'', True), (1, bytes(9), False)):
            with self.assertRaises(ValueError):
                can.pack_frame(cid, data, ext)

    def test_rtr_error_not_decoded(self):
        for flag in (can.RTR, can.ERR):
            f = can.unpack_frame(can.FRAME.pack(0x22 | flag, 6, bytes(8)))
            self.assertIsNone(can.decode_frame(f))

    def frame(self, cid, data, ext=False):
        return can.unpack_frame(can.pack_frame(cid, data, ext))

    def test_rs01_ext_type2(self):
        status = (2 << 14) | (5 << 8) | 7
        f = self.frame((2 << 24) | (status << 8) | 0xFD, struct.pack('>HHHH', 0, 65535, 0, 351), True)
        d = can.decode_frame(f)
        self.assertEqual((d['motor_id'], d['host_id'], d['faults'], d['mode']), (7, 253, 5, 2))
        self.assertAlmostEqual(d['position_rad'], -12.57)
        self.assertEqual(d['velocity_rad_s'], 44)
        self.assertEqual(d['torque_nm'], -17)
        self.assertEqual(d['temperature_c'], 35.1)

    def test_rs01_type24(self):
        d = can.decode_frame(self.frame(0x180002FD, bytes(8), True))
        self.assertEqual((d['type'], d['motor_id']), (24, 2))

    def test_rs01_wrong_type_short(self):
        self.assertIsNone(can.decode_frame(self.frame(0x030001FD, bytes(8), True)))
        self.assertIsNone(can.decode_frame(self.frame(0x020001FD, bytes(7), True)))

    def test_mi1_canopen(self):
        for base, field, raw, expected in ((0x180, 'accel', (0, 0, 1000), 9.80665), (0x280, 'gyro', (0, 0, 1800), 3.141592653589793)):
            d = can.decode_frame(self.frame(base + 2, struct.pack('<hhh', *raw)))
            self.assertEqual((d['wire'], d['node_id'], d['field']), ('canopen', 2, field))
            self.assertAlmostEqual(d['values'][2], expected)

    def test_mi1_quat_both_wires(self):
        for cid, ext in ((0x481, False), (0x18FF4601, True)):
            d = can.decode_frame(self.frame(cid, struct.pack('<hhhh', 10000, 0, -5000, 0), ext))
            self.assertEqual(d['values'], [1.0, 0.0, -.5, 0.0])
            self.assertEqual(d['units'], 'wxyz')

    def test_mi1_j1939_scaling(self):
        d = can.decode_frame(self.frame(0x18FF3401, struct.pack('<hhh', 0, 0, 2048), True))
        self.assertAlmostEqual(d['values'][2], 2048 * .00048828 * 9.80665)
        d = can.decode_frame(self.frame(0x18FF3701, struct.pack('<hhh', 0, 0, -100), True))
        self.assertLess(d['values'][2], 0)
        self.assertEqual(d['wire'], 'j1939')

    def test_mi1_node_and_lengths(self):
        for cid, ext in ((0x180, False), (0x1FF, False), (0x18FF3400, True), (0x18FF347F, True), (0x181, True)):
            self.assertIsNone(can.decode_frame(self.frame(cid, bytes(8), ext)))
        for cid in (0x181, 0x281, 0x481):
            self.assertIsNone(can.decode_frame(self.frame(cid, bytes(5))))

    def test_mti670_signed(self):
        for size in (6, 8):
            data = struct.pack('>hhh', 128, -256, 384).ljust(size, b'\0')
            d = can.decode_frame(self.frame(0x22, data))
            self.assertEqual((d['roll_deg'], d['pitch_deg'], d['yaw_deg']), (1, -2, 3))
        self.assertIsNone(can.decode_frame(self.frame(0x22, bytes(5))))
        self.assertIsNone(can.decode_frame(self.frame(0x22, bytes(8), True)))


class TestReports(unittest.TestCase):
    def test_quantiles(self):
        s = can.statistics([10, 0, 20, 30, 40])
        self.assertEqual(s['p50'], 20)
        self.assertEqual(s['p95'], 38)
        self.assertEqual(s['p99'], 39.6)
        self.assertIsNone(can.statistics([])['p50'])
        self.assertEqual(can.statistics([2])['p99'], 2)

    def test_loopback_mock(self):
        for ext in (True, False):
            r = can.loopback('offline', 50, ext, True)
            self.assertTrue(r['passed'])
            self.assertEqual((r['received'], r['loss_count'], r['payload_errors']), (50, 0, 0))
            self.assertEqual(r['rtt_ms']['p50'], .07)

    def test_loopback_socket_echo(self):
        sock = Mock()
        payload = struct.pack('>II', 0x45584F54, 0)
        sock.recvmsg.return_value = (can.pack_frame(0x7E0, payload), [], socket.MSG_CONFIRM, None)
        with patch.object(can, 'open_can', return_value=sock), patch.object(can.select, 'select', return_value=([sock], [], [])):
            r = can.loopback('can0', 1)
        self.assertTrue(r['passed'])
        sock.close.assert_called_once()

    def test_loopback_loss(self):
        sock = Mock()
        with patch.object(can, 'open_can', return_value=sock), patch.object(can.select, 'select', return_value=([], [], [])):
            r = can.loopback('can0', 2)
        self.assertEqual(r['loss_count'], 2)
        self.assertFalse(r['passed'])
        self.assertIsNone(r['rtt_ms']['p99'])

    def test_loopback_corrupt(self):
        sock = Mock()
        sock.recvmsg.return_value = (can.pack_frame(0x7E0, bytes(8)), [], socket.MSG_CONFIRM, None)
        with patch.object(can, 'open_can', return_value=sock), patch.object(can.select, 'select', side_effect=[([sock], [], []), ([], [], [])]):
            r = can.loopback('can0', 1)
        self.assertEqual((r['payload_errors'], r['loss_count']), (1, 1))
        self.assertFalse(r['passed'])

    def test_socket_bind_failure_closes(self):
        sock = Mock()
        sock.bind.side_effect = OSError('no interface')
        with patch.object(can.socket, 'socket', return_value=sock):
            with self.assertRaises(OSError):
                can.open_can('missing')
        sock.close.assert_called_once()

    def test_sniff_rates_and_gaps(self):
        frames = can.mock_frames()
        report = can.sniff_report(frames, .03, 'mock', mock=True)
        self.assertEqual(report['frame_count'], 39)
        self.assertEqual(report['per_id']['std:0x22']['hz'], 100)
        self.assertAlmostEqual(report['inter_frame_gap_ms']['p50'], 1)
        self.assertGreater(report['bus_load_estimate_percent'], 0)
        self.assertTrue(all(f['decoded'] for f in report['frames']))
        self.assertEqual({f['decoded']['protocol'] for f in report['frames']}, {'RS01', 'MI1', 'MTi-670', 'AK10-9 Servo', 'AK10-9 MIT'})

    def test_empty_sniff(self):
        r = can.sniff_report([], 1, 'offline')
        self.assertEqual(r['bus_load_estimate_percent'], 0)
        self.assertIsNone(r['inter_frame_gap_ms']['mean'])

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'nested/report.json'
            report = can.sniff_report(can.mock_frames(), .03, 'offline')
            can.save_report(report, out)
            self.assertEqual(json.loads(out.read_text()), report)

    def test_overlay_sections_comments(self):
        overlays = can.parse_overlays('# dtoverlay=mcp2515-can0\n[pi4]\ndtoverlay=mcp2515-can0,oscillator=8000000 # board\n[all]\ndtoverlay=seeed-can-fd-hat-v2\ndtoverlay=mcp251xfd,spi0-0\n')
        self.assertEqual(len(overlays), 3)
        self.assertEqual(overlays[0]['section'], 'pi4')
        self.assertNotIn('#', overlays[0]['line'])

    def test_ip_parser(self):
        text = '3: can0: <NOARP,UP,LOWER_UP> mtu 16 state UP\n can <LOOPBACK> state ERROR-ACTIVE restart-ms 0\n bitrate 1000000 sample-point 0.875'
        d = can.parse_ip_details(text)
        self.assertEqual((d['can_state'], d['link_state'], d['bitrate'], d['mtu'], d['loopback']), ('ERROR-ACTIVE', 'UP', 1000000, 16, True))
        self.assertIsNone(can.parse_ip_details('')['bitrate'])
        self.assertEqual(can.parse_ip_details('can state BUS-OFF')['can_state'], 'BUS-OFF')


class TestPi4ScriptSafety(unittest.TestCase):
    scripts = Path(__file__).resolve().parents[2] / 'src/exo_il/scripts'

    def test_rt_units_source_ros_in_clean_environment(self):
        script = self.scripts / 'configure_rpi4b_rt_isolation.sh'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmdline = root / 'cmdline.txt'
            cmdline.write_text('rootwait\n')
            units = root / 'units'
            units.mkdir()
            # Keep --apply confined to this fixture, including privileged host actions.
            mocks = root / 'mocks'
            mocks.mkdir()
            wrappers = {
                'sudo': 'exec "$@"',
                'systemctl': 'exit 0',
                'cp': f'case "$2" in {tmp}/*) exec /bin/cp "$@";; *) exit 1;; esac',
                'tee': f'case "$1" in {tmp}/*) exec /usr/bin/tee "$@";; *) /bin/cat >/dev/null;; esac',
            }
            for name, body in wrappers.items():
                wrapper = mocks / name
                wrapper.write_text('#!/bin/bash\n' + body + '\n')
                wrapper.chmod(0o755)
            env = dict(os.environ, PATH=f'{mocks}:/usr/bin:/bin')
            # Exercise both shell quoting and systemd's literal $ / % escaping.
            venv = root / 'venv space\'"$HOME%test;'
            python = venv / 'bin/python'
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/bash\nprintf "%s\\n" "${ROS_FIXTURE:?setup was not sourced}" "$@"\n')
            python.chmod(0o755)
            args = ['bash', str(script), '--cmdline', str(cmdline),
                    '--systemd-dir', str(units), '--venv', str(venv)]
            preview = subprocess.run(args + ['--dry-run'], env=env, capture_output=True, text=True)
            self.assertEqual(preview.returncode, 0, preview.stderr)
            self.assertEqual(cmdline.read_text(), 'rootwait\n')
            self.assertEqual(list(units.iterdir()), [])
            self.assertEqual(list(root.glob('cmdline.txt.bak.*')), [])
            applied = subprocess.run(args + ['--apply'], env=env, capture_output=True, text=True)
            self.assertEqual(applied.returncode, 0, applied.stderr)
            setup = root / 'setup.bash'
            setup.write_text('export ROS_FIXTURE=ros-loaded\n')
            custom = subprocess.run(args + ['--dry-run', '--ros-setup', str(setup)],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(custom.returncode, 0, custom.stderr)
            for loop in ('fast', 'slow'):
                unit = (units / f'exo-il-{loop}.service').read_text()
                self.assertIn(unit, preview.stdout)
                line = next(line for line in unit.splitlines() if line.startswith('ExecStart='))
                # Decode systemd's quoted argument and its literal escapes.
                argv = shlex.split(line.removeprefix('ExecStart='))
                argv = [arg.replace('%%', '%').replace('$$', '$') for arg in argv]
                bash_index = argv.index('/bin/bash')
                expected = ['/usr/bin/taskset', '-c', '3' if loop == 'fast' else '1-2']
                if loop == 'fast':
                    expected += ['/usr/bin/chrt', '-f', '80']
                    self.assertIn('CPUSchedulingPriority=80', unit)
                else:
                    self.assertIn('Nice=-5', unit)
                self.assertEqual(argv[:bash_index], expected)
                self.assertEqual(argv[bash_index + 1], '-c')
                command = argv[bash_index + 2]
                self.assertTrue(command.startswith('source "/opt/ros/jazzy/setup.bash" && exec '))
                custom_line = next(line for line in custom.stdout.splitlines()
                                   if line.startswith('ExecStart=') and f'--loop {loop}' in line)
                custom_command = shlex.split(custom_line.split('=', 1)[1])[-1]
                custom_command = custom_command.replace('%%', '%').replace('$$', '$')
                self.assertEqual(custom_command, command.replace('/opt/ros/jazzy/setup.bash', str(setup)))
                started = subprocess.run(['/usr/bin/env', '-i', '/bin/bash', '-c', custom_command],
                                         capture_output=True, text=True)
                self.assertEqual(started.returncode, 0, started.stderr)
                self.assertEqual(started.stdout.splitlines(),
                                 ['ros-loaded', '-m', 'exo_il.adapters.ros2_bridge', '--loop', loop])
                setup.write_text('return 1\n')
                failed = subprocess.run(['/usr/bin/env', '-i', '/bin/bash', '-c', custom_command],
                                        capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(failed.stdout, '')
                setup.write_text('export ROS_FIXTURE=ros-loaded\n')

    def test_rt_ros_setup_validation(self):
        script = self.scripts / 'configure_rpi4b_rt_isolation.sh'
        for value in ('', 'relative/setup.bash', '/tmp/has space', '/tmp/a\n', '/tmp/a\r',
                      '/tmp/a\t', '/tmp/a\x01', '/tmp/$(id)', '/tmp/`id`', '/tmp/a;b',
                      '/tmp/a"b', "/tmp/a'b", '/tmp/$HOME', '/tmp/a%u'):
            with self.subTest(value=value):
                result = subprocess.run(['bash', str(script), '--dry-run', '--ros-setup', value],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn('--ros-setup', result.stderr)
        missing = subprocess.run(['bash', str(script), '--ros-setup'], capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)

    def test_rt_conflicts_and_no_writes(self):
        script = self.scripts / 'configure_rpi4b_rt_isolation.sh'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cmdline.txt'
            original = 'rootwait isolcpus=2 nohz_full=2 rcu_nocbs=2 irqaffinity=0-3\n'
            path.write_text(original)
            result = subprocess.run(['bash', str(script), '--cmdline', str(path)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--replace-conflicts', result.stderr)
            result = subprocess.run(['bash', str(script), '--cmdline', str(path), '--replace-conflicts'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('isolcpus=3', result.stdout)
            self.assertEqual(path.read_text(), original)

    def test_default_preview_and_syntax(self):
        for name in ('setup_rpi4b_ubuntu24_ros2.sh', 'configure_rpi4b_rt_isolation.sh'):
            script = self.scripts / name
            self.assertNotIn(b'\r', script.read_bytes())
            self.assertTrue(script.stat().st_mode & 0o111)
            self.assertEqual(subprocess.run(['bash', '-n', str(script)]).returncode, 0)
            result = subprocess.run(['bash', str(script)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('dry-run', result.stdout.lower())
            self.assertIn('4B', result.stdout)

    def test_rt_default_venv_and_user_validation(self):
        script = self.scripts / 'configure_rpi4b_rt_isolation.sh'
        result = subprocess.run(['bash', str(script), '--user', 'example_user'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('/home/example_user/.venvs/exo-capture/bin/python', result.stdout)
        result = subprocess.run(['bash', str(script), '--user', 'bad%user'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)


class TestAK10Decoding(unittest.TestCase):
    frame = TestFrames.frame
    def test_servo_signed_units(self):
        d = can.decode_frame(self.frame(0x2902, struct.pack('>hhhbB', -900, 126, -100, -10, 7), True))
        self.assertEqual((d['protocol'], d['motor_id'], d['error'], d['temperature_c']), ('AK10-9 Servo', 2, 7, -10))
        self.assertAlmostEqual(d['position_rad'], -can.math.pi / 2)
        self.assertAlmostEqual(d['velocity_rad_s'], 1260 * 2 * can.math.pi / (60 * 21 * 9))
        self.assertEqual(d['current_a'], -1)
        self.assertEqual(d['torque_nm'], -1.68)

    def test_servo_boundaries_and_format(self):
        d = can.decode_frame(self.frame(0x29FF, struct.pack('>hhhbB', -32768, 32767, -32768, 127, 0), True))
        self.assertEqual(d['motor_id'], 255)
        for cid, ext, data in ((0x2901, True, bytes(7)), (0x2801, True, bytes(8)), (0x101, True, bytes(4))):
            self.assertIsNone(can.decode_frame(self.frame(cid, data, ext)))

    def test_mit_extrema_all_reply_formats(self):
        for cid, ext, mid in ((1, False, 1), (0, False, 2)):
            for raw, expected in ((bytes(5), (-12.5, -50, -65)), (bytes([255]) * 5, (12.5, 50, 65))):
                for tail in (b'', bytes([42, 3])):
                    d = can.decode_frame(self.frame(cid, bytes([mid]) + raw + tail, ext))
                    self.assertEqual((d['position_rad'], d['velocity_rad_s'], d['torque_nm']), expected)
                    self.assertEqual(d['motor_id'], mid)
                    self.assertEqual(d['temp_raw'], 42 if tail else None)
                    self.assertEqual(d['temperature_c'], 2.0 if tail else None)
                    self.assertEqual(d['error'], 3 if tail else None)
                    self.assertFalse(d['scaling_verified'])

    def test_extended_mit_is_not_decoded(self):
        for mid in (1, 2, 255):
            for size in (6, 8):
                self.assertIsNone(can.decode_frame(self.frame(0x800 | mid, bytes([mid]) + bytes(size - 1), True)))

    def test_mit_temperature_matches_hardware(self):
        from exo_hardware.motor.ak10_9_protocol import parse_mit_feedback_frame
        for raw in (0, 42, 255):
            data = bytes.fromhex('018000800800') + bytes([raw, 0])
            for offset in (40.0, 0.0, -2.5):
                d = can.decode_frame(self.frame(1, data), temp_offset_c=offset)
                expected = parse_mit_feedback_frame(1, data, temp_offset_c=offset)
                self.assertEqual(d['temp_raw'], raw)
                self.assertEqual(d['temperature_c'], expected.temperature_c)
        for offset in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                can.decode_frame(self.frame(1, data), temp_offset_c=offset)

    def test_mit_nibble_split_and_custom_bounds(self):
        f = self.frame(1, bytes.fromhex('01123456789a'))
        d = can.decode_frame(f, (95.5, 30, 18))
        self.assertAlmostEqual(d['position_rad'], (0x1234 / 65535 * 2 - 1) * 95.5)
        self.assertAlmostEqual(d['velocity_rad_s'], (0x567 / 4095 * 2 - 1) * 30)
        self.assertAlmostEqual(d['torque_nm'], (0x89a / 4095 * 2 - 1) * 18)
        for bounds in ((0, 1, 1), (float('nan'), 1, 1), (1, 2)):
            with self.assertRaises(ValueError):
                can.decode_frame(f, bounds)

    def test_mit_bad_lengths_ids_and_commands(self):
        for cid, ext, data in ((1, False, bytes.fromhex('020000000000')), (1, False, bytes(6)),
                               (0x901, True, bytes.fromhex('010000000000')),
                               (1, True, bytes.fromhex('010000000000')),
                               (1, False, bytes.fromhex('fffffffffffffffc')),
                               (255, False, bytes.fromhex('fffffffffffffffd')),
                               (0x8ff, True, bytes.fromhex('fffffffffffffffe'))):
            self.assertIsNone(can.decode_frame(self.frame(cid, data, ext)))
        for size in (0, 1, 5, 7):
            self.assertIsNone(can.decode_frame(self.frame(1, (b'\x01' + bytes(8))[:size])))
        for flag in ('remote', 'error'):
            f = self.frame(1, bytes.fromhex('010000000000'))
            f[flag] = True
            self.assertIsNone(can.decode_frame(f))


class TestBusIDs(unittest.TestCase):
    def test_clean_all_motor_profiles_and_mi1_wires(self):
        for motor in ('rs01', 'ak10_9_servo', 'ak10_9_mit'):
            for wire in ('canopen', 'j1939'):
                r = can.check_bus_ids(motor, mi1_wire=wire)
                self.assertTrue(r['passed'], r['collisions'])
                self.assertTrue(all(e['frame_type'] in ('11-bit', '29-bit') for e in r['entries']))

    def test_exact_servo_and_mit_allocations(self):
        r = can.check_bus_ids('ak10_9_servo')
        self.assertEqual({e['can_id'] for e in r['entries'] if e['owner'].startswith('motor')}, {0x101, 0x102, 0x2901, 0x2902})
        r = can.check_bus_ids('ak10_9_mit')
        self.assertEqual({e['can_id'] for e in r['entries'] if e['owner'].startswith('motor')}, {0, 1, 2})
        self.assertTrue(r['passed'])

    def test_rs01_adapter_lifecycle_tx_inventory(self):
        from exo_hardware.motor.rs01_adapter import RS01Adapter
        for host in (253, 42):
            adapter = RS01Adapter({'master_id': host})
            inventory = can.check_bus_ids('rs01', host_id=host)['entries']
            tx = [entry for entry in inventory if entry['direction'] == 'TX']
            self.assertIn((24 << 24) | (host << 8) | 1, [entry['can_id'] for entry in tx])
            for mid in (1, 2):
                frames = (adapter.startup_frames(mid) + adapter.enable_frames(mid)
                          + [adapter.torque_frame(mid, torque) for torque in (-17, -1, 0, 1, 17)]
                          + adapter.stop_frames(mid))
                for frame in frames:
                    with self.subTest(host=host, motor=mid, can_id=hex(frame.can_id)):
                        self.assertTrue(any(entry['extended'] == frame.extended
                                            and (frame.can_id & entry['mask']) == (entry['can_id'] & entry['mask'])
                                            for entry in tx))

    def test_standard_extended_same_number_clean(self):
        r = can.check_bus_ids('ak10_9_servo', imu_protocol='legacy', imu_ids=[0x101])
        self.assertTrue(r['passed'])

    def test_collisions_mit_legacy_and_mti(self):
        for protocol, mid, ids in (('legacy', 4, [4, 33]), ('mti670', 0x22, [0x22]), ('legacy', 1, [0])):
            r = can.check_bus_ids('ak10_9_mit', [mid], protocol, ids)
            self.assertFalse(r['passed'])
            self.assertTrue(r['collisions'])

    def test_duplicate_devices(self):
        for motor in ('rs01', 'ak10_9_servo', 'ak10_9_mit'):
            self.assertFalse(can.check_bus_ids(motor, [1, 1])['passed'])
        self.assertFalse(can.check_bus_ids(imu_ids=[1, 1])['passed'])
        self.assertFalse(can.check_bus_ids(imu_protocol='legacy', imu_ids=[33, 33])['passed'])

    def test_validation(self):
        for kw in ({'motor_type': 'bad'}, {'imu_protocol': 'bad'}, {'motor_ids': [0]},
                   {'motor_ids': [256]}, {'imu_ids': [127]}, {'imu_ids': []},
                   {'imu_protocol': 'legacy', 'imu_ids': [2048]}, {'host_id': -1},
                   {'mit_id_mode': 'extended'}, {'mit_id_mode': 'bad'}, {'mi1_wire': 'bad'}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                can.check_bus_ids(**kw)

    def test_cli_exit_status_and_defaults(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        for args, status in (([], 0), (['--motor-type', 'ak10_9_mit', '--motor-ids', '0x22', '--imu-protocol', 'mti670'], 1),
                             (['--imu-protocol', 'legacy'], 0)):
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(can.main(['check-bus-ids'] + args), status)
            self.assertEqual(json.loads(output.getvalue())['passed'], status == 0)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
            can.main(['check-bus-ids', '--motor-ids', '0'])
        self.assertEqual(exc.exception.code, 2)

    def test_cli_rejects_extended_mit_and_nonfinite_offsets(self):
        from contextlib import redirect_stderr
        from io import StringIO
        for args in (['check-bus-ids', '--motor-type', 'ak10_9_mit', '--mit-id-mode', 'extended'],
                     ['mock', '--ak-mit-temp-offset', 'nan'],
                     ['sniff', '--ak-mit-temp-offset', 'inf']):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                can.main(args)
            self.assertEqual(exc.exception.code, 2)

    def test_sniff_cli_passes_temperature_offset(self):
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.object(can, 'sniff', return_value={}) as sniff:
            self.assertEqual(can.main(['sniff', '--ak-mit-temp-offset', '-2.5', '--out', str(Path(tmp) / 'report.json')]), 0)
            self.assertEqual(sniff.call_args.args[-1], -2.5)

    def test_mock_cli_custom_ranges(self):
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp) / 'report.json'
            self.assertEqual(can.main(['mock', '--mit-ranges', '95.5', '30', '18', '--ak-mit-temp-offset', '10', '--out', str(out)]), 0)
            report = json.loads(out.read_text())
        mit = [f['decoded'] for f in report['sniff']['frames'] if f['decoded']['protocol'] == 'AK10-9 MIT']
        self.assertTrue(mit)
        self.assertTrue(all(d['temperature_c'] == d['temp_raw'] - 10 for d in mit if d['temp_raw'] is not None))
        self.assertTrue(all(d['scaling_bounds'] == [95.5, 30, 18] for d in mit))


if __name__ == '__main__':
    unittest.main()
