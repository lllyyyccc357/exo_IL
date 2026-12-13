"""Passive motor collection, offline CAN diagnostics and Pi 4B launch checks."""
from _support import ROOT, FakeBus, Message, node_runtime
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from exo_hardware.motor import feedback_monitor as monitor
from exo_hardware.motor import rs01_protocol as rs
from exo_hardware.can import diagnostics as diag
from exo_hardware.can.socketcan import CAN_FRAME_FORMAT, CAN_EFF_FLAG


def feedback(mid=1, kind=2, host=0xFD, fault=0, mode=2):
    return rs.CanFrame(rs.pack_ext_id(kind, mid | (fault << 8) | (mode << 14), host),
                      struct.pack('>HHHH', 40000, 36000, 35000, 325))


class VectorMessage(Message):
    def __init__(self):
        super().__init__()
        self.vector = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)


@contextmanager
def running_monitor(parameters=None):
    bus = FakeBus()
    with node_runtime(monitor), patch.object(monitor, 'Vector3Stamped', VectorMessage):
        node = monitor.RS01FeedbackMonitor(parameters, receiver=bus)
        try:
            yield node, bus
        finally:
            node.destroy_node()
        assert bus.closed
        assert bus.sent == []


class MonitorTests(unittest.TestCase):
    def test_missing_ros_is_explicit(self):
        if monitor.rclpy is None:
            with self.assertRaisesRegex(RuntimeError, 'ROS 2'):
                monitor.RS01FeedbackMonitor()
            with self.assertRaisesRegex(RuntimeError, 'ROS 2'):
                monitor.main([])

    def test_type2_type24_signed_joint_and_angle_publication(self):
        with running_monitor() as (node, bus):
            bus.incoming = [feedback(2, 24), feedback(1)]
            node._tick()
            self.assertEqual(bus.sent, [])
            msg = node.joints_pub.messages[-1]
            self.assertEqual(msg.name, ['left_motor', 'right_motor'])
            fb = rs.decode_feedback_frame(feedback().can_id, feedback().data)
            for field, raw in [('position', fb.position), ('velocity', fb.velocity), ('effort', fb.torque)]:
                self.assertEqual(getattr(msg, field), [-raw, raw])
            angles = node.angles_pub.messages[-1]
            self.assertEqual((angles.vector.x, angles.vector.y, angles.vector.z), (-fb.position, fb.position, 0.0))
            self.assertEqual(node.position_pubs[1].messages[-1].data, -fb.position)
            self.assertEqual(angles.header.stamp, msg.header.stamp)

    def test_missing_stale_fault_and_counts(self):
        with running_monitor() as (node, bus), patch.object(monitor.time, 'monotonic', return_value=10):
            node._tick()
            missing = json.loads(node.status_pub.messages[-1].data)['motors']['left']
            self.assertFalse(missing['fresh'])
            self.assertIsNone(missing['age_s'])
            self.assertIsNone(missing['fault'])
            bus.incoming = [feedback(1, fault=3), feedback(1), feedback(2, mode=1)]
            node._tick()
            status = json.loads(node.status_pub.messages[-1].data)
            self.assertTrue(status['read_only'])
            self.assertEqual(status['motors']['left']['frame_count'], 2)
            self.assertEqual(status['motors']['right']['mode'], 1)
            self.assertEqual(status['motors']['right']['temp_c'], 32.5)
            bus.incoming = [feedback(1, fault=5)]
            node._tick()
            self.assertEqual(json.loads(node.status_pub.messages[-1].data)['motors']['left']['fault'], 5)
            node._publish_status(11)
            status = json.loads(node.status_pub.messages[-1].data)
            self.assertFalse(status['motors']['left']['fresh'])
            self.assertEqual(status['motors']['left']['age_s'], 1)

    def test_ignores_wrong_host_motor_and_malformed(self):
        with running_monitor() as (node, bus):
            bus.incoming = [feedback(1, host=7), feedback(3), feedback(1, kind=3), rs.CanFrame(feedback().can_id, b'x')]
            node._tick()
            self.assertFalse(node.feedback)
            self.assertFalse(node.joints_pub.messages)

    def test_requires_both_new_and_fresh(self):
        with running_monitor() as (node, bus), patch.object(monitor.time, 'monotonic') as now:
            now.return_value = 1
            bus.incoming = [feedback(1)]
            node._tick()
            now.return_value = 2
            bus.incoming = [feedback(2)]
            node._tick()
            self.assertFalse(node.joints_pub.messages)
            bus.incoming = [feedback(1)]
            node._tick()
            self.assertEqual(len(node.joints_pub.messages), 1)
            node._tick()
            self.assertEqual(len(node.joints_pub.messages), 1)

    def test_sign_override_and_validation(self):
        with running_monitor({'left_motor_sign': 1.0, 'right_motor_sign': -1.0}) as (node, bus):
            bus.incoming = [feedback(1), feedback(2)]
            node._tick()
            self.assertGreater(node.joints_pub.messages[-1].position[0], 0)
            self.assertLess(node.joints_pub.messages[-1].position[1], 0)
        for params in ({'left_motor_id': 2}, {'poll_hz': 0}, {'feedback_timeout_s': float('nan')},
                       {'right_motor_sign': 0}, {'master_id': 1}):
            with node_runtime(monitor), self.assertRaises(ValueError):
                monitor.RS01FeedbackMonitor(params, receiver=FakeBus())

    def test_open_error_closes_without_writes(self):
        bus = FakeBus()
        bus.open = MagicMock(side_effect=OSError('open failed'))
        with node_runtime(monitor), self.assertRaises(OSError):
            monitor.RS01FeedbackMonitor(receiver=bus)
        self.assertTrue(bus.closed)
        self.assertEqual(bus.sent, [])

    def test_read_error_reports_stale_without_writes(self):
        with running_monitor() as (node, bus):
            bus.read_available = MagicMock(side_effect=OSError('disconnected'))
            node._tick()
            self.assertFalse(json.loads(node.status_pub.messages[-1].data)['motors']['right']['fresh'])

    def test_main_cleans_up_without_sending_on_spin_and_destroy_errors(self):
        for failure in ('spin', 'destroy'):
            ros = MagicMock()
            ros.ok.return_value = True
            bus = FakeBus()
            with node_runtime(monitor), patch.object(monitor, 'rclpy', ros), patch.object(monitor, 'ReadOnlyCanReceiver', return_value=bus):
                if failure == 'spin':
                    ros.spin.side_effect = RuntimeError('spin failure')
                    with self.assertRaises(RuntimeError):
                        monitor.main([])
                else:
                    bus.close = MagicMock(side_effect=OSError('close failure'))
                    with self.assertRaises(OSError):
                        monitor.main([])
                ros.shutdown.assert_called_once()
                self.assertEqual(bus.sent, [])
                if failure == 'spin':
                    self.assertTrue(bus.closed)

    def test_socket_receiver_lifecycle_never_sends(self):
        sock = MagicMock()
        sock.recv.side_effect = [struct.pack(CAN_FRAME_FORMAT, CAN_EFF_FLAG | feedback().can_id, 8, feedback().data), BlockingIOError()]
        with patch('exo_hardware.can.socketcan.socket.socket', return_value=sock):
            receiver = monitor.ReadOnlyCanReceiver()
            receiver.open()
            self.assertEqual(receiver.read_available()[0].data, feedback().data)
            receiver.close()
        sock.send.assert_not_called()
        sock.sendall.assert_not_called()
        sock.close.assert_called_once()
        self.assertFalse(hasattr(receiver, 'send'))

    def test_serial_partial_lines_no_open_close_or_can_commands(self):
        serial = MagicMock()
        ser = serial.Serial.return_value
        wire = f'T{feedback().can_id:08X}8{feedback().data.hex()}\r'.encode()
        chunks = [wire[:10], wire[10:] + b't0226000000000000\r', b'X' * 9000]
        ser.read.side_effect = chunks
        ser.in_waiting = 4096
        with patch.dict(sys.modules, {'serial': serial}):
            receiver = monitor.ReadOnlyCanReceiver('slcan')
            receiver.open()
            self.assertEqual(receiver.read_available(), [])
            self.assertEqual(len(receiver.read_available()), 1)
            receiver.read_available()
            self.assertEqual(receiver._pending, bytearray())
            receiver.close()
            receiver.close()
        ser.write.assert_not_called()
        ser.close.assert_called_once()
        self.assertFalse(hasattr(receiver, 'send'))


class DiagnosticsTests(unittest.TestCase):
    def test_ip_details_and_statistics(self):
        output = '''4: can0: <NOARP,UP,LOWER_UP,ECHO> mtu 16 state UP mode DEFAULT
    can <BERR-REPORTING> state ERROR-ACTIVE (berr-counter tx 12 rx 3) restart-ms 100
      bitrate 1000000 sample-point 0.750
      re-started bus_error arbit-lost error-warn error-pass bus-off
      2          7         0          0          0          1
    RX: bytes packets errors dropped missed mcast
        800   100     3      4       0      0
    TX: bytes packets errors dropped carrier collsns
        400   50      5      6       0       0
'''
        result = diag.parse_ip_link(output)
        expected = dict(state='ERROR-ACTIVE', link_state='UP', bitrate=1000000, restart_ms=100,
                        bus_error=7, tx_packets=50, rx_packets=100, tx_errors=5, rx_errors=3,
                        tx_dropped=6, rx_dropped=4, tx_error_counter=12, rx_error_counter=3)
        self.assertEqual(result, expected)
        self.assertEqual(diag.parse_ip_link(output.replace("bus_error", "bus-errors")), expected)
        self.assertTrue(all(v is None for v in diag.parse_ip_link('').values()))

    def test_rs01_classification_extended_only(self):
        for kind in (2, 24):
            frame = feedback(2, kind, fault=3)
            result = diag.classify_frame(frame.can_id, frame.data, True)
            self.assertEqual(result['protocol'], 'rs01')
            self.assertEqual(result['candidates'][0]['faults'], 3)
            self.assertEqual(result['candidates'][0]['frame_type'], kind)
        self.assertEqual(diag.classify_frame(frame.can_id, frame.data)['protocol'], 'invalid')

    def test_mi1_canopen_j1939_fields(self):
        for identifier, extended, field, size in ((0x181, False, 'accel', 6), (0x282, False, 'gyro', 6),
                                                  (0x481, False, 'quat', 8), (0x18FF3401, True, 'accel', 6),
                                                  (0x18FF3702, True, 'gyro', 8), (0x18FF4602, True, 'quat', 8)):
            result = diag.classify_frame(identifier, bytes(size), extended)
            candidate = next(c for c in result['candidates'] if c['protocol'] == 'mi1')
            self.assertEqual(candidate['field'], field)
            self.assertIn(result['protocol'], ('mi1', 'ambiguous'))
        result = diag.classify_frame(0x181, struct.pack('<hhh', 1000, 0, 0))
        self.assertAlmostEqual(result['candidates'][0]['values'][0], 9.80665)

    def test_legacy_and_mti_collision(self):
        result = diag.classify_frame(0x31, struct.pack('>hhh', 512, 0, -512))
        self.assertEqual(result['protocol'], 'legacy_imu')
        self.assertEqual(result['candidates'][0]['values'], (1.0, 0.0, -1.0))
        timestamp = diag.classify_frame(4, struct.pack('>I', 123))
        self.assertEqual(timestamp['candidates'][0]['values'], (123,))
        result = diag.classify_frame(0x22, struct.pack('>hhh', 0, 128, 0))
        self.assertEqual(result['protocol'], 'mti670')
        self.assertAlmostEqual(result['candidates'][0]['pitch_rad'], 3.141592653589793 / 180)
        result = diag.classify_frame(0x22, bytes(8))
        self.assertEqual(result['protocol'], 'ambiguous')
        self.assertEqual({c['protocol'] for c in result['candidates']}, {'mti670', 'legacy_imu'})
        self.assertEqual(diag.classify_frame(0x123, b'')['protocol'], 'unknown')
        self.assertEqual(diag.classify_frame(0x181, bytes(2))['protocol'], 'unknown')
        self.assertEqual(diag.classify_frame(0x181, bytes(9))['protocol'], 'invalid')

    def test_loopback_success_requires_own_echo(self):
        sock = MagicMock()
        packet = struct.pack(CAN_FRAME_FORMAT, CAN_EFF_FLAG | 0x12345, 2, b'hi' + bytes(6))
        sock.send.return_value = len(packet)
        sock.recvmsg.side_effect = [(packet, [], 0, ('can0',)), (packet, [], socket.MSG_CONFIRM, ('can0',))]
        result = diag.run_loopback_probe(can_id=0x12345, data=b'hi', extended=True, socket_factory=lambda *args: sock)
        self.assertTrue(result['success'])
        self.assertEqual(result['received'], 2)
        sock.send.assert_called_once_with(packet)
        sock.close.assert_called_once()

    def test_loopback_timeout_error_and_validation(self):
        sock = MagicMock()
        sock.send.return_value = 16
        sock.recvmsg.side_effect = TimeoutError()
        result = diag.run_loopback_probe(socket_factory=lambda *args: sock)
        self.assertFalse(result['success'])
        sock.close.assert_called_once()
        sock = MagicMock()
        sock.bind.side_effect = OSError('no can')
        with self.assertRaises(OSError):
            diag.run_loopback_probe(socket_factory=lambda *args: sock)
        sock.close.assert_called_once()
        for kwargs in ({'timeout_s': 0}, {'timeout_s': float('inf')}, {'can_id': 0x800}, {'data': bytes(9)}):
            with self.assertRaises(ValueError):
                diag.run_loopback_probe(**kwargs)


class LauncherTests(unittest.TestCase):
    def test_check_modes_bad_arguments_and_no_side_effects(self):
        script = ROOT / 'scripts/start_rpi4b_headless.sh'
        with tempfile.TemporaryDirectory() as directory:
            poison = Path(directory) / 'poison.sh'
            poison.write_text('touch "$HOME/changed"\nexit 99\n')
            env = dict(os.environ, HOME=directory, ROS_SETUP=str(poison), PYTHON_BIN=sys.executable, DRY_RUN='false')
            for mode in ('control', 'monitor'):
                result = subprocess.run([str(script), '--check'], env=dict(env, MOTOR_MODE=mode), capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('MOTOR_MODE=' + mode, result.stdout)
            for args, extra in ((['--bad'], {}), (['--check'], {'MOTOR_MODE': 'invalid'}),
                                (['--check'], {'MOTOR_MODE': 'monitor', 'DRY_RUN': 'true'})):
                result = subprocess.run([str(script)] + args, env=dict(env, **extra), capture_output=True)
                self.assertEqual(result.returncode, 2)
            self.assertEqual(list(Path(directory).iterdir()), [poison])
        source = script.read_text()
        self.assertIn('-p auto_enable:=false', source)
        self.assertNotIn('torque_limit_nm:=', source)
        branch = source.split('if [[ "$motor_mode" == monitor ]]; then')[1].split('else')[0]
        self.assertIn('start_node motor.feedback_monitor', branch)
        self.assertNotIn('stick_to_torque', branch)
        self.assertNotIn('motor.torque_driver', branch)
