"""Offline joystick fixtures: never open a real input device."""
import errno
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rpi_gamepad_test as gp


class TestJsEvents(unittest.TestCase):
    def test_wire_layout(self):
        self.assertEqual(gp.JS_EVENT.size, 8)
        event = gp.decode_event(bytes.fromhex('7856341200800204'))
        self.assertEqual((event['device_time_ms'], event['value'], event['number']), (0x12345678, -32768, 4))
        self.assertEqual(event['kind'], 'axis')

    def test_initial_flag(self):
        for kind in (1, 2):
            event = gp.decode_event(gp.JS_EVENT.pack(0, 1, kind | 0x80, 0))
            self.assertTrue(event['initial'])

    def test_invalid_lengths(self):
        for size in (0, 7, 9, 16):
            with self.assertRaises(struct.error):
                gp.decode_event(bytes(size))

    def test_invalid_type(self):
        for kind in (0, 3, 4, 0x84):
            with self.assertRaises(ValueError):
                gp.decode_event(gp.JS_EVENT.pack(0, 0, kind, 0))

    def test_normalization(self):
        for raw, expected in [(-32768, -1), (-32767, -1), (0, 0), (32767, 1)]:
            self.assertEqual(gp.normalize(raw), expected)
        self.assertAlmostEqual(gp.normalize(16384), .500015259, places=8)

    def test_deadzone(self):
        for value in (-.1, -.05, 0, .1):
            self.assertEqual(gp.deadzone(value), 0)
        self.assertEqual(gp.deadzone(.5), .5)
        self.assertEqual(gp.deadzone(-.5), -.5)
        for invalid in (-.1, 1, float('nan')):
            with self.assertRaises(ValueError):
                gp.deadzone(.1, invalid)


class TestRecorder(unittest.TestCase):
    def setUp(self):
        self.r = gp.Recorder()

    def feed(self, value, kind=1, number=0, at=0):
        self.r.feed(gp.JS_EVENT.pack(0, value, kind, number), at)

    def test_press_hold_release(self):
        for value in (1, 1, 1, 0, 0):
            self.feed(value)
        self.assertEqual([e['edge'] for e in self.r.edges], ['press', 'release'])

    def test_initial_not_press(self):
        self.feed(1, 0x81)
        self.feed(1)
        self.assertEqual(self.r.edges, [])
        self.feed(0)
        self.assertEqual([e['edge'] for e in self.r.edges], ['release'])

    def test_all_button_actions(self):
        for button in range(3):
            self.feed(1, number=button)
            self.feed(0, number=button)
        report = self.r.report('test', 1)
        self.assertTrue(report['mapping_exercised'])
        self.assertEqual([e['action'] for e in self.r.edges[::2]], ['request', 'revoke', 'estop'])

    def test_missing_release_incomplete(self):
        self.feed(1)
        report = self.r.report('test', 1)
        self.assertFalse(report['mapping_exercised'])
        self.assertFalse(report['button_mapping']['request']['passed'])

    def test_unknown_button(self):
        self.feed(1, number=10)
        self.assertEqual(self.r.edges[0]['action'], 'unmapped')

    def test_stick_movement_and_neutral(self):
        for axis in (1, 4):
            self.feed(32767, 2, axis)
            self.feed(0, 2, axis)
        report = self.r.report('test', 1)
        self.assertTrue(report['sticks_exercised'])
        self.assertTrue(report['sticks']['right_y']['final_neutral'])

    def test_absent_axis_not_neutral(self):
        self.assertFalse(self.r.report('test', 1)['sticks']['left_y']['final_neutral'])

    def test_moved_stick_final_not_neutral(self):
        self.feed(0, 2, 1)
        self.feed(32767, 2, 1)
        self.assertFalse(self.r.report('test', 1)['sticks']['left_y']['final_neutral'])

    def test_intervals_use_host_clock_not_wrapping_device_ms(self):
        self.feed(1, at=1)
        self.feed(0, at=1.025)
        self.assertAlmostEqual(self.r.report('test', 1)['inter_event_ms']['mean'], 25)

    def test_disconnect(self):
        self.r.disconnect(OSError(errno.ENODEV, 'unplug'))
        self.assertTrue(self.r.disconnected)
        self.assertIn('unplug', self.r.error)

    def test_axis_validation(self):
        for left, right in ((-1, 4), (1, 1)):
            with self.assertRaises(ValueError):
                gp.Recorder(left, right)

    def test_mock_serialization_csv(self):
        report, events = gp.mock_report()
        self.assertTrue(report['mapping_exercised'])
        self.assertTrue(report['sticks_exercised'])
        self.assertTrue(report['mock'])
        self.assertTrue(report['disconnected'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'nested/report.json'
            trace = Path(tmp) / 'trace.csv'
            gp.save_report(report, out, events, trace)
            self.assertEqual(json.loads(out.read_text())['event_count'], len(events))
            self.assertEqual(len(trace.read_text().splitlines()), len(events) + 1)

    def test_probe_permission_denied(self):
        with patch.object(gp.os, 'open', side_effect=PermissionError(errno.EACCES, 'denied')):
            report, _ = gp.probe('/dev/input/fake', .01)
        self.assertFalse(report['disconnected'])
        self.assertIn('denied', report['error'])

    def test_probe_enodev(self):
        with patch.object(gp.os, 'open', side_effect=OSError(errno.ENODEV, 'removed')):
            report, _ = gp.probe('/dev/input/fake', .01)
        self.assertTrue(report['disconnected'])

    def test_probe_eof_closes(self):
        with patch.object(gp.os, 'open', return_value=42), patch.object(gp.os, 'close') as close, \
             patch.object(gp.select, 'select', return_value=([42], [], [])), patch.object(gp.os, 'read', return_value=b''):
            report, _ = gp.probe('/dev/input/fake', .01)
        self.assertTrue(report['disconnected'])
        close.assert_called_once_with(42)

    def test_probe_partial_reads(self):
        packet = gp.JS_EVENT.pack(1, 1, 1, 0)
        with patch.object(gp.os, 'open', return_value=42), patch.object(gp.os, 'close'), \
             patch.object(gp.select, 'select', return_value=([42], [], [])), \
             patch.object(gp.os, 'read', side_effect=[packet[:3], packet[3:], b'']):
            report, events = gp.probe('/dev/input/fake', .1)
        self.assertEqual(len(events), 1)
        self.assertTrue(report['button_mapping']['request']['press_seen'])

    def test_invalid_duration(self):
        for value in ('0', '-1', 'nan', 'inf'):
            with self.assertRaises(Exception):
                gp.positive(value)


if __name__ == '__main__':
    unittest.main()
