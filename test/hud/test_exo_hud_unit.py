"""Hardware-free checks for display contracts and actual local UDP/HTTP paths."""
import asyncio
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import unittest
from unittest.mock import patch, AsyncMock, Mock
from urllib.request import urlopen

from exo_hud.state import ExoHudState
from exo_hud.rokid_display import (IDS, RokidHudDisplay, build_open_custom_view,
                                    build_update_custom_view, view_fields)
from exo_hud.ubuntu_display import TerminalHudDisplay, UbuntuHudWindow, WebHudMirror
from exo_hud.bridge import UdpHudSource, file_states, mock_sequence, read_jsonl, motor_status_fields

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).with_name('sample_hud_sequence.jsonl')


class StateTests(unittest.TestCase):
    def test_recording_defaults_roundtrip_and_validation(self):
        default = ExoHudState.from_dict({})
        self.assertEqual((default.recording, default.recording_trial_id,
                          default.recording_duration_s, default.recording_frames,
                          default.motor_type), (False, '', 0.0, 0, ''))
        state = replace(default, recording=True, recording_trial_id='trial_001',
                        recording_duration_s=65.9, recording_frames=1977, motor_type='rs01')
        self.assertEqual(ExoHudState.from_dict(json.loads(json.dumps(state.to_dict()))), state)
        self.assertEqual(ExoHudState.from_telemetry_packet(state.to_dict()), state)
        for field, values in {
            'recording': (1, 'true', None),
            'recording_trial_id': (1, None),
            'recording_duration_s': (-1, float('nan'), float('inf'), True, '65', None),
            'recording_frames': (-1, 1.5, 1.0, True, '3', None),
            'motor_type': (1, None),
        }.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    ExoHudState.from_dict({field: value})

    def test_recording_telemetry_events_and_motor_type(self):
        packet = dict(hud=dict(state='UNKNOWN'), motors=dict(motor_type='ak10_9_mit'),
                      recording=dict(active=True, trial_id='trial_001', duration_s=65.4,
                                     frames=1962, event='started'))
        for wrapper in (lambda p: p, lambda p: {'telemetry': p}, lambda p: {'data': p}):
            with self.subTest(wrapper=wrapper):
                state = ExoHudState.from_telemetry_packet(wrapper(packet))
                self.assertTrue(state.recording)
                self.assertEqual(state.recording_trial_id, 'trial_001')
                self.assertEqual(state.recording_duration_s, 65.4)
                self.assertEqual(state.recording_frames, 1962)
                self.assertEqual(state.motor_type, 'ak10_9_mit')
                self.assertEqual(state.prompt_title, '开始采集 / REC STARTED')
                self.assertEqual(state.prompt_text, state.prompt_title)
                self.assertTrue(state.speak_tts)
        packet['hud'] = dict(state='IDLE', prompt_title='Waiting for telemetry', prompt_text='')
        self.assertTrue(ExoHudState.from_telemetry_packet(packet).speak_tts)
        packet['hud'] = dict(state='ESTOP', prompt_title='急停', prompt_text='检查设备', alert_level='critical')
        self.assertEqual(ExoHudState.from_telemetry_packet(packet).prompt_title, '急停')
        packet['recording'].update(active=False, event='stopped')
        state = ExoHudState.from_telemetry_packet(packet)
        self.assertFalse(state.recording)
        self.assertEqual(state.prompt_title, '急停')
        self.assertFalse(state.speak_tts)
        packet['recording']['event'] = ''
        self.assertEqual(ExoHudState.from_telemetry_packet(packet).prompt_title, '急停')
        packet['recording']['frames'] = True
        with self.assertRaises(ValueError):
            ExoHudState.from_telemetry_packet(packet)

    def test_recording_stop_preserves_estop_prompt(self):
        state = ExoHudState.from_telemetry_packet(dict(
            hud=dict(state='ESTOP', alert_level='CRITICAL',
                     prompt_title='急停', prompt_text='检查设备'),
            recording=dict(active=False, event='stopped', event_seq=3)))
        self.assertEqual((state.mode, state.alert_level, state.prompt_title, state.prompt_text),
                         ('ESTOP', 'CRITICAL', '急停', '检查设备'))
        self.assertFalse(state.recording)

    def test_recording_events_only_fill_normal_generic_info_prompts(self):
        for event in ('started', 'stopped'):
            for mode, level in (('ESTOP', 'INFO'), ('FAULT', 'INFO'),
                                ('IDLE', 'WARN'), ('IDLE', 'CRITICAL'), ('IDLE', 'INFO')):
                for generic in (True, False):
                    hud = dict(state=mode.lower(), alert_level=level.lower(),
                               prompt_title='待机 / Standby' if generic else '保持稳定',
                               prompt_text='等待状态 / Waiting for status' if generic else '检查设备')
                    recording = dict(active=event == 'started', event=event, event_seq=3,
                                     future_metadata={'ignored': True})
                    packets = (dict(hud=hud, recording=recording),
                               dict(hud, mode='raw', recording=recording),
                               dict(mode='raw', gate_state=mode.lower(),
                                    **{k: v for k, v in hud.items() if k != 'state'},
                                    recording=recording))
                    for packet in packets:
                        with self.subTest(event=event, packet=packet):
                            state = ExoHudState.from_telemetry_packet(packet)
                            self.assertEqual((state.mode, state.alert_level), (mode, level))
                            if mode == 'IDLE' and level == 'INFO' and generic:
                                self.assertIn('REC ' + event.upper(), state.prompt_title)
                                self.assertEqual(state.prompt_title, state.prompt_text)
                                self.assertTrue(state.speak_tts)
                            else:
                                self.assertEqual(state.prompt_title, hud['prompt_title'])
                                self.assertEqual(state.prompt_text, hud['prompt_text'])
                                self.assertFalse(state.speak_tts)

    def test_generic_recording_telemetry(self):
        state = ExoHudState.from_telemetry_packet(dict(
            recording=dict(active=True, trial_id='generic', duration_s=2, frames=60),
            motors=dict(motor_type='ak10_9_servo')))
        self.assertTrue(state.recording)
        self.assertEqual(state.motor_type, 'ak10_9_servo')
        self.assertEqual(state.recording_trial_id, 'generic')

    def test_recording_formatters(self):
        state = ExoHudState(recording=True, recording_duration_s=65.9, recording_trial_id='trial_001')
        self.assertEqual(len(state.format_hud_lines()), 5)
        self.assertIn('● REC 01:05', state.format_hud_lines()[0])
        self.assertIn('REC 01:05', state.format_toast_message())
        self.assertIn('trial_001', state.format_recording_badge())
        stopped = replace(state, recording=False)
        self.assertIn('IDLE', stopped.format_hud_lines()[0])
        self.assertEqual(stopped.format_recording_badge(), '⏸ STANDBY')
        self.assertIn('IDLE', stopped.format_toast_message())

    def test_roundtrip_all_fields(self):
        for state in read_jsonl(FIXTURE):
            self.assertEqual(ExoHudState.from_dict(json.loads(json.dumps(state.to_dict()))), state)

    def test_validation(self):
        for change in [dict(stair_score=1.1), dict(stair_score=float('nan')),
                       dict(camera_fps=-1), dict(camera_fps=True), dict(battery_pct=True),
                       dict(battery_pct=101), dict(timestamp_ns=1.5), dict(timestamp_ns=2**63),
                       dict(mode='bad'), dict(gate_state='bad'), dict(lead_leg='left'),
                       dict(alert_level='warn'), dict(imu_ok=1), dict(source=23),
                       dict(motor_left_torque_nm=float('inf')), dict(speak_tts='yes')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                ExoHudState(**change)
        with self.assertRaises(ValueError):
            ExoHudState.from_dict({'mdoe': 'ASSIST'})
        with self.assertRaises(ValueError):
            ExoHudState.from_telemetry_packet([])

    def test_formatters(self):
        state = mock_sequence()[-1]
        self.assertEqual(len(state.format_hud_lines()), 5)
        self.assertIn('急停', state.format_toast_message())
        self.assertIn('ESTOP', state.format_toast_message())
        self.assertIn('CRITICAL', state.format_hud_lines()[0])
        self.assertIn('--%', ExoHudState().format_hud_lines()[0])

    def test_nested_generic_telemetry(self):
        state = ExoHudState.from_telemetry_packet({'source': 'pi', 'telemetry': {
            'gate': 'ACTIVE', 't_ns': 123, 'imu': {'left_pitch_deg': 12, 'ok': True},
            'motors': {'left_torque_nm': 2.5, 'enabled': True},
            'gamepad': {'revoke': True}, 'vision': {'stair_score': .9}, 'seq': 2}})
        self.assertEqual(state.mode, 'ACTIVE')
        self.assertEqual(state.timestamp_ns, 123)
        self.assertEqual(state.motor_left_torque_nm, 2.5)
        self.assertTrue(state.imu_ok and state.gamepad_revoke and state.motors_enabled)

    def test_flat_mirror_acquisition_mode_and_enums(self):
        for mode in ('mock', 'raw', 'ros2', 'MoCk'):
            packet = dict(state='STAIR_CLIMB', lead_leg='left', alert_level='info', mode=mode)
            for parse in (ExoHudState.from_dict, ExoHudState.from_telemetry_packet):
                with self.subTest(mode=mode, parser=parse.__name__):
                    state = parse(packet)
                    self.assertEqual((state.mode, state.gate_state), ('ASSIST', 'ASSIST'))
                    self.assertEqual((state.lead_leg, state.alert_level), ('LEFT', 'INFO'))

    def test_case_insensitive_state_aliases(self):
        for name, expected in (('aSsIsT', 'ASSIST'), ('armed', 'CONFIRM'),
                               ('unknown', 'IDLE'), ('Waiting', 'IDLE')):
            for field in ('mode', 'state'):
                with self.subTest(name=name, field=field):
                    state = ExoHudState.from_dict({field: name, 'gate_state': name,
                                                  'lead_leg': 'right', 'alert_level': 'critical'})
                    self.assertEqual((state.mode, state.gate_state), (expected, expected))
                    self.assertEqual((state.lead_leg, state.alert_level), ('RIGHT', 'CRITICAL'))
        state = ExoHudState.from_dict(dict(mode='raw', gate_state='armed', lead_leg='none'))
        self.assertEqual((state.mode, state.gate_state, state.lead_leg), ('CONFIRM', 'CONFIRM', 'NONE'))
        self.assertEqual(ExoHudState.from_dict(dict(mode='ros2')).mode, 'IDLE')

    def test_nested_exo_viz_aliases_and_metadata(self):
        packet = dict(mode='mock', t_host_ns=123, source_host='pi',
                      hud=dict(state='stair_climb', lead_leg='left', alert_level='info'),
                      imu_left=dict(pitch_deg=12, valid=True),
                      imu_right=dict(pitch_deg=3, valid=True),
                      motors=dict(enabled=True, left=dict(torque_nm=2, valid=True),
                                  right=dict(torque_nm=1, valid=True)),
                      gamepad=dict(connected=True), camera=dict(fps=30))
        state = ExoHudState.from_telemetry_packet(packet)
        self.assertEqual((state.mode, state.gate_state, state.lead_leg, state.alert_level),
                         ('ASSIST', 'ASSIST', 'LEFT', 'INFO'))
        self.assertEqual((state.timestamp_ns, state.source, state.camera_fps), (123, 'pi', 30))
        self.assertEqual(state.imu_left_pitch_deg, 12)
        self.assertEqual(state.motor_left_torque_nm, 2)
        self.assertTrue(state.imu_ok and state.can_ok and state.motors_enabled and state.gamepad_connected)

    def test_exo_viz_mock_and_driver_state_aliases(self):
        # MockSource cycles through WALK, STAIR_CLIMB and REVOKED.
        expected_states = {
            'WALK': 'IDLE', 'STAIR_CLIMB': 'ASSIST', 'REVOKED': 'WITHDRAW',
            'LEVEL_WALK': 'IDLE', 'DISABLED': 'IDLE',
            'APPROACH': 'PREPARE', 'STAIR_APPROACH': 'PREPARE',
        }
        for name, expected in expected_states.items():
            for value in (name, name.lower()):
                packets = (
                    dict(mode='mock', hud=dict(state=value, gate_state=value)),
                    dict(mode='raw', state=value, gate_state=value),
                )
                for packet in packets:
                    with self.subTest(name=value, packet=packet):
                        state = ExoHudState.from_telemetry_packet(packet)
                        self.assertEqual((state.mode, state.gate_state), (expected, expected))

    def test_exo_viz_wire_schema(self):
        packet = dict(t_host_ns=123456, source_host='rpi4b', mode='live',
                      hud=dict(state='ASSIST', lead_leg='left', alert_level='warn', stair_score=.97, prompt_title='助力', prompt_text='保持稳定'),
                      imu_left=dict(pitch_deg=26, valid=True), imu_right=dict(pitch_deg=5, valid=True),
                      motors=dict(left=dict(pos_rad=.3, torque_nm=3, valid=True), right=dict(pos_rad=.1, torque_nm=1, valid=True), can_errors=0),
                      camera=dict(fps=29.5), gamepad=dict(connected=True, request=True))
        state = ExoHudState.from_telemetry_packet(packet)
        self.assertEqual(state.mode, 'ASSIST')
        self.assertEqual(state.lead_leg, 'LEFT')
        self.assertEqual(state.alert_level, 'WARN')
        self.assertEqual(state.camera_fps, 29.5)
        self.assertEqual(state.motor_left_torque_nm, 3)
        self.assertTrue(state.imu_ok and state.can_ok)
        self.assertFalse(state.motors_enabled)  # valid feedback does not mean enabled
        packet['imu_left']['age_ms'] = 3000
        packet['motors']['can_errors'] = 1
        self.assertFalse(ExoHudState.from_telemetry_packet(packet).imu_ok)
        self.assertFalse(ExoHudState.from_telemetry_packet(packet).can_ok)

    def test_current_ros_driver_status_schema(self):
        packet = dict(state='armed', armed=True, enabled_requested=True,
                      feedback_fresh=True, dry_run=False)
        self.assertEqual(motor_status_fields(packet), dict(motors_enabled=True, can_ok=True))
        packet['dry_run'] = True
        self.assertEqual(motor_status_fields(packet), dict(motors_enabled=False, can_ok=False))
        packet.update(dry_run=False, state='watchdog_fault')
        self.assertFalse(motor_status_fields(packet)['motors_enabled'])

    def test_passive_ros_motor_status_schema(self):
        packet = dict(read_only=True, motors=dict(left=dict(fresh=True, fault=0), right=dict(fresh=True, fault=0)))
        self.assertEqual(motor_status_fields(packet), dict(can_ok=True))
        packet['motors']['right']['fresh'] = False
        self.assertFalse(motor_status_fields(packet)['can_ok'])
        with self.assertRaises(ValueError):
            motor_status_fields(dict(motors=dict(left_torque_nm=float('nan'))))

    def test_actual_exo_viz_defaults_if_present(self):
        schema = ROOT / 'src/exo_viz/exo_viz/schema.py'
        if not schema.exists():
            self.skipTest('peer exo_viz package absent')
        spec = importlib.util.spec_from_file_location('hud_test_viz_schema', schema)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        exec(compile(schema.read_text(), str(schema), 'exec'), module.__dict__)
        state = ExoHudState.from_telemetry_packet(module.TelemetryPacket().to_dict())
        self.assertFalse(state.imu_ok)
        self.assertIn('unknown', state.source)
        self.assertIn('未知', state.prompt_text)


class SchemaTests(unittest.TestCase):
    def test_official_open_schema(self):
        encoded = build_open_custom_view(mock_sequence()[2])
        self.assertNotIn('\n', encoded)
        self.assertEqual(encoded, json.dumps(json.loads(encoded), ensure_ascii=False, separators=(',', ':')))
        root = json.loads(encoded)
        self.assertEqual(root['type'], 'LinearLayout')
        self.assertEqual(root['props']['orientation'], 'vertical')
        self.assertEqual(root['props']['backgroundColor'], '#FF000000')
        self.assertEqual([c['props']['id'] for c in root['children']], list(IDS))
        for node in [root] + root['children']:
            self.assertNotIn('id', node)
            self.assertRegex(node['props']['id'], r'^[a-zA-Z0-9_]+$')
            for dimension in ('layout_width', 'layout_height'):
                self.assertIn(node['props'][dimension], ('match_parent', 'wrap_content'))
        for child in root['children']:
            self.assertEqual(child['type'], 'TextView')
            self.assertRegex(child['props']['textSize'], r'^\d+sp$')
            self.assertEqual(child['props']['textColor'], '#FF00FF00')
        self.assertIn('左腿', encoded)

    def test_official_incremental_schema(self):
        a = ExoHudState()
        b = replace(a, prompt_text='new\nquoted "内容"')
        encoded = build_update_custom_view(view_fields(a), view_fields(b))
        self.assertNotIn('\n', encoded)
        self.assertEqual(json.loads(encoded), [{'action': 'update', 'id': 'tv_prompt', 'props': {'text': b.format_hud_lines()[2]}}])
        self.assertIsNone(build_update_custom_view(view_fields(a), view_fields(a)))

    def test_sdk_source_rules_present(self):
        base = ROOT / 'third_party/rokid_sdk_docs/samples/CxrlSample/CxrlSample/app/src/main/java/com/rokid/cxr/sample/model'
        validator = (base / 'CustomViewJsonValidator.kt').read_text()
        self.assertIn('setOf("LinearLayout", "RelativeLayout", "TextView", "ImageView")', validator)
        self.assertIn('[a-zA-Z0-9_]+', validator)
        self.assertIn('actions.any { it != "update" }', validator)
        self.assertIn('val action = "update"', (base / 'selfView/UpdateViewJson.kt').read_text())
        self.assertIn('compact single-line JSON', (base / 'CONSTANT.kt').read_text())


class FakeClient:
    def __init__(self, connected=True):
        self.is_connected = connected
        self.calls = []
        self.fail = set()
        self.delay = 0

    async def call(self, kind, *args, **kwargs):
        self.calls.append((kind, args, kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        if kind in self.fail:
            raise OSError('fake ' + kind + ' failure')

    async def connect_direct(self, *args, **kwargs):
        await self.call('connect', *args, **kwargs)
        self.is_connected = True

    async def connect_via_ble(self, *args, **kwargs):
        await self.call('ble', *args, **kwargs)
        self.is_connected = True

    async def disconnect(self):
        await self.call('disconnect')
        self.is_connected = False

    async def open_custom_view(self, *args):
        await self.call('open', *args)

    async def update_custom_view(self, *args):
        await self.call('update', *args)

    async def send_toast(self, *args, **kwargs):
        await self.call('toast', *args, **kwargs)


class RokidTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = FakeClient()
        self.now = 1.0
        self.display = RokidHudDisplay(client=self.client, clock=lambda: self.now)
        self.addAsyncCleanup(self.display.close)

    async def test_open_once_diff_only_rate_limit_and_coalesce(self):
        state = ExoHudState()
        await self.display.update(state)
        await self.display.update(state)
        b = replace(state, prompt_text='B')
        await self.display.update(b)
        self.assertEqual([c[0] for c in self.client.calls], ['open'])
        self.now += .5
        c = replace(state, prompt_text='C')
        await self.display.update(c)
        self.assertEqual([c[0] for c in self.client.calls], ['open', 'update'])
        payload = json.loads(self.client.calls[-1][1][0])
        self.assertEqual([p['id'] for p in payload], ['tv_prompt'])
        self.assertIn('C', payload[0]['props']['text'])
        self.assertEqual(self.display.stats['updates_sent'], 2)

    async def test_recording_transitions_bypass_throttle_without_duplicate_toasts(self):
        idle = ExoHudState()
        await self.display.update(idle)
        active = replace(idle, recording=True, recording_trial_id='trial_001',
                         prompt_title='开始采集 / REC STARTED', speak_tts=True)
        await self.display.update(active)
        await self.display.update(active)
        await self.display.update(replace(active, recording_duration_s=65, recording_frames=1950))
        stopped = replace(idle, recording_duration_s=65, recording_frames=1950,
                          prompt_title='停止采集 / REC STOPPED', speak_tts=True)
        await self.display.update(stopped)
        await self.display.update(stopped)
        self.assertEqual([c[0] for c in self.client.calls], ['open', 'update', 'toast', 'update', 'toast'])
        toasts = [c for c in self.client.calls if c[0] == 'toast']
        self.assertIn('开始采集 / REC STARTED · trial_001', toasts[0][1][0])
        self.assertIn('停止采集 / REC STOPPED', toasts[1][1][0])
        self.assertIn('1950 frames · 01:05', toasts[1][1][0])
        self.assertTrue(all(c[2]['play_tts'] for c in toasts))
        updates = [json.loads(c[1][0]) for c in self.client.calls if c[0] == 'update']
        self.assertIn('● REC 00:00', updates[0][0]['props']['text'])
        self.assertIn('IDLE', updates[1][0]['props']['text'])

    async def test_recording_transitions_preserve_emergency_toasts(self):
        for display_mode in ('custom_view', 'toast'):
            for mode, level in (('ESTOP', 'CRITICAL'), ('ESTOP', 'INFO'),
                                ('FAULT', 'INFO'), ('IDLE', 'CRITICAL')):
                for recording in (True, False):
                    with self.subTest(display_mode=display_mode, mode=mode,
                                      level=level, recording=recording):
                        client = FakeClient()
                        display = RokidHudDisplay(client=client, mode=display_mode)
                        self.addAsyncCleanup(display.close)
                        await display.update(ExoHudState(recording=not recording))
                        client.calls.clear()
                        emergency = ExoHudState(mode=mode, alert_level=level,
                                                recording=recording, prompt_title='急停',
                                                prompt_text='检查设备')
                        await display.update(emergency)
                        toasts = [c for c in client.calls if c[0] == 'toast']
                        self.assertEqual(len(toasts), 1)
                        self.assertEqual(toasts[0][1][0], emergency.format_toast_message())
                        self.assertTrue(toasts[0][2]['play_tts'])
                        client.calls.clear()
                        await display.update(replace(emergency, recording=not recording))
                        self.assertFalse(any(c[0] == 'toast' for c in client.calls))

    async def test_recording_transition_tts_option_and_toast_mode(self):
        self.display.mode = 'toast'
        self.display.play_tts = False
        await self.display.update(ExoHudState())
        await self.display.update(ExoHudState(recording=True))
        await self.display.update(ExoHudState(recording=True))
        await self.display.update(ExoHudState())
        toasts = [c for c in self.client.calls if c[0] == 'toast']
        self.assertEqual(len(toasts), 3)
        self.assertFalse(any(c[2]['play_tts'] for c in toasts))
        self.assertIn('REC STARTED', toasts[1][1][0])
        self.assertIn('REC STOPPED', toasts[2][1][0])

    async def test_critical_toast_tts_bypasses_custom_view_throttle(self):
        await self.display.update(ExoHudState())
        state = mock_sequence()[-1]
        await self.display.update(state)
        await self.display.update(state)
        toasts = [c for c in self.client.calls if c[0] == 'toast']
        self.assertEqual(len(toasts), 1)
        self.assertTrue(toasts[0][2]['play_tts'])
        self.assertIn('急停', toasts[0][1][0])

    async def test_state_change_prompt_tts(self):
        await self.display.update(mock_sequence()[3])
        self.assertEqual(self.display.stats['toasts_sent'], 1)
        self.assertTrue(self.client.calls[-1][2]['play_tts'])

    async def test_tts_disable(self):
        self.display.play_tts = False
        await self.display.update(mock_sequence()[-1])
        self.assertFalse(self.client.calls[-1][2]['play_tts'])

    async def test_toast_mode_only_changes(self):
        self.display.mode = 'toast'
        await self.display.update(ExoHudState())
        await self.display.update(replace(ExoHudState(), imu_left_pitch_deg=1))
        self.assertEqual([c[0] for c in self.client.calls], ['toast'])
        self.assertFalse(self.client.calls[0][2]['play_tts'])

    async def test_open_failure_falls_back_to_toast(self):
        self.client.fail.add('open')
        with self.assertLogs('exo_hud.rokid_display', level='WARNING'):
            await self.display.update(ExoHudState())
        self.assertEqual([c[0] for c in self.client.calls], ['open', 'toast'])
        await self.display.update(replace(ExoHudState(), prompt_text='next'))
        self.assertEqual(self.client.calls[-1][0], 'toast')
        self.assertEqual(self.display.stats['errors'], 1)

    async def test_sensor_only_update_failure_immediately_toasts_current_prompt(self):
        state = ExoHudState()
        await self.display.update(state)
        self.now += 1
        self.client.fail.add('update')
        with self.assertLogs('exo_hud.rokid_display', level='WARNING'):
            await self.display.update(replace(state, imu_left_pitch_deg=10))
        self.assertEqual(self.client.calls[-1][0], 'toast')
        self.assertEqual(self.display.stats['toasts_sent'], 1)

    async def test_update_write_failure_and_toast_failure_isolated(self):
        await self.display.update(ExoHudState())
        self.client.fail.update(('update', 'toast'))
        self.now += 1
        with self.assertLogs('exo_hud.rokid_display', level='WARNING'):
            await self.display.update(mock_sequence()[-1])
        self.assertEqual(self.display.stats['errors'], 2)
        self.assertFalse(self.display.stats['connected'])
        self.assertFalse(self.client.is_connected)

    async def test_nonblocking_connect_and_backoff(self):
        self.client.is_connected = False
        self.client.fail.add('connect')
        await self.display.update(ExoHudState())
        self.assertIsNotNone(self.display._connect_task)
        with self.assertLogs('exo_hud.rokid_display', level='WARNING'):
            await self.display._connect_task
        for _ in range(3):
            await self.display.update(ExoHudState())
        self.assertEqual(sum(c[0] == 'connect' for c in self.client.calls), 1)
        self.client.fail.clear()
        self.now += 3
        self.assertTrue(await self.display.ensure_connected(wait=True))
        await self.display.update(ExoHudState())
        self.assertEqual(self.client.calls[-1][0], 'open')

    async def test_remote_disconnect_reopens_view(self):
        await self.display.update(ExoHudState())
        self.client.is_connected = False
        await self.display.ensure_connected(wait=True)
        await self.display.update(ExoHudState())
        self.assertEqual(sum(c[0] == 'open' for c in self.client.calls), 2)

    async def test_ble_options(self):
        self.client.is_connected = False
        self.display.ble = 'AA:BB:CC:DD:EE:FF'
        await self.display.ensure_connected(wait=True)
        self.assertEqual(self.client.calls[0][0], 'ble')
        self.assertEqual(self.client.calls[0][2], {'transport_mode': 'socket', 'channel': 3})

    async def test_timeout_isolated(self):
        self.display.timeout = .01
        self.client.delay = .05
        with self.assertLogs('exo_hud.rokid_display', level='WARNING'):
            await self.display.update(ExoHudState())
        self.assertGreaterEqual(self.display.stats['errors'], 1)
        self.assertFalse(self.display.stats['connected'])
        self.client.delay = 0

    async def test_missing_optional_sdk_isolated(self):
        display = RokidHudDisplay()
        with patch.dict(sys.modules, {'rokid_rpi_bt': None}):
            with self.assertLogs('exo_hud.rokid_display', level='WARNING'):
                await display.ensure_connected(wait=True)
        self.assertEqual(display.stats['errors'], 1)
        await display.close()


class DisplayTests(unittest.TestCase):
    def test_recording_terminal_and_headless_desktop(self):
        window = UbuntuHudWindow(headless=True)
        self.addCleanup(window.close)
        active = ExoHudState(recording=True, recording_trial_id='trial_001',
                             recording_duration_s=65, motor_type='rs01')
        for recording in (True, False):
            state = replace(active, recording=recording)
            window.update(state)
            self.assertEqual(window.recording_badge, state.format_recording_badge())
            self.assertEqual(window.state.motor_type, 'rs01')
            self.assertIn(state.format_recording_badge(), window.events[-1])
            for ansi in (False, True):
                stream = io.StringIO()
                TerminalHudDisplay(stream, ansi).update(state)
                self.assertIn(state.format_recording_badge(), stream.getvalue())
                self.assertIn('Motor rs01', stream.getvalue())
                if recording and ansi:
                    self.assertIn('\033[1;37;41m', stream.getvalue())

    def test_recording_desktop_badge_widget(self):
        window = UbuntuHudWindow(headless=True)
        self.addCleanup(window.close)
        window.root = Mock()
        window.labels = {name: Mock() for name in (
            'recording', 'mode', 'prompt', 'source', 'preview', 'left', 'right', 'health', 'events')}
        for active in (True, False):
            state = ExoHudState(recording=active, recording_duration_s=65,
                                recording_trial_id='trial_001', motor_type='ak10_9_servo')
            window.update(state)
            props = window.labels['recording'].configure.call_args.kwargs
            self.assertEqual(props['text'], state.format_recording_badge() + ' | Motor ak10_9_servo')
            self.assertEqual(props['bg'], '#b91c1c' if active else '#111e32')

    def test_recording_web_badge_and_motor_type(self):
        with patch('exo_hud.ubuntu_display.ThreadingHTTPServer') as constructor:
            mirror = WebHudMirror(port=0)
            self.addCleanup(mirror.close)
            handler_class = constructor.call_args.args[1]
            handler = object.__new__(handler_class)
            handler.send_response = Mock()
            handler.send_header = Mock()
            handler.end_headers = Mock()
            for active in (True, False):
                state = ExoHudState(recording=active, recording_duration_s=65,
                                    recording_trial_id='trial_001', motor_type='ak10_9_mit')
                mirror.update(state)
                handler.path = '/state'
                handler.wfile = io.BytesIO()
                handler.do_GET()
                body = json.loads(handler.wfile.getvalue())
                self.assertEqual(body['recording_badge'], state.format_recording_badge())
                self.assertEqual(body['state']['motor_type'], 'ak10_9_mit')
                self.assertEqual(body['state']['recording'], active)
            handler.path = '/'
            handler.wfile = io.BytesIO()
            handler.do_GET()
            page = handler.wfile.getvalue().decode()
            self.assertIn('id="recording"', page)
            self.assertIn("badge.textContent=s.recording_badge", page)
            self.assertIn("classList.toggle('recording',s.state.recording)", page)
            self.assertIn('s.state.motor_type', page)
            self.assertIn('@keyframes pulse', page)

    def test_terminal_plain_and_ansi(self):
        for ansi in (True, False):
            stream = io.StringIO()
            display = TerminalHudDisplay(stream, ansi)
            state = mock_sequence()[4]
            display.update(state)
            self.assertEqual(display.state, state)
            self.assertIn('ASSIST', stream.getvalue())
            self.assertIn('Camera', stream.getvalue())
            self.assertEqual('\033[' in stream.getvalue(), ansi)
            display.close()

    def test_ubuntu_headless_model_and_events(self):
        display = UbuntuHudWindow(headless=True)
        self.assertTrue(display.headless)
        for state in mock_sequence():
            display.update(state)
            display.pump()
        self.assertEqual(display.state.mode, 'ESTOP')
        self.assertTrue(display.events)
        display.close()
        self.assertTrue(display.closed)

    def test_ubuntu_no_display(self):
        with patch.dict('os.environ', {'DISPLAY': '', 'WAYLAND_DISPLAY': ''}):
            display = UbuntuHudWindow()
        display.update(ExoHudState())
        self.assertTrue(display.headless)
        display.close()

    def test_web_handler_in_memory(self):
        # Exercise the real request handler and lifecycle without socket permission.
        server = Mock()
        with patch('exo_hud.ubuntu_display.ThreadingHTTPServer', return_value=server) as constructor:
            mirror = WebHudMirror(port=0)
            self.addCleanup(mirror.close)
            handler_class = constructor.call_args.args[1]
            state = mock_sequence()[-1]
            mirror.update(state)
            handler = object.__new__(handler_class)
            handler.path = '/state'
            handler.wfile = io.BytesIO()
            handler.send_response = Mock()
            handler.send_header = Mock()
            handler.end_headers = Mock()
            handler.do_GET()
            self.assertEqual(json.loads(handler.wfile.getvalue())['state'], state.to_dict())
            handler.send_response.assert_called_once_with(200)
            handler.path = '/'
            handler.wfile = io.BytesIO()
            handler.do_GET()
            self.assertIn(b'textContent', handler.wfile.getvalue())
            handler.path = '/absent'
            handler.send_error = Mock()
            handler.do_GET()
            handler.send_error.assert_called_once_with(404)

    def test_web_mirror_http_and_json(self):
        try:
            mirror = WebHudMirror(port=0)
        except PermissionError as exc:
            self.skipTest(f'sandbox prohibits TCP socket: {exc}')
        self.addCleanup(mirror.close)
        state = mock_sequence()[-1]
        mirror.update(state)
        url = 'http://%s:%s' % mirror.address
        with urlopen(url + '/state', timeout=2) as response:
            data = json.load(response)
        self.assertEqual(data['state'], state.to_dict())
        self.assertEqual(data['lines'], state.format_hud_lines())
        with urlopen(url, timeout=2) as response:
            self.assertIn('textContent', response.read().decode())


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixture_and_file_replay(self):
        expected = list(read_jsonl(FIXTURE))
        actual = [s async for s in file_states(FIXTURE, interval_s=0)]
        self.assertEqual(len(actual), 8)
        self.assertEqual([s.mode for s in actual], ['IDLE', 'IDLE', 'PREPARE', 'CONFIRM', 'ASSIST', 'WITHDRAW', 'RECOVER', 'ESTOP'])
        self.assertTrue(all(s.source == 'file' for s in actual))
        self.assertEqual([s.prompt_text for s in actual], [s.prompt_text for s in expected])

    async def test_udp_endpoint_in_memory_and_invalid_packet(self):
        transport = Mock()
        source = UdpHudSource()
        source.connection_made(transport)
        loop = asyncio.get_running_loop()
        with patch.object(loop, 'create_datagram_endpoint', new=AsyncMock(return_value=(transport, source))) as create:
            listener = await UdpHudSource.listen('127.0.0.1', 9870)
            create.assert_awaited_once_with(UdpHudSource, local_addr=('127.0.0.1', 9870))
        listener.datagram_received(json.dumps(mock_sequence()[4].to_dict()).encode(), ('pi', 123))
        self.assertEqual((await listener.queue.get()).mode, 'ASSIST')
        with self.assertLogs('exo_hud.bridge', level='WARNING'):
            for bad in (b'{broken', b'[]', b'\xff', b'{"stair_score":2}'):
                listener.datagram_received(bad, ('pi', 123))
        self.assertEqual(listener.invalid_packets, 4)
        listener.close()
        transport.close.assert_called_once()

    async def test_udp_actual_socket_and_invalid_packet(self):
        try:
            source = await UdpHudSource.listen('127.0.0.1', 0)
        except PermissionError as exc:
            self.skipTest(f'sandbox prohibits UDP socket: {exc}')
        self.addCleanup(source.close)
        address = source.transport.get_extra_info('sockname')
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sender.close)
        sender.sendto(json.dumps(mock_sequence()[4].to_dict()).encode(), address)
        state = await asyncio.wait_for(source.queue.get(), 2)
        self.assertEqual(state.mode, 'ASSIST')
        with self.assertLogs('exo_hud.bridge', level='WARNING'):
            sender.sendto(b'{broken', address)
            await asyncio.sleep(.02)
        self.assertEqual(source.invalid_packets, 1)
        self.assertTrue(source.queue.empty())

    async def test_pathological_udp_packets_leave_source_running(self):
        source = UdpHudSource()
        transport = Mock()
        source.connection_made(transport)
        bad_packets = (
            b'{"camera_fps":1e9999}',
            b'{"camera_fps":' + b'9' * 400 + b'}',  # math.isfinite(int) overflows
            b'{"metadata":' + b'[' * 40 + b'0' + b']' * 40 + b'}',
            b'[' * 2000 + b'0' + b']' * 2000,  # JSON decoder recursion limit
            b' ' * (source.MAX_PACKET_BYTES + 1),
            b'{"hud":{},"imu_left":null}',
            b'{"hud":{},"motors":{"left":[]}}',
        )
        for index, bad in enumerate(bad_packets, 1):
            with self.subTest(packet=index):
                with self.assertLogs('exo_hud.bridge', level='WARNING'):
                    source.datagram_received(bad, ('pi', 123))
                self.assertEqual(source.invalid_packets, index)
                self.assertTrue(source.queue.empty())
                transport.close.assert_not_called()
                # A real consumer still receives the next valid datagram.
                states = source.states()
                consumer = asyncio.create_task(anext(states))
                source.datagram_received(b'{"state":"STAIR_CLIMB","mode":"mock"}', ('pi', 123))
                self.assertEqual((await asyncio.wait_for(consumer, 1)).mode, 'ASSIST')
                await states.aclose()

    async def test_udp_bounded_latest_queue(self):
        source = UdpHudSource()
        for state in mock_sequence():
            source.datagram_received(json.dumps(state.to_dict()).encode(), ('local', 1))
        self.assertEqual(source.queue.qsize(), 1)
        self.assertEqual((await source.queue.get()).mode, 'ESTOP')

    async def test_cli_plain_replay_and_send_prompt(self):
        # Short synchronous subprocess checks avoid executor wakeup restrictions in CI.
        def invoke(*args):
            return subprocess.run([sys.executable, '-m', 'exo_hud', *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        replay = invoke( '--display', 'terminal', '--plain', '--source', 'file', '--file', str(FIXTURE), '--interval', '0')
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertIn('ESTOP', replay.stdout)
        prompt = invoke( 'send-prompt', '--display', 'terminal', '--text', '测试提示', '--tts')
        self.assertEqual(prompt.returncode, 0, prompt.stderr)
        self.assertIn('测试提示', prompt.stdout)


if __name__ == '__main__':
    unittest.main()
