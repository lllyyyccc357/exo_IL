"""Standard-library tests; hardware and ROS are deliberately unnecessary."""
import base64
import csv
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import socket
import signal
import sys
import textwrap
import shutil
import subprocess
import struct
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from exo_viz.schema import TelemetryPacket, TelemetryHistory
from exo_viz.server import DashboardServer, ManagedReplayController
from exo_viz.replay import load_replay, ReplayController, VideoPreview
from exo_viz.rpi_streamer import (MockSource, RawSource, Ros2Source, SensorState,
                                 TelemetrySender, decode_js_event, decode_mi1, decode_rs01)
from exo_viz.cli import parser
from exo_viz.recorder_ctl import RecordingManager, PiControlServer
from exo_viz.rpi_streamer import GamepadRecordingControl, decode_ak_servo, decode_ak_mit

FIXTURE = Path(__file__).with_name('sample_telemetry.jsonl')
MALFORMED = (b'{"imu_left":{"pitch_deg":' + b'9'*401 + b'}}',
             b'{"imu_left":{"pitch_deg":' + b'9'*401 + b'.0}}',
             b'['*1100 + b'0' + b']'*1100)


def wait_for(predicate, timeout=3.):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('condition did not become true')


def write_csv(root, name, fields, rows):
    with (root/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def make_trial(root):
    (root/'metadata.json').write_text(json.dumps({'platform':'rpi4b_ubuntu24_jazzy','lead_leg':'left'}))
    # Raw CSV has a future row at 1.2s; the first 1.1s snapshot must never see it.
    rows = [dict(seq=i, t_arrival_ns=t, controller_inputs={
        'imu':[[0,0,9.81,0,0,0]]*2, 'imu_valid':True,
        'encoder_rad':[0,0], 'torque_nm':[0,0], 'motor_valid':True,
        'handheld_enable':False, 'handheld_valid':True,
        'stream_receipt_ns':{'left':1_000_000_000,'right':1_000_000_000,
                             'joints':1_000_000_000,'joy':1_000_000_000},
        'vision_stair_score':.8}) for i,t in enumerate([1_100_000_000,1_250_000_000,1_900_000_000])]
    (root/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write_csv(root,'imu_left.csv',['t_receipt_ns','ros_stamp_ns','ax','ay','az','gx','gy','gz'],[
        dict(t_receipt_ns=t,ros_stamp_ns='',ax=ax,ay=0,az=9.81,gx=0,gy=1,gz=0)
        for t,ax in [(1_000_000_000,1),(1_200_000_000,2)]])
    write_csv(root,'motors.csv',['t_receipt_ns','ros_stamp_ns','names','position_rad','velocity_rad_s','effort_nm'],[
        dict(t_receipt_ns=1_200_000_000,ros_stamp_ns='',names='["left","right"]',
             position_rad='[0.2, -0.2]',velocity_rad_s='[1, -1]',effort_nm='[3, 4]')])
    write_csv(root,'gamepad.csv',['t_receipt_ns','ros_stamp_ns','axes','buttons'],[
        dict(t_receipt_ns=1_200_000_000,ros_stamp_ns='',axes='[0.2, -0.4, 0.1, 0.3]',buttons='[0, 1, 0]')])
    write_csv(root,'camera_timestamps.csv',['frame_id','t_receipt_ns','ros_stamp_ns'],[
        dict(frame_id=0,t_receipt_ns=1_000_000_000,ros_stamp_ns=''),
        dict(frame_id=1,t_receipt_ns=1_200_000_000,ros_stamp_ns='')])


class GamepadUiTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node.js is needed to exercise dashboard JavaScript')
    def test_layouts_draw_values_labels_and_all_raw_axes(self):
        from exo_viz.static_ui import HTML
        self.assertIn('<label class="row padlayout" for="padLayout">', HTML)
        for layout in ('auto', 'xbox360', 'generic4'):
            self.assertIn(f'<option value="{layout}">', HTML)
        self.assertLess(HTML.index('id="buttons"'), HTML.index('id="rawAxes"'))
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0]
        # Run the real render loop with a minimal DOM and captured canvas calls.
        names = ('rightStickIndices', 'drawGamepad', 'draw', 'display', 'f', 'text')
        functions = '\n'.join(line for line in script.splitlines()
                              if any(line.startswith(f'function {name}(') for name in names))
        harness = r"""
const assert=require('node:assert/strict');
const elements={padLayout:{value:'auto'},rawAxes:{textContent:'',children:[],
  replaceChildren(...children){this.children=children;this.textContent=''}}};
const $=id=>elements[id], document={createElement:()=>({textContent:''})};
let calls=[],latest=null,lastDraw=0,frozen=false,held=null;
const plots=[],points=[],status={},stick=(...args)=>calls.push(args);
function requestAnimationFrame(){}
function render(axes,layout){
  elements.padLayout.value=layout;latest={gamepad:{axes}};calls=[];
  draw(lastDraw+40);return calls[1];
}
const xbox=[.1,-.2,-1,.35,-.45,-1,1,-1];
for(const axes of [xbox,xbox.slice(0,6),xbox.slice(0,5)]){
  for(const layout of ['auto','xbox360'])
    assert.deepEqual(render(axes,layout),['stickR',.35,-.45,'RIGHT · axes 3 / 4']);
}
render(xbox,'auto');
assert.deepEqual(elements.rawAxes.children.map(el=>el.textContent),
  ['a0: 0.100','a1: -0.200','a2: -1.000','a3: 0.350',
   'a4: -0.450','a5: -1.000','a6: 1.000','a7: -1.000']);
assert.deepEqual(render(xbox,'generic4'),['stickR',-1,.35,'RIGHT · axes 2 / 3']);
const generic=[.1,-.2,.6,-.7];
for(const layout of ['auto','generic4'])
  assert.deepEqual(render(generic,layout),['stickR',.6,-.7,'RIGHT · axes 2 / 3']);
assert.deepEqual(render(generic,'xbox360'),['stickR',-.7,0,'RIGHT · axes 3 / 4']);
assert.deepEqual(render([],'auto'),['stickR',0,0,'RIGHT · axes 2 / 3']);
assert.equal(elements.rawAxes.textContent,'No axes');
assert.deepEqual(render([0,0,0,0,0,0],'auto'),['stickR',0,0,'RIGHT · axes 3 / 4']);
// Freeze uses the same held axes for both the sticks and raw values.
held={points,latest:{gamepad:{axes:xbox}},status};frozen=true;
render(generic,'auto');
assert.deepEqual(calls[1],['stickR',.35,-.45,'RIGHT · axes 3 / 4']);
assert.equal(elements.rawAxes.children.length,8);
"""
        result = subprocess.run(['node', '-e', functions + harness],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


class SchemaTests(unittest.TestCase):
    def test_bounded_json_and_numbers(self):
        for payload in (*MALFORMED, b'{"hud":{"stair_score":1e999}}',
                        b'{"hud":{"stair_score":Infinity}}'):
            with self.subTest(payload=payload[:50]), self.assertRaises(ValueError):
                TelemetryPacket.from_json(payload)
        nested = 0
        for _ in range(1100):
            nested = [nested]
        with self.assertRaises(ValueError):
            TelemetryPacket.from_dict({'hud': {'extension': nested}})
        with self.assertRaises(ValueError):
            TelemetryPacket(imu_left={'pitch_deg': 10**400})
        self.assertEqual(TelemetryPacket.from_json('{"hud":{"prompt_text":"[\\\"{}]"}}').hud['prompt_text'], '["{}]')

    def test_json_escaped_brackets_do_not_count_as_depth(self):
        text = '\"' + '[' * 100 + '\\' + ']' * 100
        self.assertEqual(TelemetryPacket.from_json(json.dumps({'hud': {'prompt_text': text}})).hud['prompt_text'], text)
        # Exactly 16 container levels are supported; the next level is rejected.
        value = 0
        for _ in range(14):
            value = [value]
        TelemetryPacket.from_json(json.dumps({'hud': {'extension': value}}))
        with self.assertRaises(ValueError):
            TelemetryPacket.from_json(json.dumps({'hud': {'extension': [value]}}))

    def test_alert_case_normalization(self):
        for level in ('CRITICAL', 'critical', 'WARN', 'warn'):
            p = TelemetryPacket.from_json(json.dumps({'hud': {'alert_level': level}}))
            self.assertEqual(p.hud['alert_level'], level.lower())
            p.hud['alert_level'] = level
            self.assertEqual(p.to_dict()['hud']['alert_level'], level.lower())
        from exo_viz.static_ui import HTML
        self.assertIn('String(p.hud.alert_level).toLowerCase()', HTML)

    def test_roundtrip_all_channels(self):
        p = MockSource().sample(23,4.2)
        self.assertEqual(p,TelemetryPacket.from_json(p.to_json()))
        self.assertEqual(p.to_dict(),asdict(p))
        self.assertEqual(p.seq,23)
        self.assertTrue(p.imu_left['valid'])
        self.assertEqual(len(p.imu_right['gyro_rads']),3)

    def test_partial_defaults_and_isolation(self):
        p = TelemetryPacket(imu_left={'pitch_deg':4},motors={'left':{'temp_c':39}})
        self.assertFalse(p.imu_left['valid'])
        self.assertEqual(p.motors['left']['temp_c'],39)
        p.imu_left['acc_mps2'][0] = 99
        self.assertEqual(TelemetryPacket().imu_left['acc_mps2'][0],0)
        self.assertEqual(p.imu_right['acc_mps2'][0],0)

    def test_invalid_timestamps_and_modes(self):
        for kwargs in [{'seq':-1},{'seq':True},{'t_host_ns':1.2},{'t_host_ns':-1},
                       {'mode':'bad'},{'source_host':''}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TelemetryPacket(**kwargs)

    def test_invalid_channels(self):
        for kwargs in [{'imu_left':{'acc_mps2':[1,2]}}, {'imu_right':{'gyro_rads':[0,0,float('nan')]}},
                       {'motors':{'right':{'pos_rad':float('inf')}}}, {'gamepad':{'axes':['bad']}},
                       {'gamepad':{'estop':1}}, {'camera':{'jpeg_b64':42}},
                       {'imu_left':{'age_ms':-1}}, {'hud':{'prompt_text':None}}, {'camera':None}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TelemetryPacket(**kwargs)

    def test_invalid_json_unknown_and_nan(self):
        for payload in ['[]','{"unknown":1}','{"imu_left":{"pitch_deg":NaN}}','not-json']:
            with self.subTest(payload=payload),self.assertRaises(ValueError):
                TelemetryPacket.from_json(payload)

    def test_extension_fields_preserved(self):
        p = TelemetryPacket(hud={'diagnostics':['camera missing']})
        self.assertEqual(TelemetryPacket.from_json(p.to_json()).hud['diagnostics'],['camera missing'])

    def test_ring_buffer_rate_freshness_gap(self):
        h = TelemetryHistory(3,stale_ms=200)
        source = MockSource()
        for i in range(5):
            h.append(source.sample(i,i*.05),received_ns=1_000_000_000+i*50_000_000)
        self.assertEqual([p['seq'] for p in h.snapshot()],[2,3,4])
        stats = h.stats(now_ns=1_200_000_000)
        self.assertAlmostEqual(stats['packet_hz'],20.)
        self.assertEqual(stats['max_gap_ms'],50.)
        self.assertFalse(stats['channels']['imu_left']['stale'])
        self.assertEqual(stats['total'],5)
        self.assertTrue(h.stats(now_ns=2_000_000_000)['stale'])
        self.assertTrue(h.stats(now_ns=2_000_000_000)['channels']['motor_left']['stale'])

    def test_source_age_different_host_clock(self):
        h = TelemetryHistory()
        p = MockSource().sample(1,1.)
        p.t_host_ns=12
        p.imu_left['age_ms']=700.
        h.append(p,received_ns=10_000_000_000)
        stats=h.stats(now_ns=10_020_000_000)
        self.assertEqual(stats['channels']['imu_left']['age_ms'],720.)
        self.assertTrue(stats['channels']['imu_left']['stale'])
        self.assertFalse(stats['channels']['imu_right']['stale'])

    def test_empty_history_and_defensive_copy(self):
        h = TelemetryHistory(3)
        self.assertIsNone(h.latest)
        self.assertTrue(h.stats()['stale'])
        p=MockSource().sample(1,1.)
        h.append(p)
        p.imu_left['acc_mps2'][0]=999
        h.latest['seq']=99
        h.snapshot()[0]['seq']=88
        self.assertEqual(h.latest['seq'],1)
        self.assertNotEqual(h.latest['imu_left']['acc_mps2'][0],999)
        h.clear()
        self.assertEqual(h.snapshot(),[])

    def test_invalid_history_config(self):
        for count,age in [(1,500),(10,-1),(10,float('nan'))]:
            with self.assertRaises(ValueError):
                TelemetryHistory(count,age)


class ReplayTests(unittest.TestCase):
    def test_fixture(self):
        p=load_replay(FIXTURE)
        self.assertGreaterEqual(len(p),50)
        self.assertGreater(p[-1].t_host_ns-p[0].t_host_ns,2_000_000_000)
        self.assertTrue(all(x.mode=='replay' for x in p))
        self.assertTrue(any(x.gamepad['revoke'] for x in p))
        self.assertTrue(any(x.hud['state']=='STAIR_CLIMB' for x in p))

    def test_trial_raw_csv_causality_and_aging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);make_trial(root)
            packets=load_replay(root)
            self.assertEqual(len(packets),3)
            self.assertEqual(packets[0].imu_left['acc_mps2'][0],1)
            self.assertEqual(packets[1].imu_left['acc_mps2'][0],2)
            self.assertEqual(packets[1].motors['right']['torque_nm'],4)
            self.assertEqual(packets[1].motors['left']['vel_rads'],1)
            self.assertEqual(packets[1].gamepad['axes'][1],-.4)
            self.assertTrue(packets[1].gamepad['revoke'])
            self.assertEqual(packets[1].camera['frame_id'],1)
            self.assertAlmostEqual(packets[1].camera['fps'],5.)
            self.assertEqual(packets[1].imu_left['age_ms'],50.)
            self.assertFalse(packets[2].imu_left['valid'])
            self.assertEqual(packets[0].hud['lead_leg'],'left')

    def test_csv_only_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);make_trial(root);(root/'samples.jsonl').unlink()
            packets=load_replay(root)
            self.assertEqual(len(packets),2)
            self.assertFalse(packets[0].imu_right['valid'])

    def test_trial_without_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);make_trial(root)
            for file in root.glob('*.csv'):file.unlink()
            packets=load_replay(root)
            self.assertEqual(packets[0].imu_left['acc_mps2'][2],9.81)
            self.assertTrue(packets[0].imu_left['valid'])
            self.assertFalse(packets[-1].imu_left['valid'])

    def test_empty_invalid_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty=Path(tmp)/'empty.jsonl';empty.write_text('')
            with self.assertRaises(ValueError):load_replay(empty)
            empty.write_text('{bad}\n')
            with self.assertRaisesRegex(ValueError,'empty.jsonl:1'):load_replay(empty)
            with self.assertRaises(FileNotFoundError):load_replay(Path(tmp)/'missing')

    def test_controller_pause_seek_speed_play_live(self):
        history=TelemetryHistory(50)
        ctrl=ReplayController(history)
        try:
            state=ctrl.load(FIXTURE)
            self.assertFalse(state['playing'])
            self.assertTrue(state['active'])
            ctrl.control(seek_s=2.,speed=2.)
            self.assertAlmostEqual(ctrl.status()['position_s'],2.)
            self.assertGreater(history.latest['seq'],0)
            ctrl.control(action='play')
            wait_for(lambda: ctrl.status()['position_s']>2.05)
            ctrl.control(action='pause')
            pos=ctrl.status()['position_s'];time.sleep(.08)
            self.assertEqual(ctrl.status()['position_s'],pos)
            ctrl.control(seek_s=-100)
            self.assertEqual(ctrl.status()['position_s'],0.)
            ctrl.control(seek_s=10000)
            self.assertEqual(ctrl.status()['position_s'],ctrl.status()['duration_s'])
            ctrl.control(action='live')
            self.assertFalse(ctrl.status()['active'])
            self.assertIsNone(history.latest)
        finally:ctrl.close()

    def test_controller_invalid_inputs(self):
        ctrl=ReplayController(TelemetryHistory())
        try:
            with self.assertRaises(ValueError):ctrl.control(action='play')
            ctrl.load(FIXTURE)
            for kwargs in [{'speed':3},{'seek_s':float('nan')},{'action':'oops'}]:
                with self.assertRaises(ValueError):ctrl.control(**kwargs)
        finally:ctrl.close()

    def test_optional_missing_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            video=VideoPreview(tmp)
            self.assertIsNone(video.jpeg(0));video.close()


class SourceTests(unittest.TestCase):
    def assert_hud_envelope(self, wire, packet):
        self.assertEqual(set(wire), set(packet.to_dict()))
        self.assertNotIn('jpeg_b64', wire['camera'])
        for key in ('t_host_ns', 'source_host', 'mode', 'imu_left', 'imu_right', 'motors', 'gamepad', 'hud'):
            self.assertEqual(wire[key], packet.to_dict()[key])
        try:
            from exo_hud.state import ExoHudState
        except ImportError:
            return
        state = ExoHudState.from_telemetry_packet(wire)
        self.assertEqual(state.motor_left_torque_nm, packet.motors['left']['torque_nm'])
        self.assertEqual(state.source, packet.source_host)

    def test_server_uses_actual_bound_port_allowlist(self):
        with patch('exo_viz.server.ThreadingHTTPServer') as http, patch('exo_viz.server.socket.socket'):
            http.return_value.server_address = ('127.0.0.1', 43210)
            app = DashboardServer(port=0, allowed_hosts=['dashboard.local:43210'])
            try:
                self.assertEqual(app.allowed_hosts, {'127.0.0.1:43210', 'localhost:43210',
                                                     '[::1]:43210', 'dashboard.local:43210'})
            finally:
                app.close()

    def test_cli_explicit_replay_permits_parent(self):
        from exo_viz.cli import main
        with patch('exo_viz.server.DashboardServer') as server, patch('builtins.print'):
            server.return_value.__enter__.return_value.stop.wait.return_value = True
            main(['dashboard', '--replay', '/tmp/trial/telemetry.jsonl', '--replay-root', '/tmp/other'])
            self.assertEqual(server.call_args.kwargs['replay_root'], ['/tmp/other', Path('/tmp/trial')])
            server.return_value.__enter__.return_value.replay.load.assert_called_once_with('/tmp/trial/telemetry.jsonl')

    def test_hud_wire_and_independent_host_in_memory(self):
        with patch('exo_viz.rpi_streamer.socket.socket') as socket_factory:
            sender = TelemetrySender('192.0.2.1', also_hud_port=9871)
            p = MockSource().sample(9, 4.)
            p.camera['jpeg_b64'] = 'AAAA'
            sender.send(p)
            calls = socket_factory.return_value.sendto.call_args_list
            self.assertEqual(calls[0].args[1], ('192.0.2.1', 9870))
            self.assertEqual(calls[1].args[1], ('127.0.0.1', 9871))
            self.assert_hud_envelope(json.loads(calls[1].args[0]), p)
            sender.close()
            sender = TelemetrySender('192.0.2.1', also_hud_port=9871, also_hud_host='192.0.2.2')
            sender.send(p)
            self.assertEqual(socket_factory.return_value.sendto.call_args.args[1], ('192.0.2.2', 9871))
            sender.close()

    def test_raw_installation_signs(self):
        # feedback_monitor publishes decoded position/velocity/torque * (-1, +1).
        for signs in ((-1., 1.), (1., -1.)):
            raw = RawSource.__new__(RawSource)
            SensorState.__init__(raw, 'raw')
            raw.motor_ids, raw.imu_ids, raw.motor_signs = (1, 2), (), signs
            raw.can_count, raw.can_start, raw.can_times = 0, time.monotonic(), __import__('collections').deque()
            data = struct.pack('>4H', 60000, 50000, 45000, 420)
            for side, mid, sign in zip(('left', 'right'), (1, 2), signs):
                can_id = (2 << 24) | (mid << 8) | 0xfd
                raw.feed_can(struct.pack('=IB3x8s', 0x80000000 | can_id, 8, data))
                decoded = decode_rs01(can_id, data)[1]
                for field in ('pos_rad', 'vel_rads', 'torque_nm'):
                    self.assertAlmostEqual(raw.packet.motors[side][field], decoded[field] * sign)
                self.assertEqual(raw.packet.motors[side]['temp_c'], 42.)

    def test_ros_monitor_and_driver_status(self):
        source = Ros2Source.__new__(Ros2Source)
        SensorState.__init__(source, 'ros2')
        feedback = {'temp_c': 42., 'fault': 5, 'mode': 2, 'fresh': True}
        cases = [({'read_only': True, 'motors': {'left': feedback, 'right': feedback}}, 'UNKNOWN', False)]
        for state, expected in (('armed','ACTIVE'), ('enabled','ACTIVE'), ('fault','FAULT'),
                                ('estop','ESTOP'), ('disabled','IDLE')):
            for nested in (False, True):
                channels = {'left': feedback, 'right': feedback}
                cases.append((dict(enabled=state in ('armed','enabled'), state=state,
                                   **({'motors': channels} if nested else channels)), expected, state in ('armed','enabled')))
        for data, state, enabled in cases:
            with self.subTest(data=data):
                source.receive('status', SimpleNamespace(data=json.dumps(data)))
                p = source.sample()
                self.assertEqual(p.hud['state'], state)
                self.assertEqual(p.motors['enabled'], enabled)
                for side in ('left','right'):
                    m = p.motors[side]
                    self.assertEqual((m['temp_c'], m['fault'], m['mode']), (42., 5, 2))
                    self.assertTrue(m['temp_valid']); self.assertTrue(m['fault_valid'])
                    self.assertEqual(m['enabled'], enabled)
                source.times['status'] -= 600_000_000
                stale = source.sample()
                self.assertFalse(stale.motors['enabled'])
                self.assertEqual(stale.hud['state'], 'UNKNOWN')
                self.assertNotIn('driver_status', stale.motors)
                for side in ('left','right'):
                    self.assertFalse(stale.motors[side]['enabled'])
                    self.assertFalse(stale.motors[side]['temp_valid'])
                    self.assertFalse(stale.motors[side]['fault_valid'])
        for dry_run in (False, True):
            source.receive('status', SimpleNamespace(data=json.dumps(dict(
                armed=True, enabled_requested=True, dry_run=dry_run, state='armed'))))
            self.assertEqual(source.sample().motors['enabled'], not dry_run)
        source.receive('status', SimpleNamespace(data=json.dumps({'motors': {'left': dict(feedback, temp_valid=False, fault_valid=False)}})))
        self.assertFalse(source.sample().motors['left']['temp_valid'])
        self.assertFalse(source.sample().motors['left']['fault_valid'])
        for level in ('CRITICAL', 'critical', 'WARN', 'warn'):
            source.receive('hud', SimpleNamespace(data=json.dumps({'alert_level': level})))
            self.assertEqual(source.sample().hud['alert_level'], level.lower())

    def test_mock_states_and_signals(self):
        source=MockSource()
        walk,stair,revoke=[source.sample(i,t) for i,t in enumerate([1.,4.2,9.5])]
        self.assertEqual(walk.hud['state'],'WALK')
        self.assertEqual(stair.hud['state'],'STAIR_CLIMB')
        self.assertTrue(revoke.gamepad['revoke'])
        self.assertEqual(revoke.motors['left']['torque_nm'],0.)
        self.assertAlmostEqual(stair.motors['left']['pos_rad'],-stair.motors['right']['pos_rad'])
        self.assertNotEqual(stair.imu_left['acc_mps2'],stair.imu_right['acc_mps2'])
        for p in (walk,stair,revoke):p.validate()

    def test_mock_xbox360_axis_layout(self):
        source = MockSource()
        for t in (0., 1., 4.2, 9.5):
            with self.subTest(elapsed=t):
                p = source.sample(elapsed=t)
                self.assertEqual(p.gamepad['axes'], [
                    .7*math.sin(t), .5*math.cos(t), -1.0,
                    .4*math.cos(t*.7), .4*math.sin(t*.7), -1.0])
                self.assertEqual(TelemetryPacket.from_json(p.to_json()).gamepad['axes'],
                                 p.gamepad['axes'])

    def test_js_axis_button_and_init(self):
        e=decode_js_event(struct.pack('<IhBB',100,-32768,0x82,3))
        self.assertEqual(e,dict(time_ms=100,kind='axis',index=3,value=-1.))
        e=decode_js_event(struct.pack('<IhBB',101,1,0x81,2))
        self.assertEqual(e['kind'],'button');self.assertEqual(e['value'],1)
        with self.assertRaises(ValueError):decode_js_event(b'bad')
        with self.assertRaises(ValueError):decode_js_event(struct.pack('<IhBB',1,0,0,0))

    def test_rs01_decode_ranges_fault_mode(self):
        can_id=(2<<24)|((1|(5<<8)|(2<<14))<<8)|0xfd
        node,m=decode_rs01(can_id,struct.pack('>4H',65535,0,32768,375))
        self.assertEqual(node,1);self.assertEqual(m['fault'],5);self.assertEqual(m['mode'],2)
        self.assertAlmostEqual(m['pos_rad'],12.57)
        self.assertEqual(m['vel_rads'],-44.)
        self.assertEqual(m['temp_c'],37.5)
        self.assertIsNone(decode_rs01(0,b''))

    def test_mi1_canopen_j1939(self):
        data=struct.pack('<hhh',1000,0,0)
        field,values=decode_mi1(1,0x181,False,data)
        self.assertEqual(field,'acc');self.assertAlmostEqual(values[0],9.80665)
        field,values=decode_mi1(2,(0xff37<<8)|2,True,data)
        self.assertEqual(field,'gyro');self.assertAlmostEqual(values[0],math.radians(61.035))
        self.assertIsNone(decode_mi1(1,0x182,False,data))
        self.assertIsNone(decode_mi1(1,0x181,False,b'a'))

    def test_raw_no_devices_and_can_assembly(self):
        raw=RawSource('/nonexistent/exo-js','nonexistent','none')
        try:
            self.assertFalse(raw.sample().gamepad['connected'])
            self.assertTrue(raw.sample().hud['diagnostics'])
            self.assertFalse(raw.sample().imu_left['valid'])
            with raw.lock:
                for can_id,data in [(0x181,struct.pack('<hhh',0,0,1000)),
                                    (0x281,struct.pack('<hhh',10,20,30))]:
                    raw.feed_can(struct.pack('=IB3x8s',can_id,len(data),data))
                motor_id=0x80000000|(2<<24)|(1<<8)|0xfd
                raw.feed_can(struct.pack('=IB3x8s',motor_id,8,struct.pack('>4H',32768,32768,32768,350)))
                raw.feed_can(struct.pack('=IB3x8s',0x20000001,0,b''))
            p=raw.sample(12)
            self.assertTrue(p.imu_left['valid'])
            self.assertTrue(p.motors['left']['valid'])
            self.assertEqual(p.motors['left']['temp_c'],35)
            self.assertEqual(p.motors['can_errors'],1)
            p.validate()
        finally:raw.close()

    def test_stale_source_fields(self):
        state=SensorState('raw')
        state.packet.imu_left['valid']=True
        state.times['imu_left']=time.monotonic_ns()-1_000_000_000
        self.assertFalse(state.sample().imu_left['valid']);state.close()

    def test_sender_udp_and_hud_mirror(self):
        sockets=[socket.socket(socket.AF_INET,socket.SOCK_DGRAM) for _ in range(2)]
        try:
            for sock in sockets:sock.bind(('127.0.0.1',0));sock.settimeout(2.)
            sender=TelemetrySender('127.0.0.1',sockets[0].getsockname()[1],also_hud_port=sockets[1].getsockname()[1])
            try:
                p=MockSource().sample(7,1.);sender.send(p)
                self.assertEqual(TelemetryPacket.from_json(sockets[0].recv(65535)).seq,7)
                hud=json.loads(sockets[1].recv(65535));self.assertEqual(hud['hud']['state'],'WALK')
                self.assert_hud_envelope(hud, p)
                self.assertEqual(hud['seq'],7)
            finally:sender.close()
        finally:
            for sock in sockets:sock.close()

    def test_sender_oversized_preview_is_removed(self):
        sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',0));sock.settimeout(2.)
        sender=TelemetrySender('127.0.0.1',sock.getsockname()[1])
        try:
            p=MockSource().sample();p.camera['jpeg_b64']='A'*65000;sender.send(p)
            received=TelemetryPacket.from_json(sock.recv(65535))
            self.assertNotIn('jpeg_b64',received.camera)
            self.assertEqual(received.camera['dropped'],p.camera['dropped']+1)
            self.assertIn('jpeg_b64',p.camera)
        finally:sender.close();sock.close()

    def test_cli_defaults(self):
        d=parser().parse_args(['dashboard','--demo'])
        self.assertEqual((d.host,d.port,d.udp_port),('127.0.0.1',8765,9870))
        s=parser().parse_args(['stream','--source','raw','--target-host','192.168.1.10'])
        self.assertEqual(s.rate_hz,20.)
        self.assertEqual(s.imu_ids,[1,2])
        self.assertEqual(s.also_hud_host, '127.0.0.1')
        self.assertEqual(s.motor_signs, (-1., 1.))
        self.assertEqual(parser().parse_args(['dashboard','--replay-root','/tmp']).replay_root, ['/tmp'])


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.app=DashboardServer(port=0,udp_host='127.0.0.1',udp_port=0, replay_root=FIXTURE.parent).start()
        self.url='http://127.0.0.1:'+str(self.app.http_address[1])

    def tearDown(self):self.app.close()

    def get(self,path):
        with urlopen(self.url+path,timeout=3.) as response:return json.loads(response.read())

    def post(self,path,body):
        req=Request(self.url+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=3.) as response:return json.loads(response.read())

    def test_udp_http_latest_history_status_html(self):
        p=MockSource().sample(42,4.)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:sock.sendto(p.to_json().encode(),self.app.udp_address)
        wait_for(lambda:self.app.history.latest is not None)
        self.assertEqual(self.get('/api/latest')['seq'],42)
        self.assertEqual(self.get('/api/history')[0]['motors']['left'],p.motors['left'])
        self.assertEqual(self.get('/api/status')['count'],1)
        with urlopen(self.url,timeout=3.) as response:
            html=response.read().decode()
            self.assertIn('text/html',response.headers['Content-Type'])
            for content in ('Sensor Observatory','EventSource','<canvas','Trial replay','Export window JSON'):
                self.assertIn(content,html)
            self.assertNotIn('https://',html)

    def test_http_ingest(self):
        p=MockSource().sample(17,1.)
        self.assertTrue(self.post('/api/ingest',p.to_dict())['accepted'])
        self.assertEqual(self.get('/api/latest')['seq'],17)
        self.assertGreater(self.get('/api/status')['total'],0)

    def test_http_sender_transport(self):
        sender=TelemetrySender('127.0.0.1',http_url=self.url+'/api/ingest')
        try:sender.send(MockSource().sample(19,1.))
        finally:sender.close()
        self.assertEqual(self.get('/api/latest')['seq'],19)

    def test_empty_latest_history_status(self):
        self.assertIsNone(self.get('/api/latest'))
        self.assertEqual(self.get('/api/history'),[])
        self.assertTrue(self.get('/api/status')['stale'])

    def test_bad_udp_does_not_stop_listener(self):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            for bad in (b'{bad}', *MALFORMED):
                sock.sendto(bad,self.app.udp_address)
            sock.sendto(MockSource().sample(2,1.).to_json().encode(),self.app.udp_address)
        wait_for(lambda:self.app.history.latest is not None)
        self.assertEqual(self.get('/api/status')['rejected'],len(MALFORMED)+1)
        self.assertEqual(self.get('/api/latest')['seq'],2)

    def test_invalid_http_and_unknown_paths(self):
        for path,body in [('/api/ingest',{'imu_left':{'acc_mps2':[1]}}),
                          ('/api/replay/load',{}),('/api/replay/control',{'action':'play'})]:
            with self.subTest(path=path),self.assertRaises(HTTPError) as caught:self.post(path,body)
            self.assertEqual(caught.exception.code,400)
        with self.assertRaises(HTTPError) as caught:self.get('/missing')
        self.assertEqual(caught.exception.code,404)

    def test_replay_load_control_and_live_ingest_conflict(self):
        r=self.post('/api/replay/load',{'path':str(FIXTURE)})
        self.assertTrue(r['active']);self.assertFalse(r['playing'])
        self.assertEqual(self.get('/api/latest')['mode'],'replay')
        r=self.post('/api/replay/control',{'action':'seek','seek_s':1.5,'speed':.5})
        self.assertEqual(r['position_s'],1.5)
        with self.assertRaises(HTTPError) as caught:self.post('/api/ingest',MockSource().sample().to_dict())
        self.assertEqual(caught.exception.code,409)
        self.post('/api/replay/control',{'action':'live'})
        self.assertTrue(self.post('/api/ingest',MockSource().sample().to_dict())['accepted'])

    def test_sse_stream(self):
        self.post('/api/ingest',MockSource().sample(5,1.).to_dict())
        with urlopen(self.url+'/api/stream',timeout=3.) as response:
            self.assertIn('text/event-stream',response.headers['Content-Type'])
            self.assertEqual(response.readline().decode().strip(),'event: telemetry')
            line=response.readline().decode()
            payload=json.loads(line.removeprefix('data: '))
            self.assertEqual(payload['latest']['seq'],5)
            self.assertEqual(payload['packets'][0]['seq'],5)
            self.assertIn('channels',payload['status'])

    def test_attacker_host_with_matching_origin_rejected(self):
        authority = 'attacker.invalid:' + str(self.app.http_address[1])
        req = Request(self.url+'/api/ingest', data=b'{}',
                      headers={'Host': authority, 'Origin': 'http://'+authority})
        with self.assertRaises(HTTPError) as caught:
            urlopen(req, timeout=3.)
        self.assertEqual(caught.exception.code, 403)

    def test_cross_origin_write_rejected(self):
        req=Request(self.url+'/api/ingest',data=b'{}',headers={'Origin':'http://untrusted.invalid'})
        with self.assertRaises(HTTPError) as caught:urlopen(req,timeout=3.)
        self.assertEqual(caught.exception.code,403)



class InMemoryHttpTests(unittest.TestCase):
    """Exercise real HTTP handlers even where the runner denies all sockets.

    These complement the real UDP/TCP tests; they do not replace those tests.
    """
    def setUp(self):
        from types import SimpleNamespace
        self.app=DashboardServer.__new__(DashboardServer)
        self.app._remote_lock=__import__('threading').RLock()
        from exo_viz.pi_launcher import PiLifecycleManager
        self.app.pi_manager=PiLifecycleManager(on_remote_url_change=self.app.set_remote_control_url)
        self.app.history=TelemetryHistory()
        self.app.stop=__import__('threading').Event()
        self.app.replay=ManagedReplayController(self.app.history)
        self.app.udp=SimpleNamespace(getsockname=lambda:('127.0.0.1',9870))
        self.app.rejected=0
        self.app.last_error=''
        self.app.demo=False
        self.app.allowed_hosts={'localhost:8765', '127.0.0.1:8765'}

    def tearDown(self):self.app.replay.close()

    def request(self, method, path, data=None, origin=None, sse=False, host='localhost:8765', referer=None):
        app=self.app
        class Connection:
            def __init__(self, request):
                self.input=io.BytesIO(request)
                self.output=io.BytesIO()
            def makefile(self,*args):return self.input
            def settimeout(self,*args):pass
            def sendall(self,data):
                self.output.write(data)
                if sse and b'event: telemetry' in data:
                    app.stop.set()
        body=b'' if data is None else data if isinstance(data, bytes) else json.dumps(data).encode()
        header=f'{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Length: {len(body)}\r\n'
        if origin:header+='Origin: '+origin+'\r\n'
        if referer:header+='Referer: '+referer+'\r\n'
        conn=Connection(header.encode()+b'\r\n'+body)
        app._handler()(conn,('127.0.0.1',123),None)
        headers,body=conn.output.getvalue().split(b'\r\n\r\n',1)
        code=int(headers.split()[1])
        return code,headers,body

    def test_ingest_latest_history_status(self):
        p=MockSource().sample(33,4.)
        code,_,body=self.request('POST','/api/ingest',p.to_dict())
        self.assertEqual(code,200);self.assertTrue(json.loads(body)['accepted'])
        for path in ('/api/latest','/api/history','/api/status'):
            code,_,body=self.request('GET',path)
            self.assertEqual(code,200)
            value=json.loads(body)
            if path.endswith('latest'):self.assertEqual(value['seq'],33)
            elif path.endswith('history'):self.assertEqual(value[0]['seq'],33)
            else:self.assertEqual(value['total'],1)

    def test_dashboard_served_offline(self):
        code,headers,body=self.request('GET','/')
        self.assertEqual(code,200)
        self.assertIn(b'text/html',headers)
        self.assertIn(b'EventSource',body)
        self.assertNotIn(b'https://',body)

    def test_invalid_ingest_and_unknown_endpoint(self):
        code,_,body=self.request('POST','/api/ingest',{'seq':-1})
        self.assertEqual(code,400);self.assertIn('error',json.loads(body))
        self.assertEqual(self.request('GET','/missing')[0],404)

    def test_replay_endpoints(self):
        code,_,body=self.request('POST','/api/replay/load',{'path':str(FIXTURE)})
        self.assertEqual(code,200);self.assertTrue(json.loads(body)['active'])
        code,_,body=self.request('POST','/api/replay/control',{'action':'seek','seek_s':2.,'speed':2.})
        self.assertEqual(code,200);self.assertEqual(json.loads(body)['position_s'],2.)
        self.assertEqual(self.request('POST','/api/ingest',MockSource().sample().to_dict())[0],409)
        self.assertEqual(self.request('POST','/api/replay/control',{'action':'live'})[0],200)
        self.assertEqual(self.request('POST','/api/ingest',MockSource().sample().to_dict())[0],200)

    def test_sse_event(self):
        self.app.ingest(MockSource().sample(21,2.))
        code,headers,body=self.request('GET','/api/stream',sse=True)
        self.assertEqual(code,200);self.assertIn(b'text/event-stream',headers)
        payload=json.loads(body.decode().split('data: ',1)[1].strip())
        self.assertEqual(payload['latest']['seq'],21)
        self.assertEqual(payload['packets'][0]['seq'],21)
        self.assertIn('channels',payload['status'])
        self.assertIn('epoch',payload)

    def test_udp_listener_recovers_in_memory(self):
        incoming = iter((*MALFORMED, MockSource().sample(101).to_json().encode()))
        def receive(_):
            try:
                return next(incoming), ('127.0.0.1', 12345)
            except StopIteration:
                self.app.stop.set()
                raise socket.timeout()
        self.app.udp = SimpleNamespace(recvfrom=receive)
        self.app._listen()
        self.assertEqual(self.app.rejected, len(MALFORMED))
        self.assertTrue(self.app.last_error)
        self.assertEqual(self.app.history.latest['seq'], 101)

    def test_pathological_ingest_recovers(self):
        for bad in MALFORMED:
            self.assertEqual(self.request('POST', '/api/ingest', bad)[0], 400)
        self.assertEqual(self.app.rejected, len(MALFORMED))
        self.assertTrue(self.app.last_error)
        self.assertEqual(self.request('POST', '/api/ingest', MockSource().sample(99).to_dict())[0], 200)
        self.assertEqual(self.app.history.latest['seq'], 99)

    def test_attacker_authority_and_referer_denied(self):
        for method, path in (('POST','/api/ingest'), ('GET','/api/latest')):
            self.assertEqual(self.request(method, path, {}, host='attacker.invalid:8765',
                                         origin='http://attacker.invalid:8765')[0], 403)
        self.assertEqual(self.request('POST','/api/ingest', {}, referer='http://attacker.invalid/')[0], 403)

    def test_replay_root_confinement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'allowed'
            root.mkdir()
            outside = Path(directory)/'outside.jsonl'
            outside.write_text(TelemetryPacket().to_json()+'\n')
            inside = root/'valid.jsonl'
            inside.write_text(outside.read_text())
            (root/'escape.jsonl').symlink_to(outside)
            self.app.replay.replay_roots = (root.resolve(),)
            for path in (outside, root/'..'/'outside.jsonl', root/'escape.jsonl'):
                with self.subTest(path=path):
                    self.assertEqual(self.request('POST', '/api/replay/load', {'path':str(path)})[0], 403)
            self.assertEqual(self.request('POST', '/api/replay/load', {'path':str(inside)})[0], 200)
            trial = root/'trial'
            trial.mkdir()
            (trial/'telemetry.jsonl').symlink_to(outside)
            self.assertEqual(self.request('POST', '/api/replay/load', {'path':str(trial)})[0], 403)

    def test_cross_origin_denied(self):
        self.assertEqual(self.request('POST','/api/ingest',{},origin='http://untrusted.invalid')[0],403)





class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/'archive'
        self.manager = RecordingManager(self.root)

    def tearDown(self):
        self.manager.stop()
        self.temp.cleanup()

    def test_session_metadata_archive_and_collision(self):
        self.assertFalse(self.manager.status()['active'])
        self.assertEqual(self.manager.start('walk', 'stairs')['trial_id'], 'walk')
        packet = MockSource().sample(1, 1.)
        packet.camera['jpeg_b64'] = 'bulky'
        packet.motors['motor_type'] = 'ak10_9_servo'
        self.manager.record_packet(packet)
        self.manager.record_packet(MockSource().sample(2, 2.))
        with self.assertRaises(RuntimeError):
            self.manager.start('other')
        with self.assertRaises(RuntimeError):
            self.manager.delete_recording('walk')
        self.assertTrue(self.manager.list_recordings()[0]['active'])
        info = self.manager.stop()
        self.assertFalse(info['active'])
        self.assertEqual(info['frames'], 2)
        meta = json.loads((self.root/'walk'/'metadata.json').read_text())
        for key in ('trial_id', 'scenario', 'started_at', 'stopped_at', 'duration_s', 'frames', 'motor_type', 'status'):
            self.assertIn(key, meta)
        self.assertEqual(meta['status'], 'complete')
        self.assertEqual(meta['scenario'], 'stairs')
        self.assertGreaterEqual(meta['duration_s'], 0.)
        lines = self.manager.read_recording_jsonl('walk').splitlines()
        self.assertEqual(len(lines), 2)
        self.assertNotIn('jpeg_b64', json.loads(lines[0])['camera'])
        self.assertEqual(packet.camera['jpeg_b64'], 'bulky')
        self.assertEqual(self.manager.list_recordings()[0]['frames'], 2)
        self.assertEqual(self.manager.start('walk')['trial_id'], 'walk_1')
        self.manager.stop()
        self.assertTrue(self.manager.delete_recording('walk')['deleted'])
        self.assertFalse((self.root/'walk').exists())
        self.manager.record_packet(packet)  # idle writes nothing

    def test_flat_jsonl_autoname_and_metadata_motor(self):
        self.assertRegex(self.manager.start()['trial_id'], r'^rec_\d{8}_\d{6}')
        packet = MockSource().sample()
        packet.motors['motor_type'] = 'ak10_9_mit'
        name = self.manager.status()['trial_id']
        self.manager.record_packet(packet)
        self.manager.stop()
        self.assertEqual(json.loads((self.root/name/'metadata.json').read_text())['motor_type'], 'ak10_9_mit')
        (self.root/'flat.jsonl').write_text(packet.to_json()+'\n')
        os.utime(self.root/name/'telemetry.jsonl', (1000, 1000))
        os.utime(self.root/name, (1000, 1000))
        os.utime(self.root/'flat.jsonl', (2000, 2000))
        self.assertEqual(self.manager.resolve_recording('flat'), self.root/'flat.jsonl')
        self.assertEqual(len(self.manager.list_recordings()), 2)
        self.assertEqual(self.manager.list_recordings()[0]['id'], 'flat.jsonl')
        self.manager.delete_recording('flat.jsonl')

    def test_identifiers_and_symlink_escape(self):
        for name in ('../secret', '..', '.', 'a..b', 'a/b', 'a\\b', '', '/tmp/x', 'a%2fb', None):
            for action in (self.manager.resolve_recording, self.manager.read_recording_jsonl, self.manager.delete_recording):
                with self.assertRaises((ValueError, PermissionError)):
                    action(name)
            if name is not None:
                with self.assertRaises(ValueError):
                    self.manager.start(name)
        self.root.mkdir()
        outside = Path(self.temp.name)/'outside'
        outside.mkdir()
        payload = outside/'telemetry.jsonl'
        payload.write_text(MockSource().sample().to_json())
        (self.root/'escape').symlink_to(outside, target_is_directory=True)
        (self.root/'escape.jsonl').symlink_to(payload)
        nested = self.root/'nested'
        nested.mkdir()
        (nested/'telemetry.jsonl').symlink_to(payload)
        for name in ('escape', 'escape.jsonl', 'nested'):
            with self.assertRaises(PermissionError):
                self.manager.read_recording_jsonl(name)
            with self.assertRaises(PermissionError):
                self.manager.delete_recording(name)
        self.assertEqual(self.manager.list_recordings(), [])
        self.assertTrue(payload.exists())

    def test_threaded_toggle_and_packets(self):
        import threading
        errors = []
        def toggle():
            try:
                self.manager.toggle()
            except Exception as exc:
                errors.append(exc)
        workers = [threading.Thread(target=toggle) for _ in range(8)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertEqual(errors, [])
        self.assertFalse(self.manager.status()['active'])
        self.assertEqual(len(self.manager.list_recordings()), 0)

    def test_gamepad_edges_debounce_and_hud_mirror(self):
        ctl = GamepadRecordingControl(self.manager)
        def sample(value, stamp):
            packet = MockSource().sample()
            packet.gamepad['buttons'][7] = value
            result = ctl.update(packet, now=stamp)
            self.manager.acknowledge(result.recording['event_seq'])
            return result
        self.assertEqual(sample(0, 0.).recording['event'], '')
        started = sample(1, 1.)
        self.assertEqual(started.recording['event'], 'started')
        self.manager.record_packet(started)
        self.assertEqual(sample(1, 1.6).recording['event'], '')
        sample(0, 1.7)
        stopped = sample(1, 1.8)
        self.assertEqual(stopped.recording['event'], 'stopped')
        sample(0, 1.9)
        self.assertFalse(sample(1, 2.).recording['active'])  # bounce ignored
        sample(0, 2.5)
        self.assertTrue(sample(1, 2.6).recording['active'])
        self.assertEqual(sample(1, 3.).recording['event'], '')
        with patch('exo_viz.rpi_streamer.socket.socket') as factory:
            sender = TelemetrySender('laptop', also_hud_port=9871)
            for packet in (started, stopped):
                sender.send(packet)
                wire = json.loads(factory.return_value.sendto.call_args.args[0])
                self.assertEqual(wire['recording'], packet.recording)
                self.assertIn(packet.recording['event'], wire['hud']['prompt_title'])
            sender.close()
        # HTTP initiated transitions use exactly the same one-shot channel.
        self.manager.stop()
        self.assertEqual(sample(0, 4.).recording['event'], 'stopped')
        self.assertEqual(sample(0, 5.).recording['event'], '')

    def test_explicit_buttons_and_disabled_toggle(self):
        ctl = GamepadRecordingControl(self.manager, -1, 4, 5)
        packet = MockSource().sample()
        packet.gamepad['buttons'][7] = 1
        self.assertFalse(ctl.update(packet, 0).recording['active'])
        packet.gamepad['buttons'][4] = 1
        self.assertTrue(ctl.update(packet, 1).recording['active'])
        self.manager.acknowledge(packet.recording['event_seq'])
        packet.gamepad['buttons'][5] = 1
        self.assertEqual(ctl.update(packet, 2).recording['event'], 'stopped')

    def test_schema_legacy_and_recording_validation(self):
        legacy = TelemetryPacket.from_dict({})
        self.assertEqual(legacy.motors['motor_type'], 'rs01')
        self.assertEqual(legacy.recording, dict(active=False, trial_id='', duration_s=0., frames=0, event='', event_seq=0, event_trial_id=''))
        for recording in ({'active': 1}, {'duration_s': -1}, {'duration_s': float('inf')}, {'frames': 1.2}, {'event': None}):
            with self.assertRaises(ValueError):
                TelemetryPacket(recording=recording)
        args = parser().parse_args(['stream'])
        self.assertEqual((args.record_toggle_btn, args.record_start_btn, args.record_stop_btn, args.control_port), (7, -1, -1, 0))
        self.assertEqual((args.motor_type, args.ak_kt_output, args.ak_mit_id_mode), ('rs01', 1.68, 'standard'))


class DualMotorTests(unittest.TestCase):
    def raw(self, kind, signs=(-1., 1.), id_mode='standard'):
        from collections import deque
        raw = RawSource.__new__(RawSource)
        SensorState.__init__(raw, 'raw')
        raw.motor_ids, raw.imu_ids, raw.motor_signs = (1, 2), (), signs
        raw.motor_type, raw.ak_kt_output, raw.ak_mit_id_mode = kind, 1.68, id_mode
        raw.can_count, raw.can_start, raw.can_times = 0, time.monotonic(), deque()
        return raw

    def test_ak_servo_si_signs_temperature_fault(self):
        data = struct.pack('>hhhbB', 900, 189, 200, -5, 3)
        for signs in ((-1., 1.), (1., -1.)):
            raw = self.raw('ak10_9_servo', signs)
            for side, node, sign in zip(('left', 'right'), (1, 2), signs):
                raw.feed_can(struct.pack('=IB3x8s', 0x80002900 | node, 8, data))
                m = raw.packet.motors[side]
                self.assertAlmostEqual(m['pos_rad'], sign*math.pi/2)
                self.assertAlmostEqual(m['vel_rads'], sign*math.pi/3)
                self.assertAlmostEqual(m['torque_nm'], sign*3.36)
                self.assertEqual((m['temp_c'], m['fault']), (-5, 3))
            self.assertEqual(raw.packet.motors['motor_type'], 'ak10_9_servo')
        self.assertIsNone(decode_ak_servo(0x2901, False, data))
        self.assertIsNone(decode_ak_servo(0x2801, True, data))
        self.assertIsNone(decode_ak_servo(0x2901, True, data[:6]))

    def test_ak_mit_modes_lengths_and_signs(self):
        for id_mode in ('standard',):
            for length in (6, 8):
                for signs in ((-1., 1.), (1., -1.)):
                    raw = self.raw('ak10_9_mit', signs, id_mode)
                    for side, node, sign in zip(('left', 'right'), (1, 2), signs):
                        data = bytes([node, 0xff, 0xff, 0xff, 0xff, 0xff, 42, 2])
                        can_id = node if id_mode == 'standard' else 0x80000800 | node
                        raw.feed_can(struct.pack('=IB3x8s', can_id, length, data))
                        m = raw.packet.motors[side]
                        for key, value in [('pos_rad', 12.5), ('vel_rads', 50), ('torque_nm', 65)]:
                            self.assertAlmostEqual(m[key], sign*value)
                        self.assertEqual(m['temp_valid'], length == 8)
                        self.assertEqual(m['fault_valid'], length == 8)
                        if length == 8:
                            self.assertEqual((m['temp_c'], m['fault']), (2, 2))
                    self.assertEqual(raw.packet.motors['motor_type'], 'ak10_9_mit')
        self.assertIsNone(decode_ak_mit(0x801, True, bytes(8)))
        with self.assertRaises(ValueError):
            decode_ak_mit(0x901, True, bytes(8), 'extended')
        self.assertIsNone(decode_ak_mit(1, False, bytes(7)))


class RecordingHttpTests(unittest.TestCase):
    request = InMemoryHttpTests.request

    def setUp(self):
        InMemoryHttpTests.setUp(self)
        self.temp = tempfile.TemporaryDirectory()
        self.app.recorder = RecordingManager(Path(self.temp.name)/'local')
        self.app.remote_control_url = ''
        self.app.replay.replay_roots += (self.app.recorder.root,)

    def tearDown(self):
        self.app.replay.close()
        self.app.recorder.stop()
        self.temp.cleanup()

    def test_local_http_record_read_replay_delete(self):
        code, _, body = self.request('POST', '/api/record/start', {'trial_id': 'walk'})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)['target'], 'local')
        self.request('POST', '/api/ingest', MockSource().sample().to_dict())
        self.assertEqual(self.request('GET', '/api/record/status')[0], 200)
        self.assertEqual(self.request('POST', '/api/recordings/delete', {'id': 'walk'})[0], 409)
        self.assertEqual(self.request('POST', '/api/recordings/load', {'id': 'walk'})[0], 409)
        self.assertEqual(self.request('POST', '/api/record/stop', {})[0], 200)
        code, _, body = self.request('GET', '/api/recordings')
        self.assertEqual(code, 200)
        rows = json.loads(body)
        self.assertEqual((rows[0]['id'], rows[0]['source'], rows[0]['frames']), ('walk', 'local', 1))
        code, _, body = self.request('POST', '/api/recordings/load', {'id': 'walk', 'source': 'local'})
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)['active'])
        self.assertEqual(self.request('POST', '/api/recordings/delete', {'id': 'walk'})[0], 200)
        self.assertEqual(json.loads(self.request('GET', '/api/recordings')[2]), [])

    def test_recording_authority_and_archive_validation(self):
        for path in ('/api/record/start', '/api/record/stop', '/api/recordings/load', '/api/recordings/delete'):
            self.assertEqual(self.request('POST', path, {}, origin='http://evil.invalid')[0], 403)
            self.assertEqual(self.request('POST', path, {}, host='evil.invalid:8765', origin='http://evil.invalid:8765')[0], 403)
        for path in ('/api/record/status', '/api/recordings'):
            self.assertEqual(self.request('GET', path, host='evil.invalid:8765')[0], 403)
            self.assertEqual(self.request('GET', path, origin='http://evil.invalid')[0], 403)
        for name in ('../x', 'a/b', 'a\\b'):
            self.assertEqual(self.request('POST', '/api/record/start', {'trial_id': name})[0], 400)
            for action in ('load', 'delete'):
                self.assertEqual(self.request('POST', '/api/recordings/'+action, {'id': name})[0], 400)
        self.assertEqual(self.request('POST', '/api/recordings/load', {'id': 'ok', 'source': 'unknown'})[0], 400)
        self.assertEqual(self.request('POST', '/api/record/start', b' '*1_000_001)[0], 413)
        outside = Path(self.temp.name)/'outside.jsonl'
        outside.write_text(MockSource().sample().to_json())
        self.app.recorder.root.mkdir()
        (self.app.recorder.root/'escape.jsonl').symlink_to(outside)
        for action in ('load', 'delete'):
            self.assertEqual(self.request('POST', '/api/recordings/'+action, {'id': 'escape.jsonl'})[0], 403)
        self.assertTrue(outside.exists())

    def test_remote_urlopen_proxy_and_cached_replay(self):
        remote = RecordingManager(Path(self.temp.name)/'pi')
        self.app.remote_control_url = 'http://pi:9872'
        calls = []
        def urlopen_mock(request, timeout):
            calls.append((request.method, request.full_url))
            path = request.full_url.removeprefix('http://pi:9872')
            data = json.loads(request.data) if request.data else {}
            if path == '/api/record/start':
                value = remote.start(data.get('trial_id'))
            elif path == '/api/record/stop':
                value = remote.stop()
            elif path == '/api/record/status':
                value = remote.status()
            elif path == '/api/recordings':
                value = remote.list_recordings()
            elif path.endswith('/jsonl'):
                return io.BytesIO(remote.read_recording_jsonl(path.split('/')[-2]))
            elif request.method == 'DELETE':
                value = remote.delete_recording(path.split('/')[-1])
            else:
                raise AssertionError(path)
            return io.BytesIO(json.dumps(value).encode())
        with patch('exo_viz.server.urlopen', side_effect=urlopen_mock):
            code, _, body = self.request('POST', '/api/record/start', {'trial_id': 'pi_walk'})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)['target'], 'remote')
            remote.record_packet(MockSource().sample())
            self.assertEqual(self.request('POST', '/api/record/stop', {})[0], 200)
            rows = json.loads(self.request('GET', '/api/recordings')[2])
            self.assertEqual(rows[0]['source'], 'remote')
            code, _, body = self.request('POST', '/api/recordings/load', {'id': 'pi_walk', 'source': 'remote'})
            self.assertEqual(code, 200)
            path = Path(json.loads(body)['path'])
            self.assertFalse(path.is_relative_to(self.app.recorder.root))
            self.assertTrue(path.exists())
            self.assertEqual(self.app.recorder.list_recordings(), [])
            self.request('POST', '/api/replay/control', {'action': 'live'})
            self.assertFalse(path.exists())
            self.assertEqual(self.request('POST', '/api/recordings/delete', {'id': 'pi_walk', 'source': 'remote'})[0], 200)
            self.assertIn(('DELETE', 'http://pi:9872/api/recordings/pi_walk'), calls)
            self.assertEqual(self.request('POST', '/api/recordings/load', {'id': '../secret', 'source': 'remote'})[0], 400)
        remote.stop()

    def test_pi_http_handler(self):
        laptop = self.app
        pi = PiControlServer.__new__(PiControlServer)
        pi.manager = laptop.recorder
        pi.allowed_hosts = laptop.allowed_hosts
        self.app = pi
        try:
            self.assertEqual(self.request('POST', '/api/record/start', {'trial_id': 'pi'})[0], 200)
            self.assertEqual(self.request('GET', '/api/record/status')[0], 200)
            pi.manager.record_packet(MockSource().sample())
            self.assertEqual(self.request('DELETE', '/api/recordings/pi')[0], 409)
            self.assertEqual(self.request('POST', '/api/record/stop', {})[0], 200)
            self.assertEqual(self.request('GET', '/api/recordings')[0], 200)
            code, _, body = self.request('GET', '/api/recordings/pi/jsonl')
            self.assertEqual(code, 200)
            self.assertEqual(TelemetryPacket.from_json(body).mode, 'mock')
            self.assertEqual(self.request('GET', '/api/recordings/%2e%2e%2fsecret/jsonl')[0], 400)
            self.assertEqual(self.request('DELETE', '/api/recordings/pi')[0], 200)
            self.assertEqual(self.request('POST', '/api/record/start', b'x'*1_000_001)[0], 413)
        finally:
            self.app = laptop


class RecordingSocketTests(unittest.TestCase):
    """Loopback integration retained for the parent runner with socket access."""
    def test_pi_dashboard_remote_flow(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = RecordingManager(Path(folder)/'pi')
            with PiControlServer(manager, '127.0.0.1', 0) as pi:
                with DashboardServer(port=0, udp_host='127.0.0.1', udp_port=0,
                                     recordings_dir=Path(folder)/'local',
                                     remote_control_url=f'http://127.0.0.1:{pi.http_address[1]}') as app:
                    base = f'http://127.0.0.1:{app.http_address[1]}'
                    def post(path, data):
                        with urlopen(Request(base+path, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'}), timeout=3) as response:
                            return json.load(response)
                    self.assertTrue(post('/api/record/start', {'trial_id': 'loopback'})['active'])
                    manager.record_packet(MockSource().sample())
                    self.assertFalse(post('/api/record/stop', {})['active'])
                    with urlopen(base+'/api/recordings', timeout=3) as response:
                        self.assertEqual(json.load(response)[0]['source'], 'remote')
                    self.assertTrue(post('/api/recordings/load', {'id': 'loopback', 'source': 'remote'})['active'])
                    self.assertTrue(post('/api/recordings/delete', {'id': 'loopback', 'source': 'remote'})['deleted'])





class AuditRegressionTests(unittest.TestCase):
    request = InMemoryHttpTests.request

    def test_pi_authority_all_methods_and_no_delete(self):
        with tempfile.TemporaryDirectory() as root:
            manager = RecordingManager(Path(root))
            manager.start('keep')
            manager.record_packet(TelemetryPacket())
            manager.stop()
            with patch('exo_viz.recorder_ctl.ThreadingHTTPServer') as http:
                http.return_value.server_address = ('127.0.0.1', 9872)
                self.app = PiControlServer(manager)
                self.assertEqual(http.call_args.args[0], ('127.0.0.1', 9872))
            for method, path, data in [('GET', '/api/recordings', None),
                                       ('POST', '/api/record/start', {'trial_id': 'bad'}),
                                       ('POST', '/api/record/stop', {}),
                                       ('DELETE', '/api/recordings/keep', None)]:
                for headers in ({'host': 'evil.test:9872'}, {'origin': 'http://evil.test'},
                                {'referer': 'http://evil.test/page'}, {'origin': 'null'},
                                {'host': 'evil.test:9872', 'origin': 'http://evil.test:9872'}):
                    options = dict(host='127.0.0.1:9872')
                    options.update(headers)
                    self.assertEqual(self.request(method, path, data, **options)[0], 403)
                    self.assertTrue((Path(root)/'keep').exists())
                    self.assertFalse((Path(root)/'bad').exists())
            self.assertEqual(self.request('DELETE', '/api/recordings/keep', host='127.0.0.1:9872',
                                         origin='http://127.0.0.1:9872')[0], 200)
            self.assertFalse((Path(root)/'keep').exists())
            with patch('exo_viz.recorder_ctl.ThreadingHTTPServer') as http:
                http.return_value.server_address = ('0.0.0.0', 9872)
                server = PiControlServer(manager, host='0.0.0.0', allowed_hosts=['192.168.1.104:9872'])
                self.assertIn('192.168.1.104:9872', server.allowed_hosts)
                self.assertNotIn('0.0.0.0:9872', server.allowed_hosts)

    def test_dashboard_default_replay_is_recordings_only(self):
        with tempfile.TemporaryDirectory() as root:
            outside = Path(root)/'outside.jsonl'
            outside.write_text(MockSource().sample().to_json()+'\n')
            with patch('exo_viz.server.ThreadingHTTPServer') as http, patch('exo_viz.server.socket.socket'):
                http.return_value.server_address = ('127.0.0.1', 8765)
                self.app = DashboardServer(recordings_dir=Path(root)/'rec')
            try:
                self.assertEqual(set(self.app.replay.replay_roots), {Path(root)/'rec'})
                self.assertEqual(self.request('POST', '/api/replay/load', {'path': str(outside)})[0], 403)
            finally:
                self.app.close()

    def test_mit_address_scale_temperature_and_cli(self):
        raw = DualMotorTests.raw(self, 'ak10_9_mit')
        payload = bytes([1, 255, 255, 255, 255, 255, 70, 3])
        for address, length in [(0x181, 8), (2, 8), (0x80000001, 8), (1, 7), (1, 9)]:
            raw.feed_can(struct.pack('=IB3x8s', address, length, payload))
            self.assertFalse(raw.packet.motors['left']['valid'])
        raw.feed_can(struct.pack('=IB3x8s', 3, 8, bytes([3])+payload[1:]))
        self.assertFalse(raw.packet.motors['left']['valid'])
        raw.mit_params = (30., 10., 20., 40.)
        for address in (0, 1):
            raw.feed_can(struct.pack('=IB3x8s', address, 8, payload))
            m = raw.packet.motors['left']
            self.assertEqual((m['pos_rad'], m['vel_rads'], m['torque_nm']), (-10., -20., -40.))
            self.assertEqual((m['temp_c'], m['temp_raw']), (40., 70))
        with self.assertRaisesRegex(ValueError, 'verified'):
            RawSource(ak_mit_id_mode='extended')
        args = parser().parse_args(['stream'])
        self.assertEqual((args.ak_mit_temp_offset, args.ak_mit_p_max, args.ak_mit_v_max, args.ak_mit_t_max), (40., 12.5, 50., 65.))
        args = parser().parse_args(['stream', '--control-host', '0.0.0.0', '--control-allowed-hosts', '192.168.1.104:9872',
                                   '--ak-mit-temp-offset', '30', '--ak-mit-p-max', '10', '--ak-mit-v-max', '20', '--ak-mit-t-max', '40'])
        self.assertEqual(args.control_allowed_hosts, ['192.168.1.104:9872'])
        self.assertEqual((args.ak_mit_temp_offset, args.ak_mit_p_max, args.ak_mit_v_max, args.ak_mit_t_max), (30., 10., 20., 40.))

    def test_ros_fault_states_and_motor_type(self):
        source = Ros2Source.__new__(Ros2Source)
        SensorState.__init__(source, 'ros2')
        for motor_type in ('rs01', 'ak10_9_servo', 'ak10_9_mit'):
            for state in ('motor_fault', 'can_error', 'feedback_timeout', 'command_timeout', 'invalid_command',
                          'invalid_or_stale_command', 'mit_handshake_timeout', 'fault', 'future_fault_state', 'estop'):
                source.receive('status', SimpleNamespace(data=json.dumps(dict(motor_type=motor_type, state=state))))
                packet = source.sample()
                self.assertEqual(packet.motors['motor_type'], motor_type)
                self.assertEqual(packet.hud['state'], 'ESTOP' if state == 'estop' else 'FAULT')
                self.assertEqual(packet.hud['alert_level'], 'critical')
        source.receive('status', SimpleNamespace(data=json.dumps({'motor_type': 'unknown'})))
        self.assertEqual(source.packet.motors['motor_type'], 'ak10_9_mit')

    def test_input_edges_survive_release_before_sample(self):
        for source_type in (RawSource, Ros2Source):
            with tempfile.TemporaryDirectory() as root:
                manager = RecordingManager(Path(root))
                control = GamepadRecordingControl(manager, 7, 4, 5)
                source = source_type.__new__(source_type)
                source.can_times = __import__('collections').deque()
                source.can_start = time.monotonic()
                SensorState.__init__(source, 'raw' if source_type is RawSource else 'ros2')
                source.recording_control = control
                def event(button, value, stamp):
                    with patch('exo_viz.rpi_streamer.time.monotonic', return_value=stamp):
                        if source_type is RawSource:
                            source.feed_js(struct.pack('<IhBB', 0, value, 1, button))
                        else:
                            buttons = [0]*8
                            buttons[button] = value
                            source.receive('joy', SimpleNamespace(axes=[], buttons=buttons))
                for button, stamp in [(7, 1.), (7, 1.1), (5, 2.), (4, 3.)]:
                    event(button, 1, stamp)
                    event(button, 0, stamp+.01)
                self.assertEqual(list(control.pending), ['toggle', 'stop', 'start'])
                packet = control.update(source.sample(), capture=False)
                self.assertTrue(packet.recording['active'])
                self.assertEqual(manager.status()['event_seq'], 3)
                manager.stop()

    def test_transition_retry_order_and_emergency_preservation(self):
        with tempfile.TemporaryDirectory() as root:
            manager = RecordingManager(Path(root))
            manager.start('first'); manager.stop(); manager.start('second'); manager.stop()
            control = GamepadRecordingControl(manager)
            for seq, event, trial in [(1, 'started', 'first'), (2, 'stopped', 'first'),
                                      (3, 'started', 'second'), (4, 'stopped', 'second')]:
                packet = control.update(MockSource().sample(), capture=False)
                self.assertEqual((packet.recording['event_seq'], packet.recording['event'], packet.recording['event_trial_id']), (seq, event, trial))
                with patch('exo_viz.rpi_streamer.socket.socket') as sockets:
                    sender = TelemetrySender('localhost')
                    sockets.return_value.sendto.side_effect = OSError('send failed')
                    with self.assertRaises(OSError):
                        sender.send(packet)
                    self.assertEqual(manager.packet_status(), packet.recording)
                    sockets.return_value.sendto.side_effect = None
                    sender.send(packet)
                    manager.acknowledge(packet.recording['event_seq'])
                self.assertEqual(TelemetryPacket.from_json(packet.to_json()).recording, packet.recording)
            self.assertEqual(manager.packet_status()['event'], '')
            manager.start('third')
            for state, level in [('ESTOP', 'info'), ('FAULT', 'info'), ('ACTIVE', 'critical'), ('ACTIVE', 'warn')]:
                packet = MockSource().sample()
                packet.hud.update(state=state, alert_level=level, prompt_title='Emergency', prompt_text='Stop now')
                before = dict(packet.hud)
                control.update(packet, capture=False)
                self.assertEqual(packet.hud, before)
            manager.stop()
            for value in (-1, True, 1.5):
                with self.assertRaises(ValueError):
                    TelemetryPacket(recording={'event_seq': value})


class CameraLifecycleTests(unittest.TestCase):
    def test_raw_release_reopen_and_start_off(self):
        from unittest.mock import MagicMock
        with patch.object(RawSource, '_thread'), patch('exo_viz.rpi_streamer.os.open', side_effect=OSError), patch('exo_viz.rpi_streamer.socket.socket', side_effect=OSError):
            source = RawSource(camera_enabled=False)
        cv = MagicMock()
        caps = [MagicMock(), MagicMock()]
        cv.VideoCapture.side_effect = caps
        for cap in caps:
            cap.isOpened.return_value = True
            cap.read.return_value = (True, SimpleNamespace(shape=(480, 640, 3)))
        cv.imencode.return_value = (True, b'jpeg')
        try:
            source._capture_frame(cv)
            cv.VideoCapture.assert_not_called()
            self.assertFalse(source.camera_status()['enabled'])
            source.set_camera_enabled(True)
            source._capture_frame(cv)
            self.assertTrue(source.camera_status()['available'])
            self.assertTrue(source.sample().camera['jpeg_b64'])
            status = source.set_camera_enabled(False)
            caps[0].release.assert_called_once()
            self.assertEqual(status, dict(enabled=False, device='/dev/video0', available=False))
            camera = source.sample().camera
            self.assertNotIn('jpeg_b64', camera)
            self.assertEqual(camera['fps'], 0.)
            self.assertGreaterEqual(camera['age_ms'], 1e9)
            source._capture_frame(cv)
            caps[0].read.assert_called_once()
            source.set_camera_enabled(True)
            source._capture_frame(cv)
            self.assertEqual(cv.VideoCapture.call_count, 2)
            self.assertIn('jpeg_b64', source.sample().camera)
        finally:
            source.close()
        caps[1].release.assert_called_once()

    def test_schema_cli_and_uniform_sources(self):
        self.assertTrue(TelemetryPacket.from_dict({'camera': {}}).camera['enabled'])
        with self.assertRaises(ValueError):
            TelemetryPacket(camera={'enabled': 0})
        self.assertTrue(parser().parse_args(['stream', '--camera-off']).camera_off)
        mock = MockSource()
        mock.set_camera_enabled(False)
        self.assertFalse(mock.sample().camera['enabled'])
        ros = Ros2Source.__new__(Ros2Source)
        SensorState.__init__(ros, 'ros2')
        ros.set_camera_enabled(False)
        ros.receive('image', SimpleNamespace())  # ignored before decoding
        self.assertFalse(ros.sample().camera['enabled'])
        self.assertFalse(ros.camera_status()['available'])


class LeanStorageTests(unittest.TestCase):
    setUp = RecordingTests.setUp
    tearDown = RecordingTests.tearDown

    def test_empty_trial_discard(self):
        self.manager.start('empty')
        self.assertTrue(self.manager.stop()['discarded_empty'])
        self.assertFalse((self.root/'empty').exists())
        self.assertEqual(self.manager.list_recordings(), [])

    def test_lean_lines_and_replay(self):
        self.manager.start('lean')
        packet = TelemetryPacket(seq=1, t_host_ns=1)
        packet.camera.update(enabled=False, frame_id=22, jpeg_b64='junk')
        self.manager.record_packet(packet)
        packet.seq = 2
        packet.t_host_ns = 100000001
        packet.imu_left['valid'] = True
        packet.motors['right']['valid'] = True
        packet.camera.update(enabled=True, frame_id=23)
        packet.hud['prompt_text'] = '采集'
        self.manager.record_packet(packet)
        self.manager.stop()
        lines = (self.root/'lean'/'telemetry.jsonl').read_text().splitlines()
        first, second = map(json.loads, lines)
        self.assertEqual(set(first), {'seq', 't_host_ns', 'source_host', 'mode'})
        self.assertNotIn('imu_right', second)
        self.assertNotIn('left', second['motors'])
        self.assertNotIn('gamepad', second)
        self.assertNotIn('recording', second)
        self.assertEqual(set(second['camera']), {'fps', 'width', 'height', 'frame_id', 'dropped'})
        self.assertIn('采集', lines[1])
        for line in lines:
            self.assertNotIn('jpeg_b64', line)
            self.assertEqual(line, json.dumps(json.loads(line), separators=(',', ':'), ensure_ascii=False))
            TelemetryPacket.from_json(line)
        replay = ReplayController(TelemetryHistory(), replay_root=self.root)
        try:
            self.assertEqual(replay.load(self.root/'lean')['frames'], 2)
            replay.control(action='seek', seek_s=.1)
            self.assertTrue(replay.history.latest['imu_left']['valid'])
        finally:
            replay.close()

    def test_can_only_metrics_and_meaningful_hud(self):
        self.manager.start('metrics')
        packet = TelemetryPacket(motors={'can_errors': 1}, hud={'alert_level': 'warning'})
        self.manager.record_packet(packet)
        self.manager.stop()
        data = json.loads(self.manager.read_recording_jsonl('metrics'))
        self.assertEqual(data['motors'], {'motor_type': 'rs01', 'can_errors': 1})
        self.assertIn('hud', data)
        self.assertNotIn('camera', data)



class CameraHttpTests(unittest.TestCase):
    setUp = RecordingHttpTests.setUp
    tearDown = RecordingHttpTests.tearDown
    request = InMemoryHttpTests.request

    def exercise_camera(self):
        for action, enabled in [('stop', False), ('start', True)]:
            code, _, body = self.request('POST', '/api/camera/'+action, {})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)['enabled'], enabled)
            self.assertEqual(json.loads(self.request('GET', '/api/camera/status')[2])['enabled'], enabled)
        for method, endpoint in [('GET', 'status'), ('POST', 'start'), ('POST', 'stop')]:
            for headers in ({'host': 'evil:8765'}, {'origin': 'http://evil'}, {'referer': 'http://evil/x'}, {'origin': 'null'}):
                self.assertEqual(self.request(method, '/api/camera/'+endpoint, {} if method == 'POST' else None, **headers)[0], 403)

    def test_pi_camera_endpoints(self):
        laptop = self.app
        pi = PiControlServer.__new__(PiControlServer)
        pi.manager, pi.allowed_hosts = laptop.recorder, laptop.allowed_hosts
        pi.camera_controller = MockSource()
        self.app = pi
        try:
            self.exercise_camera()
            self.request('POST', '/api/camera/stop', {})
            self.assertFalse(json.loads(self.request('GET', '/api/record/status')[2])['camera_enabled'])
        finally:
            self.app = laptop

    def test_dashboard_proxy_and_no_controller(self):
        for method, action in [('GET', 'status'), ('POST', 'start'), ('POST', 'stop')]:
            body = self.request(method, '/api/camera/'+action, {} if method == 'POST' else None)[2]
            self.assertFalse(json.loads(body)['controllable'])
        source = MockSource()
        self.app.remote_control_url = 'http://pi:9872'
        def remote(request, timeout):
            action = request.full_url.rsplit('/', 1)[-1]
            self.assertEqual(request.method, 'GET' if action == 'status' else 'POST')
            value = source.camera_status() if action == 'status' else source.set_camera_enabled(action == 'start')
            return io.BytesIO(json.dumps(value).encode())
        with patch('exo_viz.server.urlopen', side_effect=remote):
            self.exercise_camera()

    def test_download_replacement_failed_load_and_server_close(self):
        from unittest.mock import Mock
        content = (TelemetryPacket().to_json()+'\n').encode()
        self.app.remote_control_url = 'http://pi:9872'
        with patch.object(self.app, '_remote', return_value=content):
            first = Path(self.app.archive_action('load', {'id': 'one', 'source': 'remote'})['path'])
            second = Path(self.app.archive_action('load', {'id': 'two', 'source': 'remote'})['path'])
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())
        with self.assertRaises(ValueError):
            self.app.replay.load_download(b'invalid')
        self.assertTrue(second.exists())
        self.app.udp = Mock()
        self.app.http = Mock()
        self.app.threads = []
        self.app.close()
        self.assertFalse(second.exists())
        self.assertFalse(second.parent.exists())
        self.assertFalse(self.app.recorder.root.exists())


class CameraUiTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node.js required')
    def test_off_removes_stale_preview(self):
        from exo_viz.static_ui import HTML
        self.assertIn('id="btnCamToggle"', HTML)
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0]
        render = next(line for line in script.splitlines() if line.startswith('function renderCamera('))
        harness = r"""
const assert=require('node:assert/strict');
const elements={};
const $=id=>elements[id]??=( {hidden:false,src:'old',removeAttribute(key){delete this[key]}} );
const text=(id,value)=>$(id).textContent=value;
let cameraControl={enabled:false,controllable:true};
""" + render + r"""
renderCamera({enabled:true,jpeg_b64:'stale'});
assert.equal($('camera').hidden,true);
assert.equal($('camera').src,undefined);
assert.equal($('camState').textContent,'Camera OFF');
assert.equal($('btnCamToggle').textContent,'Start Camera');
assert.equal($('cameraPlaceholder').hidden,false);
assert.equal($('cameraPlaceholder').textContent,'Camera OFF · click Start Camera to enable');
cameraControl={enabled:true,controllable:true};
renderCamera({enabled:false});
assert.equal($('camState').textContent,'Camera OFF');
renderCamera({enabled:true});
assert.equal($('btnCamToggle').textContent,'Stop Camera');
"""
        result = subprocess.run(['node', '-e', harness], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)





class SensorRefreshTests(unittest.TestCase):
    def setUp(self):
        with patch.object(RawSource, '_thread'), patch('exo_viz.rpi_streamer.os.open', side_effect=FileNotFoundError), patch('exo_viz.rpi_streamer.socket.socket', side_effect=OSError):
            self.source = RawSource()

    def tearDown(self):
        with patch('exo_viz.rpi_streamer.os.close'):
            self.source.close()

    def test_gamepad_reconnect_initial_state_and_missing(self):
        s = self.source
        with patch('exo_viz.rpi_streamer.os.open', return_value=42) as opened, patch('exo_viz.rpi_streamer.os.close') as closed, patch('exo_viz.rpi_streamer.os.read', side_effect=[struct.pack('<IhBB', 0, 16384, 0x82, 0), BlockingIOError()]):
            result = s.refresh_sensor('gamepad')
            self.assertTrue(result['ok'])
            self.assertAlmostEqual(s.packet.gamepad['axes'][0], 16384/32767)
            opened.assert_called_once_with(s.js_dev, os.O_RDONLY | os.O_NONBLOCK)
            closed.assert_not_called()
            self.assertFalse(any(e.startswith('joystick:') for e in s.errors))
        with patch('exo_viz.rpi_streamer.os.open', side_effect=FileNotFoundError), patch('exo_viz.rpi_streamer.os.close') as closed:
            result = s.refresh_sensor('gamepad')
            closed.assert_called_once_with(42)
            self.assertFalse(result['ok'])
            self.assertEqual(result['statuses']['gamepad']['error'], 'joystick: not found')
            self.assertEqual(s.packet.gamepad['axes'], [])

    def test_gamepad_already_closed_descriptor(self):
        s = self.source
        s.js_fd = 41
        with patch('exo_viz.rpi_streamer.os.close', side_effect=OSError('bad descriptor')), patch('exo_viz.rpi_streamer.os.open', return_value=42), patch('exo_viz.rpi_streamer.os.read', side_effect=BlockingIOError):
            self.assertTrue(s.refresh_sensor('gamepad')['ok'])
            self.assertEqual(s.js_fd, 42)

    def test_can_interface_flags(self):
        s = self.source
        with patch('exo_viz.rpi_streamer.Path.exists', return_value=False):
            self.assertEqual(s._can_state(), (False, 'missing'))
        with patch('exo_viz.rpi_streamer.Path.exists', return_value=True), patch('exo_viz.rpi_streamer.Path.read_text', return_value='0x1'):
            self.assertEqual(s._can_state(), (True, 'UP'))
        with patch('exo_viz.rpi_streamer.Path.exists', return_value=True), patch('exo_viz.rpi_streamer.Path.read_text', return_value='0x0'):
            self.assertEqual(s._can_state(), (False, 'down'))

    def test_can_targets_rebind_receive_only_and_down(self):
        from unittest.mock import MagicMock
        s = self.source
        for target in ('can', 'imu', 'imu_left', 'imu_right', 'motors'):
            old, new = MagicMock(), MagicMock()
            s.can_socket = old
            s.errors.append('CAN: stale')
            with patch.object(s, '_can_state', return_value=(True, 'UP')), patch('exo_viz.rpi_streamer.socket.socket', return_value=new):
                result = s.refresh_sensor(target)
            old.close.assert_called_once()
            new.bind.assert_called_once_with(('can0',))
            new.setblocking.assert_called_once_with(False)
            new.send.assert_not_called()
            new.sendto.assert_not_called()
            new.sendall.assert_not_called()
            self.assertTrue(result['statuses']['can']['bound'])
            self.assertFalse(result['statuses']['imu_left']['valid'])
            self.assertFalse(result['statuses']['motors']['left']['valid'])
            self.assertNotIn('CAN: stale', result['errors'])
        with patch.object(s, '_can_state', return_value=(False, 'down')), patch('exo_viz.rpi_streamer.socket.socket') as factory:
            result = s.refresh_sensor('can')
            self.assertFalse(result['ok'])
            self.assertIn('down', result['detail'])
            factory.assert_not_called()

    def test_camera_reopen_off_and_failure(self):
        from unittest.mock import MagicMock
        s, cv = self.source, MagicMock()
        old, new = MagicMock(), MagicMock()
        s._capture = old
        cv.VideoCapture.return_value = new
        new.read.return_value = True, SimpleNamespace(shape=(480, 640, 3))
        cv.imencode.return_value = True, b'jpeg'
        s.errors.append('camera: stale')
        with patch.dict('sys.modules', cv2=cv):
            result = s.refresh_sensor('camera')
            self.assertTrue(result['ok'])
            old.release.assert_called_once()
            cv.VideoCapture.assert_called_once_with('/dev/video0', cv.CAP_V4L2)
            new.read.assert_called_once()
            new.read.return_value = False, None
            self.assertFalse(s.refresh_sensor('camera')['ok'])
            self.assertNotIn('jpeg_b64', s.packet.camera)
            s.set_camera_enabled(False)
            cv.VideoCapture.reset_mock()
            result = s.refresh_sensor('camera')
            self.assertTrue(result['ok'])
            self.assertFalse(result['statuses']['camera']['enabled'])
            cv.VideoCapture.assert_not_called()

    def test_all_and_validation_and_ros_freshness(self):
        s = self.source
        s.set_camera_enabled(False)
        with patch('exo_viz.rpi_streamer.os.open', side_effect=FileNotFoundError), patch.object(s, '_can_state', return_value=(False, 'missing')):
            result = s.refresh_sensor('all')
        self.assertEqual(set(result['statuses']), {'imu_left', 'imu_right', 'motors', 'can', 'gamepad', 'camera'})
        self.assertGreater(result['refreshed_at_ns'], 0)
        ros = Ros2Source.__new__(Ros2Source)
        SensorState.__init__(ros, 'ros2')
        ros.errors.append('old diagnostic')
        ros.receive('joy', SimpleNamespace(axes=[], buttons=[]))
        self.assertTrue(ros.refresh_sensor('gamepad')['ok'])
        ros.times['gamepad'] -= 2_000_000_000
        self.assertFalse(ros.refresh_sensor('gamepad')['ok'])
        self.assertFalse(ros.errors)
        for source in (s, ros, MockSource(), SensorState('raw')):
            for invalid in ('bogus', None, [], 1):
                with self.assertRaises(ValueError):
                    source.refresh_sensor(invalid)
        self.assertTrue(MockSource().refresh_sensor('all')['ok'])


class SensorRefreshHttpTests(unittest.TestCase):
    setUp = RecordingHttpTests.setUp
    tearDown = RecordingHttpTests.tearDown
    request = InMemoryHttpTests.request

    def exercise_sensors(self):
        for sensor in ('imu', 'imu_left', 'imu_right', 'motors', 'can', 'gamepad', 'camera', 'all'):
            code, _, body = self.request('POST', '/api/sensors/refresh', {'sensor': sensor})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)['sensor'], sensor)
        self.assertEqual(json.loads(self.request('POST', '/api/sensors/refresh', {})[2])['sensor'], 'all')
        for invalid in ('bogus', None, []):
            self.assertEqual(self.request('POST', '/api/sensors/refresh', {'sensor': invalid})[0], 400)
        self.assertEqual(self.request('GET', '/api/sensors/status')[0], 200)
        for method, endpoint in [('GET', 'status'), ('POST', 'refresh')]:
            for headers in ({'host': 'evil:8765'}, {'origin': 'http://evil'}, {'referer': 'http://evil/x'}, {'origin': 'null'}):
                self.assertEqual(self.request(method, '/api/sensors/'+endpoint, {} if method == 'POST' else None, **headers)[0], 403)

    def test_local_freshness(self):
        self.app.history.append(MockSource().sample(), received_ns=time.monotonic_ns()-2_000_000_000)
        self.exercise_sensors()
        result = json.loads(self.request('POST', '/api/sensors/refresh', {})[2])
        self.assertTrue(result['ok'])
        self.assertFalse(result['controllable'])
        self.assertTrue(result['channels']['imu_left']['stale'])
        self.assertFalse(result['statuses']['imu_left']['fresh'])

    def test_pi_and_remote_proxy(self):
        laptop = self.app
        pi = PiControlServer.__new__(PiControlServer)
        pi.manager, pi.allowed_hosts = laptop.recorder, laptop.allowed_hosts
        pi.camera_controller = MockSource()
        self.app = pi
        try:
            self.exercise_sensors()
        finally:
            self.app = laptop
        laptop.remote_control_url = 'http://pi:9872'
        def remote(request, timeout):
            self.assertTrue(request.full_url.startswith('http://pi:9872/api/sensors/'))
            self.app = pi
            try:
                path = request.full_url.removeprefix('http://pi:9872')
                code, _, body = self.request(request.method, path, request.data)
                self.assertEqual(code, 200)
                return io.BytesIO(body)
            finally:
                self.app = laptop
        with patch('exo_viz.server.urlopen', side_effect=remote) as forwarded:
            self.exercise_sensors()
            result = json.loads(self.request('POST', '/api/sensors/refresh', {'sensor': 'gamepad'})[2])
            self.assertTrue(result['controllable'])
            self.assertTrue(result['statuses']['gamepad']['connected'])
            self.assertIn('history', result)
            self.assertEqual(json.loads(forwarded.call_args.args[0].data), {'sensor': 'gamepad'})


class SensorRefreshUiTests(unittest.TestCase):
    def test_buttons_and_javascript_syntax(self):
        from exo_viz.static_ui import HTML
        for name in ('All', 'Imu', 'Motors', 'Gamepad', 'Camera', 'Can'):
            self.assertIn('id="btnRefresh'+name+'"', HTML)
            self.assertIn('id="refresh'+name+'Feedback"', HTML)
        self.assertIn("post('/api/sensors/refresh',{sensor})", HTML)
        self.assertIn("fetch('/api/status')", HTML)
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0]
        result = subprocess.run(['node', '--check'], input=script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class PiLauncherTests(unittest.TestCase):
    def setUp(self):
        from exo_viz.pi_launcher import PiLaunchConfig, PiLifecycleManager
        from unittest.mock import Mock
        self.Config = PiLaunchConfig
        self.procs = []
        dns = patch("exo_viz.pi_launcher.socket.getaddrinfo", return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.168.1.2", 9872))])
        dns.start()
        self.addCleanup(dns.stop)
        def spawn(*args, **kwargs):
            p = Mock(pid=100+len(self.procs), stdout=io.BytesIO(b'hello\n'))
            p.poll.return_value = None
            p.wait.return_value = 0
            self.procs.append(p)
            return p
        self.spawn = Mock(side_effect=spawn)
        self.runner = Mock(return_value=SimpleNamespace(returncode=0, stdout='ok'))
        self.url = Mock()
        self.manager = PiLifecycleManager(PiLaunchConfig(laptop_host='192.168.1.10'), self.url,
                                          popen=self.spawn, runner=self.runner)

    def tearDown(self):
        self.manager.close()

    def test_validation(self):
        for address in ('raspi.local', '192.168.1.2', '2001:db8::1'):
            self.Config(pi_host=address)
        fields = ('pi_host', 'pi_user', 'remote_repo', 'remote_python', 'remote_hud_python',
                  'remote_rokid_repo', 'recordings_dir', 'camera', 'joystick', 'can_iface', 'laptop_host')
        for field in fields:
            for bad in ('x;y', '$(id)', '`id`', 'x|id', 'x&y', 'x\ny', 'x y'):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    self.Config(**{field: bad})
        for field in ('pi_host', 'pi_user', 'ssh_key'):
            with self.assertRaises(ValueError): self.Config(**{field: '-bad'})
        for field in ('remote_repo', 'remote_python', 'remote_hud_python', 'remote_rokid_repo', 'recordings_dir'):
            with self.assertRaises(ValueError): self.Config(**{field: '~/../bad'})
        for field, bad in [('source','x'), ('motor_type','x'), ('rokid_mac','bad'), ('rokid_uuid','bad'),
                           ('udp_port',1023), ('control_port',65536), ('hud_port',True), ('rate_hz',float('nan')),
                           ('record_toggle_btn',32), ('rokid_channel',31), ('ssh_key','a\nb'), ('camera_off',1)]:
            with self.subTest(field=field), self.assertRaises(ValueError): self.Config(**{field: bad})
        self.assertTrue(self.Config(ssh_key='~/.ssh/id_ed25519').ssh_key.startswith(str(Path.home())))
        with self.assertRaises(ValueError): self.manager.start({'pi_host': 'x;id'})
        self.spawn.assert_not_called()
        self.runner.assert_not_called()

    def test_probe(self):
        self.assertTrue(self.manager.probe()['reachable'])
        self.assertEqual(self.runner.call_args.kwargs['timeout'], 5)
        self.runner.return_value.returncode = 255
        self.assertFalse(self.manager.probe()['reachable'])
        self.runner.side_effect = subprocess.TimeoutExpired('ssh', 5)
        self.assertFalse(self.manager.probe()['reachable'])

    def test_start_stop(self):
        result = self.manager.start({'camera_off': True})
        self.assertTrue(result['running'])
        argv = self.spawn.call_args.args[0]
        self.assertFalse(self.spawn.call_args.kwargs['shell'])
        self.assertEqual(argv[-3], '--')
        self.assertIn('BatchMode=yes', argv)
        self.assertIn('StrictHostKeyChecking=accept-new', argv)
        for text in ('--control-host', '--control-allowed-hosts', '--camera-off', 'exo_viz stream', '"$HOME"'):
            self.assertIn(text, argv[-1])
        self.assertNotIn('torque_driver', argv[-1])
        self.url.assert_called_with('http://lycraspi.local:9872')
        with self.assertRaises(RuntimeError): self.manager.start()
        self.manager.stop()
        self.procs[0].wait.assert_called_once_with(timeout=2)
        self.url.assert_called_with('')
        self.assertFalse(self.manager.status()['running'])

    def test_hud_and_close(self):
        self.assertTrue(self.manager.start_hud()['hud_running'])
        self.assertIn('exo_hud run', self.spawn.call_args.args[0][-1])
        self.assertFalse(self.manager.status()['running'])
        self.manager.stop_hud()
        self.procs[0].wait.assert_called_once_with(timeout=2)
        self.manager.start({'start_hud': True})
        self.assertTrue(self.manager.status()['hud_running'])
        self.manager.close()
        for proc in self.procs: proc.wait.assert_called_once_with(timeout=2)
        with self.assertRaises(RuntimeError): self.manager.start()

    def test_exit_and_log_bound(self):
        self.manager.start()
        self.manager.logs.extend(str(i) for i in range(70))
        self.assertEqual(len(self.manager.status()['log_tail']), 40)
        self.procs[0].poll.return_value = 255
        self.procs[0].returncode = 255
        result = self.manager.status()
        self.assertFalse(result['running'])
        self.assertIn('255', result['last_error'])
        self.url.assert_called_with('')

    def test_auto_ip_and_kill_timeout(self):
        from unittest.mock import MagicMock
        sock = MagicMock()
        sock.__enter__.return_value = sock
        sock.getsockname.return_value = ('192.168.1.10', 123)
        with patch('exo_viz.pi_launcher.socket.getaddrinfo', return_value=[(socket.AF_INET,socket.SOCK_DGRAM,0,'',('192.168.1.2',9))]), patch('exo_viz.pi_launcher.socket.socket', return_value=sock):
            self.manager.start({'laptop_host': ''})
        sock.connect.assert_called_once_with(('192.168.1.2',9))
        self.procs[0].wait.side_effect = [subprocess.TimeoutExpired('ssh',2), 0]
        self.runner.side_effect = subprocess.TimeoutExpired('ssh',5)
        self.manager.stop()
        self.procs[0].kill.assert_called_once()
        self.url.assert_called_with('')

    def test_partial_start_failure_cleans_stream(self):
        original = self.spawn.side_effect
        def fail_hud(*args, **kwargs):
            if self.procs:
                raise OSError('HUD spawn failed')
            return original(*args, **kwargs)
        self.spawn.side_effect = fail_hud
        with self.assertRaises(OSError):
            self.manager.start({'start_hud': True})
        self.procs[0].wait.assert_called_once_with(timeout=2)
        self.assertFalse(self.manager.status()['running'])
        self.url.assert_called_with('')

    def test_ipv6_only_hostname(self):
        from unittest.mock import MagicMock
        sock = MagicMock()
        sock.__enter__.return_value = sock
        sock.getsockname.return_value = ('2001:db8::2', 123, 0, 0)
        addresses = [(socket.AF_INET6, socket.SOCK_DGRAM, 0, '', ('2001:db8::1', 9, 0, 0))]
        with patch('exo_viz.pi_launcher.socket.getaddrinfo', return_value=addresses), patch('exo_viz.pi_launcher.socket.socket', return_value=sock):
            self.manager.start({'pi_host': 'ipv6-only.local', 'laptop_host': ''})
            self.assertIn('--control-host ::', self.spawn.call_args.args[0][-1])
            # Explicit laptop addresses must not hide AAAA-only Pi DNS either.
            command = self.manager._command(self.Config(pi_host='ipv6-only.local', laptop_host='192.168.1.10'))
            self.assertIn('--control-host ::', command)
        self.assertIn('/src/exo_hardware', command)
        hud = self.manager._command(self.Config(), hud=True)
        self.assertIn('--transport socket', hud)

    def test_remote_cleanup_precedes_force_kill_and_joins_reader(self):
        self.manager.start()
        proc = self.procs[0]
        readers = [entry[0] for entry in self.manager.readers.values()]
        events = []
        self.runner.side_effect = lambda *a, **kw: events.append(('remote', kw['timeout']))
        proc.wait.side_effect = [subprocess.TimeoutExpired('ssh', 2), 0]
        proc.kill.side_effect = lambda: events.append(('kill', None))
        self.manager.stop()
        self.assertEqual(events, [('remote', 5), ('kill', None)])
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(all(not reader.is_alive() for reader in readers))
        self.assertFalse(self.manager.readers)

    def test_stop_closes_stalled_log_pipe(self):
        from unittest.mock import Mock
        read_fd, write_fd = os.pipe()
        pipe = os.fdopen(read_fd, 'rb')
        proc = Mock(pid=123, stdout=pipe)
        proc.poll.return_value = None
        proc.wait.return_value = 0
        self.spawn.side_effect = lambda *args, **kwargs: proc
        try:
            self.manager.start()
            reader = self.manager.readers[proc][0]
            # Keep the writer open with a partial line, as a stalled SSH may do.
            os.write(write_fd, b'partial log')
            self.manager.stop()
            self.assertFalse(reader.is_alive())
            self.assertTrue(pipe.closed)
            self.assertFalse(self.manager.readers)
        finally:
            os.close(write_fd)
            pipe.close()

    def test_ipv6_url_and_sender(self):
        self.manager.start({'pi_host': '2001:db8::1'})
        self.url.assert_called_with('http://[2001:db8::1]:9872')
        self.assertIn('[2001:db8::1]:9872', self.spawn.call_args.args[0][-1])
        with patch('exo_viz.rpi_streamer.socket.socket') as factory:
            sender = TelemetrySender('2001:db8::2', also_hud_port=9871)
            factory.assert_called_once_with(socket.AF_INET6, socket.SOCK_DGRAM)
            sender.send(MockSource().sample())
            self.assertEqual(factory.return_value.sendto.call_args.args[1], ('::ffff:127.0.0.1',9871))
            sender.close()

    def test_hud_before_stream_and_changed_target_rejected(self):
        self.manager.start_hud()
        self.manager.start()
        self.assertTrue(self.manager.status()['hud_running'])
        self.manager.stop_hud()
        with self.assertRaises(ValueError):
            self.manager.start_hud({'pi_host': 'another-pi.local'})


class PiHttpTests(unittest.TestCase):
    request = InMemoryHttpTests.request

    def setUp(self):
        from exo_viz.pi_launcher import PiLifecycleManager, PiLaunchConfig
        from unittest.mock import Mock
        InMemoryHttpTests.setUp(self)
        self.app.remote_control_url = ''
        def spawn(*a, **kw):
            p = Mock(pid=123, stdout=io.BytesIO())
            p.poll.return_value = None
            return p
        self.app.pi_manager = PiLifecycleManager(PiLaunchConfig(laptop_host='192.168.1.10'),
            self.app.set_remote_control_url, popen=spawn, runner=Mock(return_value=SimpleNamespace(returncode=0, stdout='ok')))

    def tearDown(self):
        self.app.pi_manager.close()
        self.app.replay.close()

    def test_endpoints_and_authorities(self):
        paths = [('GET','status'), ('POST','probe'), ('POST','start'), ('POST','stop'), ('POST','hud/start'), ('POST','hud/stop')]
        for method, path in paths:
            endpoint='/api/pi/'+path
            for headers in ({'host':'evil:8765'}, {'origin':'http://evil'}, {'referer':'http://evil/x'}, {'origin':'null'}):
                self.assertEqual(self.request(method, endpoint, {} if method=='POST' else None, **headers)[0],403)
            code, _, body = self.request(method,endpoint,{} if method=='POST' else None)
            self.assertEqual(code,200,body)
            if path=='start': self.assertEqual(self.app.remote_control_url,'http://lycraspi.local:9872')
            if path=='stop': self.assertEqual(self.app.remote_control_url,'')
        self.assertEqual(self.request('POST','/api/pi/start',{'pi_host':'x;id'})[0],400)
        self.assertEqual(self.request('POST','/api/pi/start',{})[0],200)
        self.assertEqual(self.request('POST','/api/pi/start',{})[0],409)


class StreamShutdownTests(unittest.TestCase):
    def test_real_sigterm_finalizes_recording_and_closes_resources(self):
        script = textwrap.dedent("""
            import signal, sys
            from pathlib import Path
            from unittest.mock import patch
            from exo_viz import rpi_streamer as stream
            from exo_viz.cli import parser
            from exo_viz.recorder_ctl import RecordingManager
            root = Path(sys.argv[1])
            class Recorder(RecordingManager):
                def __init__(self, path):
                    super().__init__(path)
                    self.start('sigterm')
            class Source(stream.MockSource):
                def close(self):
                    (root/'source.closed').touch()
            class Sender:
                address = ('mock', 0)
                def __init__(self, *args): pass
                def send(self, packet): (root/'ready').touch()
                def close(self): (root/'sender.closed').touch()
            class Control:
                def __init__(self, *args, **kwargs): pass
                def start(self): return self
                def close(self):
                    (root/'control.closed').touch()
                    if sys.argv[2] == 'fail': raise RuntimeError('cleanup failure')
            def previous(signum, frame): pass
            signal.signal(signal.SIGTERM, previous)
            args = parser().parse_args(['stream', '--source', 'mock', '--target-host', '127.0.0.1',
                '--control-port', '9872', '--recordings-dir', str(root)])
            with patch.object(stream, 'MockSource', Source), patch.object(stream, 'TelemetrySender', Sender), \
                 patch('exo_viz.recorder_ctl.RecordingManager', Recorder), patch('exo_viz.recorder_ctl.PiControlServer', Control):
                stream.run_stream(args)
            assert signal.getsignal(signal.SIGTERM) is previous
        """)
        for mode in ('normal', 'fail'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                proc = subprocess.Popen([sys.executable, '-c', script, temp, mode],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    wait_for(lambda: (root/'ready').exists() or proc.poll() is not None)
                    self.assertTrue((root/'ready').exists(), 'child exited before streaming')
                    proc.send_signal(signal.SIGTERM)
                    stdout, stderr = proc.communicate(timeout=5)
                    self.assertEqual(proc.returncode, 0, stdout+stderr)
                    meta = json.loads((root/'sigterm/metadata.json').read_text())
                    self.assertEqual(meta['status'], 'complete')
                    self.assertGreater(meta['frames'], 0)
                    self.assertEqual(len((root/'sigterm/telemetry.jsonl').read_text().splitlines()), meta['frames'])
                    for name in ('source', 'sender', 'control'):
                        self.assertTrue((root/(name+'.closed')).exists())
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.communicate(timeout=5)


class PiSettingsUiTests(unittest.TestCase):
    def test_hud_inputs_payload_and_javascript_syntax(self):
        from exo_viz.static_ui import HTML
        from exo_viz.pi_launcher import PiLaunchConfig
        cfg = PiLaunchConfig()
        for identifier, field in (('piHudPython', 'remote_hud_python'), ('piRokidRepo', 'remote_rokid_repo')):
            self.assertIn(f'id="{identifier}" value="{getattr(cfg, field)}"', HTML)
            self.assertIn(f"{identifier}:'{field}'", HTML)
        self.assertIn("piAction('start')", HTML)
        self.assertIn("'hud/stop':'hud/start'", HTML)
        self.assertIn("['stop','hud/stop'].includes(action)?{}:piOverrides()", HTML)
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0]
        result = subprocess.run(['node', '--check'], input=script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload_script = script[script.index('const piFields='):script.index('function piDisplay')]
        result = subprocess.run(['node', '-e', "const $=id=>({value:id,checked:false});"+payload_script+
            "const c=piOverrides();if(c.remote_hud_python!=='piHudPython'||c.remote_rokid_repo!=='piRokidRepo')process.exit(1)"],
            text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class ConsoleStartupTests(unittest.TestCase):
    def test_script_check(self):
        script=Path(__file__).resolve().parents[2]/'scripts/start_exo_console.sh'
        self.assertNotIn(b'\r',script.read_bytes())
        self.assertTrue(os.access(script, os.X_OK))
        self.assertEqual(subprocess.run(['bash','-n',str(script)],capture_output=True).returncode,0)
        result=subprocess.run([str(script),'--check'],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('no server/network',result.stdout)
        self.assertEqual(subprocess.run([str(script),'--bad'],capture_output=True).returncode,2)
        # Block all sockets and subprocess creation inside Python check mode.
        with tempfile.TemporaryDirectory() as temp:
            Path(temp,'sitecustomize.py').write_text('import ssl, socket, subprocess\ndef denied(*a, **k): raise AssertionError("side effect")\nsocket.socket=denied\nsubprocess.Popen=denied\n')
            env=dict(os.environ,EXO_PY=__import__('sys').executable,PYTHONPATH=temp)
            result=subprocess.run([str(script),'--check','--demo','--open'],env=env,capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__':
    unittest.main()
