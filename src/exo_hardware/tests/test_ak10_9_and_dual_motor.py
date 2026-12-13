"""AK golden wire vectors and integration safety tests without hardware."""
from _support import ROOT, FakeBus, Message, node_runtime, fresh_message
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from exo_hardware.motor import ak10_9_protocol as ak
from exo_hardware.motor import rs01_protocol as rs
from exo_hardware.motor import torque_driver as driver
from exo_hardware.motor import feedback_monitor as monitor
from exo_hardware.motor.base import create_motor_adapter, MotorFeedback
from exo_hardware.can.socketcan import SocketCanAdapter, CAN_FRAME_FORMAT, CAN_EFF_FLAG
from exo_hardware.can.slcan import SlcanAdapter, SlcanCanAdapter
from exo_hardware.can.diagnostics import classify_can_frame

PROFILES = ('rs01', 'ak10_9_servo', 'ak10_9_mit')


def reply(profile, mid, fault=0):
    if profile == 'rs01':
        return rs.CanFrame(rs.pack_ext_id(2, mid | (fault << 8), 253), bytes.fromhex('9c408ca088b8012c'))
    if profile == 'ak10_9_servo':
        return rs.CanFrame(0x2900 | mid, struct.pack('>hhhbB', 900, 189, 100, 30, fault))
    return rs.CanFrame(mid, bytes([mid, 0x9c, 0x40, 0x8c, 0xa8, 0x8b, 70, fault]), False)


class ServoProtocolTests(unittest.TestCase):
    def test_current_vectors_clamps_and_stop(self):
        for current, expected in ((1.234, 1234), (-1.234, -1234), (100, 60000), (-100, -60000)):
            f = ak.frame_servo_current(2, current)
            self.assertEqual(f.can_id, 0x102)
            self.assertTrue(f.extended)
            self.assertEqual(f.data, struct.pack('>i', expected))
        self.assertEqual(ak.frame_servo_current(1, 10, 2).data, struct.pack('>i', 2000))
        f = ak.frame_servo_stop(1)
        self.assertEqual((f.can_id, f.data), (0x101, bytes(4)))
        self.assertNotEqual(f.can_id >> 8, ak.CAN_PACKET_SET_CURRENT_BRAKE)

    def test_torque_conversion_and_clamp(self):
        self.assertEqual(ak.frame_servo_torque(1, 1.68).data, struct.pack('>i', 1000))
        self.assertEqual(ak.frame_servo_torque(1, -2, 2).data, struct.pack('>i', -1000))
        for torque in (-100, 100):
            expected = round(math.copysign(18, torque) / 1.68 * 1000)
            self.assertEqual(ak.frame_servo_torque(1, torque).data, struct.pack('>i', expected))

    def test_origin_command(self):
        for permanent in (False, True):
            f = ak.frame_servo_set_origin(2, permanent)
            self.assertEqual((f.can_id, f.data, f.extended), (0x502, bytes([permanent]), True))

    def test_status_units_signs_and_all_errors(self):
        for sign in (-1, 1):
            for error, name in ak.ERROR_CODES.items():
                fb = ak.parse_servo_status_frame(0x2902, struct.pack('>hhhbB', sign*900, sign*189, sign*1070, -12, error))
                self.assertIsInstance(fb, MotorFeedback)
                self.assertAlmostEqual(fb.position, sign*math.pi/2)
                self.assertAlmostEqual(fb.velocity, sign*math.pi/3)
                self.assertAlmostEqual(fb.raw_current_a, sign*10.7)
                self.assertAlmostEqual(fb.torque, sign*17.976)
                self.assertEqual((fb.temperature_c, fb.faults, fb.fault_name), (-12, error, name))
        fb = ak.parse_servo_status_frame(0x2901, struct.pack('>hhhbB', 0, 60, 100, 0, 0), kt_output=2, pole_pairs=10, gear_ratio=2)
        self.assertEqual(fb.torque, 2)
        self.assertAlmostEqual(fb.velocity, math.pi)

    def test_status_rejects_wrong_format_and_length(self):
        for identifier, data, extended in ((0x2901, bytes(8), False), (0x2801, bytes(8), True),
                                           (0x2900, bytes(8), True), (0x2901, bytes(7), True)):
            self.assertIsNone(ak.parse_servo_status_frame(identifier, data, extended=extended))

    def test_invalid_commands_and_factors(self):
        for value in (math.nan, math.inf, -math.inf):
            for fn in (ak.frame_servo_current, ak.frame_servo_torque):
                with self.assertRaises(ValueError): fn(1, value)
        for mid in (0, -1, 256):
            with self.assertRaises(ValueError): ak.frame_servo_stop(mid)
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError): ak.frame_servo_torque(1, 1, value)
            with self.assertRaises(ValueError): ak.frame_servo_current(1, 1, value)


class MitProtocolTests(unittest.TestCase):
    def test_limits_validate_every_range(self):
        for key in ('p', 'v', 'kp', 'kd', 't'):
            for low, high in ((1, 1), (2, 1), (math.nan, 1), (0, math.inf)):
                with self.assertRaises(ValueError): ak.MitLimits(**{key+'_min': low, key+'_max': high})

    def test_quantization_reference_math(self):
        for bits in (12, 16):
            maximum = (1 << bits) - 1
            self.assertEqual(ak.float_to_uint(0, -10, 10, bits), maximum//2)
            for raw in (0, 1, maximum//2, maximum-1, maximum):
                self.assertAlmostEqual(ak.uint_to_float(raw, -10, 10, bits), raw*20/maximum-10)
            self.assertEqual(ak.float_to_uint(-100, -10, 10, bits), 0)
            self.assertEqual(ak.float_to_uint(100, -10, 10, bits), maximum)
        for value in (math.nan, math.inf):
            with self.assertRaises(ValueError): ak.float_to_uint(value, -1, 1, 12)
        with self.assertRaises(ValueError): ak.uint_to_float(4096, -1, 1, 12)

    def test_pack_cmd_golden_and_roundtrip(self):
        f = ak.frame_mit_control(1, 0, 0, 0, 0, 0)
        self.assertEqual(f.data.hex(), '7fff7ff0000007ff')
        limits = ak.MitLimits()
        for values in ((-12.5,-50,0,0,-65), (12.5,50,500,5,65), (1.2,-4.5,120,2.3,8.7)):
            f = ak.frame_mit_control(2, *values, limits)
            b = f.data
            raw = (b[0]*256+b[1], b[2]*16+(b[3]>>4), ((b[3]&15)<<8)|b[4], b[5]*16+(b[6]>>4), ((b[6]&15)<<8)|b[7])
            for command, code, key, bits in zip(values, raw, ('p','v','kp','kd','t'), (16,12,12,12,12)):
                low, high = getattr(limits,key+'_min'), getattr(limits,key+'_max')
                self.assertEqual(code, int((command-low)*((1<<bits)-1)/(high-low)))
                self.assertLessEqual(abs(ak.uint_to_float(code,low,high,bits)-command), (high-low)/((1<<bits)-1)+1e-10)

    def test_identifier_modes_and_special_commands(self):
        for mode, identifier, ext in (('standard',2,False),):
            for fn, code in ((ak.frame_mit_enter,0xfc), (ak.frame_mit_exit,0xfd), (ak.frame_mit_zero,0xfe)):
                f = fn(2, mode)
                self.assertEqual((f.can_id,f.extended,f.data), (identifier,ext,b'\xff'*7+bytes([code])))
            f = ak.frame_mit_control(2,0,0,0,0,0,id_mode=mode)
            self.assertEqual((f.can_id,f.extended), (identifier,ext))
        with self.assertRaises(ValueError): ak.frame_mit_enter(1,'wrong')

    def test_unpack_reply_six_and_eight_byte(self):
        for mode, identifier, ext in (('standard',2,False),):
            for size in (6,8):
                for error in range(8):
                    data = bytes.fromhex('02ffff000fff') + (bytes([20,error]) if size==8 else b'')
                    fb = ak.parse_mit_feedback_frame(identifier,data,extended=ext,expected_id_mode=mode)
                    self.assertEqual((fb.motor_id,fb.position,fb.velocity,fb.torque),(2,12.5,-50,65))
                    self.assertEqual(fb.temperature_c,-20 if size==8 else 0)
                    self.assertEqual(fb.fault_name,ak.ERROR_CODES[error if size==8 else 0])
        fb = ak.parse_mit_feedback_frame(0,bytes.fromhex('010000fff000'))
        self.assertEqual((fb.position,fb.velocity,fb.torque),(-12.5,50,-65))

    def test_feedback_invalid_lengths_addresses_formats(self):
        payload=bytes.fromhex('017fff7ff7ff')
        for size in (0,1,5,7):
            self.assertIsNone(ak.parse_mit_feedback_frame(1,payload[:size] if size<6 else payload+b'\x00'))
        for identifier, data, ext, mode in ((1,b'\x00'+payload[1:],False,'standard'),
                (2,payload,False,'standard'), (0x901,payload,True,'standard'),
                (0x801,payload,False,'standard'), (1,payload,True,'standard')):
            self.assertIsNone(ak.parse_mit_feedback_frame(identifier,data,extended=ext,expected_id_mode=mode))


class MixedTransportTests(unittest.TestCase):
    def test_frame_bounds_and_default_format(self):
        self.assertTrue(rs.CanFrame(1,b'').extended)
        for identifier, ext in ((-1,True),(0x20000000,True),(-1,False),(0x800,False)):
            with self.assertRaises(ValueError): rs.CanFrame(identifier,b'',ext)
        with self.assertRaises(ValueError): rs.CanFrame(1,bytes(9))

    def test_socket_transmit_both_formats(self):
        bus=SocketCanAdapter(); bus._sock=Mock()
        for ext, identifier in ((False,0x123),(True,0x123456)):
            bus.send(rs.CanFrame(identifier,b'AB',ext))
            self.assertEqual(bus._sock.send.call_args.args[0],struct.pack(CAN_FRAME_FORMAT,identifier|(CAN_EFF_FLAG if ext else 0),2,b'AB'+bytes(6)))

    def test_socket_receive_defaults_and_opt_in(self):
        for configured, argument, expected in ((False,False,[True]),(True,False,[False,True]),(False,True,[False,True])):
            bus=SocketCanAdapter(accept_standard=configured);bus._sock=Mock()
            bus._sock.recv.side_effect=[struct.pack(CAN_FRAME_FORMAT,i,n,bytes(8)) for i,n in
                                       ((1,6),(0x80002901,8),(0x40000001,6),(0xa0002901,8),(1,9))]+[BlockingIOError()]
            frames=bus.read_available(accept_standard=argument)
            self.assertEqual([f.extended for f in frames],expected)

    def test_slcan_send_and_receive_both_formats(self):
        bus=SlcanAdapter('/unused');bus._ser=Mock();bus._ser.write.side_effect=len
        bus.send(rs.CanFrame(0x123,b'\xab',False))
        bus._ser.write.assert_called_with(b't1231AB\r')
        bus.send(rs.CanFrame(0x2901,b'\xab',True))
        bus._ser.write.assert_called_with(b'T000029011AB\r')
        frames=SlcanAdapter.parse_lines(b't1231AB\rT000029011AB\r')
        self.assertEqual([(f.can_id,f.data,f.extended) for f in frames],[(0x123,b'\xab',False),(0x2901,b'\xab',True)])
        buffered=SlcanCanAdapter('/unused');buffered.transport=Mock()
        buffered.transport.read_available.side_effect=[b't1231',b'AB\rT000029011AB\r']
        self.assertEqual(buffered.read_available(),[])
        self.assertEqual([f.extended for f in buffered.read_available()],[False,True])

    def test_diagnostics_servo_and_optional_mit(self):
        f=reply('ak10_9_servo',1)
        self.assertEqual(classify_can_frame(f.can_id,f.data,True)['protocol'],'ak10_9_servo')
        f=reply('ak10_9_mit',1)
        self.assertEqual(classify_can_frame(f.can_id,f.data,False)['protocol'],'unknown')
        self.assertEqual(classify_can_frame(f.can_id,f.data,False,include_mit=True)['protocol'],'ak10_9_mit')


    def test_diagnostics_extended_mit_and_ambiguous_standard_id(self):
        data = reply('ak10_9_mit', 2).data
        with self.assertRaisesRegex(ValueError, 'Unified V3 extended 0x08 MIT is disabled'):
            classify_can_frame(0x802, data, True, include_mit=True,
                               mit_id_mode='extended')
        self.assertEqual(classify_can_frame(0x802, data, True)['protocol'], 'unknown')
        self.assertEqual(classify_can_frame(0x802, data, True,
                                           include_mit=True)['protocol'], 'unknown')
        # MIT can overlap IMU identifiers; diagnostics must retain all candidates.
        data = reply('ak10_9_mit', 0x22).data
        result = classify_can_frame(0x22, data, False, include_mit=True)
        self.assertEqual(result['protocol'], 'ambiguous')
        self.assertEqual({c['protocol'] for c in result['candidates']},
                         {'ak10_9_mit', 'mti670', 'legacy_imu'})



class ProfileIntegrationTests(unittest.TestCase):
    def test_factory_validation_and_frozen_feedback(self):
        for profile in PROFILES:
            adapter=create_motor_adapter(profile,{})
            self.assertEqual(adapter.motor_type,profile)
            self.assertEqual(adapter.needs_standard_can,profile=='ak10_9_mit')
            self.assertIsNone(adapter.parse_feedback(reply(profile,3),(1,2)))
        with self.assertRaises(ValueError):create_motor_adapter('unknown',{})
        for params in ({'ak_kt_output':0},{'ak_gear_ratio':math.nan},{'ak_pole_pairs':-1},
                       {'ak_mit_id_mode':'bad'},{'ak_t_min':1},{'ak_mit_temp_offset_c':math.inf}):
            with self.assertRaises(ValueError):create_motor_adapter('ak10_9_mit',params)
        with self.assertRaisesRegex(ValueError, 'Unified V3 extended 0x08 MIT is disabled'):
            create_motor_adapter('ak10_9_mit', {'ak_mit_id_mode': 'extended'})
        fb=ak.parse_servo_status_frame(0x2901,bytes(8))
        with self.assertRaises(AttributeError):fb.position=1

    def test_startup_manual_enable_neutral_and_signs(self):
        for profile in PROFILES:
            with self.subTest(profile=profile),node_runtime(driver),patch.object(driver,'SocketCanAdapter',FakeBus),patch.object(driver.time,'sleep'):
                node=driver.TorqueDriver({'motor_type':profile,'dry_run':False})
                expected=[f for mid in (1,2) for f in node.adapter.startup_frames(mid)]
                self.assertEqual(node.bus.sent,expected)
                node.bus.incoming=[reply(profile,i) for i in (1,2)]
                node.guard.update([0,0],time.monotonic());node._tick()
                self.assertFalse(node.hw_enabled)
                node._enable_service(Message(data=True),Message())
                node.guard.update([1,1],time.monotonic());node._tick()
                self.assertFalse(node.guard.armed)
                node.guard.update([0,0],time.monotonic());node._tick()
                self.assertTrue(node.hw_enabled)
                node._on_command(fresh_message(name=['left_motor','right_motor'],effort=[99,99]));node._tick()
                self.assertEqual(node.guard.output,(10,10))
                self.assertEqual(node.bus.sent[-2:], [node.adapter.torque_frame(1,-10),node.adapter.torque_frame(2,10)])
                self.assertEqual(node.raw_pubs[1].messages[-1].data,-10)
                self.assertEqual(node.raw_pubs[2].messages[-1].data,10)
                node._publish_status()
                self.assertEqual(json.loads(node.status_pub.messages[-1].data)['motor_type'],profile)
                node.destroy_node()

    def test_ceiling_validated_before_open_for_all_profiles(self):
        for profile in PROFILES:
            with node_runtime(driver),patch.object(driver,'SocketCanAdapter') as bus:
                with self.assertRaises(ValueError):driver.TorqueDriver({'motor_type':profile,'torque_limit_nm':10.01})
                bus.assert_not_called()

    def test_fault_latching_and_emergency_stop_both_motors(self):
        for profile in PROFILES:
            with self.subTest(profile=profile),node_runtime(driver),patch.object(driver,'SocketCanAdapter',FakeBus):
                node=driver.TorqueDriver({'motor_type':profile,'auto_enable':True})
                node.guard.update([0,0],time.monotonic());node._tick()
                node.bus.sent.clear();node.bus.incoming=[reply(profile,1,2)]
                node._tick()
                self.assertEqual(node.guard.fault,'motor_fault')
                self.assertFalse(node.hw_enabled)
                self.assertEqual(node.bus.sent,[f for mid in (1,2) for f in node.adapter.stop_frames(mid)])
                if profile=='ak10_9_mit':
                    self.assertEqual([f.data.hex() for f in node.bus.sent],['7fff7ff0000007ff','fffffffffffffffd']*2)
                node.guard.update([0,0],time.monotonic());node._tick()
                self.assertFalse(node.guard.armed)
                node.destroy_node()

    def test_watchdogs_and_atomic_commands_all_profiles(self):
        for profile in PROFILES:
            for failure in ('command','feedback','atomic'):
                with self.subTest(profile=profile,failure=failure),node_runtime(driver),patch.object(driver,'SocketCanAdapter',FakeBus):
                    node=driver.TorqueDriver({'motor_type':profile,'auto_enable':True})
                    node.bus.incoming=[reply(profile,i) for i in (1,2)]
                    node.guard.update([0,0],time.monotonic());node._tick()
                    self.assertTrue(node.hw_enabled)
                    node.p['dry_run']=False
                    node.bus.sent.clear()
                    node.guard.update([1,1],time.monotonic())
                    if failure=='command':node.guard.received-=1
                    elif failure=='feedback':node.feedback_times[2]-=1
                    else:node.guard.update([1],time.monotonic())
                    node._tick()
                    self.assertFalse(node.hw_enabled)
                    self.assertEqual(node.guard.fault, {
                        'command': 'command_timeout',
                        'feedback': 'feedback_timeout',
                        'atomic': 'invalid_command',
                    }[failure])
                    self.assertEqual(node.bus.sent, [
                        f for mid in (1,2) for f in node.adapter.stop_frames(mid)
                    ])
                    self.assertEqual(node.guard.output,(0,0))
                    node.destroy_node()

    def test_failed_first_motor_still_stops_second(self):
        for profile in PROFILES[1:]:
            with node_runtime(driver),patch.object(driver,'SocketCanAdapter',FakeBus):
                node=driver.TorqueDriver({'motor_type':profile})
                node.bus.fail_motor=1
                node._stop_both()
                self.assertEqual(node.bus.sent,node.adapter.stop_frames(2))
                node.destroy_node()

    def test_passive_monitor_for_all_profiles(self):
        for profile in PROFILES:
            bus=FakeBus()
            with node_runtime(monitor),patch.object(monitor,'Vector3Stamped',lambda:Message(vector=SimpleNamespace(x=0,y=0,z=0))):
                node=monitor.RS01FeedbackMonitor({'motor_type':profile},receiver=bus)
                bus.incoming=[reply(profile,i) for i in (1,2)]
                node._tick()
                self.assertEqual(set(node.feedback),(set((1,2))))
                self.assertLess(node.joints_pub.messages[-1].position[0],0)
                self.assertGreater(node.joints_pub.messages[-1].position[1],0)
                status=json.loads(node.status_pub.messages[-1].data)
                self.assertEqual(status['motor_type'],profile)
                self.assertTrue(status['read_only'])
                node.destroy_node()
            self.assertTrue(bus.closed)
            self.assertEqual(bus.sent,[])

    def test_readonly_socket_accepts_standard_and_never_writes(self):
        sock=Mock()
        f=reply('ak10_9_mit',1)
        sock.recv.side_effect=[struct.pack(CAN_FRAME_FORMAT,f.can_id,len(f.data),f.data),BlockingIOError()]
        with patch('exo_hardware.can.socketcan.socket.socket',return_value=sock):
            bus=monitor.ReadOnlyCanReceiver(accept_standard=True)
            bus.open();frames=bus.read_available();bus.close()
        self.assertEqual(len(frames),1)
        self.assertFalse(frames[0].extended)
        sock.send.assert_not_called();sock.sendall.assert_not_called()

    def test_readonly_serial_both_protocols_never_writes(self):
        serial=Mock();ser=serial.Serial.return_value
        ser.in_waiting=4096
        ser.read.return_value=b't0018019C408CA88B4600\rT000029018038400BD00641E00\r'
        with patch.dict(sys.modules,{'serial':serial}):
            bus=monitor.ReadOnlyCanReceiver('slcan',accept_standard=True)
            bus.open();frames=bus.read_available();bus.close()
        self.assertEqual([f.extended for f in frames],[False,True])
        ser.write.assert_not_called()

    def test_launcher_profiles_custom_config_and_invalid(self):
        script=ROOT/'scripts/start_rpi4b_headless.sh'
        with tempfile.TemporaryDirectory() as directory:
            poison=Path(directory)/'poison.sh';poison.write_text('touch "$HOME/changed"\nexit 99\n')
            env={key: value for key, value in os.environ.items()
                 if key not in ('MOTOR_PROFILE', 'MOTOR_CONFIG', 'MOTOR_MODE',
                                'DRY_RUN', 'CAN_BACKEND', 'WITH_IMU',
                                'WITH_MTI670', 'WITH_RECORDER')}
            env.update(HOME=directory,ROS_SETUP=str(poison),PYTHON_BIN=sys.executable)
            for profile in PROFILES:
                for mode in ('control','monitor'):
                    result=subprocess.run([str(script),'--check'],env=dict(env,MOTOR_PROFILE=profile,MOTOR_MODE=mode,DRY_RUN='false'),capture_output=True,text=True)
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertIn('MOTOR_PROFILE='+profile,result.stdout)
                    self.assertIn('MOTOR_CONFIG='+str(ROOT/'config'/('motor_'+profile+'.yaml')),result.stdout)
                    self.assertIn('MOTOR_MODE='+mode,result.stdout)
            result=subprocess.run([str(script),'--check'],env=dict(env,MOTOR_PROFILE='bad'),capture_output=True)
            self.assertEqual(result.returncode,2)
            result=subprocess.run([str(script),'--check'],env=dict(env,MOTOR_CONFIG='/missing/profile.yaml'),capture_output=True)
            self.assertEqual(result.returncode,2)
            custom=str(ROOT/'config/motor_ak10_9_mit.yaml')
            result=subprocess.run([str(script),'--check'],env=dict(env,MOTOR_PROFILE='rs01',MOTOR_CONFIG=custom),capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn(custom,result.stdout)
            result=subprocess.run([str(script),'--check'],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('MOTOR_PROFILE=rs01;',result.stdout)
            self.assertEqual(list(Path(directory).iterdir()),[poison])


class AuditSafetyTests(unittest.TestCase):
    """Regression coverage for rejected codecs, stop retries and MIT arming."""

    def test_extended_mit_rejected_before_transport(self) -> None:
        """Every MIT entry point rejects the unverified extended codec."""
        for fn in (ak.frame_mit_enter, ak.frame_mit_exit, ak.frame_mit_zero):
            with self.assertRaises(ValueError) as raised:
                fn(1, id_mode='extended')
            self.assertEqual(str(raised.exception), ak.MIT_EXTENDED_DISABLED)
        with self.assertRaises(ValueError) as raised:
            ak.frame_mit_control(1, 0, 0, 0, 0, 0, id_mode='extended')
        self.assertEqual(str(raised.exception), ak.MIT_EXTENDED_DISABLED)
        with self.assertRaises(ValueError) as raised:
            ak.parse_mit_feedback_frame(0x801, b'', expected_id_mode='extended')
        self.assertEqual(str(raised.exception), ak.MIT_EXTENDED_DISABLED)
        with node_runtime(driver), patch.object(driver, 'SocketCanAdapter') as bus:
            with self.assertRaises(ValueError) as raised:
                driver.TorqueDriver({'motor_type': 'ak10_9_mit', 'ak_mit_id_mode': 'extended'})
            self.assertEqual(str(raised.exception), ak.MIT_EXTENDED_DISABLED)
            bus.assert_not_called()
        for include in (False, True):
            with self.assertRaises(ValueError) as raised:
                classify_can_frame(0x801, b'', True, include, 'extended')
            self.assertEqual(str(raised.exception), ak.MIT_EXTENDED_DISABLED)
        for profile in PROFILES:
            adapter = create_motor_adapter(profile, {})
            self.assertEqual(adapter.needs_probe_to_arm, profile == 'ak10_9_mit')
        self.assertTrue(create_motor_adapter('ak10_9_servo', {}).torque_frame(1, 0).extended)
        self.assertFalse(create_motor_adapter('ak10_9_mit', {}).probe_frame(1).extended)

    def test_launcher_preserves_lower_torque_limit(self) -> None:
        """The launcher preserves YAML limits and the driver enforces its ceiling."""
        self.assertNotIn('torque_limit_nm:=', (ROOT/'scripts/start_rpi4b_headless.sh').read_text())
        with node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
            with self.assertRaisesRegex(ValueError, 'hardware ceiling'):
                driver.TorqueDriver({'torque_limit_nm': 10.01})
            node = driver.TorqueDriver({'torque_limit_nm': 0.5, 'auto_enable': True})
            node.guard.update([0, 0], time.monotonic())
            node._tick()
            node.guard.update([2, -2], time.monotonic())
            node._tick()
            self.assertEqual(node.guard.output, (0.5, -0.5))
            node.destroy_node()

    def test_failed_stop_retried_with_fault_latched(self) -> None:
        """A transient motor-one failure never blocks motor two or loses the retry."""
        for profile in PROFILES:
            with self.subTest(profile=profile), node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
                node = driver.TorqueDriver({'motor_type': profile})
                node.guard.trip('feedback_timeout')
                node.bus.fail_motor = 1
                node._stop_both()
                self.assertEqual(node.bus.sent, node.adapter.stop_frames(2))
                self.assertEqual(node._pending_stop, {1})
                self.assertEqual(node.guard.fault, 'feedback_timeout')
                node.bus.fail_motor = None
                node.bus.sent.clear()
                node._tick()
                self.assertEqual(node.bus.sent, node.adapter.stop_frames(1))
                self.assertEqual(node._pending_stop, set())
                self.assertFalse(node.guard.armed)
                self.assertEqual(node.guard.fault, 'feedback_timeout')
                node.destroy_node()

    def test_mit_handshake_arms_after_both_replies(self) -> None:
        """Manual enable sends enter once and neutral probes until both replies arrive."""
        with node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
            node = driver.TorqueDriver({'motor_type': 'ak10_9_mit', 'dry_run': False})
            node._clock = Mock(return_value=100.0)
            node.last_tick = 100.0
            node._enable_service(Message(data=True), Message())
            node.bus.sent.clear()
            node.guard.update([0, 0], 100.0)
            node._tick()
            enters = [ak.frame_mit_enter(i) for i in node.ids]
            probes = [ak.frame_mit_control(i, 0, 0, 0, 0, 0) for i in node.ids]
            self.assertEqual(node.bus.sent, enters + probes)
            self.assertFalse(node.guard.armed)
            self.assertTrue(node.hw_enabled)
            node.bus.incoming = [reply('ak10_9_mit', 1)]
            node.bus.sent.clear()
            node._tick()
            self.assertEqual(node.bus.sent, probes)
            self.assertFalse(node.guard.armed)
            node.bus.incoming = [reply('ak10_9_mit', 2)]
            node.bus.sent.clear()
            node._tick()
            self.assertTrue(node.guard.armed)
            self.assertEqual(node.guard.fault, '')
            self.assertEqual(node.bus.sent, probes)
            self.assertIsNone(node._mit_handshake_started)
            node.destroy_node()

    def test_mit_handshake_times_out_and_stops_both(self) -> None:
        """No reply within the deadline latches a fault and exits both motors."""
        with node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
            node = driver.TorqueDriver({'motor_type': 'ak10_9_mit', 'dry_run': False})
            node._clock = Mock(return_value=100.0)
            node.last_tick = 100.0
            node._enable_service(Message(data=True), Message())
            node.guard.update([0, 0], 100.0)
            node._tick()
            node.bus.sent.clear()
            node._clock.return_value = 100.51
            node.guard.update([0, 0], 100.51)
            node._tick()
            self.assertEqual(node.guard.fault, 'mit_handshake_timeout')
            self.assertFalse(node.guard.armed)
            self.assertFalse(node.hw_enabled)
            self.assertEqual(node.bus.sent, [f for i in node.ids for f in node.adapter.stop_frames(i)])
            node.bus.sent.clear()
            node._tick()
            self.assertEqual(node.bus.sent, [])
            node.destroy_node()

    def test_mit_probe_interlocks(self) -> None:
        """Automatic enable, stale input and non-neutral input cannot start probing."""
        for case in ('auto', 'stale', 'nonneutral', 'fault', 'disabled', 'dry_run'):
            with self.subTest(case=case), node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
                node = driver.TorqueDriver({'motor_type': 'ak10_9_mit', 'dry_run': False, 'auto_enable': True})
                node._clock = Mock(return_value=100.0)
                node.last_tick = 100.0
                if case != 'auto':
                    node._enable_service(Message(data=case != 'disabled'), Message())
                node.guard.update([1, 1] if case == 'nonneutral' else [0, 0], 99.0 if case == 'stale' else 100.0)
                if case == 'fault':
                    node.guard.trip('motor_fault')
                if case == 'dry_run':
                    node.p['dry_run'] = True
                    node.guard.request(False)
                node.bus.sent.clear()
                node._tick()
                self.assertEqual(node.bus.sent, [])
                self.assertFalse(node.hw_enabled)
                node.destroy_node()

    def test_mit_active_handshake_aborts_on_unsafe_input(self) -> None:
        """An active handshake stops when neutral input, freshness or permission ends."""
        for case in ('stale', 'nonneutral', 'disabled', 'fault'):
            with self.subTest(case=case), node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
                node = driver.TorqueDriver({'motor_type': 'ak10_9_mit', 'dry_run': False})
                node._clock = Mock(return_value=100.0)
                node.last_tick = 100.0
                node._enable_service(Message(data=True), Message())
                node.guard.update([0, 0], 100.0)
                node._tick()
                node.bus.sent.clear()
                if case == 'stale':
                    node._clock.return_value = 100.3
                elif case == 'nonneutral':
                    node.guard.update([1, 1], 100.0)
                elif case == 'disabled':
                    node._enable_service(Message(data=False), Message())
                else:
                    node.bus.incoming = [reply('ak10_9_mit', 1, fault=1)]
                node._tick()
                self.assertFalse(node.hw_enabled)
                self.assertFalse(node.guard.armed)
                self.assertIsNone(node._mit_handshake_started)
                self.assertEqual(node.bus.sent, [f for i in node.ids for f in node.adapter.stop_frames(i)])
                node.destroy_node()


    def test_partial_stop_failure_retains_motor_until_all_frames_succeed(self) -> None:
        """Either failed MIT stop frame keeps that motor pending, for both error types."""
        for error in (OSError, RuntimeError):
            for index in (0, 1):
                with self.subTest(error=error, index=index), node_runtime(driver), patch.object(driver, 'SocketCanAdapter', FakeBus):
                    node = driver.TorqueDriver({'motor_type': 'ak10_9_mit'})
                    stop_frames = [f for mid in node.ids for f in node.adapter.stop_frames(mid)]
                    effects = [None] * len(stop_frames)
                    effects[index] = error('transient stop failure')
                    with patch.object(node.bus, 'send', side_effect=effects) as send:
                        node._stop_both()
                        self.assertEqual([call.args[0] for call in send.call_args_list], stop_frames)
                    self.assertEqual(node._pending_stop, {1})
                    self.assertEqual(node.guard.fault, 'can_error')
                    node._stop_if_needed()
                    self.assertEqual(node.bus.sent, node.adapter.stop_frames(1))
                    self.assertEqual(node._pending_stop, set())
                    self.assertEqual(node.guard.fault, 'can_error')
                    node.destroy_node()
