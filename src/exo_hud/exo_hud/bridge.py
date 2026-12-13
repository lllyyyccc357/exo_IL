"""Input adapters; all sources produce the same read-only display snapshot."""
import asyncio
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import time
from .state import ExoHudState

LOG = logging.getLogger(__name__)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield ExoHudState.from_telemetry_packet(json.loads(line))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{path}:{line_no}: {exc}') from exc


async def file_states(path, interval_s=1.0):
    for state in read_jsonl(path):
        yield replace(state, source='file')
        await asyncio.sleep(interval_s)


def mock_sequence():
    base = ExoHudState(source='mock', imu_ok=True, can_ok=True,
                       gamepad_connected=True, camera_fps=29.7, battery_pct=85)
    phases = [
        dict(mode='IDLE', prompt_title='待机 / Standby', prompt_text='平地行走 / Level walking'),
        dict(mode='IDLE', stair_score=.91, intent_label='STAIR_ASCENT', prompt_title='楼梯 / Stairs', prompt_text='发现楼梯，请减速 / Stairs ahead; slow down'),
        dict(mode='PREPARE', gate_state='PREPARE', lead_leg='LEFT', stair_score=.96, intent_label='STAIR_ASCENT', prompt_title='准备 / Prepare', prompt_text='左腿先行，等待手柄确认 / Left lead; confirm on gamepad', imu_left_pitch_deg=24.0, imu_right_pitch_deg=6.0),
        dict(mode='CONFIRM', gate_state='PREPARE', lead_leg='LEFT', stair_score=.97, gamepad_request=True, prompt_title='确认 / Confirm', prompt_text='请求已收到 / Request received', speak_tts=True),
        dict(mode='ASSIST', gate_state='ACTIVE', lead_leg='LEFT', stair_score=.98, motors_enabled=True, motor_left_torque_nm=3.2, motor_right_torque_nm=1.1, motor_left_pos_rad=.45, motor_right_pos_rad=.12, imu_left_pitch_deg=28.0, imu_right_pitch_deg=8.0, prompt_title='助力 / Assist', prompt_text='保持稳定 / Keep steady'),
        dict(mode='WITHDRAW', gate_state='WITHDRAW', gamepad_revoke=True, alert_level='WARN', prompt_title='撤销 / Revoke', prompt_text='手柄撤销，退出助力 / Handheld revoke; withdrawing', speak_tts=True),
        dict(mode='RECOVER', gate_state='RECOVER', prompt_title='恢复 / Recover', prompt_text='助力已退出 / Assistance withdrawn'),
        dict(mode='ESTOP', gate_state='FAULT', gamepad_estop=True, alert_level='CRITICAL', prompt_title='急停 / E-stop', prompt_text='急停状态，请检查设备 / Emergency stop; inspect equipment', speak_tts=True),
    ]
    return [replace(base, timestamp_ns=time.time_ns() + i * 10**9, **phase) for i, phase in enumerate(phases)]


async def mock_states(interval_s=1.5, repeat=True):
    while True:
        for state in mock_sequence():
            yield state
            await asyncio.sleep(interval_s)
        if not repeat:
            return


class UdpHudSource(asyncio.DatagramProtocol):
    """Bounded latest-state queue; invalid packets are counted and skipped."""
    MAX_PACKET_BYTES = 16 * 1024
    MAX_JSON_DEPTH = 32

    def __init__(self):
        self.queue = asyncio.Queue(maxsize=1)
        self.invalid_packets = 0
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        try:
            if len(data) > self.MAX_PACKET_BYTES:
                raise ValueError('HUD UDP packet exceeds 16 KiB')
            packet = json.loads(data.decode('utf-8'))
            # Bound even ignored metadata, without recursively walking attacker data.
            pending = [(packet, 0)]
            while pending:
                value, depth = pending.pop()
                if isinstance(value, (dict, list)):
                    if depth >= self.MAX_JSON_DEPTH:
                        raise ValueError('HUD UDP JSON is too deeply nested')
                    children = value.values() if isinstance(value, dict) else value
                    pending.extend((child, depth + 1) for child in children)
            state = ExoHudState.from_telemetry_packet(packet)
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, AttributeError) as exc:
            self.invalid_packets += 1
            LOG.warning('Invalid HUD UDP packet from %s: %s', addr, exc)
            return
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(state)

    @classmethod
    async def listen(cls, host='0.0.0.0', port=9870):
        _, protocol = await asyncio.get_running_loop().create_datagram_endpoint(cls, local_addr=(host, port))
        return protocol

    async def states(self):
        while True:
            yield await self.queue.get()

    def close(self):
        if self.transport:
            self.transport.close()


async def udp_states(host='0.0.0.0', port=9870):
    source = await UdpHudSource.listen(host, port)
    try:
        async for state in source.states():
            yield state
    finally:
        source.close()


def motor_status_fields(packet):
    """Partial HUD fields from driver or passive feedback-monitor JSON."""
    if not isinstance(packet, dict):
        raise ValueError('motor status must be an object')
    body = packet.get('motors', packet)
    if not isinstance(body, dict):
        raise ValueError('motors must be an object')
    result = {}
    for key in ('motors_enabled', 'can_ok', 'motor_left_torque_nm', 'motor_right_torque_nm', 'motor_left_pos_rad', 'motor_right_pos_rad'):
        alias = {'motors_enabled': 'enabled'}.get(key, key.removeprefix('motor_'))
        if key in body or alias in body:
            result[key] = body[key] if key in body else body[alias]
    if 'armed' in packet:
        result['motors_enabled'] = (packet['armed'] is True and packet.get('enabled_requested') is True and packet.get('dry_run') is False and packet.get('state') == 'armed')
        result['can_ok'] = packet.get('feedback_fresh') is True and packet.get('dry_run') is False
    if all(isinstance(body.get(side), dict) for side in ('left', 'right')):
        result['can_ok'] = all(body[side].get('fresh', body[side].get('valid', False)) is True and not body[side].get('fault', 0) for side in ('left', 'right'))
        for side in ('left', 'right'):
            for metric in ('torque_nm', 'pos_rad'):
                if metric in body[side]:
                    result['motor_' + side + '_' + metric] = body[side][metric]
    # Reuse strict finite/type validation before a ROS callback changes the model.
    ExoHudState.from_dict(result)
    return result


async def ros2_states(joy_buttons=(0, 1, 2)):
    """Optional ROS install only. Joy indices: request/revoke/estop (display only).

    Motor status is std_msgs/String containing JSON HUD/nested motors fields;
    joint_states maps first two joints to left/right unless named left/right.
    Sensor validity expires after two seconds without a message.
    """
    try:
        import rclpy
        from sensor_msgs.msg import Imu, JointState, Joy
        from std_msgs.msg import String, Float32
        from rclpy.qos import qos_profile_sensor_data
    except ImportError as exc:
        raise RuntimeError('ROS 2 source requires sourced ROS environment and sensor_msgs/std_msgs') from exc
    owns_context = not rclpy.ok()
    if owns_context:
        rclpy.init()
    node = rclpy.create_node('exo_hud_display')
    values = ExoHudState(source='ros2').to_dict()
    seen = {}
    def imu(msg, side):
        q = msg.orientation
        # sensor_msgs uses covariance[0] == -1 for unavailable orientation.
        if msg.orientation_covariance[0] == -1:
            seen.pop(side, None)
            return
        components = (q.w, q.x, q.y, q.z)
        if not all(math.isfinite(v) for v in components):
            seen.pop(side, None)
            return
        norm2 = sum(v * v for v in components)
        if norm2 < 1e-12:
            seen.pop(side, None)
            return
        sinp = 2 * (q.w * q.y - q.z * q.x) / norm2
        values[f'imu_{side}_pitch_deg'] = math.degrees(math.asin(max(-1, min(1, sinp))))
        seen[side] = time.monotonic()
    def joints(msg):
        for fallback, side in enumerate(('left', 'right')):
            idx = next((i for i, name in enumerate(msg.name) if side in name.lower()), fallback)
            if idx < len(msg.position):
                values[f'motor_{side}_pos_rad'] = msg.position[idx]
            if idx < len(msg.effort):
                values[f'motor_{side}_torque_nm'] = msg.effort[idx]
    def motors(msg):
        try:
            values.update(motor_status_fields(json.loads(msg.data)))
            seen['motors'] = time.monotonic()
        except (ValueError, TypeError, AttributeError) as exc:
            LOG.warning('Invalid motor status JSON: %s', exc)
    def joy(msg):
        seen['joy'] = time.monotonic()
        for key, idx in zip(('request', 'revoke', 'estop'), joy_buttons):
            values[f'gamepad_{key}'] = bool(msg.buttons[idx]) if 0 <= idx < len(msg.buttons) else False
    def stair(msg):
        if math.isfinite(msg.data) and 0 <= msg.data <= 1:
            values['stair_score'] = float(msg.data)
            seen['vision'] = time.monotonic()
    node.create_subscription(Imu, '/exo/imu/left/data', lambda msg: imu(msg, 'left'), qos_profile_sensor_data)
    node.create_subscription(Imu, '/exo/imu/right/data', lambda msg: imu(msg, 'right'), qos_profile_sensor_data)
    node.create_subscription(JointState, '/exo/joint_states', joints, qos_profile_sensor_data)
    node.create_subscription(String, '/exo/motors/status', motors, 10)
    node.create_subscription(Joy, '/joy', joy, qos_profile_sensor_data)
    node.create_subscription(Float32, '/vision/stair_score', stair, qos_profile_sensor_data)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0)
            now = time.monotonic()
            fresh = lambda key: now - seen.get(key, float('-inf')) < 2
            if not fresh('vision'):
                values['stair_score'] = 0.0
            values['imu_ok'] = fresh('left') and fresh('right')
            values['gamepad_connected'] = fresh('joy')
            if not fresh('motors'):
                values['can_ok'] = False
                values['motors_enabled'] = False
            values['timestamp_ns'] = time.time_ns()
            # Derive display indication only; these are never control commands.
            mode = 'ESTOP' if values['gamepad_estop'] and fresh('joy') else 'WITHDRAW' if values['gamepad_revoke'] and fresh('joy') else 'ASSIST' if values['motors_enabled'] else 'PREPARE' if values['stair_score'] >= .7 else 'IDLE'
            values.update(mode=mode, gate_state={'ASSIST': 'ACTIVE', 'ESTOP': 'FAULT'}.get(mode, mode), alert_level='CRITICAL' if mode == 'ESTOP' else 'WARN' if mode == 'WITHDRAW' else 'INFO', prompt_title='ROS 状态 / ROS status', prompt_text='推导显示 / Derived display: ' + mode)
            yield ExoHudState.from_dict(values)
            await asyncio.sleep(.05)
    finally:
        node.destroy_node()
        if owns_context:
            rclpy.shutdown()
