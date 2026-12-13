"""Nonblocking sensor sources; ROS and Bluetooth imports are optional."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
import asyncio
import base64
from dataclasses import asdict
import hashlib
import threading
import time
from typing import Any

import numpy as np

from .camera import CameraRecorder
from .sensor_csv import SensorCsv
from .schema import RawSyncSample, RokidFrameRecord

# Valid lossless 1×1 WebP, used only by the explicitly synthetic source.
MOCK_WEBP = base64.b64decode(
    'UklGRhoAAABXRUJQVlA4TA0AAAAvAAAAEAcQERGIiP4HAA=='
)
Frame = tuple[RokidFrameRecord, bytes]


def device_status_json(value: Any) -> Any:
    """Preserve optional SDK Caps values as JSON, including binary fields."""
    if isinstance(value, bytes):
        return {'bytes_base64': base64.b64encode(value).decode('ascii')}
    if isinstance(value, Mapping):
        return {str(key): device_status_json(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [device_status_json(item) for item in value]
    return value


def make_frame(frame_id: str, payload: bytes, request: int, arrival: int,
               width: int, height: int,
               battery: float | None = None) -> Frame:
    """Bind frame content and use host request time as sample estimate."""
    if not (payload[:4] == b'RIFF' and payload[8:12] == b'WEBP'):
        raise ValueError('photo is not a WebP container')
    record = RokidFrameRecord(
        frame_id, request, request, arrival, width, height, len(payload),
        f'rokid_frames/{frame_id}.webp', hashlib.sha256(payload).hexdigest(),
        device_battery_pct=battery,
    )
    return record, payload


class SensorSource(ABC):
    """Lifecycle and bounded-time sampling interface."""

    realtime = True

    def start(self) -> None:
        """Start background acquisition if needed."""

    @abstractmethod
    def sample(self, t_sample_ns: int) -> RawSyncSample:
        """Return the latest available causal observation without waiting."""

    def drain_frames(self) -> list[Frame]:
        """Transfer ownership of newly completed frame artifacts."""
        return []

    def close(self) -> None:
        """Release resources; safe to call repeatedly."""


class MockSensorSource(SensorSource):
    """Deterministic bilateral SI signals, 10 Hz vision and offline FSR."""

    realtime = False

    def __init__(self, with_rokid: bool = False) -> None:
        self.with_rokid = with_rokid
        self._origin: int | None = None
        self._frames: list[Frame] = []
        self._frame: RokidFrameRecord | None = None
        self._vision_tick = -1
        self._withdraw = False
        self.closed = False

    def sample(self, t_sample_ns: int) -> RawSyncSample:
        """Sample one deterministic instant; no sleeping or hardware access."""
        if self._origin is None:
            self._origin = t_sample_ns
        elapsed = t_sample_ns - self._origin
        t = elapsed * 1e-9
        phase = np.mod([t, t + 0.5], 1.0)
        imu = np.zeros((2, 6))
        imu[:, 2] = 9.81
        imu[:, 0] = np.sin(2 * np.pi * phase)
        imu[:, 4] = np.cos(2 * np.pi * phase)
        tick = elapsed // 100_000_000
        if self.with_rokid and tick != self._vision_tick:
            frame = make_frame(f'{tick:08d}', MOCK_WEBP, t_sample_ns,
                               t_sample_ns, 1, 1, 90.0)
            self._frames.append(frame)
            self._frame = frame[0]
        self._vision_tick = tick
        withdraw = 1.5 <= t < 2.0
        ctrl: dict[str, Any] = {
            'imu': imu, 'imu_valid': True,
            'encoder_rad': np.sin(2 * np.pi * phase) * 0.3,
            'torque_nm': np.cos(2 * np.pi * phase),
            'handheld_enable': not withdraw, 'withdraw': withdraw,
            'withdraw_edge': withdraw and not self._withdraw,
            'handheld_valid': True, 'emergency': False,
            'vision_stair_score': 0.8, 'vision_valid': True,
            'vision_sample_ns': self._origin + tick * 100_000_000,
        }
        self._withdraw = withdraw
        if self._frame is not None:
            age = (t_sample_ns - self._frame.t_sample_ns) * 1e-9
            ctrl['rokid'] = dict(asdict(self._frame),
                                 frame_age_s=age, dropped_frames=0)
        fsr = np.repeat(np.where(phase < 0.6, 80.0, 0.0), 2)
        return RawSyncSample(t_sample_ns, t_sample_ns, ctrl, {
            'fsr_newton': fsr, 'reference_video_frame': int(tick),
            'teacher_torque_nm': [0.0, 0.0],
        })

    def drain_frames(self) -> list[Frame]:
        """Drain pending mock frames."""
        frames, self._frames = self._frames, []
        return frames

    def close(self) -> None:
        """Mark source closed."""
        self.closed = True


class RokidGlassesCollectorSource(SensorSource):
    """Async Bluetooth worker with bounded queue and request timeouts.

    Injected clients implement async take_photo and optionally get_glass_info,
    connect_via_ble and disconnect. The client must honor task cancellation.
    Sample time is a conservative host estimate, never a device clock claim.
    """

    def __init__(self, client: Any = None, *, ble_mac: str | None = None,
                 frequency_hz: float = 2.0, timeout_s: float = 2.0,
                 width: int = 640, height: int = 480, quality: int = 80,
                 poll_device_info: bool = True, max_pending: int = 32) -> None:
        if not np.isfinite([frequency_hz, timeout_s]).all() or min(
            frequency_hz, timeout_s
        ) <= 0:
            raise ValueError('frequency and timeout must be positive finite')
        if min(width, height, max_pending) <= 0 or not 1 <= quality <= 100:
            raise ValueError('invalid photo or queue configuration')
        if client is None:
            try:
                from rokid_rpi_bt import RokidGlassesClient
            except ImportError as exc:
                raise RuntimeError(
                    'Rokid requires optional rokid_rpi_bt',
                ) from exc
            if not ble_mac:
                raise ValueError('ble_mac required for hardware client')
            client = RokidGlassesClient()
        self.client = client
        self.ble_mac = ble_mac
        self.frequency_hz = frequency_hz
        self.timeout_s = timeout_s
        self.width, self.height, self.quality = width, height, quality
        self.poll_device_info = poll_device_info
        self.max_pending = max_pending
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frames: list[Frame] = []
        self._latest: RokidFrameRecord | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[Any] | None = None
        self.dropped_frames = 0
        self.last_error = ''
        self.device_status: Any = {}
        self._battery: float | None = None

    def start(self) -> None:
        """Start a dedicated asyncio loop; never block the sampling thread."""
        with self._lock:
            if self._thread is not None or self._stop.is_set():
                return
            thread = threading.Thread(target=self._run, daemon=True)
            thread.start()
            self._thread = thread

    def _run(self) -> None:
        """Own and close the background event loop."""
        asyncio.run(self._worker())

    async def _worker(self) -> None:
        """Capture serially, retaining the last good frame during outages."""
        with self._lock:
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.current_task()
        sequence = 0
        connected = self.ble_mac is None
        try:
            while not self._stop.is_set():
                request = time.monotonic_ns()
                try:
                    if not connected:
                        await asyncio.wait_for(
                            self.client.connect_via_ble(self.ble_mac),
                            self.timeout_s,
                        )
                        connected = True
                    payload = await asyncio.wait_for(
                        self.client.take_photo(self.width, self.height,
                                               self.quality), self.timeout_s,
                    )
                    arrival = time.monotonic_ns()
                    frame = make_frame(f'{sequence:08d}', payload, request,
                                       arrival, self.width, self.height,
                                       self._battery)
                    sequence += 1
                    with self._lock:
                        if len(self._frames) >= self.max_pending:
                            self.dropped_frames += 1
                        else:
                            self._frames.append(frame)
                            self._latest = frame[0]
                        self.last_error = ''
                    if self.poll_device_info and hasattr(
                        self.client, 'get_glass_info'
                    ):
                        info = await asyncio.wait_for(
                            self.client.get_glass_info(), self.timeout_s,
                        )
                        if hasattr(info, 'to_python'):
                            info = info.to_python()
                        with self._lock:
                            self.device_status = device_status_json(info)
                        if isinstance(info, dict) and 'battery_pct' in info:
                            battery = float(info['battery_pct'])
                            if (not np.isfinite(battery)
                                    or not 0 <= battery <= 100):
                                raise ValueError('invalid device battery')
                            self._battery = battery
                except (Exception,) as exc:
                    with self._lock:
                        self.dropped_frames += 1
                        self.last_error = f'{type(exc).__name__}: {exc}'
                    connected = self.ble_mac is None
                remaining = 1 / self.frequency_hz - (
                    time.monotonic_ns() - request
                ) * 1e-9
                await asyncio.sleep(max(0.001, remaining))
        except asyncio.CancelledError:
            pass
        finally:
            if hasattr(self.client, 'disconnect'):
                try:
                    await asyncio.wait_for(self.client.disconnect(),
                                           self.timeout_s)
                except Exception:
                    pass

    def sample(self, t_sample_ns: int) -> RawSyncSample:
        """Snapshot frame reference and age without network work."""
        now = max(t_sample_ns, time.monotonic_ns())
        with self._lock:
            latest = self._latest
            values: dict[str, Any] = {
                'valid': False, 'dropped_frames': self.dropped_frames,
                'last_error': self.last_error,
                'device_status': self.device_status,
            }
            if latest is not None and latest.t_arrival_ns <= now:
                values.update(asdict(latest))
                age = (now - latest.t_sample_ns) * 1e-9
                values['frame_age_s'] = age
                values['valid'] = age <= max(2 / self.frequency_hz,
                                             self.timeout_s)
        return RawSyncSample(t_sample_ns, now, {'rokid': values})

    def drain_frames(self) -> list[Frame]:
        """Atomically transfer completed artifacts to the recorder."""
        with self._lock:
            frames, self._frames = self._frames, []
        return frames

    def close(self) -> None:
        """Cancel requests, disconnect and join the worker."""
        with self._lock:
            self._stop.set()
            loop, task, thread = self._loop, self._task, self._thread
        if loop is not None and task is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass
        if thread is not None:
            thread.join(self.timeout_s + 1)
            if thread.is_alive():
                raise RuntimeError('Rokid client failed to honor cancellation')


class Ros2JazzySource(SensorSource):
    """ROS subscriptions in a background executor, using host receipt clocks.

    Configurable topics default to /exo/imu/left/data, /exo/imu/right/data, /joy,
    /exo/joint_states, /camera/image_raw and /vision/stair_score.
    The collector binds a video sink before spinning the executor.
    """

    camera: CameraRecorder | None = None
    sensor_csv: SensorCsv | None = None

    def __init__(self, topics: dict[str, str] | None = None,
                 stale_s: float = 0.25) -> None:
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Imu, Joy, JointState, Image
            from std_msgs.msg import Float32
        except ImportError as exc:
            raise RuntimeError(
                'ROS source requires ROS 2 Jazzy rclpy/messages',
            ) from exc
        if not np.isfinite(stale_s) or stale_s <= 0:
            raise ValueError('stale_s must be positive finite')
        self.stale_s = stale_s
        self._previous_withdraw = False
        self._closed = False
        self._lock = threading.Lock()
        self._values: dict[str, Any] = {}
        self._times: dict[str, int] = {}
        self._context = Context()
        rclpy.init(context=self._context)
        self._node = rclpy.create_node(
            'exo_il_collection', context=self._context,
        )
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._thread: threading.Thread | None = None
        names = dict(left='/exo/imu/left/data', right='/exo/imu/right/data', joy='/joy',
                     joints='/exo/joint_states', image='/camera/image_raw',
                     score='/vision/stair_score')
        names.update(topics or {})
        for key, msg_type in [('left', Imu), ('right', Imu), ('joy', Joy),
                              ('joints', JointState), ('image', Image),
                              ('score', Float32)]:
            self._node.create_subscription(
                msg_type, names[key],
                lambda msg, key=key: self._receive(key, msg),
                qos_profile_sensor_data,
            )

    def _receive(self, key: str, msg: Any) -> None:
        """Store immutable primitives with monotonic receipt time."""
        now = time.monotonic_ns()
        if key in ('left', 'right'):
            a, g = msg.linear_acceleration, msg.angular_velocity
            value: Any = [a.x, a.y, a.z, g.x, g.y, g.z]
        elif key == 'joy':
            value = list(msg.buttons)
        elif key == 'joints':
            value = {'encoder_rad': list(msg.position[:2]),
                     'torque_nm': list(msg.effort[:2])}
        elif key == 'image':
            if self.camera is None:
                return
            value = self.camera.submit(now, msg)
            if value is None:
                return
        else:
            value = float(msg.data)
        if self.sensor_csv is not None:
            self.sensor_csv.submit(key, now, msg, value)
        with self._lock:
            self._values[key], self._times[key] = value, now

    def start(self) -> None:
        """Spin ROS outside the synchronous recorder."""
        self._thread = threading.Thread(
            target=self._executor.spin, daemon=True,
        )
        self._thread.start()

    def sample(self, t_sample_ns: int) -> RawSyncSample:
        """Return held latest values and explicit freshness masks."""
        if self.camera is not None:
            self.camera.check()
        if self.sensor_csv is not None:
            self.sensor_csv.check()
        with self._lock:
            values, times = dict(self._values), dict(self._times)
            now = max(time.monotonic_ns(), t_sample_ns)
        fresh = {key: 0 <= (now - stamp) * 1e-9 <= self.stale_s
                 for key, stamp in times.items()}
        buttons = values.get('joy', [])
        withdraw = bool(len(buttons) > 1 and buttons[1])
        ctrl = {
            'source_kind': 'recorded',
            'imu': [values.get('left', [0.0] * 6),
                    values.get('right', [0.0] * 6)],
            'imu_valid': all(fresh.get(k, False) for k in ('left', 'right')),
            'imu_leg_valid': [fresh.get(k, False) for k in ('left', 'right')],
            'handheld_enable': bool(buttons and buttons[0]),
            'withdraw': withdraw,
            'withdraw_edge': withdraw and not self._previous_withdraw,
            'emergency': bool(len(buttons) > 2 and buttons[2]),
            'handheld_valid': fresh.get('joy', False),
            'vision_stair_score': values.get('score', 0.0),
            'vision_valid': fresh.get('image', False),
            'vision_sample_ns': min(now, times.get('image', t_sample_ns)),
            'stream_receipt_ns': times,
            'motor_valid': fresh.get('joints', False),
        }
        self._previous_withdraw = withdraw
        if 'joints' in values:
            for key, value in values['joints'].items():
                if len(value) == 2:
                    ctrl[key] = value
                else:
                    ctrl['motor_valid'] = False
        if 'image' in values:
            ctrl['uvc_frame_id'] = values['image']
        return RawSyncSample(t_sample_ns, max(now, t_sample_ns), ctrl)

    def close(self) -> None:
        """Stop executor before destroying its node and private context."""
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown()
        if self._thread is not None:
            self._thread.join()
        self._node.destroy_node()
        self._context.try_shutdown()
