"""Per-message ROS logs retain updates between 100 Hz synchronization ticks."""
from __future__ import annotations

from contextlib import ExitStack
import csv
import json
from pathlib import Path
from queue import Full, Queue
import threading

IMU_FIELDS = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')
STREAMS = {
    'left': ('imu_left.csv', IMU_FIELDS),
    'right': ('imu_right.csv', IMU_FIELDS),
    'joints': ('motors.csv', ('names', 'position_rad', 'velocity_rad_s', 'effort_nm')),
    'joy': ('gamepad.csv', ('axes', 'buttons')),
}


def ros_stamp_ns(msg):
    stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
    return stamp.sec * 10**9 + stamp.nanosec if stamp is not None else None


class SensorCsv:
    """Offload CSV formatting and buffered I/O from the ROS executor."""

    def __init__(self, root: Path):
        self.root = root
        self.counts = {name: 0 for name, _ in STREAMS.values()}
        self.queue: Queue = Queue(maxsize=2048)
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._write, name='sensor-csv')
        self.thread.start()

    def submit(self, key, receipt, msg, value):
        if key not in STREAMS or self.error is not None:
            return
        try:
            self.queue.put_nowait((key, receipt, msg, value))
        except Full:
            self.error = RuntimeError('raw sensor CSV queue overflow')

    def check(self):
        if self.error is not None:
            raise RuntimeError(f'sensor recording failed: {self.error}') from self.error

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except Full:
                continue
        self.thread.join()
        self.check()

    def _write(self):
        try:
            with ExitStack() as stack:
                writers = {}
                for key, (name, fields) in STREAMS.items():
                    handle = stack.enter_context((self.root / name).open('x', newline=''))
                    writers[key] = csv.writer(handle)
                    writers[key].writerow(('t_receipt_ns', 'ros_stamp_ns', *fields))
                while (item := self.queue.get()) is not None:
                    key, receipt, msg, values = item
                    if key in ('joy', 'joints'):
                        fields = (('axes', 'buttons') if key == 'joy' else
                                  ('name', 'position', 'velocity', 'effort'))
                        values = [json.dumps(list(getattr(msg, k, ())), allow_nan=False)
                                  for k in fields]
                    writers[key].writerow((receipt, ros_stamp_ns(msg), *values))
                    self.counts[STREAMS[key][0]] += 1
        except Exception as exc:
            self.error = exc
