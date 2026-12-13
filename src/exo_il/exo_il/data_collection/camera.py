"""One compressed MP4 per trial. The host receipt clock drives all alignment."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from queue import Full, Queue
import threading
from typing import Any, Iterator

import numpy as np

from .sensor_csv import ros_stamp_ns

VIDEO = 'camera.mp4'
INDEX = 'camera_timestamps.csv'
COLUMNS = ('frame_id', 't_receipt_ns', 'ros_stamp_ns')
TIME_BASE = Fraction(1, 1_000_000)
FORMATS = {'rgb8': ('rgb24', 3), 'bgr8': ('bgr24', 3),
           'rgba8': ('rgba', 4), 'bgra8': ('bgra', 4), 'mono8': ('gray', 1)}


def _av():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError('Camera recording/playback requires PyAV (pip install av)') from exc
    return av


def _frame(av, msg):
    fmt = FORMATS.get(msg.encoding.lower())
    if fmt is None:
        raise ValueError(f'unsupported ROS image encoding: {msg.encoding}')
    layout, channels = fmt
    w, h = msg.width, msg.height
    if w <= 0 or h <= 0 or w % 2 or h % 2 or msg.step < w * channels:
        raise ValueError('camera requires even dimensions and valid row stride')
    rows = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)
    pixels = rows[:, :w * channels]
    if channels != 1:
        pixels = pixels.reshape(h, w, channels)
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format=layout)


class CameraRecorder:
    """Single ROS producer, bounded encoder queue. Never wait in a callback."""

    def __init__(self, root: Path):
        self.root = root
        self.av = _av()
        self.av.codec.Codec('libx264', 'w')
        self.queue: Queue = Queue(maxsize=8)
        self.count = self.dropped = 0
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._encode, name='uvc-encoder')
        self.thread.start()

    def submit(self, receipt_ns: int, msg: Any) -> int | None:
        # rclpy supplies a new message per callback. Keep it alive until encoded.
        frame_id = self.count
        try:
            self.queue.put_nowait((frame_id, receipt_ns, msg))
        except Full:
            self.dropped += 1
            return None
        self.count += 1
        return frame_id

    def check(self):
        if self.error is not None:
            raise RuntimeError(f'camera encoding failed: {self.error}') from self.error

    def _encode(self):
        try:
            item = self.queue.get()
            if item is None:
                return
            _, origin, first = item
            with self.av.open(str(self.root / VIDEO), 'w') as output, (
                self.root / INDEX
            ).open('x', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(COLUMNS)
                stream = output.add_stream('libx264', rate=30)
                stream.width, stream.height = first.width, first.height
                stream.pix_fmt = 'yuv420p'
                stream.codec_context.time_base = TIME_BASE
                stream.codec_context.thread_count = 2
                stream.options = dict(preset='ultrafast', tune='zerolatency',
                                      crf='23', maxrate='6000k', bufsize='6000k')
                last_pts = -1
                while item is not None:
                    frame_id, receipt, msg = item
                    if (msg.width, msg.height) != (first.width, first.height):
                        raise ValueError('camera resolution changed during trial')
                    frame = _frame(self.av, msg)
                    frame.time_base = TIME_BASE
                    frame.pts = last_pts = max(last_pts + 1, (receipt - origin) // 1000)
                    for packet in stream.encode(frame):
                        output.mux(packet)
                    writer.writerow((frame_id, receipt, ros_stamp_ns(msg)))
                    item = self.queue.get()
                for packet in stream.encode():
                    output.mux(packet)
        except Exception as exc:
            self.error = exc

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except Full:
                continue
        self.thread.join()
        self.check()


@dataclass(frozen=True)
class CameraVideo:
    path: Path
    receipts: tuple[int, ...]

    def frames(self) -> Iterator[np.ndarray]:
        """Sequential decode only. Keep full-resolution pixels out of snapshots."""
        with _av().open(str(self.path)) as video:
            for frame in video.decode(video=0):
                yield frame.to_ndarray(format='rgb24').transpose(2, 0, 1)

    @classmethod
    def verify(cls, root: Path, metadata: dict) -> CameraVideo | None:
        from .collector import sha256_file

        path, index = root / VIDEO, root / INDEX
        if path.is_symlink() or index.is_symlink():
            raise ValueError('unsafe camera artifact')
        if not metadata.get('camera_frame_count', 0):
            if path.exists() or index.exists():
                raise ValueError('unindexed camera artifact')
            return None
        for artifact in (path, index):
            if sha256_file(artifact) != metadata.get(artifact.name + '_sha256'):
                raise ValueError(f'{artifact.name} SHA-256 mismatch')
        times = []
        with index.open(newline='') as handle:
            rows = csv.reader(handle)
            if next(rows, []) != list(COLUMNS):
                raise ValueError('invalid camera index header')
            for number, receipt, _ in rows:
                stamp = int(receipt)
                if (int(number) != len(times) or stamp < 0
                        or (times and stamp <= times[-1])):
                    raise ValueError('invalid camera frame order')
                times.append(stamp)
        if len(times) != metadata['camera_frame_count']:
            raise ValueError('camera frame count mismatch')
        with _av().open(str(path)) as video:
            if len(video.streams.video) != 1 or video.streams.video[0].frames != len(times):
                raise ValueError('camera MP4 and timestamp index disagree')
        return cls(path, tuple(times))
