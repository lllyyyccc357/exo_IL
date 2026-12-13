"""End-to-end tests with ROS-shaped messages and the real MP4 codec."""
import _support

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import threading
import unittest
from unittest.mock import patch

from exo_il.data_collection import (
    Ros2JazzySource, TrialCollectionMeta, TrialDataCollector, load_recorded_trial,
)
from exo_il.training.dataset import Stage1FastDataset


class CameraSource(Ros2JazzySource):
    realtime = False

    def __init__(self):
        self._lock = threading.Lock()
        self._values, self._times = {}, {}
        self.stale_s = 0.25
        self._previous_withdraw = False
        self.clock = 0

    def start(self):
        pass

    def close(self):
        pass

    def sample(self, t):
        with patch('exo_il.data_collection.sources.time',
                   NS(monotonic_ns=lambda: self.clock)):
            if t in (0, 40_000_000):
                self.clock = t
                bgr = bytes([0, 0, 255] if not t else [255, 0, 0])
                self._receive('image', NS(
                    width=32, height=24, step=100, encoding='bgr8',
                    data=(bgr * 32 + bytes(4)) * 24,
                    header=NS(stamp=NS(sec=1234, nanosec=t))))
            point = NS(x=1., y=2., z=3.)
            for instant in ([t-5_000_000, t] if t else [t]):
                self.clock = instant
                for side in ('left', 'right'):
                    self._receive(side, NS(linear_acceleration=point, angular_velocity=point))
            return super().sample(t)


@unittest.skipUnless(importlib.util.find_spec('av'), 'requires camera extra')
class VideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.collector = TrialDataCollector(
            Path(temp.name), TrialCollectionMeta('s1', 'a', 'test', 'level_walk'),
            CameraSource())

    def test_synchronized_video_and_raw_sensor_rates(self):
        root = self.collector.record(.08)
        log = (root / 'samples.jsonl').read_text()
        self.assertNotIn('data_base64', log)
        ids = [json.loads(line)['controller_inputs']['uvc_frame_id']
               for line in log.splitlines()]
        self.assertEqual(ids, [0]*4 + [1]*4)
        with (root / 'camera_timestamps.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row['ros_stamp_ns']) for row in rows],
                         [1234000000000, 1234040000000])
        with (root / 'imu_left.csv').open() as handle:
            raw = list(csv.DictReader(handle))
        self.assertEqual(len(raw), 15)
        self.assertEqual(raw[1]['t_receipt_ns'], '5000000')
        trial = load_recorded_trial(root)
        self.assertEqual(trial.statistics['camera_frame_count'], 2)
        dataset = Stage1FastDataset([trial], window_len=1, stride=1)
        for i in range(8):
            image = dataset[i]['controller_inputs']['vision_image']
            self.assertEqual(int(image.mean((1, 2)).argmax()), 0 if i < 4 else 2)

        for name in ('camera.mp4', 'camera_timestamps.csv', 'imu_left.csv'):
            p = root / name
            original = p.read_bytes()
            p.write_bytes(original[:-1])
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                load_recorded_trial(root)
            p.write_bytes(original)

    def test_late_encoder_error_fails_recording(self):
        with patch('exo_il.data_collection.camera._frame', side_effect=ValueError('bad row')):
            with self.assertRaisesRegex(RuntimeError, 'bad row'):
                self.collector.record(.04)
        meta = json.loads((self.collector.trial_dir / 'metadata.json').read_text())
        self.assertEqual(meta['user_metadata']['status'], 'failed')
        self.assertFalse(self.collector.source.camera.thread.is_alive())
        self.assertFalse(self.collector.source.sensor_csv.thread.is_alive())

    def test_low_space_finalizes_incomplete_trial(self):
        with patch('exo_il.data_collection.collector.shutil.disk_usage', return_value=NS(free=1)):
            with self.assertRaisesRegex(OSError, 'GiB'):
                self.collector.record(.01)
        self.assertEqual(len(load_recorded_trial(self.collector.trial_dir).snapshots), 0)
