import _support

"""Offline integration tests for collection and all training stages."""
import asyncio
import base64
import threading
from types import SimpleNamespace
from dataclasses import FrozenInstanceError, replace
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch, MagicMock

import numpy as np
from torch.utils.data import DataLoader

from exo_il.data_collection import (
    FsrGaitLabeler, MockSensorSource, RawSyncSample,
    RokidGlassesCollectorSource, TrialCollectionMeta, TrialDataCollector,
    export_training_manifest, load_recorded_trial, attach_offline_fsr,
)
from exo_il.data_collection.cli import main
from exo_il.data_collection.sources import MOCK_WEBP, make_frame, Ros2JazzySource
from exo_il.contracts import ObservationSnapshot
from exo_il.training.dataset import (
    Stage1FastDataset, Stage2DistillDataset, Stage3FusionDataset,
)


class LoopbackClient:
    """Cancelable async transport with configurable failure behavior."""

    def __init__(self, mode: str = 'ok') -> None:
        self.mode = mode
        self.closed = False
        self.calls = 0

    async def take_photo(self, width: int, height: int, quality: int) -> bytes:
        """Produce a frame, disconnect or deliberately time out."""
        self.calls += 1
        if self.mode == 'timeout':
            await asyncio.sleep(10)
        if self.mode == 'disconnect':
            raise ConnectionError('offline')
        return MOCK_WEBP

    async def get_glass_info(self) -> dict[str, int]:
        """Return mock device status."""
        return {'battery_pct': 75}

    async def disconnect(self) -> None:
        """Record cleanup."""
        self.closed = True


class CollectionTests(unittest.TestCase):
    """Test contracts, persistence, annotation and dataset compatibility."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def record(self, suffix: str = '0', rokid: bool = False) -> Path:
        """Record three seconds of independent mock data."""
        meta = TrialCollectionMeta('s' + suffix, 'stairs' + suffix,
                                   'trial' + suffix, 'left_lead_stair', 'left',
                                   with_rokid=rokid)
        return TrialDataCollector(self.root, meta,
                                  MockSensorSource(rokid)).record(3.2)

    def test_schema(self) -> None:
        """Reject invalid identities, timestamps, units and leakage."""
        for kwargs in ({'subject_id': '../bad'}, {'scenario': 'bad'},
                       {'sample_rate_hz': float('nan')}, {'lead_leg': 'left'}):
            values = dict(subject_id='s', stair_id='a', trial_id='t',
                          scenario='right_lead_stair', lead_leg='right')
            values.update(kwargs)
            with self.assertRaises((ValueError, TypeError)):
                TrialCollectionMeta(**values)
        for ctrl in ({'imu': np.zeros((6, 2))}, {'x': float('inf')},
                     {'nested': [{'teacher_torque_nm': [1, 2]}]},
                     {'fsr_newton': [1, 2, 3, 4]}, {'phase': [0, 0]}):
            with self.assertRaises(ValueError):
                RawSyncSample(0, 1, ctrl)
        with self.assertRaises(ValueError):
            RawSyncSample(2, 1, {})
        with self.assertRaises(TypeError):
            RawSyncSample(1.0, 2, {})
        frame, _ = make_frame('f', MOCK_WEBP, 0, 1, 1, 1)
        for changes in ({'t_request_ns': 2}, {'t_sample_ns': 2},
                        {'rel_path': '../f.webp'},
                        {'device_battery_pct': 101}):
            with self.assertRaises(ValueError):
                replace(frame, **changes)

    def test_record_integrity_and_isolation(self) -> None:
        """Verify frames, immutable snapshots, stats and tamper detection."""
        path = self.record(rokid=True)
        trial = load_recorded_trial(path)
        self.assertEqual(len(trial.rokid_frames), 32)
        self.assertAlmostEqual(trial.statistics['sample_rate_hz'], 100)
        self.assertAlmostEqual(trial.statistics['rokid_fps'], 10)
        self.assertEqual(trial.statistics['imu_missing_rate'], 0)
        with self.assertRaises(FrozenInstanceError):
            trial.trial_id = 'changed'
        with self.assertRaises(TypeError):
            trial.snapshots[0].controller_inputs['fsr'] = 1
        for sample in trial.snapshots:
            self.assertNotIn('fsr_newton', sample.controller_inputs)
            self.assertNotIn('teacher_torque_nm', sample.controller_inputs)
            self.assertIn('fsr_newton', sample.evaluation_labels)
        frame = path / trial.rokid_frames[0].rel_path
        frame.write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            load_recorded_trial(path)

    def test_sample_tampering(self) -> None:
        """Reject corrupted samples and metadata."""
        path = self.record()
        with (path / 'samples.jsonl').open('a') as handle:
            handle.write('{}\n')
        with self.assertRaises(ValueError):
            load_recorded_trial(path)

    def test_fsr_phase(self) -> None:
        """Check HS/TO times and phase over complete cycles."""
        source = MockSensorSource()
        raw = [source.sample(i * 10_000_000) for i in range(320)]
        labeled = FsrGaitLabeler().label(raw)
        hs = np.array([s.evaluation_labels['heel_strike'] for s in labeled])
        to = np.array([s.evaluation_labels['toe_off'] for s in labeled])
        self.assertEqual(np.flatnonzero(hs[:, 0]).tolist(), [100, 200, 300])
        self.assertEqual(np.flatnonzero(to[:, 0]).tolist(), [60, 160, 260])
        for i in range(100, 300):
            self.assertAlmostEqual(labeled[i].evaluation_labels['phase'][0],
                                   (i % 100) / 100)
            self.assertTrue(labeled[i].evaluation_labels['phase_valid'][0])
        self.assertFalse(labeled[0].evaluation_labels['phase_valid'][0])
        self.assertFalse(labeled[319].evaluation_labels['phase_valid'][0])
        self.assertNotIn('phase', raw[150].evaluation_labels)
        self.assertNotIn('phase', labeled[150].controller_inputs)

    def test_fsr_gap_and_hysteresis(self) -> None:
        """Check missing FSR and Schmitt-trigger chatter rejection."""
        forces = [0, 50, 30, 25, 30, 10, 0, 50]
        raw = [RawSyncSample(i, i, {}, {'fsr_newton': [f, 0, 0, 0]})
               for i, f in enumerate(forces)]
        labels = FsrGaitLabeler().label(raw)
        self.assertEqual(sum(s.evaluation_labels['heel_strike'][0]
                             for s in labels), 2)
        raw[4] = RawSyncSample(4, 4, {})
        labels = FsrGaitLabeler().label(raw)
        self.assertFalse(any(s.evaluation_labels['phase_valid'][0]
                             for s in labels))

    def test_async_success_timeout_disconnect(self) -> None:
        """Requests stay off the sampling thread and cleanup cancels waits."""
        for mode in ('ok', 'timeout', 'disconnect'):
            with self.subTest(mode=mode):
                client = LoopbackClient(mode)
                source = RokidGlassesCollectorSource(
                    client, frequency_hz=100, timeout_s=0.02,
                )
                source.start()
                try:
                    deadline = time.monotonic() + 1
                    while time.monotonic() < deadline:
                        sample = source.sample(time.monotonic_ns())
                        if (sample.controller_inputs['rokid']['valid']
                                or source.dropped_frames):
                            break
                        time.sleep(0.005)
                    start = time.monotonic()
                    for _ in range(100):
                        source.sample(time.monotonic_ns())
                    self.assertLess(time.monotonic() - start, 0.2)
                    if mode == 'ok':
                        self.assertTrue(source.drain_frames())
                    else:
                        self.assertGreater(source.dropped_frames, 0)
                        self.assertFalse(
                            sample.controller_inputs['rokid']['valid'],
                        )
                finally:
                    source.close()
                self.assertTrue(client.closed)
                self.assertFalse(source._thread.is_alive())

    def test_exception_safe_close(self) -> None:
        """Exceptions and SIGINT-equivalent KeyboardInterrupt finalize logs."""
        cases = [('error', RuntimeError), ('sigint', KeyboardInterrupt)]
        for suffix, error in cases:
            class FailingSource(MockSensorSource):
                """Interrupt after several recorded samples."""

                def sample(self, stamp: int) -> RawSyncSample:
                    if stamp >= 50_000_000:
                        raise error('interrupted')
                    return super().sample(stamp)

            source = FailingSource(True)
            meta = TrialCollectionMeta('s', 'stairs', suffix, 'level_walk',
                                       with_rokid=True)
            collector = TrialDataCollector(self.root, meta, source)
            with self.assertRaises(error):
                collector.record(1)
            self.assertTrue(source.closed)
            trial = load_recorded_trial(collector.trial_dir)
            self.assertEqual(len(trial.snapshots), 5)
            metadata_path = collector.trial_dir / 'metadata.json'
            metadata = json.loads(metadata_path.read_text())
            expected_status = 'interrupted' if error is KeyboardInterrupt else 'failed'
            self.assertEqual(metadata['user_metadata']['status'],
                             expected_status)

    def test_zero_leakage_export(self) -> None:
        """Check independent participants/scenes have no split leakage."""
        self.record('0')
        with self.assertRaises(ValueError):
            export_training_manifest(self.root, self.root / 'manifest.json')
        self.record('1')
        self.record('2')
        manifest = export_training_manifest(
            self.root, self.root / 'manifest.json',
        )
        splits = list(manifest['splits'].values())
        for i, split in enumerate(splits):
            for other in splits[i + 1:]:
                for axis in ('subject_id', 'stair_id', 'trial_id'):
                    self.assertFalse({r[axis] for r in split}
                                     & {r[axis] for r in other})

    def test_real_torch_batches(self) -> None:
        """Read real Stage1/2/3 batches from exported recordings."""
        for i in range(3):
            self.record(str(i), rokid=True)
        manifest = export_training_manifest(
            self.root, self.root / 'manifest.json',
        )
        trials = [load_recorded_trial(self.root / entry['path'])
                  for entries in manifest['splits'].values()
                  for entry in entries]
        for dataset_type in (Stage1FastDataset, Stage2DistillDataset,
                             Stage3FusionDataset):
            dataset = dataset_type(trials)
            batch = next(iter(DataLoader(dataset, batch_size=2)))
            self.assertEqual(len(batch['meta']['trial_id']), 2)
            self.assertNotIn('fsr_newton', batch['controller_inputs'])
            self.assertTrue(batch['targets'])

    def test_offline_fsr_sidecar(self) -> None:
        """Align real offline FSR without editing runtime inputs."""
        path = self.record()
        before = (path / 'samples.jsonl').read_bytes()
        times = [i * 10_000_000 for i in range(320)]
        forces = [[80, 80, 0, 0] if i % 100 < 60 else [0, 0, 80, 80]
                  for i in range(320)]
        attach_offline_fsr(str(path), times, forces)
        trial = load_recorded_trial(path)
        self.assertEqual((path / 'samples.jsonl').read_bytes(), before)
        self.assertTrue(trial.snapshots[150].evaluation_labels[
            'phase_valid'][0])
        (path / 'offline_fsr.json').write_text('{}')
        with self.assertRaises(ValueError):
            load_recorded_trial(path)

    def test_live_async_recording(self) -> None:
        """Record asynchronous loopback photos alongside the main loop."""
        client = LoopbackClient()
        glasses = RokidGlassesCollectorSource(
            client, frequency_hz=50, timeout_s=0.05,
        )
        meta = TrialCollectionMeta('s', 'stairs', 'async', 'level_walk',
                                   with_rokid=True)
        path = TrialDataCollector(self.root, meta, MockSensorSource(),
                                  glasses).record(0.15)
        trial = load_recorded_trial(path)
        self.assertTrue(trial.rokid_frames)
        self.assertTrue(client.closed)
        self.assertEqual(len(trial.snapshots), 15)

    def test_missing_ros_dependency(self) -> None:
        """Report missing ROS without blocking offline imports."""
        from exo_il.data_collection import Ros2JazzySource
        with patch.dict('sys.modules', {'rclpy': None}):
            with self.assertRaisesRegex(RuntimeError, 'ROS 2 Jazzy'):
                Ros2JazzySource()

    def test_cli(self) -> None:
        """Exercise record, validate and export through the real parser."""
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for i in range(3):
                self.assertEqual(main([
                    'record', '--source', 'mock', '--with-rokid',
                    '--subject', f's{i}', '--stair', f'stairs{i}',
                    '--trial-id', f't{i}', '--scenario', 'level_walk',
                    '--duration-s', '0.2', '--out-dir', str(self.root),
                ]), 0)
            self.assertEqual(main([
                'validate', '--dataset-root', str(self.root),
            ]), 0)
            self.assertEqual(main([
                'export', '--dataset-root', str(self.root),
                '--out-manifest', str(self.root / 'out.json'),
            ]), 0)


class AuditRegressionTests(unittest.TestCase):
    setUp = CollectionTests.setUp
    tearDown = CollectionTests.tearDown
    record = CollectionTests.record
    """Regression coverage for the nine cross-audit findings."""

    def dataset_trial(self, controller=None, labels=None):
        ctrl = dict(imu=np.zeros((2, 6)), imu_valid=True,
                    vision_stair_score=0.8, vision_valid=True)
        ctrl.update(controller or {})
        ev = dict(phase=[0.6, 0.6], phase_valid=[True, False], toe_off=[0, 1])
        ev.update(labels or {})
        return SimpleNamespace(name='level_walk', labels={}, duration_ns=2_000_000_000,
            snapshots=tuple(ObservationSnapshot(1_000_000_000 + i * 10_000_000,
                                               ctrl, ev) for i in range(160)))

    def test_audit_1_phase_masks_and_measured_events(self):
        trial = self.dataset_trial()
        fast = Stage1FastDataset([trial], window_len=1)[0]
        self.assertEqual(fast['targets']['valid'].tolist(), [True, False])
        self.assertEqual(fast['targets']['toe_off_probability'].tolist(), [0, 1])
        fusion = Stage3FusionDataset([trial])[0]
        self.assertEqual(fusion['targets']['phase_valid'].tolist(), [True, False])
        self.assertEqual(fusion['targets']['toe_off_probability'].tolist(), [0, 1])
        self.assertFalse(fusion['targets']['candidate_valid'][:, :, 1].any())
        for force in (None, [0]*4, [80]*4):
            raw = [RawSyncSample(i, i, {'imu': np.zeros((2, 6)), 'imu_valid': True},
                    {} if force is None else {'fsr_newton': force}) for i in range(160)]
            labeled = FsrGaitLabeler().label(raw)
            trial.snapshots = tuple(ObservationSnapshot(r.t_arrival_ns,
                r.controller_inputs, r.evaluation_labels) for r in labeled)
            self.assertFalse(Stage1FastDataset([trial])[0]['targets']['valid'].any())
            self.assertFalse(Stage3FusionDataset([trial])[0]['targets']['phase_valid'].any())

    def test_audit_2_real_images_and_missing_frames(self):
        frame = dict(width=2, height=1, encoding='bgr8', step=8,
                     data_base64=base64.b64encode(bytes([0, 0, 255, 0, 0, 255, 99, 99])).decode())
        trial = self.dataset_trial({'uvc_frame': frame})
        for dataset in (Stage1FastDataset([trial]), Stage3FusionDataset([trial])):
            ci = dataset[0]['controller_inputs']
            image = ci.get('vision_image', ci.get('vision_images'))
            self.assertAlmostEqual(float(image.reshape(-1, 3, 32, 32)[0, 0].mean()), 1)
            self.assertEqual(float(image.reshape(-1, 3, 32, 32)[0, 1:].sum()), 0)
        for marker in ({'source_kind': 'recorded'}, {'rokid': {}}, {'uvc_frame': None}):
            trial = self.dataset_trial(marker)
            ci = Stage1FastDataset([trial])[0]['controller_inputs']
            self.assertFalse(ci['vision_valid'])
            self.assertEqual(float(ci['vision_image'].sum()), 0)
        trial = self.dataset_trial({'vision_image': np.full((3, 2, 2), 128, dtype=np.uint8)})
        self.assertAlmostEqual(float(Stage1FastDataset([trial])[0]['controller_inputs']['vision_image'].mean()), 128/255, places=6)
        self.assertGreater(float(Stage1FastDataset([self.dataset_trial()])[0]['controller_inputs']['vision_image'].sum()), 0)
        recorded = load_recorded_trial(self.record(rokid=True))
        self.assertIn('vision_image', recorded.snapshots[0].controller_inputs)
        self.assertTrue(Stage1FastDataset([recorded])[0]['controller_inputs']['vision_valid'])

    def ros_stub(self):
        source = Ros2JazzySource.__new__(Ros2JazzySource)
        source._lock = threading.Lock()
        source._values = dict(left=[0]*6, right=[0]*6, joy=[1], image={'width': 1})
        source._times = dict.fromkeys(source._values, 100)
        source.stale_s = 0.25
        source._previous_withdraw = False
        return source

    def test_audit_3_clock_snapshot_and_negative_age(self):
        source = self.ros_stub()
        def clock():
            self.assertTrue(source._lock.locked())
            return 200
        with patch('exo_il.data_collection.sources.time.monotonic_ns', side_effect=clock):
            self.assertTrue(source.sample(200).controller_inputs['imu_valid'])
        source._times = dict.fromkeys(source._values, 300)
        with patch('exo_il.data_collection.sources.time.monotonic_ns', return_value=200):
            ci = source.sample(200).controller_inputs
            for key in ('imu_valid', 'handheld_valid', 'vision_valid', 'motor_valid'):
                self.assertFalse(ci[key])
        with patch('exo_il.data_collection.sources.time.monotonic_ns', return_value=1_000_000_000):
            self.assertFalse(source.sample(1_000_000_000).controller_inputs['imu_valid'])

    def test_audit_4_ros_topics_and_cli(self):
        modules = {name: MagicMock() for name in ('rclpy', 'rclpy.context',
            'rclpy.executors', 'rclpy.qos', 'sensor_msgs', 'sensor_msgs.msg',
            'std_msgs', 'std_msgs.msg')}
        with patch.dict('sys.modules', modules):
            source = Ros2JazzySource()
            topics = [call.args[1] for call in source._node.create_subscription.call_args_list]
            self.assertEqual(topics[:5], ['/exo/imu/left/data', '/exo/imu/right/data',
                                         '/joy', '/exo/joint_states', '/camera/image_raw'])
            source.close()
        with patch('exo_il.data_collection.cli.Ros2JazzySource', return_value=MockSensorSource()) as factory, redirect_stdout(io.StringIO()):
            args = ['record', '--source', 'ros2', '--subject', 's', '--stair', 'a',
                    '--trial-id', 'topics', '--scenario', 'level_walk',
                    '--out-dir', str(self.root), '--duration-s', '0.01']
            for name in ('imu-left', 'imu-right', 'joints', 'joy', 'image'):
                args += ['--topic-' + name, '/' + name]
            self.assertEqual(main(args), 0)
            self.assertEqual(factory.call_args.kwargs['topics'], dict(left='/imu-left',
                right='/imu-right', joints='/joints', joy='/joy', image='/image'))

    def test_audit_5_handheld_age_and_validity(self):
        trial = self.dataset_trial({'handheld_valid': False,
                                   'stream_receipt_ns': {'joy': 500_000_000}})
        features = Stage3FusionDataset([trial])[0]['controller_inputs']['handheld_features']
        np.testing.assert_allclose(features[:, 2], [1.77, 1.87, 1.97, 2.07])
        self.assertFalse(features[:, 3].any())
        features = Stage3FusionDataset([self.dataset_trial()])[0]['controller_inputs']['handheld_features']
        self.assertTrue((features[:, 3] == 1).all())
        self.assertFalse(features[:, 2].any())

    def test_audit_6_frame_symlink_escape(self):
        path = self.record(rokid=True)
        directory = path / 'rokid_frames'
        outside = self.root / 'outside'
        directory.rename(outside)
        directory.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'unsafe frame'):
            load_recorded_trial(path)
        directory.unlink()
        outside.rename(directory)
        frame = next(directory.iterdir())
        target = self.root / 'external.webp'
        frame.rename(target)
        frame.symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'unsafe frame'):
            load_recorded_trial(path)

    def test_audit_7_atomic_frame_cleanup(self):
        for mode in ('write', 'replace'):
            meta = TrialCollectionMeta('s', 'a', mode, 'level_walk', with_rokid=True)
            collector = TrialDataCollector(self.root, meta, MockSensorSource(True))
            original_write = Path.write_bytes
            import os
            original_replace = os.replace
            def write(path, payload):
                if path.suffix == '.tmp' and path.stem == '00000001':
                    original_write(path, payload[:4])
                    raise OSError('partial write')
                return original_write(path, payload)
            def commit(src, dst):
                self.assertEqual(Path(src).suffix, '.tmp')
                if Path(src).stem == '00000001':
                    raise OSError('commit failed')
                return original_replace(src, dst)
            target = 'pathlib.Path.write_bytes' if mode == 'write' else 'exo_il.data_collection.collector.os.replace'
            with patch(target, new=write if mode == 'write' else commit):
                with self.assertRaises(OSError):
                    collector.record(0.2)
            trial = load_recorded_trial(collector.trial_dir)
            self.assertEqual(len(trial.snapshots), 10)
            self.assertEqual(len(trial.rokid_frames), 1)
            self.assertFalse(list(collector.trial_dir.rglob('*.tmp')))

    def test_audit_8_final_drain_failure_metadata(self):
        failure = RuntimeError('final drain failed')
        class Source(MockSensorSource):
            def drain_frames(self):
                if self.closed:
                    raise failure
                return super().drain_frames()
        source = Source(True)
        meta = TrialCollectionMeta('s', 'a', 'drain', 'level_walk', with_rokid=True)
        collector = TrialDataCollector(self.root, meta, source)
        with self.assertRaises(RuntimeError) as caught:
            collector.record(0.02)
        self.assertIs(caught.exception, failure)
        metadata = json.loads((collector.trial_dir / 'metadata.json').read_text())['user_metadata']
        self.assertEqual(metadata['status'], 'failed')
        self.assertIn('final drain failed', metadata['error'])
        self.assertEqual(len(load_recorded_trial(collector.trial_dir).snapshots), 2)

    def test_audit_9_worker_start_close_races(self):
        source = RokidGlassesCollectorSource(LoopbackClient(), timeout_s=0.05)
        source._loop = MagicMock()
        source._loop.is_closed.return_value = False
        source._task = None
        source._thread = MagicMock()
        source._thread.is_alive.return_value = False
        source.close()
        source._loop.call_soon_threadsafe.assert_not_called()
        source._thread.join.assert_called_once()
        for _ in range(10):
            source = RokidGlassesCollectorSource(LoopbackClient(), timeout_s=0.05)
            source.start()
            source.close()
            self.assertFalse(source._thread.is_alive())


if __name__ == '__main__':
    unittest.main()
