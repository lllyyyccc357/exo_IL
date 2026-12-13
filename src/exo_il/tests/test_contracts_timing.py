import unittest
import tempfile
import numpy as np
from _support import plan
from exo_il.contracts import *
from exo_il.config import Config
from exo_il.timing.clock import Timestamp, ClockMapper, VirtualClock
from exo_il.timing.readiness import ReadinessLedger


class ContractTimingTests(unittest.TestCase):
    def test_timestamp_integer_range(self):
        for bad in (1., True, 2**63):
            with self.assertRaises((TypeError, OverflowError)): ns(bad)
        self.assertIsInstance(ns(4), np.int64)

    def test_plan_horizon_shape_and_interpolation(self):
        p = plan()
        self.assertFalse(p.valid_at(9)); self.assertTrue(p.valid_at(10)); self.assertFalse(p.valid_at(1000))
        np.testing.assert_equal(p.parameters(500, 0)[:, 1], [3, 3])
        with self.assertRaises(ValueError): p.valid_at(20, 'camera')
        with self.assertRaises(ValueError): p.parameters(1001, 0)
        with self.assertRaises(ValueError): p.candidates[0, 0, 0, 0] = 5

    def test_snapshot_separates_labels(self):
        s = ObservationSnapshot(0, {'imu': 1}, {'truth': 2})
        self.assertNotIn('truth', s.controller_inputs)
        with self.assertRaises(TypeError): s.controller_inputs['truth'] = 2

    def test_ready_dependencies_and_exact_boundary(self):
        ledger = ReadinessLedger()
        ledger.register(SensorPacket('s', 0, 20, 'virtual', 1))
        ledger.register(FeaturePacket('f', 0, 30, 'virtual', 2, dependencies=('s',)))
        for t in (0, 19, 29):
            with self.assertRaises(ValueError): ledger.require('f', t)
        self.assertEqual(ledger.require('f', 30).values, 2)
        with self.assertRaises(ValueError): ledger.register(FeaturePacket('bad', 0, 10, 'virtual', 0, dependencies=('s',)))
        with self.assertRaises(ValueError): ledger.register(SensorPacket('x', 0, 1, 'camera', 0))
        with self.assertRaises(ValueError): ledger.register(FeaturePacket('cycle', 0, 50, 'virtual', 0, dependencies=('cycle',)))
        with self.assertRaises(ValueError): ledger.register(SensorPacket('s', 0, 20, 'virtual', 1))

    def test_invalid_dependencies_cannot_become_ready(self):
        l = ReadinessLedger()
        l.register(SensorPacket('s', 0, 10, 'virtual', 0, False))
        l.register(FeaturePacket('f', 0, 20, 'virtual', 0, dependencies=('s',)))
        self.assertFalse(l.is_ready('f', 100))

    def test_future_packets_do_not_change_snapshot(self):
        l = ReadinessLedger(); l.register(SensorPacket('a', 0, 5, 'virtual', 1))
        before = l.snapshot(10)
        l.register(SensorPacket('future', 11, 20, 'virtual', 99))
        self.assertEqual(before, l.snapshot(10))

    def test_clock_domain_offset_drift(self):
        with self.assertRaises(ValueError): Timestamp(10, 'a')-Timestamp(2, 'b')
        m = ClockMapper('a', 'b')
        with self.assertRaises(RuntimeError): m.map(Timestamp(1, 'a'))
        origin = 1_700_000_000_000_000_000
        for i in range(5):
            m.observe(Timestamp(origin+i*1_000_000_000, 'a'), Timestamp(origin+5000+i*1_000_100_000, 'b'))
        self.assertAlmostEqual(m.drift_ppm, 100, places=5)
        self.assertLessEqual(abs(int(m.map(Timestamp(origin+500_000_000, 'a')).value)-(origin+500_055_000)), 1)
        clock = VirtualClock(); clock.advance_to(10)
        with self.assertRaises(ValueError): clock.advance_to(9)

    def test_config_roundtrip_validation(self):
        with tempfile.TemporaryDirectory() as d:
            Config().to_json(d+'/config.json')
            self.assertEqual(Config(), Config.from_json(d+'/config.json'))
        with self.assertRaises(ValueError): Config(rate_limit_nm_s=-1)
        with self.assertRaises(ValueError): Config(slow_latency_ns=400_000_000)

    def test_packet_and_snapshot_own_readonly_payload(self):
        values = np.ones((2, 6)); inputs = {'imu': values}
        packet = SensorPacket('imu', 0, 0, 'virtual', inputs)
        snapshot = ObservationSnapshot(0, inputs)
        values[:] = 100
        np.testing.assert_equal(packet.values['imu'], np.ones((2, 6)))
        np.testing.assert_equal(snapshot.controller_inputs['imu'], np.ones((2, 6)))
        with self.assertRaises(ValueError): packet.values['imu'][0, 0] = 3
