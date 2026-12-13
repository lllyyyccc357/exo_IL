import unittest
import tempfile
import json
import io
from contextlib import redirect_stdout
from dataclasses import replace
import numpy as np
import _support
from exo_il.data.splits import TrialKey, SubjectSceneSplitter
from exo_il.data.synthetic import SyntheticTrialGenerator, SCENARIOS
from exo_il.contracts import ObservationSnapshot
from exo_il.config import Config
from exo_il.evaluation.metrics import MatchedApproachEvaluator
from exo_il.replay.engine import StreamingReplayEngine
from exo_il.cli import acceptance, main


class DataMetricTests(unittest.TestCase):
    def test_split_zero_leakage_reproducible(self):
        records = [TrialKey(f's{i}', f'c{i}', f't{i}_{j}') for i in range(12) for j in range(3)]
        s = SubjectSceneSplitter(); split = s.split(records)
        self.assertTrue(s.validate(split)); self.assertEqual(split, s.split(records))
        self.assertEqual(sum(map(len, split.values())), len(records))
        bad = dict(split); bad['test'] = bad['test']+[bad['train'][0]]
        with self.assertRaises(ValueError): s.validate(bad)

    def test_crossed_split_reports_impossibility(self):
        with self.assertRaises(ValueError):
            SubjectSceneSplitter().split([TrialKey('same', f'c{i}', f't{i}') for i in range(10)])

    def test_metrics_exact_partial_intervals_and_withdrawal(self):
        trace = [dict(t_now=i*10_000_000, dt_ns=10_000_000,
                      state=['IDLE', 'PREPARE', 'ACTIVE', 'WITHDRAW', 'RECOVER'][i],
                      gate=[1, 1] if i == 2 else [0, 0], torque_nm=tau)
                 for i, tau in enumerate(([0, 0], [0, 0], [2, -3], [1, -1], [0, 0]))]
        labels = {'is_stair': True, 'first_step_ns': 25_000_000, 'withdraw_events_ns': [27_000_000],
                  'stop_turn_intervals_ns': [[25_000_000, 35_000_000], [30_000_000, 37_000_000]]}
        out = MatchedApproachEvaluator().evaluate(trace, labels)
        self.assertEqual(out['first_step_error_ns'], -5_000_000)
        self.assertEqual(out['prepare_lead_ns'], 15_000_000)
        self.assertEqual(out['withdrawal'][0]['intent_to_gate_ns'], 3_000_000)
        self.assertEqual(out['withdrawal'][0]['gate_to_zero_ns'], 10_000_000)
        self.assertAlmostEqual(out['unexpected_abs_torque_nm_s'], 5*.005+2*.007)

    def test_metrics_missing_events_and_trial_rate(self):
        e = MatchedApproachEvaluator()
        labels = {'is_stair': True, 'first_step_ns': 10, 'withdraw_events_ns': [20]}
        out = e.evaluate([], labels)
        self.assertIsNone(out['first_step_error_ns']); self.assertTrue(out['missed_first_step'])
        self.assertIsNone(out['withdrawal'][0]['total_ns'])
        a = dict(out, non_stair_false_trigger=True); b = dict(out, non_stair_false_trigger=False)
        result = e.aggregate({'a': a, 'b': b}, {'a': {'is_stair': False}, 'b': {'is_stair': False}})
        self.assertEqual(result['non_stair_false_trigger_rate'], .5)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = SyntheticTrialGenerator().all()
        cls.traces, cls.metrics = {}, {}
        for trial in cls.trials:
            cls.traces[trial.name], cls.metrics[trial.name] = StreamingReplayEngine().run(trial)

    def test_twelve_scenarios_acceptance(self):
        self.assertEqual(len(self.trials), 12)
        result = acceptance(self.traces, self.metrics, Config())
        self.assertTrue(result['passed'], result['failed'])
        for name, rows in self.traces.items():
            self.assertEqual(len(rows), 300, name)
            self.assertTrue(all(b['t_now']-a['t_now'] == 10_000_000 for a, b in zip(rows, rows[1:])))

    def test_replay_deterministic(self):
        again, metrics = StreamingReplayEngine().run(self.trials[0])
        self.assertEqual(again, self.traces[self.trials[0].name]); self.assertEqual(metrics, self.metrics[self.trials[0].name])

    def test_labels_and_future_inputs_do_not_change_past(self):
        trial = self.trials[0]
        changed = []
        for snap in trial.snapshots:
            inputs = dict(snap.controller_inputs)
            if snap.t_now >= 2_000_000_000:
                inputs['imu'] = np.full((2, 6), 1000.); inputs['withdraw'] = True
            changed.append(ObservationSnapshot(snap.t_now, inputs, {'malicious_future_label': 999}))
        altered = replace(trial, snapshots=tuple(changed), labels={'is_stair': False})
        rows, _ = StreamingReplayEngine().run(altered)
        self.assertEqual(rows[:200], self.traces[trial.name][:200])

    def test_slow_async_completion_latency(self):
        rows, _ = StreamingReplayEngine(Config(slow_latency_ns=25_000_000)).run(self.trials[0])
        self.assertIsNone(rows[2]['available_plan_id'])
        self.assertEqual(rows[3]['plan_t_ready'], 25_000_000)
        self.assertEqual(rows[3]['last_slow_ns'], 25_000_000)
        for row in rows:
            if row['available_plan_id']:
                self.assertLessEqual(row['plan_t_ready'], row['t_now'])

    def test_fault_injection_nan_and_emergency(self):
        for kind in ('nan_command', 'emergency'):
            rows, _ = StreamingReplayEngine().run(self.trials[0], faults=[
                {'kind': kind, 'start_ns': 1_200_000_000, 'end_ns': 1_300_000_000}])
            self.assertTrue(all(r['torque_nm'] == [0., 0.] for r in rows[120:]))

    def test_recovery_and_negative_scenarios(self):
        rows = self.traces['withdraw_recover']
        self.assertTrue(any(r['state'] == 'ACTIVE' for r in rows[200:]))
        self.assertFalse(any(r['state'] == 'ACTIVE' for r in rows[150:200]))
        for name in ('left_turn', 'right_turn', 'pass_by'):
            self.assertTrue(all(r['torque_nm'] == [0., 0.] for r in self.traces[name]))
        self.assertEqual(next(r['lead'] for r in self.traces['right_lead_stair'] if r['state'] == 'ACTIVE'), 1)

    def test_trace_files_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            with redirect_stdout(io.StringIO()):
                code = main(['--output', d])
            self.assertEqual(code, 0)
            with open(d+'/metrics.json') as f: report = json.load(f)
            self.assertTrue(report['acceptance']['passed'])
            with open(d+'/left_lead_stair/trace.jsonl') as f: rows = [json.loads(line) for line in f]
            self.assertEqual(rows, self.traces['left_lead_stair'])

    def test_subtick_withdraw_is_serviced_on_next_fast_tick(self):
        trial = self.trials[0]
        rows, metrics = StreamingReplayEngine().run(trial, faults=[
            {'kind': 'withdraw', 'start_ns': 1_205_000_000, 'end_ns': 1_500_000_000}])
        self.assertEqual(rows[120]['state'], 'ACTIVE')
        self.assertEqual(rows[121]['state'], 'WITHDRAW')
        self.assertEqual(rows[121]['requested_nm'], [0., 0.])
        self.assertEqual(metrics['withdrawal'][0]['intent_to_gate_ns'], 5_000_000)
        self.assertEqual(trial.labels['withdraw_events_ns'], [])

    def test_bug5_replay_stale_visual_freeze_after_withdraw_cannot_resurrect_active(self):
        """Regression #5: in replay, frozen pre-withdraw visual evidence cannot resurrect ACTIVE."""
        trial = self.trials[0]
        # Freeze vision at t=1.0s (before withdraw at 1.2s) through end of trial
        rows, _ = StreamingReplayEngine().run(trial, faults=[
            {'kind': 'visual_freeze', 'start_ns': 1_000_000_000, 'end_ns': 3_000_000_000},
            {'kind': 'withdraw', 'start_ns': 1_200_000_000, 'end_ns': 1_250_000_000},
        ])
        # After withdraw at tick 120 (1.2s), no tick may recover to ACTIVE while vision stays frozen at 1.0s
        self.assertFalse(any(r['state'] == 'ACTIVE' for r in rows[120:]))

    def test_r2_6_replay_visual_occlusion_after_withdraw_blocks_recovery(self):
        """Round 2 Regression #6: during visual occlusion (evidence_time_ns=None), replay cannot recover ACTIVE."""
        trial = self.trials[0]
        rows, _ = StreamingReplayEngine().run(trial, faults=[
            {'kind': 'withdraw', 'start_ns': 1_200_000_000, 'end_ns': 1_250_000_000},
            {'kind': 'visual_occlusion', 'start_ns': 1_200_000_000, 'end_ns': 3_000_000_000},
        ])
        self.assertFalse(any(r['state'] == 'ACTIVE' for r in rows[120:]))
