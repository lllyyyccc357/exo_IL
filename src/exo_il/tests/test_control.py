import unittest
import numpy as np
from _support import plan
from exo_il.contracts import CandidatePlan, GateState
from exo_il.config import Config
from exo_il.control.state_machine import PrepareConfirmWithdrawRecoverFSM
from exo_il.control.templates import PeriodicSplineTemplate
from exo_il.control.decoder import AssistanceDecoder
from exo_il.control.safety import IndependentSafetyLayer


class ControlTests(unittest.TestCase):
    def test_visual_prepare_never_releases(self):
        f = PrepareConfirmWithdrawRecoverFSM()
        for t in (10, 20, 30):
            d = f.tick(t, p_prepare=.9, p_applicable=.9, plan=plan(), imu_confirm=False)
            self.assertEqual(d.state, GateState.PREPARE); self.assertEqual(d.gate, (0., 0.))

    def test_confirm_selects_right_lead(self):
        d = PrepareConfirmWithdrawRecoverFSM().tick(10, p_prepare=.9, p_applicable=.9, plan=plan(), imu_confirm=True, lead=1)
        self.assertEqual(d.state, GateState.ACTIVE); self.assertEqual(d.lead, 1)

    def test_withdraw_no_resurrection_new_evidence_required(self):
        f = PrepareConfirmWithdrawRecoverFSM(); old = plan()
        kwargs = dict(p_prepare=.9, p_applicable=.9, imu_confirm=True, lead=0)
        self.assertEqual(f.tick(10, plan=old, **kwargs).state, GateState.ACTIVE)
        self.assertEqual(f.tick(20, plan=old, withdraw=True, **kwargs).gate, (0., 0.))
        for t in (30, 40, 50):
            self.assertNotEqual(f.tick(t, plan=old, evidence_id='e1', evidence_time=0, **kwargs).state, GateState.ACTIVE)
        fresh = CandidatePlan(
            'new', 60, 60, 900,
            np.array([60, 1060, 2060, 3060], dtype=np.int64),
            old.candidates, 'e2', evidence_time_ns=60,
        )
        self.assertEqual(f.tick(60, plan=fresh, evidence_id='e2', evidence_time=0, **kwargs).state, GateState.RECOVER)
        self.assertEqual(f.tick(70, plan=fresh, evidence_id='wrong', evidence_time=60, **kwargs).state, GateState.RECOVER)
        self.assertEqual(f.tick(80, plan=fresh, evidence_id='e2', evidence_time=60, **kwargs).state, GateState.ACTIVE)

    def test_future_expired_and_fault(self):
        f = PrepareConfirmWithdrawRecoverFSM()
        kwargs = dict(p_prepare=1., p_applicable=1., imu_confirm=True, lead=0, plan=plan())
        self.assertNotEqual(f.tick(1, **kwargs).state, GateState.ACTIVE)
        self.assertEqual(f.tick(10, **kwargs).state, GateState.ACTIVE)
        self.assertEqual(f.tick(1000, **kwargs).state, GateState.WITHDRAW)
        self.assertEqual(f.tick(1001, fault=True).state, GateState.FAULT)
        self.assertEqual(f.tick(1002, **kwargs).state, GateState.FAULT)
        self.assertEqual(f.tick(1003, reset_fault=True).state, GateState.WITHDRAW)

    def test_templates_periodic_value_and_derivative(self):
        for template in (PeriodicSplineTemplate.flat(), PeriodicSplineTemplate.stair()):
            x = np.linspace(-3, 3, 100)
            np.testing.assert_allclose(template(x), template(x+1), atol=1e-14)
            value, derivative = template.boundary_error()
            self.assertLess(value, 2e-5); self.assertLess(derivative, 1e-3)
            for knot in np.arange(8)/8:
                eps = 1e-6
                left = (template(knot)-template(knot-eps))/eps
                right = (template(knot+eps)-template(knot))/eps
                self.assertLess(abs(left-right), .002)

    def test_decoder_formula_and_gated_residual(self):
        d = AssistanceDecoder(2.)
        p = np.array([[.2, 3, .1, 10], [.8, 4, -.1, -10]])
        phase, gate = np.array([.2, .7]), np.array([0., .3])
        out = d.decode(phase, p, gate)
        self.assertEqual(out[0], 0.)
        expected = .3*(4*(.2*d.flat(.6)+.8*d.stair(.6))+2*np.tanh(-10))
        self.assertAlmostEqual(out[1], expected)
        p[:, 1] = 0
        self.assertTrue(np.all(abs(d.decode(phase, p, np.ones(2))) <= 2))

    def test_safety_random_amplitude_and_slew(self):
        c = Config(torque_limit_nm=5, rate_limit_nm_s=20)
        safety = IndependentSafetyLayer(c); rng = np.random.default_rng(4); previous = np.zeros(2)
        for i in range(1000):
            now = i*10_000_000
            out = safety.apply(rng.normal(0, 100, 2), now, last_imu_ns=now, last_slow_ns=now).torque_nm
            self.assertLessEqual(max(abs(out)), 5)
            self.assertLessEqual(max(abs(out-previous)), .2+1e-12)
            previous = out

    def test_safety_watchdogs_ramp_to_zero(self):
        for kind in ('imu', 'slow'):
            s = IndependentSafetyLayer()
            for i in range(20):
                now = i*10_000_000
                s.apply([5, -5], now, last_imu_ns=now, last_slow_ns=now)
            last = s.previous.copy()
            for i in range(20, 80):
                now = i*10_000_000
                cmd = s.apply([5, -5], now, last_imu_ns=0 if kind == 'imu' else now,
                              last_slow_ns=-100_000_000 if kind == 'slow' else now)
                self.assertEqual(cmd.reason, kind+'_timeout')
                self.assertLessEqual(max(abs(cmd.torque_nm-last)), .6+1e-12)
                last = cmd.torque_nm
            np.testing.assert_equal(last, [0, 0])

    def test_safety_emergency_nan_inf_hard_cut_latched(self):
        for request, emergency in (([5, 5], True), ([np.nan, 1], False), ([np.inf, 1], False)):
            s = IndependentSafetyLayer()
            for i in range(10): s.apply([5, 5], i*10_000_000, last_imu_ns=i*10_000_000, last_slow_ns=i*10_000_000)
            out = s.apply(request, 100_000_000, last_imu_ns=100_000_000, last_slow_ns=100_000_000, emergency=emergency)
            np.testing.assert_equal(out.torque_nm, [0, 0])
            out = s.apply([5, 5], 110_000_000, last_imu_ns=110_000_000, last_slow_ns=110_000_000)
            np.testing.assert_equal(out.torque_nm, [0, 0])
            out = s.apply([5, 5], 120_000_000, last_imu_ns=120_000_000, last_slow_ns=120_000_000, reset_fault=True)
            np.testing.assert_allclose(out.torque_nm, [.6, .6])

    def test_safety_future_sensor_timestamp_is_not_fresh(self):
        s = IndependentSafetyLayer()
        out = s.apply([1, 1], 10, last_imu_ns=11, last_slow_ns=10)
        self.assertEqual(out.reason, 'imu_timeout')

    def test_delayed_old_plan_cannot_replace_recovery_plan(self):
        f = PrepareConfirmWithdrawRecoverFSM()
        kwargs = dict(p_prepare=1., p_applicable=1., imu_confirm=True, lead=0)
        base = plan()
        f.tick(10, plan=base, **kwargs)
        f.tick(20, withdraw=True)
        f.tick(30)
        fresh = CandidatePlan(
            'fresh', 40, 40, 1000,
            np.array([40, 1040, 2040, 3040], dtype=np.int64),
            base.candidates, 'new', evidence_time_ns=40,
        )
        d = f.tick(40, plan=fresh, evidence_id='new', evidence_time=40,
                   p_prepare=1., p_applicable=1., imu_confirm=False)
        self.assertEqual(d.state, GateState.PREPARE)
        delayed = plan('inflight', anchor=0, ready=50, evidence='old')
        d = f.tick(50, plan=delayed, evidence_id='old', evidence_time=0, **kwargs)
        self.assertNotEqual(d.state, GateState.ACTIVE)
        d = f.tick(60, plan=fresh, evidence_id='new', evidence_time=40, **kwargs)
        self.assertEqual(d.state, GateState.ACTIVE)
        d = f.tick(70, plan=delayed, evidence_id='old', evidence_time=0, **kwargs)
        self.assertEqual(d.state, GateState.WITHDRAW)

    def test_nonfinite_applicability_faults(self):
        f = PrepareConfirmWithdrawRecoverFSM()
        d = f.tick(10, p_prepare=float('nan'))
        self.assertEqual(d.state, GateState.FAULT)

    def test_bug5_plan_stale_evidence_time_blocks_recovery(self):
        """Regression #5: CandidatePlan.evidence_time_ns <= last_withdraw blocks recovery even if t_anchor is fresh."""
        from exo_il.contracts import CandidatePlan
        f = PrepareConfirmWithdrawRecoverFSM()
        kwargs = dict(p_prepare=1., p_applicable=1., imu_confirm=True, lead=0)
        p0 = plan('p0', anchor=0, ready=0, expire=1000, evidence='v0')
        self.assertEqual(f.tick(10, plan=p0, **kwargs).state, GateState.ACTIVE)
        self.assertEqual(f.tick(20, plan=p0, withdraw=True, **kwargs).state, GateState.WITHDRAW)
        self.assertEqual(f.tick(30).state, GateState.RECOVER)

        # Replanned at anchor=40 with stale evidence sampled at t=0
        c = np.zeros((2, 4, 2, 4)); c[..., 0] = .5; c[..., 1] = 3.
        stale_replan = CandidatePlan(
            'p_stale', 40, 40, 1000,
            np.array([40, 400, 700, 1000], dtype=np.int64),
            c, 'v0', evidence_time_ns=0,
        )
        # Even if caller mistakenly passes evidence_time=40, plan.evidence_time_ns=0 MUST block recovery
        d = f.tick(40, plan=stale_replan, evidence_id='v0', evidence_time=40, **kwargs)
        self.assertEqual(d.state, GateState.RECOVER)

    def test_bug10_fsm_bounded_memory_over_10000_plans_and_withdraws(self):
        """Regression #10: FSM seen/revoked sets stay bounded over 10,000 plans and sustained withdraw ticks."""
        f = PrepareConfirmWithdrawRecoverFSM(max_tracked_plans=64)
        for i in range(10_000):
            t = (i + 1) * 10
            p = plan(f'p_{i}', anchor=t, ready=t, expire=t + 5, evidence=f'e_{i}')
            f.tick(t, p_prepare=0.9, p_applicable=0.9, imu_confirm=True, lead=0,
                   plan=p, evidence_id=f'e_{i}', evidence_time=t, withdraw=(i % 3 == 0))
        self.assertLessEqual(len(f.seen), 64)
        self.assertLessEqual(len(f.revoked), 64)

    def test_r2_6_missing_evidence_time_remains_none_and_blocks_recovery(self):
        """Round 2 Regression #6: omitted evidence_time_ns stays None and MUST block recovery."""
        f = PrepareConfirmWithdrawRecoverFSM()
        kwargs = dict(p_prepare=1., p_applicable=1., imu_confirm=True, lead=0)
        c = np.zeros((2, 4, 2, 4)); c[..., 0] = .5; c[..., 1] = 3.
        p0 = CandidatePlan(
            'p0', 0, 0, 1000,
            np.array([0, 400, 700, 1000], dtype=np.int64),
            c, 'old_ev', evidence_time_ns=0,
        )
        self.assertEqual(f.tick(5, plan=p0, **kwargs).state, GateState.ACTIVE)
        self.assertEqual(f.tick(10, plan=p0, withdraw=True, **kwargs).state, GateState.WITHDRAW)
        self.assertEqual(f.tick(11).state, GateState.RECOVER)

        # Omit evidence_time_ns -> MUST stay None (never silently filled with t_anchor=12)
        unknown_ev_plan = CandidatePlan(
            'p_unknown', 12, 12, 1000,
            np.array([12, 400, 700, 1000], dtype=np.int64),
            c, 'old_ev',
        )
        self.assertIsNone(unknown_ev_plan.evidence_time_ns)
        d = f.tick(12, plan=unknown_ev_plan, evidence_id='old_ev', evidence_time=12, **kwargs)
        self.assertEqual(d.state, GateState.RECOVER)
        self.assertNotEqual(d.state, GateState.ACTIVE)

        # Explicit post-withdraw evidence_time_ns allows legitimate recovery
        fresh_plan = CandidatePlan(
            'p_fresh', 13, 13, 1000,
            np.array([13, 400, 700, 1000], dtype=np.int64),
            c, 'new_ev', evidence_time_ns=13,
        )
        d_ok = f.tick(13, plan=fresh_plan, evidence_id='new_ev', evidence_time=13, **kwargs)
        self.assertEqual(d_ok.state, GateState.ACTIVE)

    def test_r2_10_fsm_bounded_containers_under_10000_same_id_extensions(self):
        """Round 2 Regression #10: repeated same-ID extensions must not cause unbounded internal growth."""
        from collections import deque
        f = PrepareConfirmWithdrawRecoverFSM(max_tracked_plans=4)
        c = np.zeros((2, 4, 2, 4)); c[..., 0] = .5; c[..., 1] = 3.
        for i in range(1, 10_001):
            t = i * 10
            anchor = t + 100
            expire = anchor + 1_000 + i
            p = CandidatePlan(
                'same_id', anchor, anchor, expire,
                np.array([anchor, anchor + 100, anchor + 200, expire], dtype=np.int64),
                c, f'e_{i}', evidence_time_ns=t,
            )
            f.tick(t, p_prepare=0.9, p_applicable=0.9, imu_confirm=True, lead=0,
                   plan=p, evidence_id=f'e_{i}', evidence_time=t, withdraw=True)
        self.assertLessEqual(len(f.seen), 4)
        self.assertLessEqual(len(f.revoked), 4)
        for attr, val in f.__dict__.items():
            if isinstance(val, (dict, list, set, deque)):
                self.assertLessEqual(
                    len(val), 4,
                    f"FSM internal container {attr!r} grew to {len(val)} (> max_tracked_plans=4)",
                )
