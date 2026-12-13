"""Deterministic discrete-event replay. Neural models are separately trainable;
this untrained-data acceptance uses an explicit injectable synthetic baseline.
The policy only receives controller_inputs, never evaluation_labels.
"""
from dataclasses import asdict
from pathlib import Path
import csv
import copy
import heapq
import json
import numpy as np
from ..config import Config
from ..contracts import CandidatePlan, SensorPacket, FeaturePacket
from ..timing.clock import VirtualClock
from ..timing.readiness import ReadinessLedger
from ..control.state_machine import PrepareConfirmWithdrawRecoverFSM
from ..control.safety import IndependentSafetyLayer
from ..control.decoder import AssistanceDecoder
from ..evaluation.metrics import MatchedApproachEvaluator


class SyntheticBaselinePolicy:
    """Fixture-specific acceleration classifier; NOT pretrained or validated on people."""
    def fast(self, inputs, t_now):
        imu = inputs['imu']
        confirm = bool(inputs['imu_valid'] and np.min(imu[:, 0]) > 1 and np.max(abs(imu[:, 5])) < 1)
        return {'confirm': confirm, 'lead': int(np.argmax(imu[:, 0])),
                'phase': np.array([(t_now*1e-9) % 1, (t_now*1e-9+.5) % 1])}

    def slow(self, inputs, t_now):
        fresh = inputs['vision_valid'] and 0 <= t_now-inputs['vision_sample_ns'] <= 300_000_000
        prepare = float(inputs['vision_stair_score']) if fresh else 0.
        candidates = np.zeros((2, 4, 2, 4))
        candidates[..., 0] = .8; candidates[..., 1] = 8.
        # Separate lead hypotheses with a bounded phase offset at each knot.
        candidates[0, :, 0, 2] = .05; candidates[1, :, 1, 2] = .05
        candidates[..., 3] = .1
        return {'p_prepare': prepare, 'p_applicable': float(inputs['handheld_enable']), 'candidates': candidates}


class StreamingReplayEngine:
    def __init__(self, config=None, policy=None):
        self.config = config or Config()
        self.policy = policy or SyntheticBaselinePolicy()

    def run(self, trial, output_dir=None, faults=None):
        """faults: [{kind: imu_dropout|slow_timeout|visual_freeze|visual_occlusion|
        emergency|withdraw|nan_command, start_ns: int, end_ns: int}].
        Slow work is captured at launch and published at completion, even between
        fast ticks. Fast tick order: publish completions, ingest, launch, control.
        """
        c = self.config
        clock, ledger = VirtualClock(), ReadinessLedger()
        fsm, safety, decoder = PrepareConfirmWithdrawRecoverFSM(), IndependentSafetyLayer(c), AssistanceDecoder(c.residual_limit_nm)
        queue, trace = [], []
        plan = None; slow = {'p_prepare': 0., 'p_applicable': 0.}
        last_imu = last_slow = None
        last_imu_values = np.zeros((2, 6)); next_slow = 0; serial = 0
        for snap in trial.snapshots:
            now = int(snap.t_now)
            if now % c.fast_period_ns:
                continue
            while queue and queue[0][0] <= now:
                ready, _, candidate, result, feature = heapq.heappop(queue)
                clock.advance_to(ready)
                ledger.require(feature.packet_id, ready)
                plan, slow, last_slow = candidate, result, ready
            clock.advance_to(now)
            inp = dict(snap.controller_inputs)
            nan_command = False
            for fault in faults or []:
                if fault['start_ns'] <= now < fault['end_ns']:
                    kind = fault['kind']
                    if kind == 'imu_dropout': inp['imu_valid'] = False
                    elif kind == 'slow_timeout': inp['slow_available'] = False
                    elif kind == 'visual_freeze': inp['vision_sample_ns'] = fault['start_ns']
                    elif kind == 'visual_occlusion': inp['vision_valid'] = False
                    elif kind in ('emergency', 'withdraw'): inp[kind] = True
                    elif kind == 'nan_command': nan_command = True
                    else: raise ValueError(f"unknown fault: {kind}")
            if inp['imu_valid']:
                last_imu, last_imu_values = now, np.array(inp['imu'], copy=True)
            else:
                inp['imu'] = last_imu_values.copy()
            sensor_id = f'input:{now}'
            ledger.register(SensorPacket(sensor_id, now, now, 'virtual', dict(inp)))
            if now >= next_slow:
                next_slow += c.slow_period_ns
                if inp['slow_available']:
                    approved = ledger.require(sensor_id, now).values
                    result = self.policy.slow(approved, now)
                    ready = now+c.slow_latency_ns
                    vis_valid = bool(approved.get('vision_valid', False))
                    vis_sample_ns = (
                        int(approved['vision_sample_ns'])
                        if vis_valid and 'vision_sample_ns' in approved and approved['vision_sample_ns'] is not None
                        else None
                    )
                    evidence = (
                        f'vision:{vis_sample_ns}'
                        if (vis_valid and vis_sample_ns is not None and vis_sample_ns >= 0)
                        else f'no_vision:{now}'
                    )
                    candidate = CandidatePlan(
                        f'plan:{serial}',
                        now,
                        ready,
                        now+c.plan_lifetime_ns,
                        np.array([now+(i*c.plan_lifetime_ns)//3 for i in range(4)], dtype=np.int64),
                        result['candidates'],
                        evidence,
                        evidence_time_ns=vis_sample_ns,
                        evidence_dependencies=(sensor_id,),
                    )
                    feature = FeaturePacket(f'slow:{serial}', now, ready, 'virtual', result, dependencies=(sensor_id,))
                    ledger.register(feature)
                    heapq.heappush(queue, (ready, serial, candidate, result, feature)); serial += 1
                    # Zero-latency jobs are also available on their launch tick.
                    if ready == now:
                        _, _, plan, slow, feature = heapq.heappop(queue)
                        ledger.require(feature.packet_id, now); last_slow = now
            gait = self.policy.fast(ledger.require(sensor_id, now).values, now)
            imu_stale = last_imu is None or now-last_imu > c.imu_timeout_ns
            slow_stale = last_slow is None or now-last_slow > c.slow_timeout_ns
            decision = fsm.tick(now, p_prepare=slow['p_prepare'], p_applicable=slow['p_applicable'],
                                imu_confirm=gait['confirm'], lead=gait['lead'],
                                evidence_id=plan.evidence_id if plan else '',
                                evidence_time=(
                                    int(plan.evidence_time_ns)
                                    if (plan is not None and plan.evidence_time_ns is not None)
                                    else -1
                                ),
                                plan=plan, withdraw=inp['withdraw'] or imu_stale or slow_stale,
                                fault=inp['emergency'])
            requested = np.zeros(2)
            if decision.plan_id is not None:
                requested = decoder.decode(gait['phase'], plan.parameters(now, decision.lead), decision.gate)
            if nan_command: requested[:] = np.nan
            command = safety.apply(requested, now, last_imu_ns=last_imu, last_slow_ns=last_slow, emergency=inp['emergency'])
            trace.append({'t_now': now, 'dt_ns': min(c.fast_period_ns, trial.duration_ns-now),
                          'state': decision.state.value, 'gate': list(decision.gate), 'plan_id': decision.plan_id,
                          'available_plan_id': plan.plan_id if plan else None,
                          'plan_t_ready': int(plan.t_ready) if plan else None,
                          'plan_t_expire': int(plan.t_expire) if plan else None,
                          'evidence_id': plan.evidence_id if plan else None,
                          'last_imu_ns': last_imu, 'last_slow_ns': last_slow,
                          'lead': decision.lead, 'torque_nm': command.torque_nm.tolist(),
                          'requested_nm': requested.tolist() if np.isfinite(requested).all() else None,
                          'safety_reason': command.reason, 'gate_reason': decision.reason})
        # Injection schedules are evaluation-only ground truth; never supplied to
        # the policy. Preserve sub-tick event times for exact response latency.
        labels = copy.deepcopy(trial.labels)
        for fault in faults or []:
            if fault['kind'] in ('withdraw', 'emergency'):
                labels.setdefault('withdraw_events_ns', []).append(fault['start_ns'])
                labels.setdefault('stop_turn_intervals_ns', []).append([fault['start_ns'], fault['end_ns']])
        labels['withdraw_events_ns'] = sorted(set(labels.get('withdraw_events_ns', [])))
        metrics = MatchedApproachEvaluator().evaluate(trace, labels)
        if output_dir is not None:
            path = Path(output_dir); path.mkdir(parents=True, exist_ok=True)
            with (path/'trace.jsonl').open('w') as f:
                for row in trace: f.write(json.dumps(row, allow_nan=False, sort_keys=True)+'\n')
            with (path/'trace.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(trace[0]) if trace else ['t_now'])
                writer.writeheader(); writer.writerows(trace)
            (path/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
            (path/'manifest.json').write_text(json.dumps({'config': asdict(c), 'scenario': trial.name,
                'policy': type(self.policy).__name__, 'faults': faults or [], 'labels': labels}, indent=2)+'\n')
        return trace, metrics
