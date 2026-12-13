import numpy as np


class MatchedApproachEvaluator:
    """Trace commands are zero-order holds on [t_now, t_now+dt_ns).
    First step error = first ACTIVE time minus labeled first step (signed).
    Preparation lead = labeled first step minus first PREPARE/ACTIVE time.
    Withdrawal stages = intent->gate zero and gate zero->|tau|<=epsilon.
    Missing endpoints yield None, never an artificial zero latency.
    """
    def __init__(self, zero_threshold_nm=1e-6):
        self.zero_threshold_nm = zero_threshold_nm

    def evaluate(self, trace, labels):
        active = [r['t_now'] for r in trace if r['state'] == 'ACTIVE']
        prepare = [r['t_now'] for r in trace if r['state'] in ('PREPARE', 'ACTIVE')]
        step = labels.get('first_step_ns')
        withdrawals = []
        events = labels.get('withdraw_events_ns', [])
        for i, event in enumerate(events):
            end = events[i+1] if i+1 < len(events) else float('inf')
            eligible = [r for r in trace if event <= r['t_now'] < end]
            gate = next((r['t_now'] for r in eligible if not any(r['gate'])), None)
            zero = next((r['t_now'] for r in eligible if gate is not None and r['t_now'] >= gate
                         and max(abs(v) for v in r['torque_nm']) <= self.zero_threshold_nm), None)
            withdrawals.append({'event_ns': event, 'intent_to_gate_ns': None if gate is None else gate-event,
                                'gate_to_zero_ns': None if zero is None else zero-gate,
                                'total_ns': None if zero is None else zero-event})
        # Merge intervals so overlapping annotations never double count torque.
        intervals = []
        for start, end in sorted(labels.get('stop_turn_intervals_ns', [])):
            if end < start:
                raise ValueError("reversed evaluation interval")
            if intervals and start <= intervals[-1][1]:
                intervals[-1][1] = max(end, intervals[-1][1])
            else:
                intervals.append([start, end])
        integral = 0.
        for r in trace:
            start, end = r['t_now'], r['t_now']+r['dt_ns']
            for lo, hi in intervals:
                overlap = max(0, min(end, hi)-max(start, lo))*1e-9
                integral += sum(abs(v) for v in r['torque_nm'])*overlap
        return {'first_step_error_ns': None if step is None or not active else active[0]-step,
                'prepare_lead_ns': None if step is None or not prepare else step-prepare[0],
                'missed_first_step': bool(step is not None and not active),
                'non_stair_false_trigger': bool(not labels['is_stair'] and active),
                'withdrawal': withdrawals, 'unexpected_abs_torque_nm_s': integral,
                'peak_abs_torque_nm': max((max(abs(v) for v in r['torque_nm']) for r in trace), default=0.)}

    def aggregate(self, results, labels):
        negatives = [name for name, lab in labels.items() if not lab['is_stair']]
        errors = [r['first_step_error_ns'] for r in results.values() if r['first_step_error_ns'] is not None]
        return {'trial_count': len(results), 'non_stair_trial_count': len(negatives),
                'non_stair_false_trigger_rate': sum(results[n]['non_stair_false_trigger'] for n in negatives)/len(negatives) if negatives else None,
                'mean_abs_first_step_error_ns': float(np.mean(np.abs(errors))) if errors else None,
                'missed_first_steps': sum(r['missed_first_step'] for r in results.values()),
                'unexpected_abs_torque_nm_s': sum(r['unexpected_abs_torque_nm_s'] for r in results.values())}
