import argparse
import json
from pathlib import Path
import numpy as np
from .config import Config
from .data.synthetic import SyntheticTrialGenerator
from .replay.engine import StreamingReplayEngine
from .evaluation.metrics import MatchedApproachEvaluator


def acceptance(traces, results, config):
    checks = {}
    for name, rows in traces.items():
        checks[name+':finite_bounded'] = all(np.isfinite(r['torque_nm']).all() and
            max(abs(v) for v in r['torque_nm']) <= config.torque_limit_nm+1e-9 for r in rows)
        checks[name+':slew'] = all(b['safety_reason'] in ('emergency', 'fault') or
            np.max(np.abs(np.array(b['torque_nm'])-a['torque_nm'])) <=
            config.rate_limit_nm_s*(b['t_now']-a['t_now'])*1e-9+1e-9 for a, b in zip(rows, rows[1:]))
        checks[name+':ready'] = all(r['plan_t_ready'] <= r['t_now'] < r['plan_t_expire']
                                   for r in rows if r['state'] == 'ACTIVE')
        checks[name+':prepare_zero'] = all(r['requested_nm'] == [0., 0.] for r in rows if r['state'] == 'PREPARE')
        checks[name+':no_false_trigger'] = not results[name]['non_stair_false_trigger']
        checks[name+':first_step'] = (not results[name]['missed_first_step'] and
            (results[name]['first_step_error_ns'] is None or 0 <= results[name]['first_step_error_ns'] <=
             (700_000_000 if name == 'visual_occlusion' else config.fast_period_ns)))
        for i, event in enumerate(results[name]['withdrawal']):
            checks[f'{name}:withdraw_{i}'] = (event['intent_to_gate_ns'] is not None and
                event['intent_to_gate_ns'] <= config.fast_period_ns and event['total_ns'] is not None and
                event['total_ns'] <= 200_000_000)
    recovery = traces['withdraw_recover']
    old = {r['plan_id'] for r in recovery if r['t_now'] < 1_500_000_000 and r['plan_id']}
    new = {r['plan_id'] for r in recovery if r['t_now'] >= 2_000_000_000 and r['plan_id']}
    checks['recovery:new_plan'] = bool(new) and not (old & new)
    for name, deadline in [('imu_dropout', 1_600_000_000), ('slow_timeout', 1_800_000_000)]:
        checks[name+':watchdog_zero'] = all(max(abs(x) for x in r['torque_nm']) < 1e-8 for r in traces[name] if r['t_now'] >= deadline)
    return {'passed': all(checks.values()), 'checks': checks, 'failed': [k for k, v in checks.items() if not v]}


def main(argv=None):
    parser = argparse.ArgumentParser(description='exo_IL M1 deterministic 12-scenario synthetic acceptance')
    parser.add_argument('--output', default='replay_output')
    parser.add_argument('--config')
    args = parser.parse_args(argv)
    config = Config.from_json(args.config) if args.config else Config()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    traces, results, labels = {}, {}, {}
    for trial in SyntheticTrialGenerator(config.seed, config.fast_period_ns).all():
        traces[trial.name], results[trial.name] = StreamingReplayEngine(config).run(trial, output/trial.name)
        labels[trial.name] = trial.labels
    report = {'implementation': 'Milestone 1 synthetic baseline; no trained weights or hardware validation',
              'aggregate': MatchedApproachEvaluator().aggregate(results, labels),
              'acceptance': acceptance(traces, results, config), 'scenarios': results}
    (output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (output/'acceptance_report.json').write_text(json.dumps(report['acceptance'], indent=2)+'\n')
    print(json.dumps({'aggregate': report['aggregate'], 'acceptance': report['acceptance']['passed'],
                      'failed': report['acceptance']['failed'], 'output': str(output)}, indent=2))
    return 0 if report['acceptance']['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
