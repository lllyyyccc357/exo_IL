from dataclasses import dataclass
import numpy as np
from ..contracts import ObservationSnapshot

SCENARIOS = ('left_lead_stair', 'right_lead_stair', 'emergency_stop', 'left_turn',
             'right_turn', 'pass_by', 'visual_occlusion', 'visual_freeze',
             'handheld_withdraw', 'withdraw_recover', 'imu_dropout', 'slow_timeout')


@dataclass(frozen=True)
class SyntheticTrial:
    name: str
    snapshots: tuple
    duration_ns: int
    labels: dict


class SyntheticTrialGenerator:
    """Deterministic SI-valued test signals, not a biomechanical simulator.
    No labels are embedded in the controller dictionary; motion is inferred from
    observed acceleration/gyro by the explicitly named synthetic baseline.
    """
    def __init__(self, seed=7, period_ns=10_000_000):
        self.seed, self.period_ns = seed, period_ns

    def generate(self, name):
        if name not in SCENARIOS:
            raise ValueError(name)
        rng = np.random.default_rng(self.seed+SCENARIOS.index(name))
        duration = 3_000_000_000
        positive = name not in ('emergency_stop', 'left_turn', 'right_turn', 'pass_by')
        lead = 1 if name == 'right_lead_stair' else 0
        labels = {'scenario': name, 'is_stair': positive,
                  'first_step_ns': 1_000_000_000 if positive else None,
                  'lead': lead if positive else None, 'withdraw_events_ns': [],
                  'stop_turn_intervals_ns': []}
        if name in ('handheld_withdraw', 'withdraw_recover', 'emergency_stop'):
            labels['withdraw_events_ns'] = [1_500_000_000]
            labels['stop_turn_intervals_ns'] = [[1_500_000_000, 2_000_000_000 if name == 'withdraw_recover' else duration]]
        if not positive:
            labels['stop_turn_intervals_ns'] = [[1_000_000_000, duration]]
        snapshots = []
        for t in range(0, duration, self.period_ns):
            moving = positive and t >= 1_000_000_000
            blocked = name in ('handheld_withdraw', 'withdraw_recover', 'emergency_stop') and t >= 1_500_000_000
            if name == 'withdraw_recover' and t >= 2_000_000_000:
                blocked = False
            moving = moving and not blocked
            imu = rng.normal(0, .005, (2, 6)); imu[:, 2] += 9.81
            phase = np.array([(t*1e-9) % 1, (t*1e-9+.5) % 1])
            if moving:
                imu[:, 0] += 2.0
                imu[lead, 0] += .5
                imu[:, 4] += np.sin(2*np.pi*phase)
            if name in ('left_turn', 'right_turn') and t >= 1_000_000_000:
                imu[:, 5] += 2 if name == 'left_turn' else -2
            visual_valid = not (name == 'visual_occlusion' and 700_000_000 <= t < 1_600_000_000)
            visual_sample = min(t, 600_000_000) if name == 'visual_freeze' else t
            controller = {'imu': imu, 'imu_valid': not (name == 'imu_dropout' and t >= 1_500_000_000),
                          'vision_stair_score': .95 if t >= 300_000_000 else .1,
                          'vision_valid': visual_valid, 'vision_sample_ns': visual_sample,
                          'handheld_enable': True, 'withdraw': blocked,
                          'emergency': name == 'emergency_stop' and blocked,
                          'slow_available': not (name == 'slow_timeout' and t >= 1_500_000_000)}
            evaluation = {'phase': phase.tolist(), 'stair_motion': moving}
            snapshots.append(ObservationSnapshot(t, controller, evaluation))
        return SyntheticTrial(name, tuple(snapshots), duration, labels)

    def all(self):
        return [self.generate(name) for name in SCENARIOS]
