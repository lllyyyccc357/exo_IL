from dataclasses import dataclass
import random


@dataclass(frozen=True)
class TrialKey:
    subject: str
    scene: str
    trial: str


class SubjectSceneSplitter:
    """Split connected components of shared subjects/scenes/trials.
    This strong policy prevents overlap in ANY axis. Fully crossed datasets may
    form one component; fail explicitly instead of claiming a leakage-free split.
    """
    def split(self, records, ratios=(.6, .2, .2), seed=7):
        if len(ratios) != 3 or any(x <= 0 for x in ratios) or abs(sum(ratios)-1) > 1e-8:
            raise ValueError("three positive ratios summing to one required")
        records = list(records)
        parent = list(range(len(records)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        seen = {}
        for i, record in enumerate(records):
            for axis in ('subject', 'scene', 'trial'):
                key = (axis, getattr(record, axis))
                if key in seen:
                    parent[root(i)] = root(seen[key])
                seen[key] = i
        groups = {}
        for i, r in enumerate(records):
            groups.setdefault(root(i), []).append(r)
        groups = list(groups.values())
        if len(groups) < 3:
            raise ValueError("fewer than three independent subject/scene/trial components")
        random.Random(seed).shuffle(groups)
        groups.sort(key=len, reverse=True)
        out = {k: [] for k in ('train', 'validation', 'test')}
        names = list(out)
        for i, group in enumerate(groups):
            choice = i if i < 3 else min(range(3), key=lambda j: len(out[names[j]])/(len(records)*ratios[j]))
            out[names[choice]].extend(group)
        self.validate(out)
        return out

    @staticmethod
    def validate(splits):
        names = list(splits)
        for i, name in enumerate(names):
            for other in names[i+1:]:
                for axis in ('subject', 'scene', 'trial'):
                    if {getattr(x, axis) for x in splits[name]} & {getattr(x, axis) for x in splits[other]}:
                        raise ValueError(f"{axis} leakage between {name} and {other}")
        return True
