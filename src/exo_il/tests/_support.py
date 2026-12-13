import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from exo_il.contracts import CandidatePlan


def plan(key='p1', anchor=0, ready=10, expire=1000, evidence='e1'):
    p = np.zeros((2, 4, 2, 4)); p[..., 0] = .5; p[..., 1] = 3
    return CandidatePlan(key, anchor, ready, expire,
                         np.array([anchor, anchor+1000, anchor+2000, anchor+3000], dtype=np.int64), p, evidence)
