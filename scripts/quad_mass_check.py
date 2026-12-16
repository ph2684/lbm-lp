"""Column mass drift of the decomposition variants (D breaks sum_i K_i P_i = 0): mean |d M| per step / M_ulp."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theory_lab import Col  # noqa: E402

for prec in ("fp16", "bf16"):
    for kw in ({}, {"linear": True}, {"qmode": "exact"}, {"lin024": True}, {"mass64": True},
               {"qmode": "exact", "lin024": True, "mass64": True}):
        c = Col(prec, 32, 0.0185, U=0.01, reps=4, tag="Z", **kw)
        m0 = c.f.sum(axis=(0, 2))
        c.step(2000)
        m1 = c.f.sum(axis=(0, 2))
        print(prec, kw, "column mass change after 2000 steps (per replica):", np.round(m1 - m0, 6))
