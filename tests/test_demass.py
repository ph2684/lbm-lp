import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from lock_cause import LC  # noqa: E402
from theory_lab import Col  # noqa: E402


def test_demass_off_is_the_default_kernel():
    a, b = Col("bf16", 16, 0.02, reps=2), Col("bf16", 16, 0.02, reps=2, demass=False)
    a.step(150)
    b.step(150)
    assert np.array_equal(a.f, b.f)


def test_demass_matches_lock_cause_kernel():
    for prec, sc in (("fp16", 10), ("bf16", 0)):
        a = Col(prec, 16, 0.02, tag="K", scale=sc, reps=2, demass=True)
        b = LC(prec, 16, 0.02, tag="K", scale=sc, reps=2, demass=True)
        a.step(200)
        b.step(200)
        assert np.array_equal(a.f, b.f), prec


def test_demass_removes_the_mean_mass_offset():
    for prec in ("fp16", "bf16"):
        d, e = Col(prec, 16, 0.02, reps=4, demass=True), Col(prec, 16, 0.02, reps=4)
        d.step(300)
        e.step(300)
        md, me = np.abs(d.f.sum((0, 2))).max(), np.abs(e.f.sum((0, 2))).max()
        assert md < me, (prec, md, me)
