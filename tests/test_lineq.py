"""Linear-equilibrium variant of the crossover path (scripts/lineq_crossover.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from lineq_crossover import WINDOWS, compact, ext_jobs, key, s60_jobs, work  # noqa: E402
from lock_cause import LC  # noqa: E402
from theory_lab import Col  # noqa: E402


def test_linear_switch_is_the_lock_cause_linear_equilibrium():
    for prec in ("fp16", "bf16"):
        a = Col(prec, 16, 0.02, tag="K", reps=2, linear=True)
        b = LC(prec, 16, 0.02, tag="K", reps=2, quad=1)
        assert a.c45 == 0.0 and a.c15 == 0.0
        assert np.array_equal(a.f, b.f)
        a.step(100)
        b.step(100)
        assert np.array_equal(a.f, b.f), prec


def test_full_and_linear_share_the_initial_state_and_part_after_one_step():
    a = Col("fp16", 16, 0.02, U=0.04, reps=2, tag="Z")
    b = Col("fp16", 16, 0.02, U=0.04, reps=2, tag="Z", linear=True)
    assert np.array_equal(a.f, b.f)
    a.step(1)
    b.step(1)
    assert not np.array_equal(a.f, b.f)


def test_jobs_pair_every_configuration():
    js = s60_jobs()
    assert len(js) == 120 and len({key(j) for j in js}) == 120
    full = {key({**j, "linear": True}) for j in js if not j["linear"]}
    assert full == {key(j) for j in js if j["linear"]}
    assert {j["prec"] for j in ext_jobs()} == {"fp16", "bf16"}


def test_linear_rate_uses_its_own_fp64_reference():
    j = {"set": "EXT", "tag": "E", "prec": "bf16", "n": 8, "nu": 0.1, "U": 0.01, "linear": True}
    r = work(j)
    q = work({**j, "linear": False})
    assert len(r["r64"]) == len(WINDOWS)
    # u^2 terms are even in c_x, so they cancel from J_x of the shear wave: same exact decay rate
    assert abs(r["r64"][0] / q["r64"][0] - 1) < 1e-12
    c = compact(r)
    assert c["finite"] == 16 and -1.5 < c["beta"] < 0.5
