"""The two parameter-free laws of ``v14_highomega``: the walk sum and the damped noise sum, against closed forms."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import v14_highomega as h  # noqa: E402


def test_walk_constant_D():
    N, D = 24, 3.5
    T = [1, 10, 377]
    v = h.var_theta_series(N, "fp16", [0, 1000], [D, D], T)
    kc = (2 * math.pi / N) * h.EPS["fp16"] / (36.0 * N * N)
    for t, x in zip(T, v):
        assert abs(x / (kc * kc * D * t * (t + 1) * (2 * t + 1) / 6) - 1) < 1e-12


def test_walk_linear_D_brute_force():
    N, T = 12, 250
    ts, D = [0, 100, 400], [1.0, 4.0, 2.0]
    s = np.arange(1, T + 1)
    brute = np.sum(np.interp(s, ts, D) * (T - s + 1.0) ** 2)
    kc = (2 * math.pi / N) * h.EPS["bf16"] / (36.0 * N * N)
    assert abs(h.var_theta_series(N, "bf16", ts, D, [T])[0] / (kc * kc * brute) - 1) < 1e-12


def test_noise_undamped_and_damped():
    N, U, T, r = 8, 0.05, 300, 2.0
    e0 = h.noise_series(N, "bf16", 0.0, U, [0, T], [r, r], [T])[0]
    ex = h.EPS["bf16"] ** 2 * r * T * (N * N - 1) / (1296.0 * N**4) / (U * U / 2)
    assert abs(e0 / ex - 1) < 1e-9
    nu = 1e-3
    q = 2 * math.pi * np.arange(N) / N
    q2 = (4 - 2 * np.cos(q)[:, None] - 2 * np.cos(q)[None, :]).ravel()[1:]
    sat = np.sum((1 - np.exp(-2 * nu * q2 * T)) / (2 * nu * q2))
    exd = h.EPS["bf16"] ** 2 * r * sat / (1296.0 * N**4) / (U * U / 2)
    e1 = h.noise_series(N, "bf16", nu, U, [0, T], [r, r], [T])[0]
    assert abs(e1 / exd - 1) < 1e-4


def test_store_round_matches_rne():
    """Block P: one fp64-arithmetic step then the store pass equals the step followed by an independent RtN."""
    import v13_counter as c13
    j = h.P("bf16", 6, 2e-3, 0.08, 2, "std", "bgk", "rne", 1.0, salt="t") | {"arith": "fp64"}
    a = h.HWLat(j)
    F = a.f.copy()
    a.step(3)
    for _ in range(3):
        a.kernel(F, 1, h.F64, 0, np.zeros(1, np.uint64))
        F = c13._rne_arr(F, h._FMT["bf16"])
    assert np.array_equal(F, a.f)


def test_mom_correct_exact_store():
    """Block Q: with an fp64 store the correction restores the total momentum exactly and leaves the mass."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(9, 3, 5, 7))
    K = np.array([16.0, 4, 4, 4, 4, 1, 1, 1, 1])
    m0, x0, y0 = h.tot(f)
    tx, ty = x0 + rng.normal(size=3), y0 + rng.normal(size=3)
    h._mom_correct(f, (tx - x0) / 35, (ty - y0) / 35, K, h.F64, 0, np.zeros(1, np.uint64))
    m1, x1, y1 = h.tot(f)
    assert np.allclose(x1, tx, atol=1e-12) and np.allclose(y1, ty, atol=1e-12) and np.allclose(m1, m0, atol=1e-12)


def test_column_normalization():
    """N_x = 1: the walk sum uses N_x N_y nodes and the noise sum the N_y modes of a column."""
    N, T, U, r = 16, 120, 0.08, 2.0
    v1 = h.var_theta_series(N, "bf16", [0, T], [r, r], [T], nx=1)[0]
    vN = h.var_theta_series(N, "bf16", [0, T], [r, r], [T])[0]
    assert abs(v1 / vN - N * N) < 1e-9 * N * N
    e = h.noise_series(N, "bf16", 0.0, U, [0, T], [r, r], [T], nx=1)[0]
    ex = h.EPS["bf16"] ** 2 * r * T * (N - 1) / (1296.0 * N**2) / (U * U / 2)
    assert abs(e / ex - 1) < 1e-9


def test_xinv_start_is_x_invariant_and_on_grid():
    j = h.P("bf16", 6, 2e-4, 0.08, 2, "std", "bgk", "rne", 1.0, salt="t") | {"start": "xinv"}
    a = h.HWLat(j)
    assert np.array_equal(a.f, a.f[:, :, :1, :].repeat(6, axis=2))
    import v13_counter as c13
    assert np.array_equal(a.f, c13._rne_arr(a.f, h._FMT["bf16"]))
