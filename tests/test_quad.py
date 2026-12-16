"""Quadratic-term controls of the column kernel (theory_lab.Col(qmode=...), scripts/quad_control.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from lbmlp.precision import get_format, round_nearest  # noqa: E402
from theory_lab import Col  # noqa: E402

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])


def reference_step(c, prec, qmode, lin024=False, mass64=False):
    """One BGK step of the shifted column kernel, vectorised over (R, NY), with RNE from lbmlp.precision."""
    fmt = get_format(prec)
    rd = (lambda x: round_nearest(x, fmt).astype(np.float64)) if qmode != "only" else (lambda x: np.asarray(x))
    rq = lambda x: round_nearest(x, fmt).astype(np.float64)  # noqa: E731
    rmass = (lambda x: np.asarray(x)) if mass64 else rd
    f = c.f.copy()
    m = f[0]
    for i in range(1, 9):
        m = rmass(m + f[i])
    jx = f[1]
    for i, s in ((3, -1), (5, 1), (6, -1), (7, -1), (8, 1)):
        jx = rd(jx + s * f[i])
    jy = f[2]
    for i, s in ((4, -1), (5, 1), (6, 1), (7, -1), (8, -1)):
        jy = rd(jy + s * f[i])
    R = rmass(c.R_ref + m)
    drho = rmass(m / 36.0)
    rho = rmass(R / 36.0)
    ux, uy = rd(jx / R), rd(jy / R)
    post = np.empty_like(f)
    for i in range(9):
        diag = CX[i] != 0 and CY[i] != 0
        cu = rd(CX[i] * ux + CY[i] * uy) if diag else CX[i] * ux + CY[i] * uy
        b = rd(1.5 * rd(rd(ux * ux) + rd(uy * uy)))
        if lin024 and CX[i] == 0:
            P = rd(3.0 * cu)
        elif qmode is None:
            P = rd(rd(rd(rd(4.5 * cu) + 3.0) * cu) - b)
        elif qmode == "split":
            P = rd(rd(3.0 * cu) + rd(rd(rd(4.5 * cu) * cu) - b))
        elif qmode == "exact":
            ce = CX[i] * ux + CY[i] * uy
            P = rd(rd(3.0 * cu) + (4.5 * ce * ce - 1.5 * (ux * ux + uy * uy)))
        else:
            cq = rq(CX[i] * ux + CY[i] * uy) if diag else cu
            Q = rq(rq(rq(4.5 * cq) * cq) - rq(1.5 * rq(rq(ux * ux) + rq(uy * uy))))
            P = 3.0 * cu + Q
        feq = rd(c.K[i] * rd(drho + rd(rho * P)))
        neq = rd(f[i] - feq)
        v = rd(rd(c.sigma * neq) - neq)
        post[i] = np.roll(rd(feq + v), CY[i], axis=-1)
    return post


def test_variants_match_a_vectorised_reference():
    for prec in ("fp16", "bf16"):
        for qmode in ("exact", "only"):
            c = Col(prec, 16, 0.02, U=0.04, reps=3, tag="Z", qmode=qmode)
            c.step(7)  # leave the initial state
            want = reference_step(c, prec, qmode)
            c.step(1)
            assert np.array_equal(c.f, want), (prec, qmode)
        for qmode, lin024, mass64 in ((None, False, False), ("split", False, False), (None, True, False),
                                      (None, False, True), ("exact", True, True)):
            c = Col(prec, 16, 0.02, U=0.04, reps=3, tag="Z", qmode=qmode, lin024=lin024, mass64=mass64)
            c.step(7)
            want = reference_step(c, prec, qmode, lin024, mass64)
            c.step(1)
            assert np.array_equal(c.f, want), (prec, qmode, lin024, mass64)


def test_split_differs_from_full_and_d_e_change_the_run():
    for prec in ("fp16", "bf16"):
        cs = [Col(prec, 16, 0.02, U=0.04, reps=2, tag="Z", **kw) for kw in
              ({}, {"qmode": "split"}, {"lin024": True}, {"mass64": True})]
        for c in cs:
            c.step(20)
        for c in cs[1:]:
            assert not np.array_equal(cs[0].f, c.f)


def test_default_path_untouched_and_variants_share_the_initial_state():
    for prec in ("fp16", "bf16"):
        full = Col(prec, 16, 0.02, U=0.04, reps=2, tag="Z")
        a = Col(prec, 16, 0.02, U=0.04, reps=2, tag="Z", qmode="exact")
        b = Col(prec, 16, 0.02, U=0.04, reps=2, tag="Z", qmode="only")
        lin = Col(prec, 16, 0.02, U=0.04, reps=2, tag="Z", linear=True)
        assert full.qmode == 0 and np.array_equal(full.f, a.f) and np.array_equal(full.f, b.f)
        for c in (full, a, b, lin):
            c.step(3)
        assert not np.array_equal(full.f, a.f) and not np.array_equal(a.f, lin.f)
        fmt = get_format(prec)
        on_grid = lambda x: np.array_equal(round_nearest(x, fmt).astype(np.float64), x)  # noqa: E731
        assert on_grid(a.f) and on_grid(full.f)
        assert not on_grid(b.f)  # (B) stores the populations in fp64


def test_exact_q_restores_the_three_populations_the_linear_equilibrium_zeroes():
    """Shear wave u_x(y): the linear equilibrium has P_0 = P_2 = P_4 = 0; exact Q gives them -1.5 u^2."""
    a = Col("fp16", 16, 0.02, U=0.04, reps=1, tag="Z", qmode="exact")
    lin = Col("fp16", 16, 0.02, U=0.04, reps=1, tag="Z", linear=True)
    for c in (a, lin):
        c.step(50)
    m = lambda c: c.f.sum(0)  # noqa: E731
    # populations 0, 2, 4 relative to their mass share K_i m / 36
    da = np.abs(a.f[[0, 2, 4]] - a.K[[0, 2, 4], None, None] * m(a) / 36).max()
    dl = np.abs(lin.f[[0, 2, 4]] - lin.K[[0, 2, 4], None, None] * m(lin) / 36).max()
    assert da > 4 * dl


def test_only_q_is_close_to_fp64():
    """Only the Q operations rounded: beta near 0 where the full bf16 scheme stagnates (beta about -0.98)."""
    from theory_lab import decay
    r = decay("bf16", 32, 0.1013, qmode="only", reps=4)
    assert abs(r["beta"]) < 0.05
