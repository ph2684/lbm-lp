"""D2Q9 on 1 x N nodes in exact rational arithmetic: the level moments of the populations with c_y = 0, +1, -1,
g = sum_cx f (mass group), h = sum_cx c_x f (the scalar j_x), p = sum_cx c_x^2 f, under the collisions of the paper.

Statements tested (exact, Fractions):
1. g^eq is the D1Q3 isothermal equilibrium in (rho, u_y), free of u_x; h^eq = w_cy j_x (1 + 3 c_y u_y).
2. BGK, the projected collision, increment-form MRT with every rate omega, and TRT with omega_- != omega: g evolves
   on its own (a D1Q3 fluid), h is driven by g only through rho and u_y (a D1Q3 scalar advected by u_y), p feeds
   nothing back.  For BGK, g and h follow the explicit D1Q3 updates; for TRT, h is a D1Q3 two-rate update whose flux
   relaxes at omega and whose c_y-even part at omega_-, while g follows D1Q3 BGK (its c_y-odd non-equilibrium is zero).
3. MRT in the Lallemand-Luo basis with s_e != s_nu: h still evolves without p, but p enters the non-conserved moment
   sum c_y^2 f of g with weight (s_e - s_nu)/2, so the D1Q3 fluid is no longer autonomous.
"""
import os
import random
import sys
from fractions import Fraction as Fr

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from v11_controls import MLL  # noqa: E402

CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
OPP = (0, 3, 4, 1, 2, 7, 8, 5, 6)
W = (Fr(4, 9),) + (Fr(1, 9),) * 4 + (Fr(1, 36),) * 4
LEVELS = (0, 1, -1)
WD1 = {0: Fr(2, 3), 1: Fr(1, 6), -1: Fr(1, 6)}
M = [[Fr(int(v)) for v in row] for row in MLL]
NM = [sum(v * v for v in row) for row in M]
IDX = {(CX[i], CY[i]): i for i in range(9)}


def feq(rho, ux, uy):
    out = []
    for i in range(9):
        cu = CX[i] * ux + CY[i] * uy
        out.append(W[i] * rho * (1 + 3 * cu + Fr(9, 2) * cu * cu - Fr(3, 2) * (ux * ux + uy * uy)))
    return out


def moments(f):
    rho = sum(f)
    return rho, sum(CX[i] * f[i] for i in range(9)) / rho, sum(CY[i] * f[i] for i in range(9)) / rho


def bgk(f, om, om_m=None):
    e = feq(*moments(f))
    return [e[i] + (1 - om) * (f[i] - e[i]) for i in range(9)]


def trt(f, om, om_m):
    e = feq(*moments(f))
    n = [f[i] - e[i] for i in range(9)]
    return [e[i] + (1 - om) * (n[i] + n[OPP[i]]) / 2 + (1 - om_m) * (n[i] - n[OPP[i]]) / 2 for i in range(9)]


def proj(f, om, om_m=None):
    e = feq(*moments(f))
    n = [f[i] - e[i] for i in range(9)]
    dm, dx, dy = sum(n), sum(CX[i] * n[i] for i in range(9)), sum(CY[i] * n[i] for i in range(9))
    n2 = [n[i] - 36 * W[i] * (dm / 36 + (CX[i] * dx + CY[i] * dy) / 12) for i in range(9)]
    return [f[i] - om * n2[i] for i in range(9)]


def mrt(f, rates):
    """Increment-form MRT (Lallemand-Luo); rates for the moments e, eps, q_x, q_y, p_xx, p_xy (k = 1, 2, 4, 6, 7, 8)."""
    meq = [sum(M[k][i] * v for i, v in enumerate(feq(*moments(f)))) for k in range(9)]
    m = [sum(M[k][i] * f[i] for i in range(9)) for k in range(9)]
    r = [Fr(0)] * 9
    for k, s in zip((1, 2, 4, 6, 7, 8), rates):
        r[k] = -s * (m[k] - meq[k])
    return [f[i] + sum(M[k][i] * r[k] / NM[k] for k in range(9)) for i in range(9)]


def step(F, coll):
    """Collide every node, stream along y (N_x = 1, so c_x moves nothing)."""
    n = len(F[0])
    post = [coll([F[i][y] for i in range(9)]) for y in range(n)]
    return [[post[(y - CY[i]) % n][i] for y in range(n)] for i in range(9)]


def levels(F, y):
    """(g, h, p) per level c_y = 0, +1, -1 at node y."""
    out = {}
    for cy in LEVELS:
        v = {cx: F[IDX[(cx, cy)]][y] for cx in (-1, 0, 1)}
        out[cy] = (v[-1] + v[0] + v[1], v[1] - v[-1], v[1] + v[-1])
    return out


def group(F, which):
    return [[levels(F, y)[cy][which] for cy in LEVELS] for y in range(len(F[0]))]


def perturb(F, rng, dh, dp):
    """Change h and/or p at every node and level, g unchanged: f_0 -= dp, f_+-1 += (dp +- dh)/2."""
    G = [row[:] for row in F]
    for y in range(len(F[0])):
        for cy in LEVELS:
            a = Fr(rng.randint(-50, 50), 4096) if dh else Fr(0)
            b = Fr(rng.randint(-50, 50), 4096) if dp else Fr(0)
            G[IDX[(0, cy)]][y] -= b
            G[IDX[(1, cy)]][y] += (b + a) / 2
            G[IDX[(-1, cy)]][y] += (b - a) / 2
    return G


def state(rng, n):
    """Equilibrium of a random rational (rho, u) per node plus a random rational non-equilibrium part."""
    F = [[None] * n for _ in range(9)]
    for y in range(n):
        rho = 1 + Fr(rng.randint(-40, 40), 1024)
        e = feq(rho, Fr(rng.randint(-90, 90), 1024), Fr(rng.randint(-90, 90), 1024))
        for i in range(9):
            F[i][y] = e[i] + Fr(rng.randint(-20, 20), 8192)
    return F


OM, OMM = Fr(19, 10), Fr(3, 10)
COLLS = {
    "bgk": lambda f: bgk(f, OM),
    "trt": lambda f: trt(f, OM, OMM),
    "proj": lambda f: proj(f, OM),
    "mrt_equal": lambda f: mrt(f, (OM,) * 6),
    "mrt_odd_rate": lambda f: mrt(f, (OM, OM, OMM, OMM, OM, OM)),  # q_x, q_y at omega_- (the "l4" rates)
}


def test_equilibrium_groups():
    rng = random.Random(1)
    for _ in range(20):
        rho = 1 + Fr(rng.randint(-40, 40), 1024)
        ux, uy = Fr(rng.randint(-90, 90), 1024), Fr(rng.randint(-90, 90), 1024)
        e = feq(rho, ux, uy)
        lv = levels([[v] for v in e], 0)
        for cy in LEVELS:
            assert lv[cy][0] == WD1[cy] * rho * (1 + 3 * cy * uy + Fr(9, 2) * cy * cy * uy * uy - Fr(3, 2) * uy * uy)
            assert lv[cy][1] == WD1[cy] * rho * ux * (1 + 3 * cy * uy)


@pytest.mark.parametrize("name", list(COLLS))
def test_groups_separate(name):
    """g is unchanged by any change of h and p; h is unchanged by any change of p (three steps)."""
    rng = random.Random(7)
    coll = COLLS[name]
    F = state(rng, 5)
    Fh = perturb(F, rng, dh=True, dp=True)
    Fp = perturb(F, rng, dh=False, dp=True)
    for _ in range(3):
        F, Fh, Fp = step(F, coll), step(Fh, coll), step(Fp, coll)
        assert group(Fh, 0) == group(F, 0)
        assert group(Fp, 1) == group(F, 1)


def test_mrt_unequal_even_rates_couple_p_into_g():
    """s_e != s_nu: p enters g with weight (s_e - s_nu)/2; h stays separate."""
    rng = random.Random(11)
    se, snu = Fr(17, 10), OM
    coll = lambda f: mrt(f, (se, OM, OM, OM, snu, snu))  # noqa: E731
    F = state(rng, 5)
    Fp = perturb(F, rng, dh=False, dp=True)
    a, b = step(F, coll), step(Fp, coll)
    assert group(b, 1) == group(a, 1)
    assert group(b, 0) != group(a, 0)
    # one node, collision only: change of sum c_y^2 f* against the formula
    f = [F[i][0] for i in range(9)]
    for _ in range(5):
        dp = Fr(rng.randint(1, 50), 4096)
        fp = [f[i] - dp if i == 0 else f[i] for i in range(9)]  # g unchanged, p of level 0 raised by dp
        fp[IDX[(1, 0)]] += dp / 2
        fp[IDX[(-1, 0)]] += dp / 2
        y2 = lambda v: sum(CY[i] ** 2 * v[i] for i in range(9))  # noqa: E731
        d = y2(coll(fp)) - y2(coll(f))
        assert d == -(se - snu) / 2 * dp


def test_bgk_and_trt_are_d1q3_updates():
    """Collision only, one node: g follows D1Q3 BGK at omega; h follows the D1Q3 two-rate update (flux at omega,
    c_y-even part at omega_-; omega_- = omega for BGK)."""
    rng = random.Random(3)
    for coll, om_m in ((lambda f: bgk(f, OM), OM), (lambda f: trt(f, OM, OMM), OMM)):
        for _ in range(10):
            F = state(rng, 1)
            f = [F[i][0] for i in range(9)]
            rho, ux, uy = moments(f)
            lv, lv2 = levels([[v] for v in f], 0), levels([[v] for v in coll(f)], 0)
            for cy in LEVELS:
                geq = WD1[cy] * rho * (1 + 3 * cy * uy + Fr(9, 2) * cy * cy * uy * uy - Fr(3, 2) * uy * uy)
                assert lv2[cy][0] == geq + (1 - OM) * (lv[cy][0] - geq)
            heq = {cy: WD1[cy] * rho * ux * (1 + 3 * cy * uy) for cy in LEVELS}
            n = {cy: lv[cy][1] - heq[cy] for cy in LEVELS}
            for cy in LEVELS:
                even, odd = (n[cy] + n[-cy]) / 2, (n[cy] - n[-cy]) / 2
                assert lv2[cy][1] == heq[cy] + (1 - om_m) * even + (1 - OM) * odd
