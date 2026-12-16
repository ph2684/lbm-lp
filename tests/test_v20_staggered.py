"""D2Q9 on N_x x N_y periodic nodes in exact rational arithmetic: the staggered momenta
G_x = sum_nodes (-1)^(x+t) j_x and G_y = sum_nodes (-1)^(y+t) j_y.

The collision conserves j at every node; streaming multiplies the Fourier component at q = (0, pi) of every population
with c_y = +-1 by -1, and populations with c_y = 0 carry no j_y, so G_y changes sign each step exactly (likewise G_x at
q = (pi, 0)).  Tested: G_x and G_y are conserved to the last digit, for BGK, TRT, the projected collision and
increment-form MRT (every rate omega, and unequal rates), with the full nonlinear equilibrium and with a uniform
correction added to every node, on an even lattice; on an odd lattice the same sums are not conserved; the staggered
mass sum_nodes (-1)^(y+t) rho is not conserved on either.
"""
import os
import random
import sys
from fractions import Fraction as Fr

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v16_groups import CX, CY, W, bgk, mrt, proj, trt  # noqa: E402

OM, OMM = Fr(39, 20), Fr(1, 20)  # omega = 1.95, omega_- = 2 - omega
COLLS = {
    "bgk": lambda f: bgk(f, OM),
    "trt": lambda f: trt(f, OM, OMM),
    "proj": lambda f: proj(f, OM),
    "mrt": lambda f: mrt(f, (OM,) * 6),
    "mrt unequal": lambda f: mrt(f, (Fr(3, 2), Fr(7, 5), OM, OM, OM, OM)),
}


def start(nx, ny, seed):
    rnd = random.Random(seed)
    return [[[W[i] * (1 + Fr(rnd.randint(-40, 40), 400)) for y in range(ny)] for x in range(nx)] for i in range(9)]


def step(F, coll, corr=None):
    nx, ny = len(F[0]), len(F[0][0])
    post = {}
    for x in range(nx):
        for y in range(ny):
            p = coll([F[i][x][y] for i in range(9)])
            if corr is not None:
                p = [p[i] + corr[i] for i in range(9)]
            post[(x, y)] = p
    return [[[post[((x - CX[i]) % nx, (y - CY[i]) % ny)][i] for y in range(ny)] for x in range(nx)] for i in range(9)]


def staggered(F, t):
    nx, ny = len(F[0]), len(F[0][0])
    gx = sum((-1) ** (x + t) * sum(CX[i] * F[i][x][y] for i in range(9)) for x in range(nx) for y in range(ny))
    gy = sum((-1) ** (y + t) * sum(CY[i] * F[i][x][y] for i in range(9)) for x in range(nx) for y in range(ny))
    gm = sum((-1) ** (y + t) * sum(F[i][x][y] for i in range(9)) for x in range(nx) for y in range(ny))
    return gx, gy, gm


@pytest.mark.parametrize("name", sorted(COLLS))
@pytest.mark.parametrize("corr", [False, True])
def test_conserved_on_even_lattice(name, corr):
    F = start(4, 6, 1)
    d = [Fr(1, 997) * W[i] * (1 + CX[i] - 2 * CY[i]) for i in range(9)] if corr else None
    g0 = staggered(F, 0)
    assert g0[0] != 0 and g0[1] != 0
    for t in range(1, 4):
        F = step(F, COLLS[name], d)
        g = staggered(F, t)
        assert g[0] == g0[0] and g[1] == g0[1], (name, t)
        assert g[2] != g0[2]


@pytest.mark.parametrize("name", ["bgk", "mrt"])
def test_not_conserved_on_odd_lattice(name):
    F = start(5, 5, 2)
    g0 = staggered(F, 0)
    F = step(F, COLLS[name])
    g = staggered(F, 1)
    assert g[0] != g0[0] and g[1] != g0[1]
