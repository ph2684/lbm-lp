"""The column kernel ``_colx`` of scripts/v11_controls.py against exact rational arithmetic with correct rounding
(standard and projected collisions, BGK and TRT, RNE and RZ, fp16 / bf16 / fp32)."""
import math
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from v11_controls import XCol  # noqa: E402

P_EMIN = {"fp16": (11, -14), "bf16": (8, -126), "fp32": (24, -126)}
CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
OPP = (0, 3, 4, 1, 2, 7, 8, 5, 6)


def rnd(q, prec, mode):
    """Correctly rounded value of the rational q (mode "rne" or "rz"); subnormals included, no overflow."""
    if q == 0:
        return 0.0
    p, emin = P_EMIN[prec]
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    quantum = Fraction(2) ** (max(e, emin) - p + 1)
    x = a / quantum
    n = math.floor(x)
    if mode == "rne" and (x - n > Fraction(1, 2) or (x - n == Fraction(1, 2) and n % 2 == 1)):
        n += 1
    return math.copysign(float(n * quantum), q)


def reference(f, nsteps, prec, mode, K, sigma, sigma_m, c45, c15, proj):
    """``_colx`` (horner, all groups rounded) operation for operation, each operation exact, then rounded once."""
    F = Fraction

    def r(q):
        return rnd(q, prec, mode)

    f = f.copy()
    n = f.shape[-1]
    trt = sigma_m >= 0.0
    kb = 2 if proj else 1
    for _ in range(nsteps):
        g = np.empty_like(f)
        for y in range(n):
            fi = [float(f[i, 0, y]) for i in range(9)]
            m = fi[0]
            for i in range(1, 9):
                m = r(F(m) + F(fi[i]))
            jx, jy = fi[1], fi[2]
            for k in (3, 5, 6, 7, 8):
                jx = r(F(jx) + CX[k] * F(fi[k]))
            for k in (4, 5, 6, 7, 8):
                jy = r(F(jy) + CY[k] * F(fi[k]))
            R = r(36 + F(m))
            drho = r(F(m) / 36)
            rho = r(F(R) / 36)
            ux, uy = r(F(jx) / F(R)), r(F(jy) / F(R))
            usq = r(F(r(F(ux) ** 2)) + F(r(F(uy) ** 2)))
            b = r(F(c15) * F(usq))
            feq, neq = [0.0] * 9, [0.0] * 9
            for i in range(9):
                if CX[i] == 0 or CY[i] == 0:
                    c = float(CX[i] * F(ux) + CY[i] * F(uy))
                else:
                    c = r(CX[i] * F(ux) + CY[i] * F(uy))
                a = r(F(r(F(c45) * F(c))) + 3)
                a = r(F(a) * F(c))
                P = r(F(a) - F(b))
                feq[i] = r(F(K[i]) * F(r(F(drho) + F(r(F(rho) * F(P))))))
            for i in range(9):
                neq[i] = r(F(fi[i]) - F(feq[i]))
            if proj:
                dm = neq[0]
                for i in range(1, 9):
                    dm = r(F(dm) + F(neq[i]))
                dx, dy = neq[1], neq[2]
                for k in (3, 5, 6, 7, 8):
                    dx = r(F(dx) + CX[k] * F(neq[k]))
                for k in (4, 5, 6, 7, 8):
                    dy = r(F(dy) + CY[k] * F(neq[k]))
                pm, px, py = r(F(dm) / 36), r(F(dx) / 12), r(F(dy) / 12)
                new = [0.0] * 9
                for i in range(9):
                    if CX[i] == 0 or CY[i] == 0:
                        cp = float(CX[i] * F(px) + CY[i] * F(py))
                    else:
                        cp = r(CX[i] * F(px) + CY[i] * F(py))
                    new[i] = r(F(neq[i]) - F(r(F(K[i]) * F(r(F(pm) + F(cp))))))
                neq, feq = new, fi
            for i in range(9):
                if trt:
                    sp = r(F(1, 2) * F(r(F(neq[i]) + F(neq[OPP[i]]))))
                    am = r(F(1, 2) * F(r(F(neq[i]) - F(neq[OPP[i]]))))
                    vs = r(F(r(F(sigma) * F(sp))) - kb * F(sp))
                    va = r(F(r(F(sigma_m) * F(am))) - kb * F(am))
                    v = r(F(feq[i]) + F(r(F(vs) + F(va))))
                else:
                    v = r(F(r(F(sigma) * F(neq[i]))) - kb * F(neq[i]))
                    v = r(F(feq[i]) + F(v))
                g[i, 0, (y + CY[i]) % n] = v
        f = g
    return f


@pytest.mark.parametrize("prec", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("rounding", ["rne", "rz"])
@pytest.mark.parametrize("coll", ["std", "proj"])
@pytest.mark.parametrize("om, om_m", [(1.5, None), (1.9, None), (1.5, 0.6)])
def test_colx_is_correctly_rounded(prec, rounding, coll, om, om_m):
    n, steps = 12, 6
    a = XCol(prec, n, om, 0.01, 1, rounding, "horner", om_m, coll)
    f0 = a.f.copy()
    a.step(steps)
    ref = reference(f0, steps, prec, rounding, a.K, a.sigma, a.sigma_m, a.c45, a.c15, coll == "proj")
    assert np.array_equal(a.f, ref), np.argwhere(a.f != ref)[:5]
