"""The N_x x N_y kernel ``_sq`` of scripts/v13_square.py on a 1 x N_y lattice against exact rational arithmetic with
correct rounding, for the two-relaxation-time collision at Lambda = 1/4 in both forms of the odd part:
"l4"  (v13): sigma_m = fl(2 - omega_-) = fl(omega),  odd part  fl(fl(sigma_m g) - g);
"l4w" (v14): som = fl(omega_-) = fl(2 - omega),      odd part  fl(g - fl(som g))."""
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
import v13_counter as c13  # noqa: E402
import v13_square as sq  # noqa: E402
from test_colx_exact import CX, CY, OPP, rnd  # noqa: E402


def reference(f, nsteps, prec, mode, K, sigma, sigma_m, c45, c15):
    """One 1 x N_y step of ``_sq`` (standard collision, TRT), operation for operation, each exact, rounded once."""
    F = Fraction

    def r(q):
        return rnd(q, prec, mode)

    f = f.copy()
    n = f.shape[-1]
    wc = sigma_m >= 3.0
    som = sigma_m - 4.0
    for _ in range(nsteps):
        g = np.empty_like(f)
        for y in range(n):
            fi = [float(f[i, 0, 0, y]) for i in range(9)]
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
            for i in range(9):
                sp = r(F(1, 2) * F(r(F(neq[i]) + F(neq[OPP[i]]))))
                am = r(F(1, 2) * F(r(F(neq[i]) - F(neq[OPP[i]]))))
                vs = r(F(r(F(sigma) * F(sp))) - F(sp))
                if wc:
                    va = r(F(am) - F(r(F(som) * F(am))))
                else:
                    va = r(F(r(F(sigma_m) * F(am))) - F(am))
                v = r(F(feq[i]) + F(r(F(vs) + F(va))))
                g[i, 0, 0, (y + CY[i]) % n] = v
        f = g
    return f


@pytest.mark.parametrize("prec", ["fp16", "bf16"])
@pytest.mark.parametrize("rounding", ["rne", "rz"])
@pytest.mark.parametrize("rates", ["l4", "l4w"])
@pytest.mark.parametrize("om", [1.5, 1.95, 1.98])
def test_sq_trt_is_correctly_rounded(prec, rounding, rates, om):
    a = sq.SqLat(c13.P("X", "shear", prec, 1, 12, om, 0.01, 1, "std", rates, rounding))
    f0 = a.f.copy()
    a.step(6)
    ref = reference(f0, 6, prec, rounding, a.K, a.sigma, a.sigma_m, a.c45, a.c15)
    assert np.array_equal(a.f, ref), np.argwhere(a.f != ref)[:5]


def test_l4w_constant_is_sigma():
    a = sq.SqLat(c13.P("X", "shear", "bf16", 1, 12, 1.98, 0.01, 1, "std", "l4w", "rne"))
    assert a.sigma_m == 4.0 + a.sigma
