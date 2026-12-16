"""Increment-form MRT collisions of ``_colx`` (coll "imx": dense M^-1; "irb": M^T N^-1 after the division by the
norms; notes/v13-mrt-prereg.md): the standard BGK / TRT scheme in fp64, and correctly rounded operation for operation
against exact rational arithmetic (fp16 / bf16 / fp32, RNE and RZ, BGK- and TRT-equivalent rates)."""
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
from test_colx_exact import CX, CY, rnd  # noqa: E402
from v11_controls import MLL, NLL, ODDK, XCol  # noqa: E402

NONCONS = (1, 2, 4, 6, 7, 8)


def reference(f, nsteps, prec, mode, sigma, sigma_m, MI, coll):
    """``_colx`` coll 3 / 4 (horner, all groups rounded): each operation exact, then rounded once."""
    F = Fraction

    def r(q):
        return rnd(q, prec, mode)

    f = f.copy()
    n = f.shape[-1]
    trt = sigma_m >= 0.0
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
            mom = [0.0] * 9
            for k in NONCONS:
                acc = None
                for i in range(9):
                    if MLL[k, i] != 0:
                        t = int(MLL[k, i]) * F(fi[i])
                        acc = float(t) if acc is None else r(F(acc) + t)
                mom[k] = acc
            R = r(36 + F(m))
            ux, uy = r(F(jx) / F(R)), r(F(jy) / F(R))
            uxx, uyy = r(F(ux) ** 2), r(F(uy) ** 2)
            usq = r(F(uxx) + F(uyy))
            t3 = r(3 * F(r(F(R) * F(usq))))
            meq = [0.0] * 9
            meq[1] = r(F(t3) - 2 * F(m))
            meq[2] = r(F(m) - F(t3))
            meq[7] = r(F(R) * F(r(F(uxx) - F(uyy))))
            meq[8] = r(F(R) * F(r(F(ux) * F(uy))))
            meq[4], meq[6] = -jx, -jy
            rk, bk = [0.0] * 9, [0.0] * 9
            for k in NONCONS:
                s = sigma_m if (trt and ODDK[k] == 1) else sigma
                nk = r(F(mom[k]) - F(meq[k]))
                rk[k] = r(F(r(F(s) * F(nk))) - 2 * F(nk))
                bk[k] = r(F(rk[k]) / int(NLL[k]))
            for i in range(9):
                acc = None
                for k in NONCONS:
                    if MLL[k, i] != 0:
                        t = int(MLL[k, i]) * F(bk[k]) if coll == "irb" else F(r(F(MI[i, k]) * F(rk[k])))
                        acc = float(t) if acc is None else r(F(acc) + t)
                g[i, 0, (y + CY[i]) % n] = r(F(fi[i]) + F(acc))
        f = g
    return f


@pytest.mark.parametrize("prec", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("rounding", ["rne", "rz"])
@pytest.mark.parametrize("coll", ["imx", "irb"])
@pytest.mark.parametrize("om, om_m", [(1.5, None), (1.98, None), (1.9, 0.1)])
def test_increment_mrt_is_correctly_rounded(prec, rounding, coll, om, om_m):
    n, steps = 12, 6
    a = XCol(prec, n, om, 0.01, 1, rounding, "horner", om_m, coll)
    f0 = a.f.copy()
    a.step(steps)
    ref = reference(f0, steps, prec, rounding, a.sigma, a.sigma_m, a.MI, coll)
    assert np.array_equal(a.f, ref), np.argwhere(a.f != ref)[:5]


@pytest.mark.parametrize("coll", ["imx", "irb"])
@pytest.mark.parametrize("om, om_m", [(0.6, None), (1.5, None), (1.98, None), (1.9, 0.1), (1.98, 0.02), (1.2, 1.9)])
def test_increment_mrt_is_the_standard_scheme_in_fp64(coll, om, om_m):
    """With exact M^-1 entries the fp64 run equals the standard BGK / TRT collision (2000 steps, U = 0.05)."""
    s = XCol("fp16", 24, om, 0.05, 1, "fp64", "horner", om_m, "std", init="exact")
    t = XCol("fp16", 24, om, 0.05, 1, "fp64", "horner", om_m, coll, init="exact", exact_mi=True)
    f0 = np.abs(s.f).max()
    for _ in range(20):
        s.step(100)
        t.step(100)
        assert np.abs(s.f - t.f).max() / f0 < 1e-12


@pytest.mark.parametrize("prec", ["fp16", "bf16", "fp32"])
def test_stored_inverse_keeps_conserved_rows(prec):
    """The stored M^-1 (format-rounded) still maps any moment increment to zero density and momentum exactly."""
    a = XCol(prec, 12, 1.9, 0.01, 1, "rne", "horner", None, "imx")
    cx, cy = np.array(CX, float), np.array(CY, float)
    for k in NONCONS:
        col = a.MI[:, k]
        assert col.sum() == 0.0 and (cx * col).sum() == 0.0 and (cy * col).sum() == 0.0, (k, col)
