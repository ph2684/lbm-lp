"""``v13_drift_kernel._colz`` (finer masks, compensated store) is bit-identical to ``v11_controls._colx`` for the coarse
masks, every collision, rate set, equilibrium variant, format and rounding; the fine groups add up to EQ; the
compensated store keeps the node's j_y of the unrounded values up to the rounding of G_2 and G_4."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import v11_controls as vc  # noqa: E402
from v13_drift import ZCol  # noqa: E402
from v13_drift_kernel import CST, DIV, PR, SUM, U2  # noqa: E402

CASES = [(c, v) for c in ("std", "proj", "mrt", "imx", "irb") for v in ("horner", "linear")] + \
    [("std", "split"), ("proj", "split")]


def pair(prec, coll, variant, om_m, rounding, mask=vc.ALLM):
    kw = dict(variant=variant, om_m=om_m, coll=coll, salt="t14", mask=mask)
    a = vc.XCol(prec, 12, 1.9, 0.08, 3, rounding, **kw)
    b = ZCol(prec, 12, 1.9, 0.08, 3, rounding, **kw)
    return a, b


@pytest.mark.parametrize("prec", ["fp16", "bf16"])
@pytest.mark.parametrize("rounding", ["sr", "rz", "rne"])
@pytest.mark.parametrize("coll, variant", CASES)
@pytest.mark.parametrize("om_m", [None, 0.1])
def test_steps_identical(prec, rounding, coll, variant, om_m):
    a, b = pair(prec, coll, variant, om_m, rounding)
    a.step(40)
    b.step(40)
    assert np.array_equal(a.f, b.f)
    assert np.array_equal(a.st, b.st)


@pytest.mark.parametrize("coll, variant", CASES)
@pytest.mark.parametrize("mask", [1, 2, 4, 3, 5, 6])
def test_masks_identical(coll, variant, mask):
    a, b = pair("bf16", coll, variant, None, "sr", mask)
    for c in (a, b):
        c._kst = np.array([12345], dtype=np.uint64)
    Fa = np.ascontiguousarray(np.repeat(a.f, 7, axis=1))
    Fb = Fa.copy()
    a.kernel_one(Fa, 1, vc._FMT["bf16"])
    b.kernel_one(Fb, 1, vc._FMT["bf16"])
    assert np.array_equal(Fa, Fb)
    b.mask = SUM | DIV | U2 | PR | (mask & 6)
    Fc = np.ascontiguousarray(np.repeat(a.f, 7, axis=1))
    b._kst = np.array([12345], dtype=np.uint64)
    b.kernel_one(Fc, 1, vc._FMT["bf16"])
    if mask & 1:
        assert np.array_equal(Fa, Fc)


@pytest.mark.parametrize("coll", ["std", "proj", "irb"])
def test_compensated_store(coll):
    a = ZCol("bf16", 12, 1.9, 0.08, 1, "sr", coll=coll, salt="t14", mask=4 | CST)
    E = a.f.copy()
    a._kst = np.array([7], dtype=np.uint64)
    a.kernel_one(E, 0, vc.F64)
    F = np.ascontiguousarray(np.repeat(a.f, 64, axis=1))
    a.kernel_one(F, 1, vc._FMT["bf16"])
    jy = lambda f: (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]).sum(-1)  # noqa: E731
    jx = lambda f: (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]).sum(-1)  # noqa: E731
    G = np.ascontiguousarray(np.repeat(a.f, 64, axis=1))
    a.mask = 4
    a.kernel_one(G, 1, vc._FMT["bf16"])
    vy_c, vy = np.var(jy(F) - jy(E)[0]), np.var(jy(G) - jy(E)[0])
    vx_c, vx = np.var(jx(F) - jx(E)[0]), np.var(jx(G) - jx(E)[0])
    assert vy_c < 0.2 * vy
    assert 0.5 < vx_c / vx < 2.0
