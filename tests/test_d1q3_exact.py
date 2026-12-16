"""The D1Q3 step of scripts/d1q3_probe.py: exact rational arithmetic conserves mass and momentum, the fp64 kernel keeps
them to roundoff, and the RtN kernel equals the exact operations correctly rounded, bit for bit."""
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import d1q3_probe as d  # noqa: E402
from test_colx_exact import rnd  # noqa: E402


def reference(F, sig, coll, prec):
    """One step of ``d1q3_probe._run`` operation for operation; prec None: exact, else each operation rounded RtN."""
    Q = Fraction
    R_ = (lambda q: q) if prec is None else (lambda q: Q(rnd(q, prec, "rne")))
    s, W0, W1, sg = Q(d.S), Q(d.S) * Q(2, 3), Q(d.S) / 6, Q(sig)
    N = F.shape[1]
    G = [[None] * N for _ in range(3)]
    for x in range(N):
        f0, f1, f2 = (Q(float(F[i, x])) for i in range(3))
        m = R_(R_(f0 + f1) + f2)
        j = R_(f1 - f2)
        R = R_(s + m)
        if coll == 1:
            u = R_(j / R)
            t3 = R_(3 * R_(R * R_(u * u)))
            meq = R_(t3 - m)
            e = R_(R_(-2 * f0 + f1) + f2)
            n = R_(e - meq)
            b = R_(R_(R_(sg * n) - 2 * n) / 6)
            p = (R_(f0 - 2 * b), R_(f1 + b), R_(f2 + b))
        else:
            drho, rho, u = R_(m / s), R_(R / s), R_(j / R)
            b = R_(Q(3, 2) * R_(u * u))
            fe = [R_(W0 * R_(drho + R_(rho * -b)))]
            for c in (1, -1):
                a = R_(R_(R_(Q(9, 2) * c * u) + 3) * (c * u))
                fe.append(R_(W1 * R_(drho + R_(rho * R_(a - b)))))
            p = tuple(R_(fe[i] + R_(R_(sg * R_(fi - fe[i])) - R_(fi - fe[i]))) for i, fi in enumerate((f0, f1, f2)))
        G[0][x], G[1][(x + 1) % N], G[2][(x - 1) % N] = p
    return G


def state(N, prec, U=3e-3):
    F = d.wave(N, U) + np.random.default_rng(N).normal(0, 0.3 * U * d.S, (3, N))
    if prec is None:
        return F
    return d._round_arr(F, d._FMT[prec], 0, np.zeros(1, np.uint64))


@pytest.mark.parametrize("coll", [0, 1])
def test_exact_conserves(coll):
    F = state(12, None)
    G = reference(F, 0.05, coll, None)
    Q = Fraction
    for tot in (lambda A, x: A[0][x] + A[1][x] + A[2][x], lambda A, x: A[1][x] - A[2][x]):
        before = sum(tot([[Q(float(F[i, x])) for x in range(12)] for i in range(3)], x) for x in range(12))
        assert sum(tot(G, x) for x in range(12)) == before


@pytest.mark.parametrize("coll", [0, 1])
def test_fp64_conserves(coll):
    F = state(32, None)[:, None, :].copy()
    M0, J0 = F.sum(), (F[1] - F[2]).sum()
    X = np.zeros(1)
    d._run(F, np.empty_like(F), 2000, d.F64, 0, np.zeros(1, np.uint64), d.S, 0.05, coll, False, d.F64, 0, False, X, X, X)
    scale = np.abs(F).sum()
    assert abs(F.sum() - M0) < 1e-13 * scale
    assert abs((F[1] - F[2]).sum() - J0) < 1e-13 * scale


@pytest.mark.parametrize("prec", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("coll", [0, 1])
def test_rtn_bit_for_bit(prec, coll):
    sig = float(d._round_arr(np.array([0.05]), d._FMT[prec], 0, np.zeros(1, np.uint64))[0])
    F = state(10, prec)
    G = reference(F, sig, coll, prec)
    K = F[:, None, :].copy()
    X = np.zeros(1)
    fm = d._FMT[prec]
    d._run(K, np.empty_like(K), 1, fm, 0, np.zeros(1, np.uint64), d.S, sig, coll, False, fm, 0, False, X, X, X)
    for i in range(3):
        for x in range(10):
            assert K[i, 0, x] == float(G[i][x]), (i, x)

