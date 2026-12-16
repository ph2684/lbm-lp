from fractions import Fraction

import numpy as np
import pytest

from lbmlp.precision import FORMATS, Arith, round_scalar, stochastic_round

UINT = {2: np.uint16, 4: np.uint32}


def reference_round(q: Fraction, fmt) -> float:
    """RNE by brute force over the neighbours of a guess, exact distances."""
    g = np.asarray(float(q)).astype(np.float64)
    g = g.astype(fmt.wide).astype(fmt.dtype)
    ut = UINT[fmt.dtype.itemsize]
    cands = []
    for d in (-2, -1, 0, 1, 2):
        b = np.asarray(int(g.view(ut)) + d).astype(ut)
        c = float(b.view(fmt.dtype))
        if np.isfinite(c):
            cands.append((abs(Fraction(c) - q), int(b) % 2, c))
    cands.sort()
    return cands[0][2]


@pytest.mark.parametrize("name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_ops_are_correctly_rounded(name, op):
    fmt = FORMATS[name]
    ar = Arith(name)
    rng = np.random.default_rng(1)
    # random significands over a few binades, both signs, plus near-cancellation pairs
    x = rng.uniform(-4, 4, 400) * 2.0 ** rng.integers(-6, 6, 400)
    y = rng.uniform(-4, 4, 400) * 2.0 ** rng.integers(-6, 6, 400)
    y[:50] = -x[:50] * (1 + rng.uniform(-1e-2, 1e-2, 50))
    a = ar.asarray(x)
    b = ar.asarray(y)
    got = getattr(ar, op)(a, b)
    assert got.dtype == fmt.dtype
    f = {"add": lambda p, q: p + q, "sub": lambda p, q: p - q,
         "mul": lambda p, q: p * q, "div": lambda p, q: p / q}[op]
    for ai, bi, gi in zip(a, b, got):
        exact = f(Fraction(float(ai)), Fraction(float(bi)))
        assert float(gi) == reference_round(exact, fmt)


def test_round_scalar_avoids_double_rounding():
    # 1 + 2**-8 + 2**-30 rounds up in bf16, but fp64 -> fp32 -> bf16 gives 1.
    x = 1 + 2.0 ** -8 + 2.0 ** -30
    assert float(round_scalar(x, "bf16")) == 1 + 2.0 ** -7
    # exact ties go to even
    assert float(round_scalar(1 + 2.0 ** -8, "bf16")) == 1.0
    assert float(round_scalar(1 + 3 * 2.0 ** -8, "bf16")) == 1 + 2.0 ** -6


@pytest.mark.parametrize("name", ["fp16", "bf16"])
def test_bf16_asarray_matches_round_scalar(name):
    ar = Arith(name)
    x = np.array([1 + 2.0 ** -8 + 2.0 ** -30, 1 / 3, -1 / 9, 1e-6])
    assert [float(v) for v in ar.asarray(x)] == [float(round_scalar(v, name)) for v in x]


@pytest.mark.parametrize("name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("x", [1 / 3, -0.1, 3e-6, 1 / 36])
def test_stochastic_rounding_neighbours_and_mean(name, x):
    fmt = FORMATS[name]
    n = 200_000
    r = stochastic_round(np.full(n, x), fmt, np.random.default_rng(0)).astype(np.float64)
    vals = np.unique(r)
    assert len(vals) == 2
    lo, hi = vals
    assert lo < x < hi
    # neighbours: nothing representable strictly between them
    assert float(round_scalar((Fraction(lo) + Fraction(hi)) / 2, name)) in (lo, hi)
    p = (x - lo) / (hi - lo)
    assert abs(r.mean() - x) / (hi - lo) < 5 * np.sqrt(p * (1 - p) / n)


def test_stochastic_rounding_keeps_representable_values():
    fmt = FORMATS["fp16"]
    x = np.array([0.0, 1.0, -0.5, 2.0 ** -24, 65504.0])
    assert np.array_equal(stochastic_round(x, fmt, np.random.default_rng(0)).astype(np.float64), x)


def reference_rz(q: Fraction, fmt) -> float:
    """Largest-magnitude value of ``fmt`` not exceeding |q|, with the sign of q (brute force)."""
    g = np.asarray(float(q)).astype(fmt.dtype)
    ut = UINT[fmt.dtype.itemsize]
    cands = []
    for d in (-2, -1, 0, 1, 2):
        b = np.asarray(int(g.view(ut)) + d).astype(ut)
        c = float(b.view(fmt.dtype))
        if np.isfinite(c) and (c == 0 or (c > 0) == (q > 0)) and abs(Fraction(c)) <= abs(q):
            cands.append((abs(q) - abs(Fraction(c)), c))
    return min(cands)[1]


@pytest.mark.parametrize("name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_rz_ops_truncate_the_exact_result(name, op):
    fmt = FORMATS[name]
    ar = Arith(name, "rz")
    rng = np.random.default_rng(2)
    x = rng.uniform(-4, 4, 400) * 2.0 ** rng.integers(-6, 6, 400)
    y = rng.uniform(-4, 4, 400) * 2.0 ** rng.integers(-6, 6, 400)
    y[:50] = -x[:50] * (1 + rng.uniform(-1e-2, 1e-2, 50))
    if name == "bf16":  # exponent gaps beyond fp64: the fp64 sum is inexact
        y[50:100] = x[50:100] * 2.0 ** -rng.integers(54, 80, 50) * rng.choice([-1, 1], 50)
    a = Arith(name).asarray(x)
    b = Arith(name).asarray(y)
    got = getattr(ar, op)(a, b)
    assert got.dtype == fmt.dtype
    f = {"add": lambda p, q: p + q, "sub": lambda p, q: p - q,
         "mul": lambda p, q: p * q, "div": lambda p, q: p / q}[op]
    for ai, bi, gi in zip(a, b, got):
        exact = f(Fraction(float(ai)), Fraction(float(bi)))
        assert float(gi) == (0.0 if exact == 0 else reference_rz(exact, fmt)), (float(ai), float(bi))


def test_rz_round_keeps_inf_and_saturates_finite():
    ar = Arith("fp16", "rz")
    x = np.array([np.inf, -np.inf, 70000.0, -1e6, 65504.0, 1 + 2.0 ** -11, -(1 + 2.0 ** -11), 2.0 ** -25])
    assert ar.round(x).astype(np.float64).tolist() == [np.inf, -np.inf, 65504.0, -65504.0, 65504.0, 1.0, -1.0, 0.0]
