import numpy as np
import pytest

from lbmlp.d2q9 import D2Q9, Config
from lbmlp.fast import Fast
from lbmlp.flows import Case
from lbmlp.predict import nu_of_omega

CFGS = [Config("fp64"), Config("fp32"), Config("fp16"), Config("bf16"), Config("fp16", relax="omega"),
        Config("bf16", True, "omega", "rounded"), Config("fp16", True, "sigma", "rounded"),
        Config("fp16", accum="fp32"), Config("bf16", accum="fp32"),
        Config("fp64", storage="bf16"), Config("fp64", relax="omega", storage="fp16"),
        Config("fp32", True, "omega", "rounded"), Config("fp16", scale_exp=8)]


def _pair(cfg, kind, omega=1.9):
    nu = nu_of_omega(omega)
    if kind == "shear":
        rho, ux, uy, _ = Case("shear", 16, 0.05, nx=3).fields(2)
        return [D2Q9(cfg, nu, rho, ux, uy) for _ in range(2)]
    if kind == "poiseuille":
        z = np.zeros((2, 2, 12))
        ux = z + 0.03 * np.sin(np.arange(12) / 3.0)
        return [D2Q9(cfg, nu, z + 1, ux, z, force=2e-4, walls=True) for _ in range(2)]
    y = np.arange(16) + 0.5
    F = 1e-4 * np.sin(2 * np.pi * y / 16)  # Kolmogorov: force varying along y
    z = np.zeros((1, 2, 16))
    return [D2Q9(cfg, nu, z + 1, z + 0.02 * np.cos(2 * np.pi * y / 16), z, force=F[None, :]) for _ in range(2)]


@pytest.mark.parametrize("kind", ["shear", "poiseuille", "kolmogorov"])
@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.label())
def test_rne_bit_identical_to_numpy(cfg, kind):
    ref, fs = _pair(cfg, kind)
    fast = Fast(fs)
    for _ in range(3):
        ref.step(40)
        fast.step(40)
        a, b = ref.f.astype(np.float64), fs.f.astype(np.float64)
        assert np.array_equal(a, b, equal_nan=True), np.abs(a - b).max()
    assert fs.t == ref.t == 120
    for x, y in zip(ref.macroscopic(), fs.macroscopic()):
        assert np.array_equal(x, y)


RZ_CFGS = [Config("fp32", rounding="rz"), Config("fp16", rounding="rz"), Config("bf16", rounding="rz"),
           Config("fp16", relax="omega", rounding="rz"), Config("bf16", accum="fp32", rounding="rz"),
           Config("fp64", storage="bf16", store_rounding="rz"), Config("fp16", storage="bf16", store_rounding="rz")]


@pytest.mark.parametrize("kind", ["shear", "kolmogorov"])
@pytest.mark.parametrize("cfg", RZ_CFGS, ids=lambda c: c.label())
def test_rz_bit_identical_to_numpy(cfg, kind):
    ref, fs = _pair(cfg, kind)
    fast = Fast(fs)
    for _ in range(3):
        ref.step(40)
        fast.step(40)
        assert np.array_equal(ref.f.astype(np.float64), fs.f.astype(np.float64), equal_nan=True)


def test_sr_is_unbiased_against_numpy():
    # Different random streams: compare the replica-mean decay of a shear wave.
    case, nu = Case("shear", 16, 0.01, nx=2), nu_of_omega(1.5)
    rho, ux, uy, modes = case.fields(16)
    amps = []
    for fast in (False, True):
        s = D2Q9(Config("fp16", rounding="sr", seed=3), nu, rho, ux, uy)
        (Fast(s).step if fast else s.step)(300)
        _, u, _ = s.macroscopic()
        amps.append((u * modes[0]).sum(axis=(-2, -1)) / (modes[0] ** 2).sum(axis=(-2, -1)))
    a, b = amps
    se = np.hypot(a.std(ddof=1), b.std(ddof=1)) / np.sqrt(len(a))
    assert abs(a.mean() - b.mean()) < 4 * se + 1e-12


def test_blow_up_matches_numpy():
    # bf16 with rounded weights gains momentum and overflows (results/sweep.md):
    # inf / nan must appear exactly as in the numpy reference (IEEE division by zero).
    rho, ux, uy, _ = Case("shear", 8, 0.05, nx=1).fields(1)
    ref, fs = (D2Q9(Config("bf16", True, "sigma", "rounded"), nu_of_omega(1.9), rho, ux, uy) for _ in range(2))
    with np.errstate(all="ignore"):
        ref.step(3000)
    Fast(fs).step(3000)
    a, b = ref.f.astype(np.float64), fs.f.astype(np.float64)
    assert not np.all(np.isfinite(a)) and np.array_equal(a, b, equal_nan=True)


def test_fixed_point_detection():
    z = np.zeros((1, 2, 8))
    s = D2Q9(Config("fp16"), nu_of_omega(1.9), z + 1, z, z, walls=True)  # rest: an exact fixed point
    unchanged = Fast(s).step(100, stop_on_fixed=True)
    assert s.t == 1 and unchanged[-1] == 9 * 2 * 8


def _uncached(fn, sig_fn):
    import numba as nb

    opts = {k: v for k, v in fn.targetoptions.items() if k not in ("cache", "nopython")}
    return nb.njit(**opts)(sig_fn)


def test_no_fast_math_flags_in_compiled_kernel():
    # No fastmath / contraction / reassociation / flush-to-zero: neither in the
    # decorator options nor in the IR and machine code of the kernel.
    import re

    from lbmlp import fast

    for fn in (fast._run, fast._round):
        # error_model="numpy" only drops the ZeroDivisionError check (IEEE x / 0, as numpy)
        assert "fastmath" not in fn.targetoptions and fn.targetoptions.get("error_model") == "numpy"
    k = _uncached(fast._run, fast._run.py_func)
    z = np.zeros((1, 1, 8))
    s = D2Q9(Config("fp16"), nu_of_omega(1.9), z + 1, z, z, force=1e-4, walls=True)
    F = Fast(s)
    D, K, om, sg, R = F.args
    k(F.f, F.g, 1, F.fmt, F.sr, F.acc, F.mom_sr, F.sto, F.sto_sr, True, D, K, om, sg, R, True, F.F_half, F.KA,
      True, False, np.zeros(1, np.int64), F.st, 4.5, 1.5)
    ir = next(iter(k.inspect_llvm().values()))
    asm = next(iter(k.inspect_asm().values()))
    for flag in ("fast", "contract", "reassoc", "nnan", "ninf", "nsz", "arcp", "afn", "llvm.fma", "fmuladd",
                 "denormal-fp-math"):
        assert not re.search(r"\b" + re.escape(flag) + r"\b", ir), flag
    assert not re.search(r"\bv?f(n)?m(add|sub)\d", asm)


def test_multiply_add_is_not_fused():
    from lbmlp import fast

    def raw(a, b, c):
        return a * b + c

    def via16(a, b, c):
        fm = (11, -14, 65504.0, 2.0**24, 2.0**-24)
        return fast._round(fast._round(a * b, fm, False, None) + c, fm, False, None)

    # fp64: a*b = 1 + 2^-26 + 2^-54 rounds to 1 + 2^-26; fused it would give 2^-54.
    a = 1 + 2.0**-27
    assert _uncached(fast._run, raw)(a, a, -(1 + 2.0**-26)) == 0.0
    # fp16: find a triple where round(round(a*b) + c) differs from round(a*b + c).
    rng = np.random.default_rng(0)
    for _ in range(100000):
        x = rng.uniform(-2, 2, 3).astype(np.float16)
        sep = np.float16(np.float32(np.float16(np.float32(x[0]) * np.float32(x[1]))) + np.float32(x[2]))
        fused = np.float16(np.float64(x[0]) * np.float64(x[1]) + np.float64(x[2]))
        if sep != fused:
            break
    else:
        raise AssertionError("no separating triple found")
    got = _uncached(fast._run, via16)(*(float(v) for v in x))
    assert got == float(sep) != float(fused)


def test_no_flush_to_zero():
    from lbmlp import fast
    from lbmlp.precision import get_format, round_nearest

    def r16(y):
        fm = (11, -14, 65504.0, 2.0**24, 2.0**-24)
        return fast._round(y, fm, False, None)

    def mul(a, b):
        return a * b

    k, m = _uncached(fast._run, r16), _uncached(fast._run, mul)
    assert m(1e-300, 1e-10) == 1e-310  # fp64 subnormal survives
    ys = np.concatenate([np.geomspace(2.0**-26, 2.0**-13, 300), -np.geomspace(2.0**-26, 2.0**-13, 300)])
    ref = round_nearest(ys, get_format("fp16")).astype(np.float64)
    assert np.array_equal(np.array([k(float(y)) for y in ys]), ref)  # fp16 subnormals


@pytest.mark.parametrize("prec", ["fp16", "bf16", "fp32"])
def test_sr_probabilities_match_numpy_reference(prec):
    # Per value: P(round up) of the compiled SR equals the exact fractional distance
    # and the frequency of the numpy reference (binomial / two-proportion z < 5).
    from lbmlp import fast
    from lbmlp.precision import get_format, stochastic_round

    def draws(y, fm, n, st):
        out = np.empty(n)
        for i in range(n):
            out[i] = fast._round(y, fm, True, st)
        return out

    k = _uncached(fast._run, draws)
    fmt, fm = get_format(prec), fast._FMT[prec]
    n = 100000
    rng = np.random.default_rng(1)
    st = np.array([12345], dtype=np.uint64)
    emin = {"fp16": -14, "bf16": -126, "fp32": -126}[prec]
    for y in (1.0 + 0.3 * 2.0 ** (1 - fmt.mant_bits), -3.7e-3, 0.1, 2.0 ** (emin - 3) * 1.37, -(2.0**emin) * 0.61):
        a = k(y, fm, n, st)
        b = stochastic_round(np.full(n, y), fmt, rng).astype(np.float64)
        vals = np.unique(np.concatenate([a, b]))
        assert len(vals) == 2 and vals[0] <= y <= vals[1], (y, vals)
        p = (y - vals[0]) / (vals[1] - vals[0])
        pa, pb = np.mean(a == vals[1]), np.mean(b == vals[1])
        se = np.sqrt(p * (1 - p) / n)
        assert abs(pa - p) < 5 * se and abs(pa - pb) < 5 * np.sqrt(2) * se, (y, p, pa, pb)
