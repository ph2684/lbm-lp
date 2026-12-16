import numpy as np
import pytest

from lbmlp.d2q9 import D2Q9, Config
from lbmlp.flows import Case
from lbmlp.precision import Arith, get_format, round_nearest, round_scalar
from lbmlp.predict import nu_of_omega


@pytest.mark.parametrize("fmt", ["fp32", "fp16", "bf16"])
def test_round_nearest_is_exact_rne(fmt):
    rng = np.random.default_rng(1)
    y = rng.standard_normal(2000) * 10.0 ** rng.integers(-6, 3, 2000)
    got = round_nearest(y, get_format(fmt))
    assert all(g == round_scalar(float(v), fmt) for g, v in zip(got, y))


def test_few_bit_sr_is_biased_down_by_at_most_2_to_minus_k_ulp():
    fmt = get_format("fp16")
    y = np.full(200000, 1.0 + 2.0**-10 * 0.3)  # 0.3 ulp above 1
    for bits, lo in ((None, 0.299), (2, 0.25 - 1e-3)):
        r = Arith(fmt, "sr", 0, bits).round(y).astype(np.float64)
        frac = (r.mean() - 1.0) / 2.0**-10
        assert lo < frac < 0.301 if bits is None else frac == pytest.approx(0.25, abs=3e-3)


@pytest.mark.parametrize("storage", ["fp16", "bf16"])
def test_storage_holds_only_representable_values(storage):
    rho, ux, uy, _ = Case("shear", 16).fields()
    s = D2Q9(Config("fp32", storage=storage), nu_of_omega(1.9), rho, ux, uy)
    s.step(5)
    f = s.f.astype(np.float64)
    assert np.array_equal(round_nearest(f, get_format(storage)).astype(np.float64), f)


def test_fp32_accumulation_equals_exact_sum_for_fp16():
    # 9 fp16 values sum exactly in fp32 when exponents are close: compare to fp64 sum.
    rho, ux, uy, _ = Case("tgv", 16).fields()
    s = D2Q9(Config("fp16", accum="fp32"), nu_of_omega(1.9), rho, ux, uy)
    m, jx, _ = s._moments()
    f = s.f.astype(np.float64)
    assert np.array_equal(m, round_nearest(f.sum(axis=0), get_format("fp16")))
