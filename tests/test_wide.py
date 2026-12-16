import numpy as np

from lbmlp.fast import _FMT, WIDE16, _round as _r

ST = np.zeros(1, np.uint64)


def _round(v, fm, sr, st):
    return _r(v, fm, 0, ST)

TINY16 = 2.0**-14  # smallest normal fp16


def test_wide_matches_fp16_on_normal_values():
    rng = np.random.default_rng(3)
    x = rng.uniform(-4, 4, 4000) * 2.0 ** rng.integers(-14, 14, 4000)
    x = x[(np.abs(x) >= TINY16) & (np.abs(x) < 6e4)]
    for v in x:
        assert _round(float(v), WIDE16, False, None) == _round(float(v), _FMT["fp16"], False, None)
        assert _round(float(v), WIDE16, False, None) == float(np.float16(v))


def test_wide_keeps_values_below_fp16_normal_range_normal():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 2, 2000) * 2.0 ** rng.integers(-40, -14, 2000) * rng.choice([-1, 1], 2000)
    for v in x:
        w = _round(float(v), WIDE16, False, None)
        m, e = np.frexp(w)  # w = m 2^e, 0.5 <= |m| < 1: an 11-bit significand at every exponent
        assert w != 0.0 and abs(w - v) <= abs(v) * 2.0**-11
        assert float(m * 2**11) == round(m * 2**11)
        # fp16 has only the subnormal grid 2^-24 there
        f = _round(float(v), _FMT["fp16"], False, None)
        assert f == float(np.float16(v)) and f % 2.0**-24 == 0.0
