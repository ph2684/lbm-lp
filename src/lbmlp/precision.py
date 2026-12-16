"""Emulated floating-point formats with per-operation rounding.

Every arithmetic operation of the solver goes through :class:`Arith`.  For a
target format with ``p`` significand bits, an operation ``a op b`` on two
target-format operands is evaluated in a wider IEEE format with at least
``2p + 2`` bits and then rounded once to the target (round to nearest, ties to
even).  For ``+ - * /`` this double rounding is innocuous, so the result is
exactly the correctly rounded IEEE result in the target format:

=======  ==  =============  ==========
target   p   compute in     2p + 2
=======  ==  =============  ==========
fp64     53  fp64 (native)  --
fp32     24  fp64 (53)      50
fp16     11  fp32 (24)      24
bf16      8  fp32 (24)      18
=======  ==  =============  ==========

No fused multiply-add is ever formed.  Reductions are never delegated to
numpy (whose summation order and accumulator width are unspecified); callers
sum sequentially with :meth:`Arith.add`.

Constants are rounded with :func:`round_scalar`, which is exact: casting a
Python float to ``ml_dtypes.bfloat16`` goes through fp32 and can double-round.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import ml_dtypes
import numpy as np

_UINT = {2: np.uint16, 4: np.uint32, 8: np.uint64}


@dataclass(frozen=True)
class Format:
    name: str
    dtype: np.dtype
    wide: np.dtype  # format in which a single op is evaluated before rounding
    mant_bits: int  # p, including the implicit bit

    @property
    def eps(self) -> float:
        """Unit roundoff u = 2**-p (half an ulp of 1)."""
        return 2.0 ** -self.mant_bits


FORMATS = {
    "fp64": Format("fp64", np.dtype(np.float64), np.dtype(np.float64), 53),
    "fp32": Format("fp32", np.dtype(np.float32), np.dtype(np.float64), 24),
    "fp16": Format("fp16", np.dtype(np.float16), np.dtype(np.float32), 11),
    "bf16": Format("bf16", np.dtype(ml_dtypes.bfloat16), np.dtype(np.float32), 8),
}


def get_format(name: str) -> Format:
    return FORMATS[name]


def round_scalar(x: float | Fraction, fmt: Format | str):
    """Correctly rounded (RNE) value of the exact number ``x`` in ``fmt``.

    Returns a numpy scalar of the target dtype.  Works by examining the two
    neighbours of a first guess and comparing exact distances.
    """
    if isinstance(fmt, str):
        fmt = FORMATS[fmt]
    q = Fraction(x)
    guess = np.asarray(float(q)).astype(fmt.wide).astype(fmt.dtype)
    ut = _UINT[fmt.dtype.itemsize]
    bits = guess.view(ut)
    best, best_d, best_bits = None, None, None
    for delta in (-1, 0, 1):
        b = np.asarray(int(bits) + delta).astype(ut)
        c = b.view(fmt.dtype)
        if not np.isfinite(np.float64(c)):
            continue
        d = abs(Fraction(float(c)) - q)
        if best is None or d < best_d or (d == best_d and int(b) % 2 == 0 and int(best_bits) % 2 == 1):
            best, best_d, best_bits = c, d, b
    return fmt.dtype.type(best)


_EMIN = {"fp32": -126, "fp16": -14, "bf16": -126}  # exponent of the smallest normal


def stochastic_round(y: np.ndarray, fmt: Format, rng: np.random.Generator, bits: int | None = None) -> np.ndarray:
    """Round fp64 values ``y`` to ``fmt``: up with probability (y - lo) / (hi - lo).

    ``lo <= y <= hi`` are the neighbours of ``y`` in ``fmt``.  With
    ``ulp = 2**(max(floor(log2|y|), emin) - p + 1)`` the value ``y / ulp`` is
    scaled exactly, and ``floor(y / ulp + r)``, ``r ~ U[0, 1)``, picks the
    neighbour.  The fp64 addition of ``r`` perturbs the probability by at most
    2**-41 (unit roundoff of fp64 times 2**p), far below anything measured
    here.  Overflow is not handled.

    ``bits=k`` models hardware SR with k random bits: ``r`` is drawn from
    ``{0, 1, ..., 2**k - 1} / 2**k`` (biased by up to 2**-k ulp).
    """
    y = np.asarray(y, dtype=np.float64)
    _, e = np.frexp(y)  # y = m 2**e, 0.5 <= |m| < 1, so floor(log2|y|) = e - 1
    e = np.maximum(e - 1, _EMIN[fmt.name]) - (fmt.mant_bits - 1)
    r = rng.random(y.shape) if bits is None else np.ldexp(rng.integers(0, 2**bits, y.shape).astype(np.float64), -bits)
    q = np.floor(np.ldexp(y, -e) + r)
    return np.ldexp(q, e).astype(fmt.dtype)  # exact: q has <= p significant bits


def round_nearest(y: np.ndarray, fmt: Format) -> np.ndarray:
    """Exact RNE of fp64 (or narrower) values to ``fmt`` (no double rounding)."""
    y = np.asarray(y, dtype=np.float64)
    if fmt.name == "fp64":
        return y
    _, e = np.frexp(y)
    e = np.maximum(e - 1, _EMIN[fmt.name]) - (fmt.mant_bits - 1)
    return np.ldexp(np.rint(np.ldexp(y, -e)), e).astype(fmt.dtype)  # rint: ties to even


def round_toward_zero(y: np.ndarray, fmt: Format) -> np.ndarray:
    """Exact RZ (truncation) of fp64 values to ``fmt``; finite values never round to inf."""
    y = np.asarray(y, dtype=np.float64)
    _, e = np.frexp(y)
    e = np.maximum(e - 1, _EMIN[fmt.name]) - (fmt.mant_bits - 1)
    vmax = float(ml_dtypes.finfo(fmt.dtype).max)
    r = np.clip(np.ldexp(np.trunc(np.ldexp(y, -e)), e), -vmax, vmax)
    return np.where(np.isfinite(y), r, y).astype(fmt.dtype)  # inf / nan stay as they are


def _rz_sum(a, b, fmt: Format) -> np.ndarray:
    """RZ of the exact sum a + b (fp64 operands; the fp64 sum itself may be inexact for bf16).

    s = fl64(a + b) and its error e (TwoSum) are exact.  Truncating s gives RZ(a + b)
    unless s is representable in ``fmt`` and e points towards zero; then the exact sum
    lies strictly between the next value towards zero and s."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    r = round_toward_zero(s, fmt)
    fix = np.isfinite(s) & (e != 0) & (r.astype(np.float64) == s) & ((e < 0) != (s < 0))
    if np.any(fix):
        r = np.where(fix, round_toward_zero(np.nextafter(s, 0.0), fmt), r)
    return r


class Arith:
    """Element-wise arithmetic rounded to ``fmt`` after every operation.

    ``rounding="rne"`` (default) rounds to nearest even.  ``rounding="sr"``
    evaluates the operation in fp64 and rounds stochastically (unbiased in
    expectation); for 16-bit operands ``+ - *`` are then exact before rounding.
    ``rounding="rz"`` rounds toward zero (truncation), correctly for the exact
    result: ``+ -`` correct an inexact fp64 sum with its TwoSum error, ``*``
    is exact in fp64, and an fp64 quotient never lands on a target value
    unless the exact one does (the gap is >= 2**-2p relative >> 2**-53).
    """

    def __init__(self, fmt: Format | str, rounding: str = "rne", seed: int = 0, sr_bits: int | None = None):
        self.fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
        self.sr_bits = sr_bits
        self.dtype = self.fmt.dtype
        self.rounding = rounding
        self.rng = np.random.default_rng(seed)
        self._native = self.fmt.wide == self.fmt.dtype
        if rounding not in ("rne", "sr", "rz"):
            raise ValueError(rounding)
        if rounding != "rne" and self.fmt.name == "fp64":
            raise ValueError(f"{rounding} is not emulated for fp64")

    def const(self, x: float | Fraction):
        return round_scalar(x, self.fmt)

    def asarray(self, x):
        """Round an fp64 array to the target (initial data only)."""
        x = np.asarray(x, dtype=np.float64)
        if self.fmt.name == "bf16":
            # fp64 -> fp32 -> bf16 may double-round; round each element exactly.
            flat = [round_scalar(float(v), self.fmt) for v in x.ravel()]
            return np.array(flat, dtype=self.dtype).reshape(x.shape)
        return x.astype(self.dtype)

    def _op(self, ufunc, a, b):
        if self.rounding == "sr":
            return stochastic_round(ufunc(a, b, dtype=np.float64), self.fmt, self.rng, self.sr_bits)
        if self.rounding == "rz":
            if ufunc is np.add:
                return _rz_sum(a, b, self.fmt)
            if ufunc is np.subtract:
                return _rz_sum(a, np.negative(np.asarray(b, dtype=np.float64)), self.fmt)
            return round_toward_zero(ufunc(a, b, dtype=np.float64), self.fmt)
        if self._native:
            return ufunc(a, b)
        return ufunc(a, b, dtype=self.fmt.wide).astype(self.dtype)

    def round(self, x):
        """Round an array of a wider (or equal) format to this one, with this rounding."""
        if self.rounding == "sr":
            return stochastic_round(x, self.fmt, self.rng, self.sr_bits)
        if self.rounding == "rz":
            return round_toward_zero(x, self.fmt)
        return round_nearest(x, self.fmt)

    def add(self, a, b):
        return self._op(np.add, a, b)

    def sub(self, a, b):
        return self._op(np.subtract, a, b)

    def mul(self, a, b):
        return self._op(np.multiply, a, b)

    def div(self, a, b):
        return self._op(np.divide, a, b)
