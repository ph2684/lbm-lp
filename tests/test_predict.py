from fractions import Fraction

import numpy as np
import pytest

from lbmlp.d2q9 import W, Config, coefficient_values
from lbmlp.precision import round_scalar
from lbmlp.predict import (
    closed_form_bias,
    dnu_over_nu_omega,
    dnu_over_nu_sigma,
    linear_decay_rate,
    nu_of_omega,
    predicted_bias,
    weight_errors,
)


@pytest.mark.parametrize(
    "prec,omega,expected",
    [("fp16", 1.9, -4.1e-3), ("fp16", 1.99, -2.4e-2), ("bf16", 1.9, 1.7e-2), ("bf16", 1.99, -2.2e-1)],
)
def test_dnu_from_rounded_omega(prec, omega, expected):
    w = float(round_scalar(omega, prec))
    d = dnu_over_nu_omega(omega, w)
    assert d == pytest.approx(expected, rel=0.05)
    # leading order -2 domega / (omega sigma)
    assert d == pytest.approx(-2 * (w - omega) / (omega * (2 - omega)), rel=0.05)


@pytest.mark.parametrize("prec", ["fp16", "bf16"])
@pytest.mark.parametrize("omega", [1.9, 1.99])
def test_dnu_from_rounded_sigma_is_bounded_by_unit_roundoff(prec, omega):
    s = 2 - omega
    st = float(round_scalar(s, prec))
    d = dnu_over_nu_sigma(s, st)
    u = {"fp16": 2.0 ** -11, "bf16": 2.0 ** -8}[prec]
    assert abs(d) <= 2 * u / (2 - s) * 1.01
    assert d == pytest.approx(2 * (st - s) / (s * (2 - s)), rel=0.01)


def test_weight_errors_d2q9():
    exact = weight_errors(list(W), 1)
    assert exact == {"mass": 0.0, "cs2": 0.0, "visc": 0.0}
    assert weight_errors([16, 4, 4, 4, 4, 1, 1, 1, 1], 36) == exact
    # 4/9, 1/9, 1/36 share a significand, so all three errors coincide
    for prec, e in [("fp16", -2.4e-4), ("bf16", 2.0e-3)]:
        K = [Fraction(float(round_scalar(w, prec))) for w in W]
        we = weight_errors(K, 1)
        for v in we.values():
            assert v == pytest.approx(e, rel=0.03)


def test_linear_rate_matches_continuum_for_small_k():
    nu = nu_of_omega(1.9)
    for n in (64, 128):
        k = 2 * np.pi / n
        lam = linear_decay_rate(list(W), 1, 1.9, (0.0, k), shift=True)
        assert lam == pytest.approx(nu * k * k, rel=2 * k * k)


def test_int36_has_only_relaxation_error():
    nu = nu_of_omega(1.9)
    kv = (0.0, 2 * np.pi / 32)
    cfg = Config("fp16", relax="omega", weights="int36")
    co = coefficient_values(cfg, nu)
    ref = dnu_over_nu_omega(1.9, float(co["omega_eff"]))
    assert predicted_bias(cfg, nu, kv) == pytest.approx(ref, rel=0.02)
    assert closed_form_bias(cfg, nu, kv) == pytest.approx(ref, rel=1e-12)


def test_closed_form_tracks_linear_theory_for_weights():
    nu = nu_of_omega(1.9)
    for kv in [(0.0, 2 * np.pi / 32), (2 * np.pi / 32, 2 * np.pi / 32)]:
        for shift in (True, False):
            cfg = Config("fp16", shift=shift, relax="sigma", weights="rounded")
            p, c = predicted_bias(cfg, nu, kv), closed_form_bias(cfg, nu, kv)
            assert c == pytest.approx(p, abs=0.02 * max(1.0, abs(p)))
