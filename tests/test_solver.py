import pytest

from lbmlp.d2q9 import D2Q9, Config
from lbmlp.flows import Case, measure_decay
from lbmlp.predict import exact_coefficients, linear_decay_rate, nu_of_omega, predicted_bias

NU = nu_of_omega(1.9)


@pytest.mark.parametrize("name", ["shear", "tgv"])
@pytest.mark.parametrize(
    "cfg",
    [Config("fp64", True, "omega", "rounded"), Config("fp64", False, "sigma", "int36"),
     Config("fp64", True, "sigma", "int36", scale_exp=4)],
    ids=lambda c: c.label(),
)
def test_fp64_matches_linear_theory(name, cfg):
    case = Case(name, 16)
    ex = exact_coefficients(NU)
    lam0 = linear_decay_rate(ex["K"], 1, float(ex["omega_eff"]), case.kvec, True)
    m = measure_decay(case, cfg, NU, 600)
    assert m.lam == pytest.approx(lam0, rel=2e-4)


def test_int36_shifted_conserves_mass_fp64():
    rho, ux, uy, _ = Case("tgv", 16).fields()
    s = D2Q9(Config("fp64"), NU, rho, ux, uy)
    m0 = s.f.sum()
    s.step(50)
    assert s.f.sum() == pytest.approx(m0, abs=1e-12)


def test_rounded_weights_fp16_leak_matches_prediction():
    # The fastest, largest effect: rounded weights with shifting leak momentum.
    case = Case("shear", 16)
    cfg = Config("fp16", True, "sigma", "rounded", rounding="sr")
    ref = measure_decay(case, Config("fp64"), NU, 600).lam
    m = measure_decay(case, cfg, NU, 600, replicas=4)
    assert m.lam / ref - 1 == pytest.approx(predicted_bias(cfg, NU, case.kvec), rel=0.05)


@pytest.mark.parametrize("name", ["shear", "tgv"])
@pytest.mark.parametrize("relax", ["omega", "sigma"])
def test_fp64_with_fp32_coefficients_matches_prediction(name, relax):
    # Coefficient error alone (no state rounding): the fp32 rounded-weights
    # leak is reproduced by fp64 arithmetic with fp32 coefficients.
    case = Case(name, 16)
    cfg = Config("fp64", True, relax, "rounded", coef_precision="fp32")
    ref = measure_decay(case, Config("fp64"), NU, 600).lam
    m = measure_decay(case, cfg, NU, 600)
    assert m.lam / ref - 1 == pytest.approx(predicted_bias(cfg, NU, case.kvec), rel=1e-3)
