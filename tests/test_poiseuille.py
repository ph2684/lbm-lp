from fractions import Fraction

import numpy as np
import pytest

from lbmlp.d2q9 import D2Q9, Config
from lbmlp.poiseuille import diffusion_time, discrete_profile, fit_profile, force_for, run
from lbmlp.precision import round_scalar
from lbmlp.predict import nu_of_omega


@pytest.mark.parametrize("prec", ["fp16", "bf16"])
def test_force_prefactor_forms(prec):
    nu = nu_of_omega(1.99)
    z = np.zeros((1, 1, 4))
    om = Fraction(float(round_scalar(1 / (3 * nu + 0.5), prec)))
    sg = Fraction(float(round_scalar(12 * nu / (6 * nu + 1), prec)))
    s = D2Q9(Config(prec, relax="omega"), nu, z + 1, z, z, force=1e-3)
    assert Fraction(float(s.prefactor)) == 1 - om / 2  # exact (Sterbenz)
    s = D2Q9(Config(prec, relax="sigma"), nu, z + 1, z, z, force=1e-3)
    assert Fraction(float(s.prefactor)) == sg / 2
    s = D2Q9(Config(prec, relax="omega", force_prefactor="sigma"), nu, z + 1, z, z, force=1e-3)
    assert Fraction(float(s.prefactor)) == sg / 2


@pytest.mark.parametrize("cfg", [Config("fp64"), Config("fp64", True, "omega", "rounded")], ids=lambda c: c.label())
def test_force_adds_exact_momentum_and_walls_conserve_mass(cfg):
    # Periodic box: momentum grows by F per cell per step (u includes F/2); walls keep mass.
    nu, F = nu_of_omega(1.5), 1e-4
    z = np.zeros((1, 4, 6))
    s = D2Q9(cfg, nu, z + 1, z, z, force=F)
    s.step(10)
    rho, ux, _ = s.macroscopic()
    assert (rho * ux).mean() == pytest.approx(10.5 * F, rel=1e-10)
    s = D2Q9(cfg, nu, z + 1, z, z, force=F, walls=True)
    m0 = s.f.astype(np.float64).sum()
    s.step(200)
    assert s.f.astype(np.float64).sum() == pytest.approx(m0, abs=1e-12)


@pytest.mark.parametrize("omega", [1.0, 1.5, 1.8])
def test_fp64_matches_discrete_bgk_solution(omega):
    H, nu = 8, nu_of_omega(omega)
    F = force_for(H, nu, 0.01)
    r = run(Config("fp64"), H, nu, 0.01, int(30 * diffusion_time(H, nu)), samples=4)
    u = r.profile[0]
    ex = discrete_profile(H, nu, F)
    assert np.abs(u - ex).max() < 1e-9 * ex.max()
    nu_fit, slip = fit_profile(u, F)
    assert nu_fit == pytest.approx(nu, rel=1e-8)
