"""Check of the statement in Sec. II that at omega = 1 one collide-stream step of D2Q9 BGK on a shear wave is the
explicit finite-difference update of the momentum at diffusion number 1/6 (weights 1:4:1), in double precision.

    uv run --no-project --with numpy python paper/scripts/check_omega1.py

Linear equilibrium: the momentum update is exact FTCS.  Full (quadratic) equilibrium: the quadratic terms are even
in c_x and drop out of the x-momentum, so J_x is unchanged (the density also stays uniform for this flow).
The initial state need not be at equilibrium: at omega = 1 the post-collision state is the equilibrium whatever f was.
"""
import numpy as np

C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)


def feq(rho, ux, uy, quad):
    cu = C[:, 0, None] * ux + C[:, 1, None] * uy
    p = 3 * cu
    if quad:
        p = p + 4.5 * cu**2 - 1.5 * (ux**2 + uy**2)
    return W[:, None] * rho * (1 + p)


def step(f, omega, quad):
    rho = f.sum(0)
    ux = (f * C[:, 0, None]).sum(0) / rho
    uy = (f * C[:, 1, None]).sum(0) / rho
    post = f - omega * (f - feq(rho, ux, uy, quad))
    return np.stack([np.roll(post[i], C[i, 1]) for i in range(9)])  # column along y; x is homogeneous


def main(N=32, U=1e-2):
    y = np.arange(N)
    ux0 = U * np.sin(2 * np.pi * y / N)
    for quad in (False, True):
        f = feq(np.ones(N), ux0, np.zeros(N), quad)
        g = step(f, 1.0, quad)
        J0 = (f * C[:, 0, None]).sum(0)
        J1 = (g * C[:, 0, None]).sum(0)
        ftcs = J0 + (np.roll(J0, 1) - 2 * J0 + np.roll(J0, -1)) / 6
        drho = np.abs(g.sum(0) - 1).max()
        print(f"{'full' if quad else 'linear'} equilibrium: max |J_x - FTCS(1/6)| = {np.abs(J1 - ftcs).max():.2e} "
              f"(|J| ~ {U:g}); max |rho - 1| after the step = {drho:.2e}")
        assert np.abs(J1 - ftcs).max() < 1e-15


if __name__ == "__main__":
    main()
