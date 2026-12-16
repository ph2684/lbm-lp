"""The (omega, chi) stagnation map of the column shear wave in IEEE binary32 (eps_u = 2^-24).

    uv run python scripts/fp32_map.py --selftest            # native fp32 kernel == emulated fp32 kernel, bit for bit
    uv run python scripts/fp32_map.py --bench               # ns per cell-step of the native kernel
    uv run python scripts/fp32_map.py --estimate [--set S]  # core-hours of the design
    uv run python scripts/fp32_map.py --run --set S [--jobs 4] [--raw DIR]  # -> DIR/fp32_map.jsonl

Kernel: the BGK column of ``scripts/theory_lab.py`` (shifted int36 storage, sigma form, full equilibrium, RNE,
no force, NX = 1) with the same operations in the same order, but evaluated natively in float32 instead of fp64
followed by ``lbmlp.fast._round``.  IEEE float32 ``+ - * /`` are correctly rounded, so this gives the same bits as
the emulated path provided nothing is contracted (no FMA: numba compiles without fast-math, LLVM does not form
``fma`` without the ``contract`` flag) and no constant or intermediate is promoted to fp64.  ``--selftest``
checks this bit for bit against ``theory_lab.run_col`` with the fp32 format, and the fp64 specialisation of the
same code against ``run_col`` in fp64.  The inner loop runs over the column (struct of arrays, streaming by
shifted copies) so that LLVM vectorises it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

EPS32 = 2.0**-24


@nb.njit(cache=True, error_model="numpy", boundscheck=False)
def run_native(f, g, p, nsteps, K, sigma, c45, c15, R_ref, cst):
    """f, g: (9, R, NY) shifted populations, p: (9, NY) scratch, cst = (36, 3, 0); all of one float dtype
    (float32 or float64), and so are the scalars.  Advances by nsteps; the state ends in f if nsteps is even,
    in g if odd (returns nsteps % 2)."""
    nR, NY = f.shape[1], f.shape[2]
    c36 = cst[0]
    c3 = cst[1]
    z = cst[2]
    K0, K1, K2, K3, K4, K5, K6, K7, K8 = K[0], K[1], K[2], K[3], K[4], K[5], K[6], K[7], K[8]
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                F0 = f[0, r, y]
                F1 = f[1, r, y]
                F2 = f[2, r, y]
                F3 = f[3, r, y]
                F4 = f[4, r, y]
                F5 = f[5, r, y]
                F6 = f[6, r, y]
                F7 = f[7, r, y]
                F8 = f[8, r, y]
                m = F0 + F1
                m = m + F2
                m = m + F3
                m = m + F4
                m = m + F5
                m = m + F6
                m = m + F7
                m = m + F8
                jx = F1 - F3
                jx = jx + F5
                jx = jx - F6
                jx = jx - F7
                jx = jx + F8
                jy = F2 - F4
                jy = jy + F5
                jy = jy + F6
                jy = jy - F7
                jy = jy - F8
                R = R_ref + m
                drho = m / c36
                rho = R / c36
                ux = jx / R
                uy = jy / R
                usq = ux * ux
                usq = usq + uy * uy
                b = c15 * usq
                # c = c_i . u, rounded once for the diagonals (exact for the axes)
                p[0, y] = _post(F0, z * uy, K0, drho, rho, b, sigma, c45, c3)
                p[1, y] = _post(F1, ux, K1, drho, rho, b, sigma, c45, c3)
                p[2, y] = _post(F2, uy, K2, drho, rho, b, sigma, c45, c3)
                p[3, y] = _post(F3, -ux, K3, drho, rho, b, sigma, c45, c3)
                p[4, y] = _post(F4, -uy, K4, drho, rho, b, sigma, c45, c3)
                p[5, y] = _post(F5, ux + uy, K5, drho, rho, b, sigma, c45, c3)
                p[6, y] = _post(F6, -ux + uy, K6, drho, rho, b, sigma, c45, c3)
                p[7, y] = _post(F7, -ux - uy, K7, drho, rho, b, sigma, c45, c3)
                p[8, y] = _post(F8, ux - uy, K8, drho, rho, b, sigma, c45, c3)
            # streaming along y (cy = 0, 0, 1, 0, -1, 1, 1, -1, -1)
            for i in (0, 1, 3):
                for y in range(NY):
                    g[i, r, y] = p[i, y]
            for i in (2, 5, 6):
                g[i, r, 0] = p[i, NY - 1]
                for y in range(1, NY):
                    g[i, r, y] = p[i, y - 1]
            for i in (4, 7, 8):
                for y in range(NY - 1):
                    g[i, r, y] = p[i, y + 1]
                g[i, r, NY - 1] = p[i, 0]
        f, g = g, f
    return nsteps % 2


@nb.njit(inline="always")
def _post(fi, c, Ki, drho, rho, b, sigma, c45, c3):
    a = c45 * c
    a = a + c3
    a = a * c
    P = a - b
    q = rho * P
    q = drho + q
    feq = Ki * q
    neq = fi - feq
    v = sigma * neq
    v = v - neq
    return feq + v


@nb.njit(inline="always")
def _ftcs_cell(up, w, um, nu, two, mode):
    if mode == 2:  # d: Croci-Giles form (u+ - w) - (w - u-)
        t = up - w
        t = t - (w - um)
    else:  # a: (u+ + u-) - 2 w  (2 w exact)
        t = up + um
        t = t - two * w
    m = nu * t
    return w + m


@nb.njit(cache=True, error_model="numpy", boundscheck=False)
def ftcs_native(u, v, nsteps, nu, two, mode):
    """1-D FTCS of ``scripts/ftcs_control._ftcs`` (variants a: mode 0, d: mode 2) natively in the dtype of u
    (R, NY); v is a buffer.  State ends in u if nsteps is even, in v if odd (returns nsteps % 2)."""
    R, NY = u.shape
    for _ in range(nsteps):
        for r in range(R):
            v[r, 0] = _ftcs_cell(u[r, 1], u[r, 0], u[r, NY - 1], nu, two, mode)
            for y in range(1, NY - 1):
                v[r, y] = _ftcs_cell(u[r, y + 1], u[r, y], u[r, y - 1], nu, two, mode)
            v[r, NY - 1] = _ftcs_cell(u[r, 0], u[r, NY - 1], u[r, NY - 2], nu, two, mode)
        u, v = v, u
    return nsteps % 2


FTCS_MODE = {"a": 0, "d": 2}


class Ftcs32:
    """FTCS state built as ``ftcs_control.work`` (seeds, dither, nu rounded to the format), native float32."""

    def __init__(self, n, nu, var, U=0.01, reps=8, block="F32"):
        import zlib
        import ftcs_control as FC
        self.j = FC.job(block, "1d", "fp32", n, nu, U, "rne", var, reps)
        u, mode = FC.init(self.j, zlib.crc32(FC.key(self.j).encode()))
        self.u = np.ascontiguousarray(u[:, 0, :].astype(np.float32))
        assert np.array_equal(self.u.astype(np.float64), u[:, 0, :])
        self.v = np.empty_like(self.u)
        self.nu = np.float32(FC.nu_in(self.j))
        assert float(self.nu) == FC.nu_in(self.j)
        self.two, self.mode_id = np.float32(2.0), FTCS_MODE[var]
        self.mode = mode[0, 0]
        self.lam = FC.lam_exact(self.j)
        self.t = 0

    def step(self, k):
        if ftcs_native(self.u, self.v, k, self.nu, self.two, self.mode_id):
            self.u, self.v = self.v, self.u
        self.t += k

    def amp(self):
        return (self.u.astype(np.float64) * self.mode).sum(-1) / (self.mode**2).sum()


class Col32:
    """Column state built exactly as ``theory_lab.Col`` (seeds of block N), advanced by ``run_native``."""

    def __init__(self, prec, n, nu, U=0.01, reps=16, tag="N", rep=None):
        """rep: keep only replica ``rep`` of the ``reps`` dithered replicas (same bits as in the full set)."""
        from theory_lab import Col
        c = Col(prec, n, nu, U=U, reps=reps, tag=tag)
        dt = np.float32 if prec == "fp32" else np.float64
        assert prec in ("fp32", "fp64")
        self.c = c
        sl = slice(None) if rep is None else slice(rep, rep + 1)
        self.f = np.ascontiguousarray(c.f[:, sl].astype(dt))
        assert np.array_equal(self.f.astype(np.float64), c.f[:, sl])
        c.mode = c.mode[sl]
        c.f = c.g = c.s = None
        self.g = np.empty_like(self.f)
        self.p = np.empty((9, n), dtype=dt)
        self.K = c.K.astype(dt)
        assert np.array_equal(self.K.astype(np.float64), c.K)
        self.sigma, self.c45, self.c15, self.R_ref = (dt(v) for v in (c.sigma, c.c45, c.c15, c.R_ref))
        for a, b_ in ((self.sigma, c.sigma), (self.c45, c.c45), (self.c15, c.c15), (self.R_ref, c.R_ref)):
            assert float(a) == b_
        self.cst = np.array([36.0, 3.0, 0.0], dtype=dt)
        self.mode, self.lam, self.t = c.mode, c.lam, 0

    def step(self, k):
        if run_native(self.f, self.g, self.p, k, self.K, self.sigma, self.c45, self.c15, self.R_ref, self.cst):
            self.f, self.g = self.g, self.f
        self.t += k

    def amp(self):
        G = self.f.astype(np.float64)
        m = G.sum(axis=0)
        jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
        ux = jx / (float(self.R_ref) + m)
        return (ux * self.mode).sum(-1) / (self.mode**2).sum(-1)


def selftest():
    from lbmlp.fast import _FMT
    from theory_lab import Col, run_col
    for n, nu, steps in ((48, 0.01, 3000), (64, 0.3, 2000), (40, 1.0 / 6.0, 1000), (96, 0.0008, 3000)):
        for prec in ("fp32", "fp64"):
            c = Col(prec, n, nu, reps=3, tag="N")
            if prec == "fp32":
                assert c.fm == _FMT["fp32"]
            a = Col32(prec, n, nu, reps=3)
            a.step(steps // 2)
            a.step(steps - steps // 2)
            c.step(steps)
            same = np.array_equal(a.f.astype(np.float64), c.f)
            d = np.abs(a.f.astype(np.float64) - c.f).max()
            print(f"n={n} nu={nu} omega={1 / (3 * nu + 0.5):.4f} {prec} {steps} steps: identical={same} maxdiff={d:.3g}",
                  flush=True)
            assert same, (n, nu, prec)
    # the emulated fp32 path is itself the numpy reference solver (theory_lab.selftest covers fp16/bf16);
    # check fp32 against D2Q9 directly on a short run
    from second_var_runs import build, job, key
    import zlib
    j = job("N", "shear", "fp32", 32, 0.02, reps=2)
    s, _ = build(j, zlib.crc32(key(j).encode()))
    a = Col32("fp32", 32, 0.02, reps=2)
    s.step(300)
    a.step(300)
    assert np.array_equal(s.f.astype(np.float64)[:, :, 0, :], a.f.astype(np.float64)), "D2Q9 fp32"
    import ftcs_control as FC
    from lbmlp.fast import _FMT
    for var in ("a", "d"):
        for n, nu in ((64, 0.01), (37, 0.3), (200, 1e-3)):
            z = Ftcs32(n, nu, var, reps=3)
            u = z.u.astype(np.float64)[:, None, :].copy()
            FC._ftcs(u, np.empty_like(u), 2001, _FMT["fp32"], False, np.zeros(1, np.uint64), float(z.nu),
                     FC.MODE[var], False)
            z.step(1000)
            z.step(1001)
            assert np.array_equal(z.u.astype(np.float64), u[:, 0, :]), ("ftcs", var, n, nu)
    print("FTCS: native float32 == ftcs_control._ftcs fp32 (a, d)")
    print("selftest: native float32 == emulated fp32 (theory_lab.run_col) == D2Q9 fp32; float64 == run_col fp64")


def bench():
    for prec in ("fp32", "fp64"):
        for n in (512, 4096, 16384):
            a = Col32(prec, n, 0.05, reps=4)
            a.step(10)
            k = max(10, int(2e7 / (n * 4)))
            t0 = time.perf_counter()
            a.step(k)
            dt_ = time.perf_counter() - t0
            print(f"{prec} N={n}: {dt_ / (k * n * 4) * 1e9:.2f} ns per cell-step", flush=True)
    from theory_lab import Col
    c = Col("fp32", 512, 0.05, reps=4)
    c.step(10)
    t0 = time.perf_counter()
    c.step(500)
    print(f"emulated fp32 N=512: {(time.perf_counter() - t0) / (500 * 512 * 4) * 1e9:.2f} ns per cell-step")


CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
W = (4 / 9,) + (1 / 9,) * 4 + (1 / 36,) * 4


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def eig_rate(n, nu):
    """-ln |lambda| of the shear eigenvalue of the linear D2Q9 BGK map at k = 2 pi / n along y (the fp64 rate
    of the U -> 0 shear wave; checked against fp64 runs in --check-ref)."""
    om, k = 1.0 / (3 * nu + 0.5), 2 * math.pi / n
    c = np.array([CX, CY], float)
    E = np.array(W)[:, None] * (1.0 + 3.0 * (c.T @ c))
    M = np.diag(np.exp(-1j * k * np.array(CY))) @ (np.eye(9) - om * (np.eye(9) - E))
    lam, V = np.linalg.eig(M)
    jx = np.abs(np.array(CX) @ V) / np.linalg.norm(V, axis=0)
    return float(-math.log(abs(lam[np.argmax(jx)])))


# ---- design ----------------------------------------------------------------------------------------------------
# U: main set at U / eps_u = 0.01 / 2^-11 (fp16 at U = 1e-2, the format with most of the 16-bit data), i.e.
# U = 0.01 * 2^-13: the same significand as 0.01, so the crest sits at the same place in its binade, and the
# quadratic part of f_eq is the same number of ulp as in fp16.  Cross-check: U = 1e-2 (U / eps_u = 1.7e5).
U_MAIN = 0.01 * 2.0**-13
U_PHYS = 0.01
NS_PER_CELL_STEP = 6.0e-9  # host A, native float32, one replica (bench); fp64 runs are not needed (eig_rate)


def cfg(chi0, om, U, reps, tag="F32"):
    nu = nu_of(om)
    n = round(2 * math.pi * math.sqrt(nu / (chi0 * EPS32)))
    chi = nu * (2 * math.pi / n) ** 2 / EPS32
    return {"prec": "fp32", "tag": tag, "chi0": chi0, "omega": om, "n": n, "nu": nu, "chi": chi, "U": U,
            "reps": reps}


def cfg_ftcs(chi0, nu0, var, reps=8):
    """FTCS at chi = chi0 exactly (chi = nu k_h^2 / eps_u, k_h^2 = 4 sin^2(pi / N)) with nu near nu0."""
    n = round(math.pi / math.asin(math.sqrt(chi0 * EPS32 / nu0) / 2))
    kh2 = 4 * math.sin(math.pi / n) ** 2
    nu = chi0 * EPS32 / kh2
    return {"kind": "ftcs", "prec": "fp32", "tag": "F32", "chi0": chi0, "nu0": nu0, "var": var, "n": n, "nu": nu,
            "chi": chi0, "omega": None, "U": 0.01, "reps": reps}


def ckey(c):
    if c.get("kind") == "ftcs":
        return f"ftcs-{c['var']}|chi0={c['chi0']}|nu0={c['nu0']}|n={c['n']}|R={c['reps']}"
    return f"{c['tag']}|chi0={c['chi0']}|om={c['omega']}|n={c['n']}|U={c['U']:.6g}|R={c['reps']}"


def units(cfgs):
    out = []
    for c in cfgs:
        if c.get("kind") == "ftcs":  # cheap: all replicas in one unit
            out.append(dict(c, rep=-1, key=ckey(c), ukey=ckey(c)))
        else:
            out += [dict(c, kind="lbm", rep=r, key=ckey(c), ukey=f"{ckey(c)}|r={r}") for r in range(c["reps"])]
    return out


def unit_seconds(u):
    if u.get("kind") == "ftcs":
        return u["n"] / (u["chi"] * EPS32) * u["reps"] * 0.6e-9
    return u["n"] / (u["chi"] * EPS32) * NS_PER_CELL_STEP


def run_unit(u, raw, ck_every=600.0):
    """One replica of one configuration over lambda_64 t in [0, 1]; checkpoints to raw/ckpt every ck_every s.
    FTCS: all replicas, fp64 rate -ln(1 - nu k_h^2) (exact for the linear scheme)."""
    t0 = time.time()
    ck = os.path.join(raw, "ckpt", u["ukey"].replace("|", "_").replace("=", "") + ".npz")
    if u["kind"] == "ftcs":
        a = Ftcs32(u["n"], u["nu"], u["var"], reps=u["reps"])
        out = {k: u[k] for k in ("key", "ukey", "kind", "prec", "var", "chi0", "nu0", "n", "nu", "chi", "U", "reps")}
        r64 = a.lam
    else:
        a = Col32("fp32", u["n"], u["nu"], U=u["U"], reps=u["reps"], tag=u["tag"], rep=u["rep"])
        out = {k: u[k] for k in ("key", "ukey", "kind", "prec", "tag", "chi0", "omega", "n", "nu", "chi", "U", "reps",
                                 "rep")}
        r64 = eig_rate(u["n"], u["nu"])
    steps = math.ceil(1.0 / a.lam)
    every = max(2, steps // 200)
    st = "u" if u["kind"] == "ftcs" else "f"
    ts, amps = [0], [a.amp().tolist()]
    if os.path.exists(ck):
        z = np.load(ck)
        getattr(a, st)[...] = z["f"]
        a.t = int(z["t"])
        ts, amps = z["ts"].tolist(), z["amps"].tolist()
    last = time.time()
    while a.t < steps:
        a.step(min(every, steps - a.t))
        ts.append(a.t)
        amps.append(a.amp().tolist())
        if time.time() - last > ck_every and a.t < steps:
            np.savez(ck + ".tmp.npz", f=getattr(a, st), t=a.t, ts=np.array(ts), amps=np.array(amps))
            os.replace(ck + ".tmp.npz", ck)
            last = time.time()
    t, am = np.array(ts, float), np.array(amps)
    sel = (a.lam * t >= 0.2) & (a.lam * t <= 1.0)
    rates = [-np.polyfit(t[sel], np.log(am[sel, r]), 1)[0] if np.all(am[sel, r] > 0) else float("nan")
             for r in range(am.shape[1])]
    out.update(steps=steps, lam0=a.lam, r64=r64, rates=[float(x) for x in rates], t=ts, amp=am.tolist(),
               seconds=time.time() - t0)
    if os.path.exists(ck):
        os.remove(ck)
    return out


def set_pilot():
    """Replica scatter and the fp32 picture at a few cheap points, both amplitudes."""
    out = []
    for U, reps in ((U_MAIN, 16), (U_PHYS, 8)):
        for chi0, om in ((2.0, 1.9), (1.0, 1.9), (0.5, 1.95), (2.0, 1.5), (1.0, 1.98)):
            out.append(cfg(chi0, om, U, reps))
    return out


CHIS = (0.3, 0.5, 0.7, 1.0, 1.4, 2.0)
OMEGAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 1.9, 1.95, 1.98)
SIGMA_HALF = (1.45, 1.49, 1.51, 1.55)  # around sigma = 1/2 (1.50 is in OMEGAS)
MAX_REP_H = 1.5  # units longer than this get REPS_LONG replicas


def reps_for(c, reps, reps_long):
    return reps if unit_seconds(c) / 3600 <= MAX_REP_H else reps_long


SPARSE = {0.3: (0.5, 0.8, 1.0, 1.2, 1.5, 1.65, 1.8, 1.9, 1.95, 1.98),
          0.5: (0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 1.9, 1.95, 1.98)}


def set_main(reps=2, reps_long=1):
    """Stage 1: every chi line over the omega range, U = U_MAIN.  chi = 0.3 and 0.5 are sparse below omega = 1.5,
    where every 16-bit format stalls and the fp32 cost is largest (N up to 3e4)."""
    out = []
    for chi0 in CHIS:
        oms = SPARSE.get(chi0, OMEGAS + (SIGMA_HALF if chi0 in (0.7, 1.0) else ()))
        for om in sorted(oms):
            c = cfg(chi0, om, U_MAIN, reps)
            out.append(dict(c, reps=reps_for(c, reps, reps_long)))
    for om in (1.6, 1.8, 1.9, 1.95, 1.98):  # small chi near omega -> 2 (positive-beta branch of fp16)
        c = cfg(0.2, om, U_MAIN, reps)
        out.append(dict(c, reps=reps_for(c, reps, reps_long)))
    return out


TEETH = (0.75, 1.25, 1.5, 1.75)  # sigma = 2 - omega = 5/4, 3/4, 1/2, 1/4 (1-3 significant bits)
CONTROLS = (0.8125, 1.1875, 1.3125, 1.4375)  # sigma = 19/16, 13/16, 11/16, 9/16 (odd k/16, 4-5 bits)
STENCIL = (0.0, 1e-3, -1e-3, 2e-3, -2e-3, 5e-3, -5e-3)  # offsets in sigma; the fp32 sigma plateau is ~1e-7 wide


def set_teeth(reps=1):
    """The preregistered sigma = k/4 step test of PR #27 read off in fp32: a fixed stencil around each tooth and each
    matched odd-k/16 control on two chi lines.  One replica: at U_MAIN the replica s.d. of beta is <= 2e-4."""
    return [cfg(chi0, round(om0 - d, 6), U_MAIN, reps, tag="F32T") for chi0 in (0.5, 1.0)
            for om0 in TEETH + CONTROLS for d in STENCIL]


def set_phys(reps=2):
    """Cross-check at U = 1e-2 (U / eps_u = 1.7e5) on two chi lines."""
    return [cfg(chi0, om, U_PHYS, reps) for chi0 in (0.7, 1.4)
            for om in (0.6, 0.8, 0.95, 1.0, 1.05, 1.2, 1.5, 1.8, 1.95)]


def set_ftcs(reps=8):
    chis = (0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1)
    return [cfg_ftcs(chi, nu0, var, reps) for nu0 in (1e-3, 0.03, 0.25) for chi in chis
            for var in (("d", "a") if nu0 == 0.03 else ("d",))]


SETS = {"pilot": set_pilot, "main": set_main, "teeth": set_teeth, "phys": set_phys, "ftcs": set_ftcs}


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["ukey"]] = r
    return done


def run(cfgs, raw, jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(os.path.join(raw, "ckpt"), exist_ok=True)
    path = os.path.join(raw, "fp32_map.jsonl")
    done = load(path)
    todo = sorted((u for u in units(cfgs) if u["ukey"] not in done), key=unit_seconds, reverse=True)
    print(f"{len(todo)} units to run, {sum(map(unit_seconds, todo)) / 3600:.1f} core-h estimated", flush=True)
    with ProcessPoolExecutor(jobs) as ex, open(path, "a") as fo:
        futs = {ex.submit(run_unit, u, raw): u for u in todo}
        for f in as_completed(futs):
            r = f.result()
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{r['ukey']}: beta {np.nanmean(r['rates']) / r['r64'] - 1:+.3f} ({r['seconds']:.0f} s)", flush=True)


# ---- analysis --------------------------------------------------------------------------------------------------
EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": EPS32}
PRECS = ("fp16", "bf16", "fp32")
CHI_RANGE = (0.3, 3.0)  # crossings used for X0, as scripts/kinetic_collapse.py (PR 27)
NEAR1 = 0.05


def g2(om):
    return 1.0 / (om * (2.0 - om))


def rows16():
    """The 16-bit design points of scripts/kinetic_collapse.py (PR 27), loaded the same way: full-equilibrium BGK
    column shear wave, U = 1e-2, 16 replicas; duplicates (format, N, chi to 0.001) keep the first source."""
    rj = lambda name: json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))  # noqa: E731
    rows, seen = [], set()

    def add(src, prec, n, nu, beta, se, line=None):
        chi = nu * (2 * math.pi / n) ** 2 / EPS[prec]
        k = (prec, n, round(chi, 3))
        if k in seen:
            return
        seen.add(k)
        om = 1 / (3 * nu + 0.5)
        rows.append({"src": src, "prec": prec, "n": n, "nu": nu, "chi": chi, "omega": om, "beta": beta, "se": se,
                     "line": line if line is not None else round(chi, 2), "omega1": abs(om - 1) < 1e-9})

    for r in rj("q_pin.json"):
        add("q_pin", r["prec"], r["n"], r["nu"], r["beta"], r["se"])
    for p in rj("second_var.json")["points"]:
        if p["flow"] == "shear" and p["U"] == 0.01 and p["prec"] in ("fp16", "bf16"):
            add("second_var", p["prec"], p["n"], p["nu"], p["beta"], p["se"])
    for r in rj("lineq_crossover.json"):
        if not r["linear"] and r["U"] == 0.01 and r["set"] in ("S60", "EXT"):
            add("lineq", r["prec"], r["n"], r["nu"], r["beta"], r["se"])
    for r in rj("omega_one.json")["rows"]:
        if r["var"] == "full":
            add("omega_one", r["prec"], r["n"], r["nu"], r["beta"], r["se"], line=r["chi0"])
    return rows


def rows32(raw, U=U_MAIN, kind="lbm", tags=("F32",)):
    """Configurations of the fp32 runs: beta per replica = rate / r64 - 1, mean and s.e. over replicas.  The same
    configuration run in two sets (pilot and main share seeds) keeps the set with more replicas."""
    groups = {}
    for r in load(os.path.join(raw, "fp32_map.jsonl")).values():
        if r.get("kind", "lbm") != kind or (kind == "lbm" and (abs(r["U"] / U - 1) > 1e-9 or r["tag"] not in tags)):
            continue
        groups.setdefault(r["key"], []).append(r)
    best = {}
    for key, us in groups.items():
        c = (us[0].get("tag"), us[0]["chi0"], us[0].get("omega"), us[0].get("nu0"), us[0].get("var"))
        if c not in best or len(us) > len(groups[best[c]]):
            best[c] = key
    out = []
    for key, us in ((k, groups[k]) for k in best.values()):
        r0 = us[0]
        rates = [x for u in us for x in u.get("rates", [u.get("rate")])]
        amps = [np.array(u["amp"]).reshape(len(u["t"]), -1) for u in us]
        b = np.array(rates) / r0["r64"] - 1
        b = b[np.isfinite(b)]
        frozen = sum(int(np.sum(a[-1] == a[-2])) for a in amps)
        row = {k: r0.get(k) for k in ("prec", "tag", "chi0", "omega", "n", "nu", "chi", "U", "var", "nu0", "steps")}
        row.update(key=key, reps=len(rates), done=len(rates) == r0["reps"], beta=float(b.mean()),
                   se=float(b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 1 else None, frozen=frozen,
                   betas=b.tolist(), r64=r0["r64"], line=r0["chi0"],
                   omega1=r0.get("omega") is not None and abs(r0["omega"] - 1) < 1e-9)
        out.append(row)
    return sorted(out, key=lambda r: (r["chi0"], r["omega"] or 0, r.get("nu0") or 0))


def crossings(rows):
    """Along each fixed-chi line (>= 3 rows, omega = 1 excluded), sorted by omega, every sign change of beta + 1/2;
    ln nu, ln N, ln chi interpolated linearly in beta (as scripts/kinetic_collapse.py)."""
    lines = {}
    for r in rows:
        if not r["omega1"]:
            lines.setdefault((r["prec"], r["line"]), []).append(r)
    out = []
    for (prec, line), L in sorted(lines.items()):
        if len(L) < 3:
            continue
        L.sort(key=lambda r: r["omega"])
        for a, b in zip(L, L[1:]):
            if (a["beta"] + 0.5) * (b["beta"] + 0.5) < 0:
                t = (-0.5 - a["beta"]) / (b["beta"] - a["beta"])
                li = {v: math.exp(math.log(a[v]) + t * math.log(b[v] / a[v])) for v in ("nu", "n", "chi")}
                om = 1 / (3 * li["nu"] + 0.5)
                out.append({"prec": prec, "line": line, "nu": li["nu"], "n": li["n"], "chi": li["chi"], "omega": om,
                            "near1": abs(1 - om) < NEAR1, "side": "lo" if om < 1 else "hi",
                            "rising": b["beta"] > a["beta"],
                            "pair": [[a["omega"], a["beta"]], [b["omega"], b["beta"]]]})
    return out


def x0_of(xs):
    return float(np.exp(np.mean([math.log(x["chi"] * math.sqrt(g2(x["omega"]))) for x in xs])))


def boot_x0(xs, nb, rng):
    """X0 = geometric mean of chi* [omega (2 - omega)]^-1/2 over crossings in CHI_RANGE, resampled over crossings."""
    xs = [x for x in xs if CHI_RANGE[0] <= x["line"] <= CHI_RANGE[1]]
    if not xs:
        return None
    v = [x0_of([xs[i] for i in rng.integers(0, len(xs), len(xs))]) for _ in range(nb)]
    sc = np.std([math.log(x["chi"] * math.sqrt(g2(x["omega"]))) for x in xs])
    return {"x0": x0_of(xs), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "n": len(xs),
            "scatter": float(sc), "boot": v}


def _model(lx, l0, p):
    return -1 / (1 + np.exp(np.clip(p * (lx - l0), -50, 50)))


def bfit(lx, b):
    """beta = -1/(1 + (V/V0)^p), 0.3 <= p <= 8, grid least squares refined twice (scripts/kinetic_collapse.py)."""
    L = np.linspace(lx.min() - 0.5, lx.max() + 0.5, 81)
    P = np.linspace(0.3, 8.0, 78)
    for _ in range(3):
        s = ((_model(lx[None, None], L[:, None, None], P[None, :, None]) - b) ** 2).mean(-1)
        i, j = np.unravel_index(np.argmin(s), s.shape)
        best = (float(L[i]), float(P[j]), float(s[i, j]))
        dL, dP = L[1] - L[0], P[1] - P[0]
        L = np.linspace(L[i] - 2 * dL, L[i] + 2 * dL, 21)
        P = np.clip(np.linspace(P[j] - 2 * dP, P[j] + 2 * dP, 21), 0.3, 8.0)
    return best


def boot_fit(rows, nb, rng):
    """X0 = V0 of the beta fit in V = chi [omega (2 - omega)]^-1/2 over the design points with 0.3 <= chi <= 3,
    omega != 1 (reproduces 1.029 fp16 / 1.189 bf16 of PR 27); 95 % bootstrap over design points."""
    rs = [r for r in rows if not r["omega1"] and CHI_RANGE[0] <= r["chi"] <= CHI_RANGE[1]]
    if len(rs) < 5:
        return None
    lx = np.array([math.log(r["chi"] * math.sqrt(g2(r["omega"]))) for r in rs])
    b = np.array([r["beta"] for r in rs])
    l0, p, ms = bfit(lx, b)
    v = []
    for _ in range(nb):
        i = rng.integers(0, len(rs), len(rs))
        v.append(math.exp(bfit(lx[i], b[i])[0]))
    return {"x0": math.exp(l0), "p": p, "rms": math.sqrt(ms), "n": len(rs),
            "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "boot": v}


def eps_law(B, nb, rng):
    """ln X0 = a + p ln eps_u over the formats (OLS); p with the bootstrap of each format's X0 drawn jointly."""
    ps = [p for p in PRECS if B.get(p)]
    le = np.log([EPS[p] for p in ps])
    fit = lambda lx: np.polyfit(le, lx, 1)  # noqa: E731
    p0, a0 = fit(np.log([B[p]["x0"] for p in ps]))
    bs = [fit(np.log([B[p]["boot"][i] for p in ps]))[0] for i in range(nb)]
    pair = {}
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            r = [B[b]["boot"][k] / B[a]["boot"][k] for k in range(nb)]
            pair[f"{b}/{a}"] = {"ratio": B[b]["x0"] / B[a]["x0"],
                                "ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                                "p": math.log(B[b]["x0"] / B[a]["x0"]) / math.log(EPS[b] / EPS[a])}
    return {"p": float(p0), "p_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "a": float(a0), "pairs": pair}


CHI_FIT = (0.1, 3.0)  # design points used by the cross-format law fits (fp32 crossings may lie below chi = 0.3)
# ln chi* = a (common, or one per format) + fixed . z + sum_j theta_j (v_j . z), z = (ln[omega(2-omega)], ln eps_u,
# ln N, ln(nu / tau^2), ln Kn_Delta); beta = -1 / (1 + (chi / chi*)^p).  Kn_Delta = 3 nu = 1/omega - 1/2.
# ghost: ln g = 0.64 - 0.47 ln[sigma(2-sigma)] - 0.04 ln eps - 0.26 ln N (notes/sqrt-nu-theory.md), chi* ~ g^-b.
GHOST = (0.47, 0.04, 0.26, 0, 0)
LAWS = {  # every omega != 1, the [omega (2 - omega)]^1/2 form of PR 27 Sec. 3
    "X0 constant": dict(fixed=(0.5, 0, 0, 0, 0)),
    "X0 one per format": dict(fixed=(0.5, 0, 0, 0, 0), per_fmt=True),
    "X0 ~ eps^s": dict(fixed=(0.5, 0, 0, 0, 0), free=[(0, 1, 0, 0, 0)]),
    "X0 ~ N^q": dict(fixed=(0.5, 0, 0, 0, 0), free=[(0, 0, 1, 0, 0)]),
    "X0 ~ eps^s N^q": dict(fixed=(0.5, 0, 0, 0, 0), free=[(0, 1, 0, 0, 0), (0, 0, 1, 0, 0)]),
    "ghost, chi* ~ 1/g": dict(fixed=GHOST),
    "ghost, chi* ~ g^-b": dict(free=[GHOST]),
    "tau k* ~ eps^1/2": dict(fixed=(0, 0, 0, 1, 0)),
}
LAWS_KN = {  # over-relaxation branch omega > 1 (Kn_Delta < 1/2): chi* = A Kn_Delta^1/2 x law (the manuscript form)
    "A constant": dict(fixed=(0, 0, 0, 0, 0.5)),
    "A one per format": dict(fixed=(0, 0, 0, 0, 0.5), per_fmt=True),
    "A ~ eps^s": dict(fixed=(0, 0, 0, 0, 0.5), free=[(0, 1, 0, 0, 0)]),
    "A ~ N^q": dict(fixed=(0, 0, 0, 0, 0.5), free=[(0, 0, 1, 0, 0)]),
    "A ~ eps^s N^q": dict(fixed=(0, 0, 0, 0, 0.5), free=[(0, 1, 0, 0, 0), (0, 0, 1, 0, 0)]),
    "free Kn exponent, A constant": dict(free=[(0, 0, 0, 0, 1)]),
    "free Kn exponent, A one per format": dict(free=[(0, 0, 0, 0, 1)], per_fmt=True),
    "ghost, chi* ~ g^-b": dict(free=[GHOST]),
    "tau k* ~ eps^1/2": dict(fixed=(0, 0, 0, 1, 0)),
}


def _law_z(rows):
    om = np.array([r["omega"] for r in rows])
    nu = np.array([r["nu"] for r in rows])
    return np.stack([np.log(om * (2 - om)), np.log([EPS[r["prec"]] for r in rows]), np.log([r["n"] for r in rows]),
                     np.log(nu * om ** 2), np.log(1 / om - 0.5)], 1)


def law_fit(rows, spec, x0=None):
    """Levenberg-Marquardt on beta; parameters (a per format or common, theta_j, ln p)."""
    z = _law_z(rows)
    lchi = np.log([r["chi"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    fi = np.array([PRECS.index(r["prec"]) for r in rows])
    na = 3 if spec.get("per_fmt") else 1
    V = np.array(spec.get("free", []), float).reshape(-1, 5)
    off = z @ np.array(spec.get("fixed", (0, 0, 0, 0, 0)), float)
    zv = z @ V.T

    def model(x):
        a = x[:na][fi] if na == 3 else x[0]
        ls = a + off + zv @ x[na:na + len(V)]
        return -1 / (1 + np.exp(np.clip(np.exp(x[-1]) * (lchi - ls), -50, 50)))

    if x0 is None:
        x0 = np.r_[np.full(na, np.mean(lchi - off)), np.zeros(len(V)), math.log(2.0)]
    x, lam = np.array(x0, float), 1e-2
    r = model(x) - b
    for _ in range(200):
        J = np.stack([(model(x + h) - model(x - h)) / 2e-6 for h in np.eye(len(x)) * 1e-6], 1)
        A, g = J.T @ J, J.T @ r
        dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
        r2 = model(x + dx) - b
        if r2 @ r2 < r @ r:
            x, r, lam = x + dx, r2, lam / 3
            if np.abs(dx).max() < 1e-7:
                break
        else:
            lam *= 4
    return x, float(np.sqrt(np.mean(r ** 2))), r


def laws(rows, nb, rng, specs=LAWS, hi_only=False):
    """Every law of specs on the design points of all three formats (omega != 1; omega > 1 only if hi_only);
    AIC = n ln rms^2 + 2k; 95 % bootstrap of the free coefficients, resampling design points within each format."""
    rs = [r for r in rows if not r["omega1"] and CHI_FIT[0] <= r["chi"] <= CHI_FIT[1] and (r["omega"] > 1 or not hi_only)]
    n = len(rs)
    idx = {p: [i for i, r in enumerate(rs) if r["prec"] == p] for p in PRECS}
    out = {}
    for name, spec in specs.items():
        x, rms, res = law_fit(rs, spec)
        k = len(x)
        bs = []
        for _ in range(nb):
            sel = [i for p in PRECS for i in rng.choice(idx[p], len(idx[p]))]
            bs.append(law_fit([rs[i] for i in sel], spec, x0=x)[0])
        bs = np.array(bs)
        na = 3 if spec.get("per_fmt") else 1
        out[name] = {"k": k, "rms": rms, "aic": n * math.log(rms ** 2) + 2 * k, "x": x.tolist(),
                     "a": x[:na].tolist(), "theta": x[na:na + len(spec.get("free", []))].tolist(),
                     "theta_ci": [np.percentile(bs[:, na + j], [2.5, 97.5]).tolist()
                                  for j in range(len(spec.get("free", [])))],
                     "a_ci": [np.percentile(bs[:, j], [2.5, 97.5]).tolist() for j in range(na)],
                     "p": math.exp(x[-1]),
                     "res_fmt": {p: float(np.mean(res[idx[p]])) for p in PRECS},
                     "rms_fmt": {p: float(np.sqrt(np.mean(res[idx[p]] ** 2))) for p in PRECS}}
    best = min(v["aic"] for v in out.values())
    for v in out.values():
        v["daic"] = v["aic"] - best
    return {"n": n, "n_fmt": {p: len(idx[p]) for p in PRECS}, "laws": out}


def kn_sets(r32, chi_lo=0.2):
    """Design points of the over-relaxation fit: 16 bit as scripts/q_pin.py 'old + new, omega >= 1' (the set behind
    the manuscript's 2.10 / 2.84); fp32 the main-U rows with omega >= 1 and chi_lo <= chi <= 3."""
    import q_pin as QP
    new = [r for r in QP.rj("q_pin.json") if r["set"] == "Q"]
    out = {}
    for prec in ("fp16", "bf16"):
        rs = QP.old_rows(prec)
        old = {QP.gkey(r) for r in rs}
        out[prec] = rs + [r for r in new if r["prec"] == prec and QP.gkey(r) not in old and r["finite"] == 16
                          and r["beta"] is not None and r["omega"] >= 1]
    out["fp32"] = [r for r in r32 if r["omega"] >= 1 - 1e-9 and chi_lo <= r["chi"] <= 3]
    return out


def kn_fit(rows, nb, jobs):
    """q of Kn_Delta (profile, as paper/scripts/v8_numbers.stats) and the prefactor A of chi* = A Kn_Delta^1/2
    (A = X0 / 3^1/2, X0 = chi* / nu^1/2), with the cluster bootstrap over design points of v8_numbers (seed 2026+k)."""
    import q_pin as QP
    from concurrent.futures import ProcessPoolExecutor
    V = QP.v8()
    chi = np.array([r["chi"] for r in rows])
    nu = np.array([r["nu"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    groups = [(r["n"], round(r["nu"], 12)) for r in rows]
    st = V.stats(chi, nu, b, False)
    seeds = [V.SEED + k for k in range(nb)]
    with ProcessPoolExecutor(jobs) as ex:
        res = [x for part in ex.map(V._boot_chunk, [(chi, nu, b, groups, False, None, seeds[k::jobs])
                                                    for k in range(jobs)]) for x in part]
    bq = np.array([r["q"] for r in res])
    bA = np.array([r["X0"] for r in res]) / math.sqrt(3)
    return {"n": len(rows), "q": st["q"], "q_lr": [st["q_lo"], st["q_hi"]], "q95": np.percentile(bq, [2.5, 97.5]).tolist(),
            "x0": st["X0"] / math.sqrt(3), "ci": np.percentile(bA, [2.5, 97.5]).tolist(), "X0_nu": st["X0"],
            "p": st["p"], "rms_half": st["rms_half"], "rms_q": st["rms_q"], "boot": bA.tolist()}


def teeth(raw):
    """The sigma = k/4 step test of notes/kinetic-prereg.md (PR 27) on the fp32 stencils: jump = beta(omega0 + d) -
    beta(omega0 - d), d = 1e-3 (primary) and 2e-3, 5e-3; one replica per point, s.e. from the pilot (2e-4 per
    point); positive: jump > 0.05 and > 3 s.e.; saturated: beta <= -0.95 or >= -0.02 on both sides."""
    rs = rows32(raw, tags=("F32T",))
    se1 = 2e-4
    out = []
    for chi0 in sorted({r["chi0"] for r in rs}):
        for om0 in TEETH + CONTROLS:
            pts = {round(r["omega"] - om0, 6): r["beta"] for r in rs
                   if r["chi0"] == chi0 and abs(r["omega"] - om0) < 6e-3}
            row = {"chi0": chi0, "omega0": om0, "sigma0": 2 - om0, "kind": "tooth" if om0 in TEETH else "control",
                   "beta": {f"{d:+g}": pts.get(round(-d, 6)) for d in STENCIL}}
            for d in (1e-3, 2e-3, 5e-3):
                lo, hi = pts.get(round(-d, 6)), pts.get(round(d, 6))
                j = None if lo is None or hi is None else hi - lo
                sat = j is not None and ((lo <= -0.95 and hi <= -0.95) or (lo >= -0.02 and hi >= -0.02))
                row[f"jump{d:g}"] = j
                row[f"sat{d:g}"] = sat
                row[f"pos{d:g}"] = j is not None and not sat and j > 0.05 and j > 3 * se1 * math.sqrt(2)
            out.append(row)
    return out


def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (row 1 = teeth: positive, not)."""
    n1, n2, k = a + b, c + d, a + c
    tot = math.comb(n1 + n2, k)
    return sum(math.comb(n1, i) * math.comb(n2, k - i) for i in range(a, min(n1, k) + 1)) / tot


def ftcs16():
    """16-bit FTCS steps of results/ftcs_gap.json (variant d): (prec, nu*, chi*)."""
    d = json.load(open(os.path.join(ROOT, "results", "ftcs_gap.json"), encoding="utf-8"))
    return [s for s in d["series"] if s["var"] == "d" and s["chi_star"]]


def ftcs_steps(rows):
    out = []
    for var in ("d", "a"):
        for nu0 in sorted({r["nu0"] for r in rows if r["var"] == var}):
            L = sorted([r for r in rows if r["var"] == var and r["nu0"] == nu0], key=lambda r: r["chi"])
            star = None
            for a, b in zip(L, L[1:]):
                if a["beta"] <= -0.5 < b["beta"]:
                    t = (-0.5 - a["beta"]) / (b["beta"] - a["beta"])
                    star = math.exp(math.log(a["chi"]) + t * math.log(b["chi"] / a["chi"]))
                    break
            out.append({"var": var, "nu0": nu0, "chi_star": star, "rows": [[r["chi"], r["beta"], r["se"]] for r in L],
                        "lo": max((r["chi"] for r in L if r["beta"] <= -0.9), default=None),
                        "hi": min((r["chi"] for r in L if r["beta"] >= -0.1), default=None)})
    return out


def f3(x, fmt="{:+.3f}"):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt.format(x)


def law_rows(LW):
    out = []
    for name, v in sorted(LW["laws"].items(), key=lambda kv: kv[1]["aic"]):
        co = [f"{t:+.3f} ({c[0]:+.3f}...{c[1]:+.3f})" for t, c in zip(v["theta"], v["theta_ci"])]
        if len(v["a"]) == 3:
            co += [f"exp(a) {p} {math.exp(a):.3f}" for p, a in zip(PRECS, v["a"])]
        elif not v["theta"]:
            co = [f"exp(a) {math.exp(v['a'][0]):.3f} ({math.exp(v['a_ci'][0][0]):.3f}-{math.exp(v['a_ci'][0][1]):.3f})"]
        out.append(f"| {name} | {v['k']} | {v['rms']:.3f} | {v['daic']:.1f} | {'; '.join(co)} | "
                   + " / ".join(f"{v['res_fmt'][p]:+.3f}" for p in PRECS) + " |")
    return out


def analyse(raw, nb=1000, jobs=4):
    rng = np.random.default_rng(2026)
    r16 = rows16()
    r32 = rows32(raw)
    rphys = rows32(raw, U=U_PHYS)
    rft = rows32(raw, kind="ftcs")
    allrows = r16 + r32
    xs = crossings(allrows)
    xs_phys = crossings(rphys)
    B = {p: boot_x0([x for x in xs if x["prec"] == p], nb, rng) for p in PRECS}
    B_hi = {p: boot_x0([x for x in xs if x["prec"] == p and x["side"] == "hi" and not x["near1"]], nb, rng)
            for p in PRECS}
    F = {p: boot_fit([r for r in allrows if r["prec"] == p], nb, rng) for p in PRECS}
    law_fit = eps_law(F, nb, rng) if all(F.values()) else None
    law = eps_law(B, nb, rng) if all(B.values()) else None
    law_hi = eps_law(B_hi, nb, rng) if all(B_hi.values()) else None
    fst = ftcs_steps(rft) if rft else []
    LW = laws(allrows, min(nb, 200), rng) if r32 else None
    LK = laws(allrows, min(nb, 200), rng, LAWS_KN, hi_only=True) if r32 else None
    KS = kn_sets(r32)
    K = {p: kn_fit(KS[p], nb, jobs) for p in PRECS}
    K["fp32 (chi >= 0.3)"] = kn_fit(kn_sets(r32, 0.3)["fp32"], nb, jobs)
    law_kn = eps_law(K, nb, rng)
    T = teeth(raw)
    J = {"laws": LW, "laws_kn": LK, "kn": {p: {k: v for k, v in K[p].items() if k != "boot"} for p in K},
         "eps_law_kn": law_kn, "teeth": T, "fp32_rows": r32, "fp32_phys_rows": rphys, "ftcs_rows": rft, "crossings": xs, "crossings_phys": xs_phys,
         "X0": {p: {k: v for k, v in (B[p] or {}).items() if k != "boot"} for p in PRECS},
         "X0_hi": {p: {k: v for k, v in (B_hi[p] or {}).items() if k != "boot"} for p in PRECS},
         "X0_fit": {p: {k: v for k, v in (F[p] or {}).items() if k != "boot"} for p in PRECS},
         "eps_law": law, "eps_law_hi": law_hi, "eps_law_fit": law_fit, "ftcs_steps": fst}
    L = ["# FP32 stagnation map of the column shear wave (scripts/fp32_map.py)", "",
         f"BGK column shear wave, shifted int36 storage, full equilibrium, RNE, every operation in IEEE binary32 "
         f"(native float32 kernel, bit-identical to the emulated path).  Main set U = 0.01 * 2^-13 = {U_MAIN:.4g} "
         "(U / eps_u = 20.5, as fp16 at U = 1e-2); cross-check U = 1e-2.  beta = rate / rate_64 - 1 per replica over "
         "lambda_64 t in [0.2, 1], rate_64 the shear eigenvalue of the linear BGK map (equal to the fp64 run to "
         "1e-11).  N = round(2 pi (nu / (chi eps_u))^1/2) at exact omega, so chi is within 0.1 % of nominal.  "
         "16-bit rows: the committed design points used by scripts/kinetic_collapse.py (U = 1e-2).", ""]
    L += ["## beta along the fixed-chi lines (fp32, main U)", "",
          "Cells: beta (s.e.) [replicas]; * = some replica frozen at the end of the window.", ""]
    lines = sorted({r["line"] for r in r32})
    oms = sorted({r["omega"] for r in r32})
    L += ["| omega | " + " | ".join(f"chi {c:g}" for c in lines) + " |", "|---|" + "---|" * len(lines)]
    for om in oms:
        cells = []
        for c in lines:
            r = next((r for r in r32 if r["line"] == c and r["omega"] == om), None)
            cells.append("" if r is None else f"{r['beta']:+.3f} ({f3(r['se'], '{:.3f}')}) [{r['reps']}]"
                         + ("*" if r["frozen"] else ""))
        L.append(f"| {om:g} | " + " | ".join(cells) + " |")
    L += ["", "## Crossings beta = -1/2 (fp32, main U)", "",
          "| chi line | omega* | side | N* | steps per e-fold 1/(chi eps) | bracket (omega, beta) |", "|---|---|---|---|---|---|"]
    for x in [x for x in xs if x["prec"] == "fp32"]:
        L.append(f"| {x['line']:g} | {x['omega']:.3f} | {x['side']}{' (near 1)' if x['near1'] else ''} | "
                 f"{x['n']:.0f} | {1 / (x['chi'] * EPS32):.3g} | "
                 + ", ".join(f"({o:g}, {b:+.2f})" for o, b in x["pair"]) + " |")
    L += ["", "## X0 = chi* [omega (2 - omega)]^-1/2 per format", "",
          "Fit (the definition behind 1.03 / 1.19 of PR 27): beta = -1/(1 + (V/X0)^p), V = chi [omega (2 - "
          f"omega)]^-1/2, design points with {CHI_RANGE[0]} <= chi <= {CHI_RANGE[1]}, omega != 1; 95 % bootstrap over "
          f"design points ({nb}).", "", "| format | eps_u | points | X0 (95 %) | p | beta rms |", "|---|---|---|---|---|---|"]
    for p in PRECS:
        f = F[p]
        if f:
            L.append(f"| {p} | 2^{int(round(math.log2(EPS[p])))} | {f['n']} | {f['x0']:.3f} ({f['ci'][0]:.3f}-"
                     f"{f['ci'][1]:.3f}) | {f['p']:.2f} | {f['rms']:.3f} |")
    if law_fit:
        L += ["", f"* X0 (fit) against eps_u: p = {law_fit['p']:+.3f} (95 % {law_fit['p_ci'][0]:+.3f} ... "
              f"{law_fit['p_ci'][1]:+.3f}).  Pairwise: "
              + "; ".join(f"{k} = {v['ratio']:.3f} ({v['ci'][0]:.3f}-{v['ci'][1]:.3f}), p = {v['p']:+.3f}"
                          for k, v in law_fit["pairs"].items()), ""]
    L += ["Model-free version: "
          f"geometric mean over the crossings with {CHI_RANGE[0]} <= chi <= {CHI_RANGE[1]}; 95 % bootstrap over "
          f"crossings ({nb}); scatter = sd of ln(chi* g^1/2).", "",
          "| format | eps_u | crossings | X0 (95 %) | scatter | omega > 1 side only (excl. near 1): X0 (95 %) |",
          "|---|---|---|---|---|---|"]
    for p in PRECS:
        b, h = B[p], B_hi[p]
        L.append(f"| {p} | 2^{int(round(math.log2(EPS[p])))} | {b['n'] if b else 0} | "
                 + (f"{b['x0']:.3f} ({b['ci'][0]:.3f}-{b['ci'][1]:.3f}) | {b['scatter']:.2f}" if b else "- | -")
                 + " | " + (f"{h['x0']:.3f} ({h['ci'][0]:.3f}-{h['ci'][1]:.3f}), {h['n']}" if h else "-") + " |")
    for nm, lw in (("all crossings", law), ("omega > 1 side", law_hi)):
        if lw:
            L += ["", f"* X0 against eps_u ({nm}): ln X0 = a + p ln eps_u, p = {lw['p']:+.3f} "
                  f"(95 % {lw['p_ci'][0]:+.3f} ... {lw['p_ci'][1]:+.3f}).  Pairwise: "
                  + "; ".join(f"{k} = {v['ratio']:.3f} ({v['ci'][0]:.3f}-{v['ci'][1]:.3f}), p = {v['p']:+.3f}"
                              for k, v in lw["pairs"].items())]
    L += ["", "## Over-relaxation branch in the manuscript form: chi* = A Kn_Delta^q, Kn_Delta = 3 nu = 1/omega - 1/2", "",
          "As paper/scripts/v8_numbers.stats: q profiled (x = chi Kn^-q), A at q = 1/2 (= X0 / 3^1/2 with X0 = chi*/nu^1/2, "
          f"given once for the nu form); 95 % cluster bootstrap over design points ({nb}).  16 bit: the 'old + new, omega "
          ">= 1' set of scripts/q_pin.py (reproduces 2.10 / 2.84).  fp32: main-U rows with omega >= 1.", "",
          "| format | eps_u | points | q (95 %) | A (95 %) | X0 = chi*/nu^1/2 | p | rms at q / q = 1/2 |",
          "|---|---|---|---|---|---|---|---|"]
    for p, k in K.items():
        e = EPS[p.split()[0]]
        L.append(f"| {p} | 2^{int(round(math.log2(e)))} | {k['n']} | {k['q']:.2f} ({k['q95'][0]:.2f}-{k['q95'][1]:.2f}) | "
                 f"{k['x0']:.2f} ({k['ci'][0]:.2f}-{k['ci'][1]:.2f}) | {k['X0_nu']:.2f} | {k['p']:.2f} | "
                 f"{k['rms_q']:.3f} / {k['rms_half']:.3f} |")
    L += ["", f"* A against eps_u (fp16, bf16, fp32): ln A = a + s ln eps_u, s = {law_kn['p']:+.3f} (95 % "
          f"{law_kn['p_ci'][0]:+.3f} ... {law_kn['p_ci'][1]:+.3f}).  Pairwise: "
          + "; ".join(f"{k} = {v['ratio']:.3f} ({v['ci'][0]:.3f}-{v['ci'][1]:.3f}), s = {v['p']:+.3f}"
                      for k, v in law_kn["pairs"].items() if "(" not in k)]
    if LK:
        L += ["", f"Laws for the over-relaxation branch over all three formats (design points with omega > 1, "
              f"{CHI_FIT[0]} <= chi <= {CHI_FIT[1]}; {LK['n']}: " + ", ".join(f"{p} {LK['n_fmt'][p]}" for p in PRECS)
              + ").  ln chi* = a + law, same fit and bootstrap as below.", "",
              "| law | k | beta rms | dAIC | coefficients (95 %) | res fp16 / bf16 / fp32 |", "|---|---|---|---|---|---|"]
        L += law_rows(LK)
    if LW:
        L += ["", "## Cross-format laws for the threshold", "",
              f"All design points of the three formats with {CHI_FIT[0]} <= chi <= {CHI_FIT[1]}, omega != 1 "
              f"({LW['n']}: " + ", ".join(f"{p} {LW['n_fmt'][p]}" for p in PRECS) + ").  beta = -1/(1 + (chi/chi*)^p), "
              "ln chi* = a + law; at fixed (chi, omega) the formats differ only in eps_u and N ~ eps_u^-1/2.  "
              "AIC = n ln rms^2 + 2k; 95 % bootstrap within formats.  res = mean residual beta(model) - beta per "
              "format.", "",
              "| law | k | beta rms | dAIC | coefficients (95 %) | res fp16 / bf16 / fp32 |", "|---|---|---|---|---|---|"]
        L += law_rows(LW)
        L += ["", "Crossings in wavelength terms (tau = 1/omega, k* = 2 pi / N*):", "",
              "| format | chi line | omega* | N* | tau k* | (tau k*)^2 / eps_u | chi* g^-1/2 |", "|---|---|---|---|---|---|---|"]
        for x in sorted(xs, key=lambda x: (PRECS.index(x["prec"]), x["line"], x["omega"])):
            if not x["near1"]:
                tk = 2 * math.pi / x["n"] / x["omega"]
                L.append(f"| {x['prec']} | {x['line']:g} | {x['omega']:.3f} | {x['n']:.0f} | {tk:.3g} | "
                         f"{tk ** 2 / EPS[x['prec']]:.3g} | {x['chi'] * math.sqrt(g2(x['omega'])):.3f} |")
    if T:
        L += ["", "## sigma = k/4 steps in fp32 (rule of notes/kinetic-prereg.md, PR 27)", "",
              "One replica per point (replica s.d. <= 2e-4 at this U).  jump = beta(omega0 + d) - beta(omega0 - d).", "",
              "| chi | omega0 | sigma0 | kind | beta at sigma offsets -5e-3 ... +5e-3 | jump 1e-3 | 2e-3 | 5e-3 |",
              "|---|---|---|---|---|---|---|---|"]
        for t in T:
            bs = ", ".join(f3(t["beta"][f"{d:+g}"]) for d in sorted(STENCIL))
            L.append(f"| {t['chi0']:g} | {t['omega0']:g} | {t['sigma0']:g} | {t['kind']} | {bs} | "
                     + " | ".join(f3(t[f"jump{d:g}"]) + (" s" if t[f"sat{d:g}"] else "") + (" +" if t[f"pos{d:g}"] else "")
                                  for d in (1e-3, 2e-3, 5e-3)) + " |")
        for d in (1e-3, 2e-3):
            ns = {k: [t for t in T if t["kind"] == k and not t[f"sat{d:g}"] and t[f"jump{d:g}"] is not None]
                  for k in ("tooth", "control")}
            a = sum(t[f"pos{d:g}"] for t in ns["tooth"])
            c = sum(t[f"pos{d:g}"] for t in ns["control"])
            if ns["tooth"] and ns["control"]:
                p = fisher_greater(a, len(ns["tooth"]) - a, c, len(ns["control"]) - c)
                L.append(f"* d = {d:g}: teeth positive {a}/{len(ns['tooth'])}, controls {c}/{len(ns['control'])}, "
                         f"one-sided Fisher p = {p:.3g}")
    if rphys:
        L += ["", "## Replicas at U = 1e-2: frozen and bimodal configurations", "",
              "frozen = beta <= -0.9 in that replica.", ""]
        for r in rphys:
            bb = np.array(r["betas"])
            nf = int(np.sum(bb <= -0.9))
            L.append(f"* chi {r['line']:g}, omega {r['omega']:g}: {nf}/{len(bb)} frozen; others "
                     f"{f3(float(np.mean(bb[bb > -0.9])) if nf < len(bb) else None)} "
                     f"(s.d. {f3(float(np.std(bb[bb > -0.9])) if len(bb) - nf > 1 else None, '{:.3f}')})")
    L += ["", "## omega = 1 exactly and its neighbours (fp32)", ""]
    for c in lines:
        rs = {r["omega"]: r for r in r32 if r["line"] == c and abs(r["omega"] - 1) <= 0.05 + 1e-9}
        if 1.0 in rs:
            L.append(f"* chi {c:g}: " + ", ".join(f"{o:g}: {rs[o]['beta']:+.3f}" for o in sorted(rs)))
    L += ["", "## sigma = 1/2 (omega = 1.5) and its neighbours (fp32)", ""]
    for c in lines:
        rs = {r["omega"]: r for r in r32 if r["line"] == c and 1.44 <= r["omega"] <= 1.56}
        if len(rs) >= 3:
            L.append(f"* chi {c:g}: " + ", ".join(f"{o:g}: {rs[o]['beta']:+.3f}" for o in sorted(rs)))
    pos = [r for r in r32 if r["beta"] > 0.05]
    L += ["", f"## beta > 0.05 (decaying faster than fp64): {len(pos)} configurations", ""]
    L += [f"* chi {r['chi']:.3f}, omega {r['omega']:g}, N {r['n']}: {r['beta']:+.3f} ({f3(r['se'], '{:.3f}')})"
          for r in pos]
    if rphys:
        L += ["", "## Cross-check U = 1e-2 (U / eps_u = 1.7e5) against the main U", "",
              "| chi line | omega | beta, U = 1e-2 | beta, main U |", "|---|---|---|---|"]
        for r in rphys:
            m = next((q for q in r32 if q["line"] == r["line"] and q["omega"] == r["omega"]), None)
            L.append(f"| {r['line']:g} | {r['omega']:g} | {r['beta']:+.3f} ({f3(r['se'], '{:.3f}')}) | "
                     f"{f3(m['beta']) if m else '-'} |")
        L += ["", "Crossings at U = 1e-2: " + (", ".join(f"chi {x['line']:g}: omega* {x['omega']:.3f}"
                                                        for x in xs_phys) or "none")]
    if fst:
        L += ["", "## FTCS heat equation in fp32", "",
              "chi = nu k_h^2 / eps_u, U = 1e-2, 8 replicas, same window.  chi_lo / chi_hi: last chi with beta <= "
              "-0.9 / first with beta >= -0.1.  16-bit (results/ftcs_gap.json, variant d) for comparison.", "",
              "| variant | nu | chi* | chi_lo | chi_hi | beta along chi |", "|---|---|---|---|---|---|"]
        for s in fst:
            L.append(f"| {s['var']} | {s['nu0']:g} | {f3(s['chi_star'], '{:.3f}')} | {f3(s['lo'], '{:g}')} | "
                     f"{f3(s['hi'], '{:g}')} | " + ", ".join(f"{c:g}: {b:+.2f}" for c, b, _ in s["rows"]) + " |")
        L += ["", "16-bit variant d: " + "; ".join(f"{s['prec']} nu* {s['nu_star']:.2g}: {s['chi_star']:.2f}"
                                                  for s in ftcs16())]
    open(os.path.join(ROOT, "results", "fp32_map.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "fp32_map.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(L))
    figure(allrows, xs, B, fst, K)


def figure(rows, xs, B, fst, K):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    norm = Normalize(-1, 0.3)
    cmap = plt.get_cmap("RdYlBu")
    om = np.linspace(0.45, 1.999, 400)
    for a, p in zip(ax, PRECS):
        rs = [r for r in rows if r["prec"] == p]
        sc = a.scatter([r["omega"] for r in rs], [r["chi"] for r in rs], c=[r["beta"] for r in rs], cmap=cmap,
                       norm=norm, s=9, marker="s", lw=0)
        x = [c for c in xs if c["prec"] == p]
        a.plot([c["omega"] for c in x], [c["chi"] for c in x], "o", mfc="none", mec="k", ms=3.2, mew=0.6)
        if B.get(p):
            a.plot(om, B[p]["x0"] * np.sqrt(om * (2 - om)), "-", color="k", lw=0.8)
            a.text(0.04, 0.95, rf"$X_0={B[p]['x0']:.2f}$", transform=a.transAxes, va="top", fontsize=6.5)
        oh = om[om > 1]
        a.plot(oh, K[p]["x0"] * np.sqrt(1 / oh - 0.5), "--", color="k", lw=0.8)
        a.text(0.04, 0.86, rf"$A={K[p]['x0']:.2f}$ (dashed)", transform=a.transAxes, va="top", fontsize=6.5)
        a.axvline(1, color="0.5", lw=0.5, ls=":")
        a.set_yscale("log")
        a.set_xlim(0.45, 2.0)
        a.set_ylim(0.08, 4)
        a.set_xlabel(r"$\omega$")
        a.set_title(rf"{p}, $\epsilon_u=2^{{{int(round(math.log2(EPS[p])))}}}$", fontsize=7)
    ax[0].set_ylabel(r"$\chi=\nu k^2/\epsilon_u$")
    ax[0].set_yticks([0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 3])
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(r"$\beta$")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_fp32_map.{ext}"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--set", default="pilot")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw_fp32"))
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.bench:
        bench()
    if a.estimate or a.run:
        cfgs = [c for name in a.set.split(",") for c in SETS[name]()]
        us = units(cfgs)
        print(f"set {a.set}: {len(cfgs)} configurations, {len(us)} units, "
              f"{sum(map(unit_seconds, us)) / 3600:.1f} core-h, longest unit {max(map(unit_seconds, us)) / 3600:.2f} h")
        if a.estimate:
            for c in cfgs:
                print(f"  chi0={c['chi0']} omega={c['omega']} N={c['n']} chi={c['chi']:.3f} U={c['U']:.3g} "
                      f"R={c['reps']}: {c['reps'] * unit_seconds(c) / 3600:.2f} core-h")
        if a.run:
            run(cfgs, a.raw, a.jobs)
    if a.analyse:
        analyse(a.raw, a.boot, a.jobs)
