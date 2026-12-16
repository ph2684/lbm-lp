"""Linear white-noise theory of the 16-bit LBM under stochastic rounding (SR), and its test.

    uv run python scripts/sr_law.py selftest                      # kernel against theory_lab.Col / lbmlp.fast
    uv run python scripts/sr_law.py predict [--jobs 4]            # WP0 -> results/sr_law_predict.{json,md}
    uv run python scripts/sr_law.py predict3 [--jobs 6]           # WP3 addendum -> results/sr_law_wp3_predict.*
    uv run python scripts/sr_law.py estimate [--set WP1,WP2]      # core-hour estimate of the runs
    uv run python scripts/sr_law.py run --set WP1 [--jobs 6] [--raw DIR]   # -> DIR/sr_law_runs.jsonl
    uv run python scripts/sr_law.py compact [--raw DIR]           # -> results/sr_law_runs.jsonl.gz
    uv run python scripts/sr_law.py analyse                       # -> results/sr_law_wp{1,2}.{json,md}
    uv run python scripts/sr_law.py figures                       # -> results/fig_sr_law_*.{pdf,png}
    uv run python scripts/sr_law.py analyse3 / figures3           # WP3 -> results/sr_law_wp3.*, fig_sr_law_wp3.*

Kernel: the column D2Q9 kernel of ``theory_lab.run_col`` (shifted int36 storage, sigma form, Horner equilibrium,
NX = 1), the same operations in the same order, with a rounding switch ``sr`` (0 RtN, 1 SR) passed to
``lbmlp.fast._round``.  With ``sr = 0`` it is bit-identical to ``theory_lab.Col`` (hence to ``lbmlp.fast``); with
``sr = 1`` it agrees with ``lbmlp.fast`` in distribution (``selftest``, as ``results/sr_equiv.md``).

Model (WP0, ``notes/sr-law-predictions.md``).  The x-odd sector of the column (populations G1 - G3, G5 - G6,
G8 - G7 per node: a0, a+, a-) carries the shear wave and is closed under the linearised step: a0 stays, a+
streams by +1, a- by -1, and the collision is C = (sigma - 1) I + (2 - sigma) e 1^T with e = (2/3, 1/6, 1/6).
Every SR rounding error is zero-mean and independent; its size is proportional to the magnitude of the operands,
so the per-step kick is proportional to the local amplitude.  In the frame normalised by the deterministic decay
(x~ = x / A(t)) the kicks have a constant covariance Q~ (sampled from single steps: the input), the shear mode at
k is a random walk with variance q t, and every other mode has the covariance of the discrete Lyapunov recursion
P~(t+1) = (L / a) P~(t) (L / a)^T + Q~ (the prediction).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _round  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24}
PRECS = ("fp16", "bf16")
TAG = "SL"
F64 = _FMT["fp64"]


# --- kernel ---------------------------------------------------------------------------------------------------

GROUPS = ("moments", "divide", "usq", "poly", "feq", "neq", "relax")  # rounding groups of ``_col``, bit g of mask
ALL = (1 << len(GROUPS)) - 1


@nb.njit(cache=True)
def _rg(y, fm, sr, st, on):
    return _round(y, fm, sr, st) if on else y


@nb.njit(cache=True, error_model="numpy")
def _col(f, g, nsteps, fm, sr, K, sigma, c45, c15, R_ref, st, split, mask=ALL):
    """theory_lab.run_col (shift, BGK sigma form, qmode 0 or 3 = split) with rounding mode ``sr``.  ``mask``: the
    operation groups (GROUPS) that are rounded; the others are carried in fp64 (kick attribution only)."""
    nR, NY = f.shape[1], f.shape[2]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    c3 = 3.0
    o0, o1, o2, o3 = mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1
    o4, o5, o6 = (mask >> 4) & 1, (mask >> 5) & 1, (mask >> 6) & 1
    fi = np.empty(9)
    feq = np.empty(9)
    neq = np.empty(9)
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                for i in range(9):
                    fi[i] = f[i, r, y]
                m = fi[0]
                for i in range(1, 9):
                    m = _rg(m + fi[i], fm, sr, st, o0)
                jx = fi[1]
                jx = _rg(jx - fi[3], fm, sr, st, o0)
                jx = _rg(jx + fi[5], fm, sr, st, o0)
                jx = _rg(jx - fi[6], fm, sr, st, o0)
                jx = _rg(jx - fi[7], fm, sr, st, o0)
                jx = _rg(jx + fi[8], fm, sr, st, o0)
                jy = fi[2]
                jy = _rg(jy - fi[4], fm, sr, st, o0)
                jy = _rg(jy + fi[5], fm, sr, st, o0)
                jy = _rg(jy + fi[6], fm, sr, st, o0)
                jy = _rg(jy - fi[7], fm, sr, st, o0)
                jy = _rg(jy - fi[8], fm, sr, st, o0)
                R = _rg(R_ref + m, fm, sr, st, o1)
                drho = _rg(m / 36.0, fm, sr, st, o1)
                rho = _rg(R / 36.0, fm, sr, st, o1)
                ux = _rg(jx / R, fm, sr, st, o1)
                uy = _rg(jy / R, fm, sr, st, o1)
                usq = _rg(_rg(ux * ux, fm, sr, st, o2) + _rg(uy * uy, fm, sr, st, o2), fm, sr, st, o2)
                b = _rg(c15 * usq, fm, sr, st, o2)
                for i in range(9):
                    if cx[i] == 0:
                        c = cy[i] * uy
                    elif cy[i] == 0:
                        c = cx[i] * ux
                    else:
                        c = _rg(cx[i] * ux + cy[i] * uy, fm, sr, st, o3)
                    if split:
                        aq = _rg(_rg(c45 * c, fm, sr, st, o3) * c, fm, sr, st, o3)
                        P = _rg(_rg(c3 * c, fm, sr, st, o3) + _rg(aq - b, fm, sr, st, o3), fm, sr, st, o3)
                    else:
                        a = _rg(_rg(c45 * c, fm, sr, st, o3) + c3, fm, sr, st, o3)
                        a = _rg(a * c, fm, sr, st, o3)
                        P = _rg(a - b, fm, sr, st, o3)
                    feq[i] = _rg(K[i] * _rg(drho + _rg(rho * P, fm, sr, st, o4), fm, sr, st, o4), fm, sr, st, o4)
                for i in range(9):
                    neq[i] = _rg(fi[i] - feq[i], fm, sr, st, o5)
                for i in range(9):
                    v = _rg(_rg(sigma * neq[i], fm, sr, st, o6) - neq[i], fm, sr, st, o6)
                    v = _rg(feq[i] + v, fm, sr, st, o6)
                    g[i, r, (y + cy[i]) % NY] = v
        for i in range(9):
            for r in range(nR):
                for y in range(NY):
                    f[i, r, y] = g[i, r, y]
    return nsteps


class Column:
    """Shear-wave column: initial state of ``second_var_runs.build`` (exact fp64 populations, dithered per replica
    for 16-bit formats), stepped by ``_col``.  ``rounding``: 'sr' or 'rne'; ``variant``: horner, split, linear."""

    def __init__(self, prec, n, nu, U, reps, rounding="sr", variant="horner", tag=TAG, salt="", init="dither"):
        """``rounding``: 'sr', 'rne' or 'fp64' (fp64 arithmetic with the coefficients of ``prec``: the companion /
        reference run).  ``init``: 'dither' (sub-ulp SR of the exact populations, independent per replica) or
        'exact' (the fp64 populations)."""
        from second_var_runs import build, job, key
        self.j = job(tag, "shear", prec, n, nu, U=U, reps=reps)
        self.seed = zlib.crc32((key(self.j) + salt).encode())
        s, modes = build(self.j, self.seed)
        self.prec, self.n, self.nu, self.U = prec, n, nu, U
        self.mode = modes[0][0, 0, :].copy()  # sin(k y)
        if init == "exact" and prec != "fp64":
            s0, _ = build(dict(self.j, prec="fp64"), self.seed)
            self.f = np.ascontiguousarray(s0.f.astype(np.float64)[:, :, 0, :])
        else:
            self.f = np.ascontiguousarray(s.f.astype(np.float64)[:, :, 0, :])
        self.g = np.empty_like(self.f)
        self.fm = F64 if rounding == "fp64" else _FMT[prec]
        self.sr = 1 if (rounding == "sr" and prec != "fp64") else 0
        self.K = np.array([float(k) for k in s.K])
        self.sigma = float(s.sigma)
        lin = variant == "linear"
        self.c45 = 0.0 if lin else float(s.c45)
        self.c15 = 0.0 if lin else float(s.c15)
        self.split = variant == "split"
        self.R_ref = 36.0
        self.st = np.array([(self.seed * 1000003 + 12345 + (7 if self.sr else 0)) % 2**64], dtype=np.uint64)
        self.t = 0
        self.lam = nu * (2 * math.pi / n) ** 2

    def step(self, n):
        if n > 0:
            _col(self.f, self.g, n, self.fm, self.sr, self.K, self.sigma, self.c45, self.c15, self.R_ref, self.st,
                 self.split)
            self.t += n

    def amp(self, f=None):
        G = self.f if f is None else f
        m = G.sum(axis=0)
        jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
        return ((jx / (self.R_ref + m)) * self.mode).sum(-1) / (self.mode**2).sum(-1)


def odd(G):
    """x-odd populations (a0, a+, a-) = (G1 - G3, G5 - G6, G8 - G7); G (9, ..., N) -> (3, ..., N)."""
    return np.stack([G[1] - G[3], G[5] - G[6], G[8] - G[7]])


CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
SHIFT = (0, 1, -1)  # streaming of (a0, a+, a-) along y
C_PI = np.array([0.0, 1.0, -1.0])            # Pi_xy = a+ - a-
C_Q = np.array([-1 / 3, 2 / 3, 2 / 3])        # Q = a+ + a- - J / 3
C_J = np.array([1.0, 1.0, 1.0])               # J = j_x


# --- linear model (x-odd sector) ------------------------------------------------------------------------------

class Model:
    """Linearised step of the x-odd sector for a column of n nodes and stored sigma: L = S C.

    Per wavenumber k_j = 2 pi j / n the 3x3 block is diag(1, e^{-i k}, e^{i k}) C.  ``sh[j]`` is the shear branch
    (continued from j = 0, where it is the conserved J), with right vector v_j (normalised to sum_c v = 36, so
    that its coordinate is a velocity amplitude) and left vector w_j (from the null space of (L_j - mu)^H, so it
    stays accurate where the two ghost branches nearly coincide), w_j^H v_j = 1.  The real-space shear mode
    vectors are V_j(c, y) = v_j[c] e^{i k_j y}, rows W_j(c, y) = conj(w_j[c]) e^{-i k_j y} / n."""

    def __init__(self, n, sigma, C=None):
        """``C``: a 3x3 collision matrix of the x-odd sector in place of the BGK one (TRT,
        ``scripts/counterexamples.py``); the default is unchanged."""
        self.n, self.sigma = n, sigma
        e = np.array([2 / 3, 1 / 6, 1 / 6])
        if C is None:
            C = (sigma - 1) * np.eye(3) + (2 - sigma) * np.outer(e, np.ones(3))
        self.C = C
        self.mu = np.zeros((n, 3), complex)
        self.mush = np.zeros(n, complex)
        self.v = np.zeros((n, 3), complex)
        self.w = np.zeros((n, 3), complex)
        prev = e / np.linalg.norm(e)
        for j in range(n // 2 + 1):
            k = 2 * math.pi * j / n
            Lh = np.diag([1, np.exp(-1j * k), np.exp(1j * k)]) @ C
            mu, vr = np.linalg.eig(Lh)
            vr = vr / np.linalg.norm(vr, axis=0)
            s = int(np.argmax(np.abs(prev.conj() @ vr)))
            v = vr[:, s]
            prev = v
            _, _, vh = np.linalg.svd((Lh - mu[s] * np.eye(3)).conj().T)
            w = vh[-1].conj()
            v = v * 36.0 / v.sum()
            w = w / np.conj(w.conj() @ v)
            self.mu[j], self.mush[j], self.v[j], self.w[j] = mu, mu[s], v, w
            if 0 < j < n - j:  # the block at -k is the complex conjugate
                self.mu[n - j], self.mush[n - j], self.v[n - j], self.w[n - j] = mu.conj(), np.conj(mu[s]), v.conj(), w.conj()
        self.a = float(self.mush[1].real)
        self.lam = -math.log(self.a)
        y = np.arange(n)
        self.sin = np.sin(2 * math.pi * y / n)

    def shear_rows(self, js=None):
        """Rows W (len(js), 3, n) and vectors V (len(js), 3, n) of the shear modes at wavenumber indices js."""
        js = range(self.n) if js is None else js
        y = np.arange(self.n)
        W = np.array([self.w[j].conj()[:, None] * np.exp(-2j * math.pi * j * y / self.n)[None, :] / self.n for j in js])
        V = np.array([self.v[j][:, None] * np.exp(2j * math.pi * j * y / self.n)[None, :] for j in js])
        return W, V

    def amp_coef(self, V):
        """A_meas (sin projection of u_x = J / 36) of each vector V (modes, 3, n) -> (modes,) complex."""
        return (V.sum(axis=1) / 36.0 * self.sin).sum(-1) / (self.sin**2).sum()

    @staticmethod
    def unstream_rows(W):
        """Rows acting on pre-streaming kicks: (W S)(c, y) = W(c, y + s_c)."""
        return np.stack([np.roll(W[:, c, :], -SHIFT[c], axis=-1) for c in range(3)], axis=1)

    def modal_Q(self, Wa, Qpre):
        """W_a S Qpre S^T W_a^H for pre-streaming kick covariances Qpre (n, 3, 3) (independent between nodes)."""
        Ua = self.unstream_rows(Wa)
        return np.einsum("acy,ycd,bdy->ab", Ua, Qpre, Ua.conj())

    def shear_k(self):
        """w_s (3, n): functional on post-streaming kicks giving the change of A_meas carried by the shear modes
        at +-k (which then decay with a, as the deterministic wave)."""
        W, V = self.shear_rows([1, self.n - 1])
        return np.einsum("m,mcy->cy", self.amp_coef(V), W).real

    def dense(self):
        """Real-space L (3n x 3n, index c n + y), the streaming matrix S and the shear projector."""
        n = self.n
        S = np.zeros((3 * n, 3 * n))
        for c in range(3):
            for y in range(n):
                S[c * n + (y + SHIFT[c]) % n, c * n + y] = 1.0
        L = S @ np.kron(self.C, np.eye(n))
        W, V = self.shear_rows()
        Psh = np.real(V.reshape(n, -1).T @ W.reshape(n, -1))
        return L, S, Psh


def lyap(La, Q, t):
    """P(t) = sum_{s < t} La^s Q La^sT by binary doubling."""
    P = np.zeros_like(Q)
    A = np.eye(len(Q))
    Pm, Am = Q.copy(), La.copy()  # block of length m = 1
    first = True
    while t > 0:
        if t & 1:
            P = Pm.copy() if first else P + A @ Pm @ A.T
            A = Am @ A if not first else Am.copy()
            first = False
        t >>= 1
        if t:
            Pm = Pm + Am @ Pm @ Am.T
            Am = Am @ Am
    return P


# --- WP0: input (single-step kicks) and prediction ---------------------------------------------------------------

LAMTS = (0.2, 0.6, 1.0)   # snapshot times (decay times) for the kick covariance
WIN = (0.2, 1.0)          # beta window (decay times)
SPD = 100                 # amplitude samples per decay time
MDRAW = 512               # single-step draws per snapshot


def sample_kicks(prec, n, nu, U, variant="horner", lamts=LAMTS, M=MDRAW, mask=ALL):
    """Pre-streaming SR kicks of one step on the x-odd sector, in units of the current amplitude A_meas.

    The state at each snapshot is the fp64 trajectory (coefficients of ``prec``) from the exact initial state,
    rounded to ``prec`` by SR (a stored state); the kick is (SR step) - (fp64 step) from that same state, drawn M
    times.  Returns per snapshot: Qpre (n, 3, 3) and the mean kick (3, n), both / A (and / A^2)."""
    from lbmlp.steady import dither
    c = Column(prec, n, nu, U, 1, rounding="fp64", init="exact", variant=variant, salt="Q")
    st = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    out = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), prec, c.seed + c.t)
        A = float(c.amp(S)[0])
        F = np.ascontiguousarray(np.repeat(S, M, axis=1))
        _col(F, np.empty_like(F), 1, _FMT[prec], 1, c.K, c.sigma, c.c45, c.c15, c.R_ref, st, c.split, mask)
        E = S.copy()
        _col(E, np.empty_like(E), 1, F64, 0, c.K, c.sigma, c.c45, c.c15, c.R_ref, st, c.split)
        kick = F - E
        pre = np.stack([np.roll(kick[i], -CY[i], axis=-1) for i in range(9)])
        o = odd(pre) / A  # (3, M, n)
        mean = o.mean(axis=1)
        dev = o - mean[:, None, :]
        Q = np.einsum("cmy,dmy->ycd", dev, dev) / (M - 1)
        out.append({"lamt": lt, "t": c.t, "A": A, "Q": Q, "mean": mean})
    return c.sigma, out


def ols_weights(t):
    t = np.asarray(t, float)
    d = t - t.mean()
    return d / (d * d).sum()


def sample_times(lam, ne=WIN[1], spd=SPD):
    steps = math.ceil(ne / lam)
    every = max(1, int(1 / (lam * spd)))
    return np.unique(np.append(np.arange(0, steps + 1, every), steps)), steps


def predict_point(prec, n, nu, U, variant="horner", ghosts=False, mask=ALL):
    """The linear-noise prediction for one configuration (see the module docstring and the WP0 note)."""
    eps = EPS[prec]
    sigma, snaps = sample_kicks(prec, n, nu, U, variant, mask=mask)
    mdl = Model(n, sigma)
    lam_an = nu * (2 * math.pi / n) ** 2
    ws = mdl.shear_k()
    a = mdl.a
    u = mdl.unstream_rows(ws[None])[0]
    q, b, bse = [], [], []
    for s in snaps:
        qq = float(np.einsum("cy,ycd,dy->", u, s["Q"], u)) / a**2
        q.append(qq)
        b.append(float((u * s["mean"]).sum()) / a)
        bse.append(math.sqrt(qq / MDRAW))
    q = np.array(q)
    lts = np.array([s["lamt"] for s in snaps])
    t, steps = sample_times(lam_an)
    grid = np.arange(steps)
    Vc = np.concatenate([[0.0], np.cumsum(np.interp(lam_an * grid, lts, q))])  # V(t) = sum_{s < t} q(s)
    V = Vc[t]
    sel = (lam_an * t >= WIN[0] - 1e-12) & (lam_an * t <= WIN[1] + 1e-12)
    g = ols_weights(t[sel])
    lam = mdl.lam
    out = {"prec": prec, "n": n, "nu": nu, "U": U, "r": U / eps, "variant": variant, "sigma": sigma,
           "omega_hat": 2 - sigma, "kn": 1 / (2 - sigma) - 0.5, "lam": lam, "lam_an": lam_an, "chi": lam_an / eps,
           "q": q.tolist(), "kappa": (q * n / eps**2).tolist(), "lamts": lts.tolist(),
           "b": b, "b_se": bse, "A_snap": [s["A"] for s in snaps],
           "V_end": float(V[-1]), "V_at": {f"{x:g}": float(Vc[min(steps, int(round(x / lam_an)))]) for x in lts},
           "beta_bias": float(g @ (V[sel] / 2)) / lam,
           "beta_sd": math.sqrt(float(g @ np.minimum(V[sel][:, None], V[sel][None, :]) @ g)) / lam}
    if ghosts:
        out.update(ghost_stats(mdl, snaps, eps))
    return out


def node_rows(n, cvec):
    R = np.zeros((n, 3 * n))
    for y in range(n):
        for c in range(3):
            R[y, c * n + y] = cvec[c]
    return R


def fourier_rows(n, j):
    """x_hat_j = sum_y x(c, y) e^{-i k_j y}: (3, 3n)."""
    F = np.zeros((3, 3 * n), complex)
    ph = np.exp(-2j * math.pi * j * np.arange(n) / n)
    for c in range(3):
        F[c, c * n:(c + 1) * n] = ph
    return F


def ghost_stats(mdl, snaps, eps):
    """Ghost statistics at a node and at k, the shear-mode (momentum) spectrum and the measurement noise of A_meas
    from the ghosts at +-k, from the time-dependent Lyapunov recursion (Q~ held at each snapshot's value)."""
    n, a = mdl.n, mdl.a
    L, S, Psh = mdl.dense()
    Pg = np.eye(3 * n) - Psh
    La = L / a
    D = La - np.eye(3 * n)
    om = 2 - mdl.sigma
    Wsh, Vsh = mdl.shear_rows()
    Wf = Wsh.reshape(n, -1)
    F1 = fourier_rows(n, 1)
    G1 = (np.eye(3) - np.outer(mdl.v[1], mdl.w[1].conj())) @ F1  # ghost content at k
    Ak = np.zeros(3 * n)
    for c in range(3):
        Ak[c * n:(c + 1) * n] = mdl.sin / 36.0 / (mdl.sin**2).sum()
    Akg = Ak @ Pg
    res = {"mu_k": [[float(x.real), float(x.imag)] for x in mdl.mu[1] / a], "snap": []}
    for s in snaps:
        Qb = np.zeros((3 * n, 3 * n))
        for y in range(n):
            idx = [c * n + y for c in range(3)]
            Qb[np.ix_(idx, idx)] = s["Q"][y]
        Qt = S @ Qb @ S.T
        P = lyap(La, Qt, max(1, s["t"]))
        Pgh = Pg @ P @ Pg.T
        dP = D @ P @ D.T + Qt
        row = {"lamt": s["lamt"], "t": s["t"]}
        for name, cvec in (("Pi", C_PI), ("Q", C_Q)):
            R = node_rows(n, cvec)
            var = np.einsum("yi,ij,yj->y", R, Pgh, R)
            lag = np.einsum("yi,ij,yj->y", R, La @ Pgh, R)
            dv = np.einsum("yi,ij,yj->y", R, dP, R)
            kick = np.einsum("yi,ij,yj->y", R, Qt, R)
            row[name] = {"rms": math.sqrt(var.mean()) / eps, "rho1": float(lag.mean() / var.mean()),
                         "g_half_step": math.sqrt(dv.mean()) / 2 / eps, "s_kick": math.sqrt(kick.mean()) / eps,
                         "ar1": math.sqrt(kick.mean() / (om * (2 - om))) / eps}
        c0 = np.trace(G1 @ Pgh @ G1.conj().T).real
        c1 = np.trace(G1 @ La @ Pgh @ G1.conj().T)
        row["ghost_k"] = {"rms": math.sqrt(c0) / n / eps, "rho1_re": float(c1.real / c0), "rho1_im": float(c1.imag / c0)}
        row["sigma_g"] = math.sqrt(max(float(Akg @ P @ Akg), 0.0)) / eps
        spec = np.real(np.einsum("ji,ik,jk->j", Wf, P, Wf.conj()))
        sp = np.zeros(n // 2 + 1)
        for j in range(n):
            sp[min(j, n - j)] += spec[j]
        row["spec"] = (sp / eps**2).tolist()
        res["snap"].append(row)
    return res


# --- designs ----------------------------------------------------------------------------------------------------

OMEGAS = (0.6, 0.8, 1.0, 1.2, 1.5, 1.7, 1.9, 1.95, 1.98)
WP1_N = (16, 32, 64, 128)
WP1_U = 0.01
WP1_REPS = 32
CHIS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
RATIOS = (20.48, 2.56)
NE_LT = 12          # long-time runs: decay times
COST_NS = {"sr": 600e-9, "rne": 420e-9, "fp64": 60e-9}  # seconds per replica-node-step on one core (host B, est.)
CAP = 3600.0        # a WP2 point costing more than this (s) at 32 replicas is cut
REPS64_MAX = 1800.0  # 64 replicas where that costs at most this (s), else 32


def nu_of(om):
    return (1 / om - 0.5) / 3


def wp1_specs():
    out = []
    for prec in PRECS:
        for om in OMEGAS:
            for n in WP1_N:
                out.append({"set": "WP1", "prec": prec, "n": n, "nu": nu_of(om), "U": WP1_U, "reps": WP1_REPS,
                            "rounding": "sr", "variant": "horner"})
        out.append({"set": "WP1rest", "prec": prec, "n": 32, "nu": nu_of(1.9), "U": 0.0, "reps": 4,
                    "rounding": "sr", "variant": "horner"})
    for prec, n, om in (("fp16", 32, 1.9), ("bf16", 32, 1.5)):  # RtN contrast
        out.append({"set": "WP1rne", "prec": prec, "n": n, "nu": nu_of(om), "U": WP1_U, "reps": WP1_REPS,
                    "rounding": "rne", "variant": "horner"})
    return out


def wp2_points():
    """(prec, chi, n, nu) per chi line: N = round(2 pi sqrt(nu(omega_target) / (chi eps))), nu then set from N so
    that chi is exact; N >= 8, distinct per line, 0.55 <= omega <= 1.985."""
    out = []
    for prec in PRECS:
        eps = EPS[prec]
        for chi in CHIS:
            seen = set()
            for om in OMEGAS:
                n = int(round(2 * math.pi * math.sqrt(nu_of(om) / (chi * eps))))
                if n < 8 or n in seen:
                    continue
                nu = chi * eps * n * n / (4 * math.pi**2)
                omega = 1 / (3 * nu + 0.5)
                if 0.55 <= omega <= 1.985:
                    seen.add(n)
                    out.append((prec, chi, n, nu))
    return out


def run_cost(j):
    lam = j["nu"] * (2 * math.pi / j["n"]) ** 2
    ne = NE_LT if j["set"] == "LT" else 1.0
    steps = math.ceil(ne / lam)
    return steps * j["n"] * j["reps"] * (COST_NS[j["rounding"]] + COST_NS["fp64"])


def wp2_specs():
    out = []
    for prec, chi, n, nu in wp2_points():
        for r in RATIOS:
            j = {"set": "WP2", "prec": prec, "chi0": chi, "n": n, "nu": nu, "U": r * EPS[prec], "r": r,
                 "reps": 32, "rounding": "sr", "variant": "horner"}
            c = run_cost(j)
            if c > CAP:
                continue
            if 2 * c <= REPS64_MAX:
                j["reps"] = 64
            out.append(j)
    return out


def lt_specs():
    """Long-time state: N = 32, omega 1.5 and 1.9, both amplitudes, NE_LT decay times."""
    out = []
    for prec in PRECS:
        for om in (1.5, 1.9):
            for r in RATIOS:
                out.append({"set": "LT", "prec": prec, "n": 32, "nu": nu_of(om), "U": r * EPS[prec], "r": r,
                            "reps": 32, "rounding": "sr", "variant": "horner"})
    return out


WP3_OMEGAS = (0.8, 1.0, 1.5, 1.9, 1.98)
WP3_CHIS = (0.03, 0.3, 3.0)
VARIANTS = ("horner", "split", "linear")
WP3P_POINTS = ((32, 1.0), (32, 1.5), (32, 1.9), (64, 1.5))  # FP32 (N, omega), U = 0.01
WP3L_POINTS = ((64, 1.2),)                                   # extra long-time configuration (N, omega), r = 20.48


def wp3f_points():
    """The WP2 points on the reduced grid (WP3_CHIS x WP3_OMEGAS): the same (prec, chi, n, nu)."""
    keep = set()
    for prec in PRECS:
        eps = EPS[prec]
        for chi in WP3_CHIS:
            for om in WP3_OMEGAS:
                keep.add((prec, chi, int(round(2 * math.pi * math.sqrt(nu_of(om) / (chi * eps))))))
    return [p for p in wp2_points() if (p[0], p[1], p[2]) in keep]


def wp3_specs():
    """WP3F: split and linear equilibria on the reduced grid (horner = the WP2 runs); WP3P: FP32; WP3L: long time."""
    out = []
    for prec, chi, n, nu in wp3f_points():
        for r in RATIOS:
            for v in ("split", "linear"):
                j = {"set": "WP3F", "prec": prec, "chi0": chi, "n": n, "nu": nu, "U": r * EPS[prec], "r": r,
                     "reps": 32, "rounding": "sr", "variant": v}
                if run_cost(j) > CAP:
                    continue
                if 2 * run_cost(j) <= REPS64_MAX:
                    j["reps"] = 64
                out.append(j)
    for n, om in WP3P_POINTS:
        out.append({"set": "WP3P", "prec": "fp32", "n": n, "nu": nu_of(om), "U": 0.01, "reps": 64,
                    "rounding": "sr", "variant": "horner"})
    for prec in PRECS:
        for n, om in WP3L_POINTS:
            out.append({"set": "LT", "prec": prec, "n": n, "nu": nu_of(om), "U": 20.48 * EPS[prec], "r": 20.48,
                        "reps": 32, "rounding": "sr", "variant": "horner", "tag3": "WP3L"})
    return out


def specs(sets):
    out = []
    if "WP1" in sets:
        out += wp1_specs()
    if "WP2" in sets:
        out += wp2_specs()
    if "LT" in sets:
        out += lt_specs()
    if "WP3" in sets:
        out += wp3_specs()
    return out


def jkey(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


def estimate(sets):
    js = specs(sets)
    by = {}
    for j in js:
        k = (j["set"], j["prec"])
        nn, c = by.get(k, (0, 0.0))
        by[k] = (nn + 1, c + run_cost(j))
    for k, (nn, c) in sorted(by.items()):
        print(f"{k[0]} {k[1]}: {nn} runs, {c / 3600:.2f} core-h")
    print(f"total {len(js)} runs, {sum(run_cost(j) for j in js) / 3600:.2f} core-h")
    cut = []
    for prec, chi, n, nu in wp2_points():
        for r in RATIOS:
            j = {"set": "WP2", "prec": prec, "n": n, "nu": nu, "reps": 32, "rounding": "sr"}
            if run_cost(j) > CAP:
                cut.append((prec, chi, n, round(1 / (3 * nu + 0.5), 3), r))
    print("cut (cost at 32 replicas > CAP):", cut)


# --- runs ---------------------------------------------------------------------------------------------------------

def _rates(t, a, lam, w=WIN):
    sel = (lam * t >= w[0] - 1e-12) & (lam * t <= w[1] + 1e-12)
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        ok = np.all(np.isfinite(ar)) and np.all(ar > 0)
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if ok else np.nan)
    return np.array(out)


def _f(x, d=6):
    return [None if not math.isfinite(v) else float(f"{v:.{d}g}") for v in np.asarray(x, float).ravel()]


def burst_stats(mdl, mats, d0, d1):
    """Per-replica statistics of the normalised deviation (SR - companion) at t (d0) and t + 1 (d1), (3, R, n)."""
    n = mdl.n
    Pg, G1, Wf, ws, Ak = mats
    R = d0.shape[1]
    X0 = d0.transpose(1, 0, 2).reshape(R, -1)
    X1 = d1.transpose(1, 0, 2).reshape(R, -1)
    g0, g1 = X0 @ Pg.T, X1 @ Pg.T
    out = {}
    for name, cvec in (("Pi", C_PI), ("Q", C_Q)):
        def node(X, cvec=cvec):
            return np.einsum("c,rcy->ry", cvec, X.reshape(R, 3, n))
        p0, p1 = node(g0), node(g1)
        out[name + "_var"] = _f((p0**2).mean(-1))
        out[name + "_lag"] = _f((p1 * p0).mean(-1))
        out[name + "_dvar"] = _f(((node(X1) - node(X0)) ** 2).mean(-1))
    h0, h1 = g0 @ G1.T, g1 @ G1.T  # (R, 3) ghost content at k
    out["gk_var"] = _f((np.abs(h0) ** 2).sum(-1))
    c1 = (h1 * h0.conj()).sum(-1)
    out["gk_lag_re"], out["gk_lag_im"] = _f(c1.real), _f(c1.imag)
    al = X0 @ Wf.T  # (R, n) shear modal coordinates
    sp = np.zeros((R, n // 2 + 1))
    for jj in range(n):
        sp[:, min(jj, n - jj)] += np.abs(al[:, jj]) ** 2
    out["spec_mean"] = _f(sp.mean(0))
    out["spec_sd"] = _f(sp.std(0, ddof=1))
    out["delta_k"] = _f(X0 @ ws.reshape(-1))
    out["A_ghost"] = _f(X0 @ (Ak @ Pg))
    return out


def _ux(f):
    return (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / (36.0 + f.sum(0))


def work(j):
    t0 = time.time()
    prec, n, nu, U, R = j["prec"], j["n"], j["nu"], j["U"], j["reps"]
    a = Column(prec, n, nu, U, R, rounding=j["rounding"], variant=j["variant"], salt=j["set"])
    b = Column(prec, n, nu, U, R, rounding="fp64", variant=j["variant"], salt=j["set"])
    assert np.array_equal(a.f, b.f)
    lam = a.lam
    ne = NE_LT if j["set"] == "LT" else 1.0
    steps = math.ceil(ne / lam)
    res = {**j, "key": jkey(j), "omega_hat": 2 - a.sigma, "sigma": a.sigma, "lam_an": lam, "chi": lam / EPS[prec],
           "steps": steps}
    if U == 0.0:
        a.step(10000)
        res["nonzero_after_10000"] = int(np.count_nonzero(a.f))
        res["seconds"] = time.time() - t0
        return res
    instr = j["set"] in ("WP1", "WP1rne")
    bursts = {}
    if instr:
        mdl = Model(n, a.sigma)
        L, S, Psh = mdl.dense()
        Pg = np.eye(3 * n) - Psh
        G1 = (np.eye(3) - np.outer(mdl.v[1], mdl.w[1].conj())) @ fourier_rows(n, 1)
        Wsh, _ = mdl.shear_rows()
        Ak = np.zeros(3 * n)
        for c in range(3):
            Ak[c * n:(c + 1) * n] = mdl.sin / 36.0 / (mdl.sin**2).sum()
        mats = (Pg, G1, Wsh.reshape(n, -1), mdl.shear_k(), Ak)
        bursts = {int(round(x / lam)): x for x in LAMTS}
    ltmarks = {min(steps, int(round(x / lam))) for x in range(1, NE_LT + 1)} if j["set"] == "LT" else set()
    every = max(1, int(1 / (lam * SPD)))
    marks = set(range(0, steps + 1, every)) | {steps} | ltmarks | set(bursts) | {t + 1 for t in bursts}
    ts, A, A64, B, lt = [], [], [], {}, []
    prev = None
    for m in sorted(marks):
        a.step(m - a.t)
        b.step(m - b.t)
        if m <= steps:
            ts.append(m)
            A.append(a.amp())
            A64.append(b.amp())
        if m in bursts:
            prev = odd(a.f - b.f) / b.amp()[None, :, None]
        if (m - 1) in bursts:
            B[f"{bursts[m - 1]:g}"] = burst_stats(mdl, mats, prev, odd(a.f - b.f) / b.amp()[None, :, None])
        if m in ltmarks:
            ux, ux64 = _ux(a.f), _ux(b.f)
            lt.append({"t": m, "lamt": lam * m, "A": _f(a.amp()), "A64": _f(b.amp()),
                       "urms": _f(np.sqrt(((ux - ux.mean(-1, keepdims=True)) ** 2).mean(-1))),
                       "urms64": _f(np.sqrt(((ux64 - ux64.mean(-1, keepdims=True)) ** 2).mean(-1))),
                       "umean": _f(ux.mean(-1)), "zero_frac": float(np.mean(a.f == 0.0)),
                       "sub_frac": float(np.mean((a.f != 0) & (np.abs(a.f) < 2.0**-14))) if prec == "fp16" else 0.0})
    t = np.array(ts, float)
    A, A64 = np.array(A), np.array(A64)
    r = _rates(t, A, lam)
    r64 = _rates(t, A64, lam)
    res["beta"] = _f(r / r64 - 1)
    res["r64"] = _f(r64)
    i1 = int(np.argmin(np.abs(lam * t - 1.0)))
    i02 = int(np.argmin(np.abs(lam * t - 0.2)))
    res["dA_1"] = _f(A[i1] / A64[i1] - 1)
    res["dA_02"] = _f(A[i02] / A64[i02] - 1)
    if instr:
        res["bursts"] = B
    if lt:
        res["lt"] = lt
    res["seconds"] = time.time() - t0
    return res


def load(path):
    done = {}
    if os.path.exists(path):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    done[r["key"]] = r
    return done


def run(sets, raw, njobs):
    path = os.path.join(raw, "sr_law_runs.jsonl")
    js = specs(sets)
    done = load(path)
    todo = [j for j in js if jkey(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, {sum(run_cost(j) for j in todo) / 3600:.2f} core-h", flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -run_cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            bb = [x for x in r.get("beta", []) if x is not None]
            print(json.dumps({k: r[k] for k in ("set", "prec", "n", "rounding") if k in r}
                             | {"omega": round(r["omega_hat"], 4), "chi": round(r["chi"], 4),
                                "beta": round(float(np.mean(bb)), 5) if bb else None,
                                "sd": round(float(np.std(bb, ddof=1)), 5) if len(bb) > 1 else None,
                                "s": round(r["seconds"], 1)}), flush=True)


def compact(raw):
    rows = list(load(os.path.join(raw, "sr_law_runs.jsonl")).values())
    rows.sort(key=lambda r: r["key"])
    with gzip.open(os.path.join(ROOT, "results", "sr_law_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"{len(rows)} rows -> results/sr_law_runs.jsonl.gz")


# --- predictions for every design point ---------------------------------------------------------------------------

def _pred_job(a):
    j, ghosts = a
    t0 = time.time()
    p = predict_point(j["prec"], j["n"], j["nu"], j["U"], j.get("variant", "horner"), ghosts=ghosts)
    p["key"] = jkey(j)
    p["set"] = j["set"]
    p["chi0"] = j.get("chi0")
    p["seconds"] = time.time() - t0
    return p


def predict_all(jobs, out):
    js = [j for j in specs({"WP1", "WP2"}) if j["set"] != "WP1rest" and j["rounding"] == "sr"]
    todo = [(j, j["set"] == "WP1") for j in js]
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_pred_job, a) for a in todo]
        for fu in as_completed(futs):
            rows.append(fu.result())
            print(len(rows), "/", len(todo), rows[-1]["key"][:80], f"{rows[-1]['seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: r["key"])
    with gzip.open(os.path.join(out, "sr_law_predict.json.gz"), "wt", encoding="utf-8") as fh:
        json.dump(rows, fh, separators=(",", ":"))
    print(f"{len(rows)} predictions -> {out}/sr_law_predict.json.gz")


def selftest():
    """(1) sr = 0 is bit-identical to theory_lab.Col (horner and split); (2) sr = 1 agrees with lbmlp.fast SR in
    distribution (decay rate over one decay time, 64 replicas each, KS and Welch); (3) the rest state is exact."""
    from theory_lab import Col
    for prec in ("fp16", "bf16"):
        for v in ("horner", "split"):
            c = Col(prec, 16, 0.01, reps=2, tag=TAG, qmode="split" if v == "split" else None)
            d = Column(prec, 16, 0.01, 0.01, 2, rounding="rne", variant=v)
            assert np.array_equal(c.f, d.f)
            c.step(300)
            d.step(300)
            assert np.array_equal(c.f, d.f), (prec, v)
        cl = Col(prec, 16, 0.01, reps=2, tag=TAG, linear=True)
        dl = Column(prec, 16, 0.01, 0.01, 2, rounding="rne", variant="linear")
        cl.step(300)
        dl.step(300)
        assert np.array_equal(cl.f, dl.f), (prec, "linear")
    print("sr = 0: bit-identical to theory_lab.Col (horner, split, linear; fp16, bf16; 300 steps)")
    from lbmlp.d2q9 import D2Q9, Config
    from lbmlp.fast import Fast
    from second_var_runs import build, job, key
    rows = []
    for prec, om in (("fp16", 1.5), ("fp16", 1.9), ("bf16", 1.5), ("bf16", 1.9)):
        nu = (1 / om - 0.5) / 3
        n = 16
        lam = nu * (2 * math.pi / n) ** 2
        steps = math.ceil(1 / lam)
        every = max(1, steps // 50)
        out = {}
        for kern in ("col", "fast"):
            j = job(TAG + kern, "shear", prec, n, nu, U=0.01, reps=64)
            seed = zlib.crc32(key(j).encode())
            if kern == "col":
                c = Column(prec, n, nu, 0.01, 64, salt=kern)
                adv, amp = c.step, c.amp
            else:
                s, modes = build(j, seed)
                s2 = D2Q9(Config(prec, True, "sigma", "int36", 0, "sr", seed=seed + 1), nu,
                          *(np.ones((64, 1, n)), np.zeros((64, 1, n)), np.zeros((64, 1, n))))
                s2.f = s.f.copy()
                fa = Fast(s2)
                mode = modes[0][0, 0, :]

                def adv(k, fa=fa):
                    fa.step(k)

                def amp(fa=fa, mode=mode):
                    G = fa.f[:, :, 0, :]
                    jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
                    return ((jx / (36.0 + G.sum(0))) * mode).sum(-1) / (mode**2).sum(-1)
            t, ts, amps = 0, [0], [amp()]
            while t < steps:
                k = min(every, steps - t)
                adv(k)
                t += k
                ts.append(t)
                amps.append(amp())
            ts, a = np.array(ts, float), np.array(amps)
            sel = ts >= 0.2 * steps
            out[kern] = np.array([-np.polyfit(ts[sel], np.log(a[sel, r]), 1)[0] for r in range(64)])
        x, y = out["col"], out["fast"]
        z = (x.mean() - y.mean()) / math.sqrt(x.var(ddof=1) / 64 + y.var(ddof=1) / 64)
        ks = ks2(x, y)
        rows.append((prec, om, z, x.std(ddof=1) / y.std(ddof=1), ks))
        print(f"SR {prec} omega {om}: z = {z:+.2f}, sd ratio {rows[-1][3]:.2f}, KS p {ks:.2f}")
    assert all(abs(r[2]) < 3.5 and r[4] > 0.05 / len(rows) for r in rows), rows
    c = Column("fp16", 32, 0.01, 0.0, 4)
    assert not np.any(c.f)
    c.step(1000)
    assert not np.any(c.f)
    print("rest state (U = 0): shifted populations stay exactly 0 under SR (1000 steps)")
    print("selftest ok")


def ks2(x, y):
    """Two-sample Kolmogorov-Smirnov, asymptotic p."""
    x, y = np.sort(x), np.sort(y)
    allv = np.concatenate([x, y])
    d = np.max(np.abs(np.searchsorted(x, allv, side="right") / len(x) - np.searchsorted(y, allv, side="right") / len(y)))
    ne = len(x) * len(y) / (len(x) + len(y))
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    return float(min(1.0, max(0.0, 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101)))))


def chi95_coef(c, level=0.95):
    """Var* of beta at which P(|beta| <= c) = level for beta ~ Normal(Var / 3, Var)."""
    from statistics import NormalDist
    nd = NormalDist()
    lo, hi = 1e-8, 10.0
    for _ in range(200):
        v = math.sqrt(lo * hi)
        s, m = math.sqrt(v), v / 3
        p = nd.cdf((c - m) / s) - nd.cdf((-c - m) / s)
        lo, hi = (v, hi) if p > level else (lo, v)
    return math.sqrt(lo * hi)


def predict_report(out):
    rows = json.load(gzip.open(os.path.join(out, "sr_law_predict.json.gz"), "rt", encoding="utf-8"))
    w1 = [r for r in rows if r["set"] == "WP1"]
    w2 = [r for r in rows if r["set"] == "WP2"]
    L = ["# SR linear-noise predictions (scripts/sr_law.py predict), WP0\n",
         "Input: single-step SR kicks sampled at stored states (512 draws, snapshots at 0.2, 0.6, 1 decay times). "
         "Everything else follows from the linear model.  kappa = q N / eps_u^2, with q the per-step variance of "
         "the relative amplitude of the shear mode (mean over the three snapshots).  Ghost rms in units of "
         "eps_u A (A = current wave amplitude; one ulp of the diagonal populations at the crest = 6 eps_u A).  "
         "Values at the 0.6 snapshot.\n",
         "## WP1 configurations: ghosts and kappa\n",
         "| prec | omega | N | chi | kappa | Pi rms | AR(1) s/sqrt(w(2-w)) | ratio | rho1 Pi node | Q rms | rho1 Q node "
         "| rho1 ghost at k | 1 - omega | sd delta(1) | beta sd | beta bias |",
         "|" + "---|" * 16]
    for r in sorted(w1, key=lambda r: (r["prec"], r["omega_hat"], r["n"])):
        s = r["snap"][1]
        L.append(f"| {r['prec']} | {r['omega_hat']:.3f} | {r['n']} | {r['chi']:.3g} | {np.mean(r['kappa']):.2f} | "
                 f"{s['Pi']['rms']:.1f} | {s['Pi']['ar1']:.1f} | {s['Pi']['rms'] / s['Pi']['ar1']:.2f} | "
                 f"{s['Pi']['rho1']:+.2f} | {s['Q']['rms']:.1f} | {s['Q']['rho1']:+.2f} | "
                 f"{s['ghost_k']['rho1_re']:+.2f} | {1 - r['omega_hat']:+.2f} | {math.sqrt(r['V_end']):.3g} | "
                 f"{r['beta_sd']:.3g} | {r['beta_bias']:.2g} |")
    # dt and Kn exponents of the mode error at one decay time
    ex = {}
    for prec in PRECS:
        for om in OMEGAS:
            rs = sorted([r for r in w1 if r["prec"] == prec and abs(1 / (3 * r["nu"] + 0.5) - om) < 1e-9],
                        key=lambda r: r["n"])
            x = np.log([r["n"] for r in rs])
            y = np.log([math.sqrt(r["V_end"]) for r in rs])
            ex[f"{prec}|{om}"] = float(np.polyfit(x, y, 1)[0])
    exk = {}
    for prec in PRECS:
        for n in WP1_N:
            rs = [r for r in w1 if r["prec"] == prec and r["n"] == n and r["omega_hat"] > 1.05]
            x = np.log([r["kn"] for r in rs])
            y = np.log([math.sqrt(r["V_end"]) for r in rs])
            exk[f"{prec}|{n}"] = float(np.polyfit(x, y, 1)[0])
    L += ["\n## Exponents of the predicted mode error sd(delta) at one decay time\n",
          "d ln sd / d ln N at fixed omega (diffusive scaling: N ~ dt^(-1/2), so the dt exponent is -1/2 of this):\n",
          "| prec | " + " | ".join(f"{o}" for o in OMEGAS) + " |", "|---|" + "---|" * len(OMEGAS),
          *[f"| {p} | " + " | ".join(f"{ex[f'{p}|{o}']:.3f}" for o in OMEGAS) + " |" for p in PRECS],
          "\nd ln sd / d ln Kn at fixed N (omega > 1.05):\n",
          "| prec | " + " | ".join(str(n) for n in WP1_N) + " |", "|---|" + "---|" * len(WP1_N),
          *[f"| {p} | " + " | ".join(f"{exk[f'{p}|{n}']:.3f}" for n in WP1_N) + " |" for p in PRECS]]
    L += ["\n## WP2 design points\n",
          "| prec | chi | N | omega | r | kappa | sd delta(1) | beta sd | beta bias |", "|" + "---|" * 9]
    for r in sorted(w2, key=lambda r: (r["prec"], r["chi0"], r["n"], -r["r"])):
        L.append(f"| {r['prec']} | {r['chi0']:g} | {r['n']} | {r['omega_hat']:.3f} | {r['r']:g} | "
                 f"{np.mean(r['kappa']):.2f} | {math.sqrt(r['V_end']):.3g} | {r['beta_sd']:.3g} | "
                 f"{r['beta_bias']:.2g} |")
    v1, v05 = chi95_coef(0.1), chi95_coef(0.05)
    summ = {"dt_exp_N": ex, "kn_exp": exk, "var95": {"0.1": v1, "0.05": v05},
            "chi95_coef": {"0.1": 1.5 / v1, "0.05": 1.5 / v05}}
    L += [f"\nSingle-run 95 % thresholds: Var(beta) = {v1:.4g} (|beta| <= 0.1) and {v05:.4g} (<= 0.05); "
          f"with Var(beta) ~ 1.5 kappa eps_u / (N chi): chi_95 = {1.5 / v1:.0f} kappa eps_u / N and "
          f"{1.5 / v05:.0f} kappa eps_u / N."]
    open(os.path.join(out, "sr_law_predict.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(out, "sr_law_predict.json"), "w"), indent=1)
    print("\n".join(L[-30:]))


# --- WP3 predictions (addendum, registered before the WP3 runs) ---------------------------------------------------

WP3_LT_PRED = ((32, 1.5), (32, 1.9), (64, 1.2))  # LT configurations for the mean-flow / floor prediction


def _p3_job(a):
    kind, j, mask = a
    t0 = time.time()
    p = predict_point(j["prec"], j["n"], j["nu"], j["U"], j.get("variant", "horner"), mask=mask)
    if kind == "M":
        p["q0x"] = sample_uy0(j["prec"], j["n"], j["nu"], j["U"], comp="x")
    p.update(kind=kind, mask=mask, chi0=j.get("chi0"), key=jkey(j), seconds=time.time() - t0)
    return p


def wp3_pred_jobs():
    out = []
    for prec in PRECS:
        for om in OMEGAS:
            base = {"set": "P3", "prec": prec, "n": 64, "nu": nu_of(om), "U": WP1_U}
            for v in VARIANTS:
                out.append(("A", dict(base, variant=v), ALL))
            for v in ("horner", "linear"):
                for g in range(len(GROUPS)):
                    out.append(("B", dict(base, variant=v), 1 << g))
        for n, om in WP3_LT_PRED:
            for r in RATIOS:
                out.append(("M", {"set": "P3", "prec": prec, "n": n, "nu": nu_of(om), "U": r * EPS[prec]}, ALL))
    for prec, chi, n, nu in wp3f_points():
        for r in RATIOS:
            for v in VARIANTS:
                out.append(("C", {"set": "P3", "prec": prec, "chi0": chi, "n": n, "nu": nu, "U": r * EPS[prec],
                                  "variant": v}, ALL))
    for n, om in WP3P_POINTS:
        out.append(("D", {"set": "P3", "prec": "fp32", "n": n, "nu": nu_of(om), "U": 0.01}, ALL))
    return out


def predict_wp3(jobs, out):
    todo = wp3_pred_jobs()
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_p3_job, a) for a in todo]
        for fu in as_completed(futs):
            rows.append(fu.result())
    rows.append({"kind": "FD", **fd_predict()})
    with gzip.open(os.path.join(out, "sr_law_wp3_predict.json.gz"), "wt", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print(f"{len(rows)} predictions -> {out}/sr_law_wp3_predict.json.gz")


def _kap(r):
    return float(np.mean(r["kappa"]))


def predict_wp3_report(out):
    rows = json.load(gzip.open(os.path.join(out, "sr_law_wp3_predict.json.gz"), "rt", encoding="utf-8"))
    A = {(r["prec"], round(r["omega_hat"], 2), r["variant"]): _kap(r) for r in rows if r["kind"] == "A"}
    B = {(r["prec"], round(r["omega_hat"], 2), r["variant"], r["mask"]): _kap(r) for r in rows if r["kind"] == "B"}
    oms = sorted({k[1] for k in A})
    summ = {"kappa": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in A.items()}}
    L = ["# WP3 predictions (scripts/sr_law.py predict3): equilibrium form, operation groups, FP32, mean flow\n",
         "Registered before the WP3 runs (addendum to notes/sr-law-predictions.md).  kappa = q N / eps_u^2 as in "
         "WP0, N = 64, U = 0.01, mean over the three snapshots.\n",
         "## kappa by equilibrium form\n",
         "| prec | omega | Kn | horner | split | linear | split / horner | linear / horner | 3 omega^2 |",
         "|" + "---|" * 9]
    for prec in PRECS:
        for om in oms:
            h, sp, li = (A[(prec, om, v)] for v in VARIANTS)
            L.append(f"| {prec} | {om:g} | {1 / om - 0.5:.3f} | {h:.2f} | {sp:.2f} | {li:.2f} | {sp / h:.2f} | "
                     f"{li / h:.2f} | {3 * om * om:.2f} |")
    fits = {}
    for prec in PRECS:
        for v in VARIANTS:
            w = np.array(oms)
            k = np.array([A[(prec, o, v)] for o in oms])
            c = float(np.exp(np.mean(np.log(k / w**2))))
            kn = 1 / w - 0.5
            pp = np.polyfit(np.log(kn), np.log(k), 1)
            fits[f"{prec}|{v}"] = {"c_omega2": c, "maxdev_omega2": float(np.max(np.abs(k / (c * w**2) - 1))),
                                   "p_kn": float(pp[0]), "a_kn": float(np.exp(pp[1])),
                                   "maxdev_kn": float(np.max(np.abs(k / np.exp(np.polyval(pp, np.log(kn))) - 1)))}
    summ["fits"] = fits
    L += ["\n## kappa(omega): two closed forms\n",
          "| prec | variant | c in kappa = c omega^2 | max rel. dev. | p in kappa = a Kn^p | a | max rel. dev. |",
          "|" + "---|" * 7]
    for k, f in fits.items():
        pr, v = k.split("|")
        L.append(f"| {pr} | {v} | {f['c_omega2']:.2f} | {f['maxdev_omega2']:.2f} | {f['p_kn']:.2f} | "
                 f"{f['a_kn']:.2f} | {f['maxdev_kn']:.2f} |")
    L += ["\n## Operation groups (only that group rounded): fraction of the sum, and sum / all rounded\n"]
    summ["ops"] = {}
    for v in ("horner", "linear"):
        L += [f"\n{v}:\n", "| prec | omega | " + " | ".join(GROUPS) + " | sum / all |",
              "|" + "---|" * (len(GROUPS) + 3)]
        for prec in PRECS:
            for om in oms:
                ks = [B[(prec, om, v, 1 << g)] for g in range(len(GROUPS))]
                tot = sum(ks)
                summ["ops"][f"{prec}|{om}|{v}"] = ks
                L.append(f"| {prec} | {om:g} | " + " | ".join(f"{x / tot:.2f}" for x in ks) +
                         f" | {tot / A[(prec, om, v)]:.2f} |")
    C = [r for r in rows if r["kind"] == "C"]
    L += ["\n## WP3F design points\n", "| prec | chi | N | omega | r | variant | kappa | beta sd | beta bias |",
          "|" + "---|" * 9]
    for r in sorted(C, key=lambda r: (r["prec"], r["chi0"], r["n"], -r["r"], VARIANTS.index(r["variant"]))):
        L.append(f"| {r['prec']} | {r['chi0']:g} | {r['n']} | {r['omega_hat']:.3f} | {r['r']:g} | {r['variant']} | "
                 f"{_kap(r):.2f} | {r['beta_sd']:.3g} | {r['beta_bias']:.2g} |")
    D = [r for r in rows if r["kind"] == "D"]
    L += ["\n## FP32 points (U = 0.01)\n",
          "| N | omega | kappa fp32 | kappa fp16 (N 64) | kappa bf16 (N 64) | sqrt(V) at one decay time |",
          "|---|---|---|---|---|---|"]
    for r in sorted(D, key=lambda r: (r["n"], r["omega_hat"])):
        om = round(r["omega_hat"], 2)
        L.append(f"| {r['n']} | {om:g} | {_kap(r):.2f} | {A.get(('fp16', om, 'horner'), float('nan')):.2f} | "
                 f"{A.get(('bf16', om, 'horner'), float('nan')):.2f} | {math.sqrt(r['V_end']):.3g} |")
    M = [r for r in rows if r["kind"] == "M"]
    L += ["\n## Mean flow and long-time floor\n",
          "u0 = rms over replicas of the column-mean u_x after the wave has decayed: U sqrt(q0 / (2 lambda)), q0 the "
          "per-step kick variance of the mean u_x in units of A^2.  Floor = eps_u u0 sqrt(kappa / (2 N lambda)).\n",
          "| prec | N | omega | r | q0 N / eps^2 | u0 pred | u0 / U | floor pred (with u0 pred) |",
          "|---|---|---|---|---|---|---|---|"]
    summ["lt"] = []
    for r in sorted(M, key=lambda r: (r["prec"], r["n"], r["omega_hat"], -r["r"])):
        q0 = float(np.mean(r["q0x"]))
        u0 = r["U"] * math.sqrt(q0 / (2 * r["lam_an"]))
        eps = EPS[r["prec"]]
        fl = eps * u0 * math.sqrt(_kap(r) / (2 * r["n"] * r["lam_an"]))
        summ["lt"].append({"prec": r["prec"], "n": r["n"], "omega": r["omega_hat"], "r": r["r"], "q0": q0,
                           "kappa": _kap(r), "u0": u0, "floor": fl, "lam": r["lam_an"]})
        L.append(f"| {r['prec']} | {r['n']} | {r['omega_hat']:.2f} | {r['r']:g} | {q0 * r['n'] / eps**2:.2f} | "
                 f"{u0:.3g} | {u0 / r['U']:.3g} | {fl:.3g} |")
    fd = next(r for r in rows if r["kind"] == "FD")
    summ["fd"] = fd
    L += ["\n## FTCS control (1D diffusion, SR, background m)\n",
          f"N = {fd['n']}, d = {fd['d']:.4g}, A = {fd['A']:g}.  Floor = sqrt((q_node / N) sum_k 1 / (1 - g_k^2)), "
          "q_node sampled per step at the late state u = m.\n",
          "| prec | m | q_node / eps^2 | floor pred |", "|---|---|---|---|"]
    for e in fd["rows"]:
        L.append(f"| {e['prec']} | {e['m']:g} | {e['q'] / EPS[e['prec']]**2:.3g} | {e['floor']:.3g} |")
    open(os.path.join(out, "sr_law_wp3_predict.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(out, "sr_law_wp3_predict.json"), "w"), indent=1)
    print("\n".join(L))


# --- FTCS control: SR floor of a scheme with a conserved mean ------------------------------------------------------

FD_N, FD_D, FD_A, FD_M = 32, 0.25, 0.01, (0.0, 0.25, 1.0)  # d = 1/4 is exact in both formats


@nb.njit(cache=True, error_model="numpy")
def _ftcs(u, nsteps, fm, sr, d, st):
    """u (R, N) <- u + d (u[+1] - 2 u + u[-1]), every operation rounded (periodic)."""
    R, N = u.shape
    v = np.empty(N)
    for t in range(nsteps):
        for r in range(R):
            for y in range(N):
                t1 = _round(u[r, (y + 1) % N] + u[r, (y - 1) % N], fm, sr, st)
                t2 = _round(t1 - 2.0 * u[r, y], fm, sr, st)
                t3 = _round(d * t2, fm, sr, st)
                v[y] = _round(u[r, y] + t3, fm, sr, st)
            for y in range(N):
                u[r, y] = v[y]
    return nsteps


def _fd_init(prec, m, reps, seed):
    from lbmlp.steady import dither
    y = np.arange(FD_N)
    u0 = m + FD_A * np.sin(2 * math.pi * y / FD_N)
    return np.ascontiguousarray(dither(np.repeat(u0[None], reps, 0).astype(np.float64), prec, seed))


def fd_predict(M=4096):
    """Per-node SR kick variance of one FTCS step at the late state (u = m plus a spread of a few ulps), and the
    stationary fluctuation rms sqrt((q / N) sum_{k != 0} 1 / (1 - g_k^2)) for white node noise."""
    k = np.arange(1, FD_N)
    g = 1 - 4 * FD_D * np.sin(math.pi * k / FD_N) ** 2
    rows = []
    for prec in PRECS:
        for m in FD_M:
            if m == 0.0:
                rows.append({"prec": prec, "m": m, "q": 0.0, "floor": 0.0})
                continue
            st = np.array([12345 + int(m * 1000)], dtype=np.uint64)
            ulp = 2 * EPS[prec] * m  # m is a power of two
            rng = np.random.default_rng(7)
            S = np.ascontiguousarray((m + ulp * np.round(rng.normal(0, 4, FD_N)))[None])  # late state: m + a few ulps
            F = np.ascontiguousarray(np.repeat(S, M, 0))
            _ftcs(F, 1, _FMT[prec], 1, FD_D, st)
            E = S.copy()
            _ftcs(E, 1, F64, 0, FD_D, st)
            q = float((F - E).var())
            rows.append({"prec": prec, "m": m, "q": q, "floor": math.sqrt(q / FD_N * np.sum(1 / (1 - g**2)))})
    return {"n": FD_N, "d": FD_D, "A": FD_A, "rows": rows}


# --- post hoc (deviation, not registered): phase drift by the round-off mean flow along y -----------------------

def sample_uy0(prec, n, nu, U, lamts=LAMTS, M=MDRAW, variant="horner", comp="y"):
    """Per-step variance of the SR kick on the column-mean u_y (the conserved j_y / 36 / N; ``comp`` = 'x': u_x),
    in units of A^2, sampled from single steps as ``sample_kicks``."""
    from lbmlp.steady import dither
    c = Column(prec, n, nu, U, 1, rounding="fp64", init="exact", salt="Q", variant=variant)
    st = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    out = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), prec, c.seed + c.t)
        A = float(c.amp(S)[0])
        F = np.ascontiguousarray(np.repeat(S, M, axis=1))
        _col(F, np.empty_like(F), 1, _FMT[prec], 1, c.K, c.sigma, c.c45, c.c15, c.R_ref, st, c.split)
        E = S.copy()
        _col(E, np.empty_like(E), 1, F64, 0, c.K, c.sigma, c.c45, c.c15, c.R_ref, st, c.split)
        k = F - E
        if comp == "x":
            jy = (k[1] - k[3] + k[5] - k[6] - k[7] + k[8]).sum(-1) / 36.0 / n
        else:
            jy = (k[2] - k[4] + k[5] + k[6] - k[7] - k[8]).sum(-1) / 36.0 / n
        out.append(float(jy.var(ddof=1)) / A**2)
    return out


def drift_mc(p, qu, nrep=4000, seed=1):
    """Monte Carlo of the window-fit beta with (i) the registered shear random walk delta (variance rate q) and
    (ii) a phase phi = k X, X = sum of the mean y-velocity u0, u0 a random walk with kick variance qu A(t)^2
    (absolute: A(t) = U a^t); the measured amplitude is A (1 + delta) cos(phi)."""
    rng = np.random.default_rng(seed)
    lam_an, n = p["lam_an"], p["n"]
    t, steps = sample_times(lam_an)
    a = math.exp(-p["lam"])
    k = 2 * math.pi / n
    lts = np.array(p["lamts"])
    q = np.interp(lam_an * np.arange(steps), lts, p["q"])
    qy = np.interp(lam_an * np.arange(steps), lts, qu) * (p["U"] * a ** np.arange(steps)) ** 2
    # coarse-grain on the sample grid: increments between consecutive sample times
    dt = np.diff(t)
    Qd = np.array([q[t[i]:t[i + 1]].sum() for i in range(len(dt))])
    Qu = np.array([qy[t[i]:t[i + 1]].sum() for i in range(len(dt))])
    dd = rng.normal(size=(nrep, len(dt))) * np.sqrt(Qd)
    du = rng.normal(size=(nrep, len(dt))) * np.sqrt(Qu)
    delta = np.concatenate([np.zeros((nrep, 1)), np.cumsum(dd, 1)], 1)
    u0 = np.concatenate([np.zeros((nrep, 1)), np.cumsum(du, 1)], 1)
    X = np.concatenate([np.zeros((nrep, 1)), np.cumsum(u0[:, :-1] * dt, 1)], 1)
    amp = (1 + delta) * np.cos(k * X) * a ** t
    sel = (lam_an * t >= WIN[0] - 1e-12) & (lam_an * t <= WIN[1] + 1e-12)
    g = ols_weights(t[sel])
    lam = p["lam"]
    with np.errstate(invalid="ignore", divide="ignore"):
        la = np.log(amp[:, sel])
    ok = np.all(np.isfinite(la), 1)
    beta = np.full(nrep, np.nan)
    beta[ok] = (-(la[ok] @ g)) / lam - 1
    b = beta[ok]
    return {"mean": float(b.mean()), "sd": float(b.std()), "median": float(np.median(b)), "lost": float(1 - ok.mean()),
            "p10": float(np.mean(np.abs(beta) <= 0.1)), "p05": float(np.mean(np.abs(beta) <= 0.05)),
            "rms_phi_end": float(np.sqrt(np.mean((k * X[:, -1]) ** 2)))}


def _drift_job(a):
    key, p = a
    qu = sample_uy0(p["prec"], p["n"], p["nu"], p["U"])
    return key, qu, drift_mc(p, qu)


def posthoc(jobs):
    pred = json.load(gzip.open(os.path.join(ROOT, "results", "sr_law_predict.json.gz"), "rt", encoding="utf-8"))
    todo = [(p["key"], p) for p in pred]
    out = {}
    with ProcessPoolExecutor(jobs) as ex:
        for key, qu, mc in ex.map(_drift_job, todo):
            out[key] = {"qu": qu, "mc": mc}
    json.dump(out, gzip.open(os.path.join(ROOT, "results", "sr_law_posthoc.json.gz"), "wt", encoding="utf-8"),
              separators=(",", ":"))
    print(f"{len(out)} post-hoc drift predictions -> results/sr_law_posthoc.json.gz")


# --- analysis -------------------------------------------------------------------------------------------------------

CHI2_31 = (0.5519, 1.5596)  # 95 % interval of chi^2_31 / 31 (variance ratio, 32 replicas)


def chi2_interval(dof):
    """Wilson-Hilferty 95 % interval of chi^2_dof / dof."""
    z = 1.959964
    a = 2 / (9 * dof)
    return ((1 - a - z * math.sqrt(a)) ** 3, (1 - a + z * math.sqrt(a)) ** 3)


def _vals(x):
    return np.array([v for v in x if v is not None], float)


def _gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def _load_all():
    pred = {r["key"]: r for r in json.load(gzip.open(os.path.join(ROOT, "results", "sr_law_predict.json.gz"), "rt",
                                                     encoding="utf-8"))}
    runs = list(load(os.path.join(ROOT, "results", "sr_law_runs.jsonl.gz")).values())
    return pred, runs


def analyse_wp1(pred, runs):
    eps_of = EPS
    rows, rne, rest = [], [], []
    for r in runs:
        if r["set"] == "WP1rest":
            rest.append({"prec": r["prec"], "nonzero": r["nonzero_after_10000"]})
            continue
        if r["set"] not in ("WP1", "WP1rne"):
            continue
        eps = eps_of[r["prec"]]
        # the SR prediction of the same configuration (for the RtN contrast as well)
        pk = jkey({k: (v if k != "rounding" else "sr") for k, v in r.items()
                   if k in ("set", "prec", "n", "nu", "U", "reps", "rounding", "variant")} | {"set": "WP1"})
        p = pred.get(pk)
        R = r["reps"]
        o = {"set": r["set"], "prec": r["prec"], "n": r["n"], "omega": r["omega_hat"], "chi": r["chi"],
             "kn": 1 / r["omega_hat"] - 0.5, "rounding": r["rounding"], "bursts": {}}
        for lt, b in r["bursts"].items():
            ps = next(s for s in p["snap"] if f"{s['lamt']:g}" == lt) if p else None
            dk = _vals(b["delta_k"])
            m = {"var_delta": float(dk.var(ddof=1)), "V_pred": p["V_at"][lt] if p else None}
            for nm in ("Pi", "Q"):
                v, lag, dv = _vals(b[nm + "_var"]), _vals(b[nm + "_lag"]), _vals(b[nm + "_dvar"])
                m[nm] = {"rms": math.sqrt(v.mean()) / eps, "rho1": float(lag.mean() / v.mean()),
                         "g_half_step": math.sqrt(dv.mean()) / 2 / eps}
                if ps:
                    m[nm]["pred"] = {k: ps[nm][k] for k in ("rms", "rho1", "g_half_step", "ar1")}
            gv = _vals(b["gk_var"])
            m["ghost_k"] = {"rms": math.sqrt(gv.mean()) / r["n"] / eps,
                            "rho1_re": float(_vals(b["gk_lag_re"]).mean() / gv.mean())}
            if ps:
                m["ghost_k"]["pred"] = ps["ghost_k"]
                spm = np.array(b["spec_mean"], float) / eps**2
                spp = np.array(ps["spec"])
                jj = np.arange(2, min(8, r["n"] // 2) + 1)
                m["spec_ratio"] = (spm[jj] / spp[jj]).tolist()
                m["spec_gm"] = _gm(spm[jj] / spp[jj])
                m["spec_meas"] = spm.tolist()
                m["spec_pred"] = spp.tolist()
                m["sigma_g_meas"] = float(np.std(_vals(b["A_ghost"]), ddof=1)) / eps
                m["sigma_g_pred"] = ps["sigma_g"]
            o["bursts"][lt] = m
        o["beta_mean"] = float(np.mean(_vals(r["beta"])))
        o["beta_sd"] = float(np.std(_vals(r["beta"]), ddof=1))
        o["delta_k_1"] = r["bursts"]["1"]["delta_k"]
        if p:
            o["beta_sd_pred"], o["beta_bias_pred"] = p["beta_sd"], p["beta_bias"]
        (rows if r["set"] == "WP1" else rne).append(o)
    rows.sort(key=lambda o: (o["prec"], o["omega"], o["n"]))
    # tests
    lo, hi = chi2_interval(WP1_REPS - 1)
    t1 = [o["bursts"][lt]["var_delta"] / o["bursts"][lt]["V_pred"] for o in rows for lt in o["bursts"]]
    T1 = {"gm": _gm(t1), "frac_in_chi2": float(np.mean([(lo <= x <= hi) for x in t1])), "n": len(t1),
          "interval": [lo, hi]}
    T1["pass"] = bool(0.9 <= T1["gm"] <= 1 / 0.9 and T1["frac_in_chi2"] >= 0.9)

    def rng_of(o):
        return "sub" if o["omega"] < 1 - 1e-6 else ("one" if o["omega"] < 1.05 else "over")
    T2 = {}
    for nm in ("Pi", "Q"):
        rat = {g: [o["bursts"]["0.6"][nm]["rms"] / o["bursts"]["0.6"][nm]["pred"]["rms"] for o in rows if rng_of(o) == g]
               for g in ("sub", "one", "over")}
        T2[nm] = {g: {"gm": _gm(v), "frac20": float(np.mean([abs(x - 1) <= 0.2 for x in v])),
                      "max_dev": float(max(abs(x - 1) for x in v)), "n": len(v)} for g, v in rat.items()}
    T2["pass"] = bool(all(T2[nm][g]["frac20"] >= 0.9 and T2[nm][g]["max_dev"] <= 0.4
                          for nm in ("Pi", "Q") for g in ("sub", "over")))
    T3 = {}
    for nm in ("Pi", "Q"):
        d = [o["bursts"]["0.6"][nm]["rho1"] - o["bursts"]["0.6"][nm]["pred"]["rho1"] for o in rows]
        T3[nm] = {"frac05": float(np.mean([abs(x) <= 0.05 for x in d])), "max_abs": float(max(abs(x) for x in d))}
    dk = [o["bursts"]["0.6"]["ghost_k"]["rho1_re"] - o["bursts"]["0.6"]["ghost_k"]["pred"]["rho1_re"] for o in rows]
    T3["ghost_k"] = {"frac05": float(np.mean([abs(x) <= 0.05 for x in dk])), "max_abs": float(max(abs(x) for x in dk))}
    T3["pass"] = bool(all(T3[k]["frac05"] >= 0.9 for k in ("Pi", "Q", "ghost_k")))
    sg = [o["bursts"]["0.6"]["spec_gm"] for o in rows]
    T4 = {"gm": _gm(sg), "frac_cfg": float(np.mean([0.75 <= x <= 1 / 0.75 for x in sg])), "min": min(sg),
          "max": max(sg)}
    T4["pass"] = bool(0.85 <= T4["gm"] <= 1 / 0.85 and T4["frac_cfg"] == 1.0)
    # T5: N exponent of sd(delta_k) at one decay time
    rng = np.random.default_rng(SEED_BOOT)
    T5 = {"lines": []}
    for prec in PRECS:
        for om in OMEGAS:
            ls = sorted([o for o in rows if o["prec"] == prec and abs(o["omega"] - om) < 0.01], key=lambda o: o["n"])
            if len(ls) < 3:
                continue
            x = np.log([o["n"] for o in ls])
            data = [_vals(o["delta_k_1"]) for o in ls]
            ymeas = np.log([d.std(ddof=1) for d in data])
            ypred = np.log([math.sqrt(o["bursts"]["1"]["V_pred"]) for o in ls])
            sm, sp = np.polyfit(x, ymeas, 1)[0], np.polyfit(x, ypred, 1)[0]
            bs = []
            for _ in range(1000):
                yb = np.log([rng.choice(d, len(d)).std(ddof=1) for d in data])
                bs.append(np.polyfit(x, yb, 1)[0])
            ci = np.percentile(bs, [2.5, 97.5])
            T5["lines"].append({"prec": prec, "omega": om, "slope": float(sm), "ci": ci.tolist(), "pred": float(sp),
                                "ok": bool(ci[0] <= sp <= ci[1])})
    T5["frac"] = float(np.mean([ln["ok"] for ln in T5["lines"]]))
    T5["pass"] = bool(T5["frac"] >= 0.8)
    return {"rows": rows, "rne": rne, "rest": rest, "T1": T1, "T2": T2, "T3": T3, "T4": T4, "T5": T5}


SEED_BOOT = 20261113


def p_within(c, m, s):
    from statistics import NormalDist
    nd = NormalDist()
    return nd.cdf((c - m) / s) - nd.cdf((-c - m) / s)


def _posthoc():
    f = os.path.join(ROOT, "results", "sr_law_posthoc.json.gz")
    return json.load(gzip.open(f, "rt", encoding="utf-8")) if os.path.exists(f) else {}


def analyse_wp2(pred, runs):
    ph = _posthoc()
    pts = []
    for r in runs:
        if r["set"] != "WP2":
            continue
        p = pred[r["key"]]
        b = _vals(r["beta"])
        R = len(b)
        d1 = _vals(r["dA_1"])
        o = {"prec": r["prec"], "chi0": r["chi0"], "n": r["n"], "omega": r["omega_hat"], "kn": 1 / r["omega_hat"] - 0.5,
             "r": r["r"], "reps": R, "mean": float(b.mean()), "sd": float(b.std(ddof=1)), "se": float(b.std(ddof=1) / math.sqrt(R)),
             "sd_pred": p["beta_sd"], "bias_pred": p["beta_bias"], "kappa": float(np.mean(p["kappa"])),
             "var_d1": float(d1.var(ddof=1)), "V_pred": p["V_end"],
             "frac10": float(np.mean(np.abs(b) <= 0.1)), "frac05": float(np.mean(np.abs(b) <= 0.05)),
             "q95abs": float(np.quantile(np.abs(b), 0.95)), "nan": int(sum(x is None for x in r["beta"]))}
        o["ratio_sd"] = o["sd"] / o["sd_pred"]
        o["z_bias"] = (o["mean"] - o["bias_pred"]) / o["se"]
        o["p10_pred"] = p_within(0.1, o["bias_pred"], o["sd_pred"])
        o["p05_pred"] = p_within(0.05, o["bias_pred"], o["sd_pred"])
        if r["key"] in ph:
            mc = ph[r["key"]]["mc"]
            o.update({"mc_mean": mc["mean"], "mc_sd": mc["sd"], "mc_p10": mc["p10"], "mc_p05": mc["p05"],
                      "mc_phi": mc["rms_phi_end"], "z_mc": (o["mean"] - mc["mean"]) / o["se"],
                      "ratio_sd_mc": o["sd"] / mc["sd"]})
        pts.append(o)
    pts.sort(key=lambda o: (o["prec"], o["chi0"], o["n"], -o["r"]))
    rs = [o["ratio_sd"] for o in pts]
    T6 = {"gm": _gm(rs), "frac": float(np.mean([0.8 <= x <= 1.25 for x in rs])), "n": len(rs),
          "gm_var_d1": _gm([o["var_d1"] / o["V_pred"] for o in pts]),
          "frac_var_d1": float(np.mean([chi2_interval(o["reps"] - 1)[0] <= o["var_d1"] / o["V_pred"] <=
                                        chi2_interval(o["reps"] - 1)[1] for o in pts]))}
    T6["pass"] = bool(T6["frac"] >= 0.8 and 0.9 <= T6["gm"] <= 1 / 0.9)
    T6["by_omega"] = {}
    for prec in PRECS:
        for om in OMEGAS:
            v = [o["ratio_sd"] for o in pts if o["prec"] == prec and abs(o["omega"] - om) < 0.03]
            if v:
                T6["by_omega"][f"{prec}|{om}"] = {"gm": _gm(v), "n": len(v)}
    zs = [o["z_bias"] for o in pts]
    T7 = {"frac3": float(np.mean([abs(z) <= 3 for z in zs])), "n": len(zs),
          "small_chi": [{k: o[k] for k in ("prec", "chi0", "n", "omega", "r", "mean", "se", "bias_pred", "z_bias")}
                        for o in pts if o["chi0"] <= 0.03]}
    T7["pass"] = bool(T7["frac3"] >= 0.9)
    pairs = {}
    for o in pts:
        pairs.setdefault((o["prec"], o["chi0"], o["n"]), {})[o["r"]] = o
    pr = [v[2.56]["sd"] / v[20.48]["sd"] for v in pairs.values() if len(v) == 2]
    T8 = {"frac": float(np.mean([0.8 <= x <= 1.25 for x in pr])), "gm": _gm(pr), "n": len(pr)}
    T8["pass"] = bool(T8["frac"] >= 0.8)
    # T9: chi where the fraction of single runs within the tolerance crosses 0.95, per (format, omega target, r)
    T9 = {"cols": []}
    for prec in PRECS:
        for om in OMEGAS:
            for rr in RATIOS:
                col = sorted([o for o in pts if o["prec"] == prec and abs(o["omega"] - om) < 0.03 and o["r"] == rr],
                             key=lambda o: o["chi0"])
                if len(col) < 2:
                    continue
                for tol, fk, pk in ((0.1, "frac10", "p10_pred"), (0.05, "frac05", "p05_pred")):
                    def cross(vals):
                        lc = np.log([o["chi0"] for o in col])
                        for i in range(len(col) - 1):
                            if vals[i] < 0.95 <= vals[i + 1]:
                                return float(math.exp(np.interp(0.95, [vals[i], vals[i + 1]], lc[i:i + 2])))
                        return None
                    cm, cp = cross([o[fk] for o in col]), cross([o[pk] for o in col])
                    T9["cols"].append({"prec": prec, "omega": om, "r": rr, "tol": tol, "chi_meas": cm, "chi_pred": cp,
                                       "ratio": (cm / cp) if (cm and cp) else None})
    ok = [c["ratio"] for c in T9["cols"] if c["ratio"]]
    T9["frac15"] = float(np.mean([1 / 1.5 <= x <= 1.5 for x in ok])) if ok else None
    T9["n"] = len(ok)
    T9["pass"] = bool(ok and T9["frac15"] >= 0.8)
    PH = {}
    if pts and "mc_mean" in pts[0]:
        PH = {"frac_sd": float(np.mean([0.8 <= o["ratio_sd_mc"] <= 1.25 for o in pts])),
              "gm_sd": _gm([o["ratio_sd_mc"] for o in pts]),
              "frac_z3": float(np.mean([abs(o["z_mc"]) <= 3 for o in pts])),
              "phi_gt_0.3": int(sum(o["mc_phi"] > 0.3 for o in pts))}
    return {"points": pts, "T6": T6, "T7": T7, "T8": T8, "T9": T9, "posthoc": PH}


def analyse_lt(pred, runs):
    out = []
    for r in runs:
        if r["set"] != "LT":
            continue
        eps = EPS[r["prec"]]
        # q at one decay time from the WP1 prediction of the same (format, N, omega); kappa does not depend on r
        p = next(x for x in pred.values() if x["set"] == "WP1" and x["prec"] == r["prec"] and x["n"] == r["n"]
                 and abs(x["nu"] - r["nu"]) < 1e-12)
        qe, Ve, T = p["q"][-1], p["V_end"], 1 / r["lam_an"]
        rows = []
        for s in r["lt"]:
            A, A64 = _vals(s["A"]), _vals(s["A64"])
            d = A / A64 - 1
            Vp = Ve + qe * max(0.0, s["t"] - T)
            rows.append({"lamt": s["lamt"], "sd_d": float(d.std(ddof=1)), "sd_pred": math.sqrt(Vp),
                         "mean_d": float(d.mean()), "urms": float(np.mean(_vals(s["urms"]))),
                         "urms64": float(np.mean(_vals(s["urms64"]))), "umean_rms": float(np.sqrt(np.mean(_vals(s["umean"])**2))),
                         "zero_frac": s["zero_frac"], "sub_frac": s["sub_frac"], "urms_over_eps": float(np.mean(_vals(s["urms"]))) / eps})
        out.append({"prec": r["prec"], "omega": r["omega_hat"], "r": r["r"], "n": r["n"], "chi": r["chi"], "rows": rows})
    return out


def analyse():
    pred, runs = _load_all()
    w1 = analyse_wp1(pred, runs)
    w2 = analyse_wp2(pred, runs)
    lt = analyse_lt(pred, runs)
    json.dump({"wp1": w1, "lt": lt}, open(os.path.join(ROOT, "results", "sr_law_wp1.json"), "w"), indent=1,
              default=float)
    json.dump(w2, open(os.path.join(ROOT, "results", "sr_law_wp2.json"), "w"), indent=1, default=float)
    report_wp1(w1, lt)
    report_wp2(w2)


# --- WP3 analysis -----------------------------------------------------------------------------------------------------

def fd_run(reps=64, ne=12):
    """FTCS control: SR from m + A sin(k y) for each background m; fluctuation rms (u - mean u) and |mean u - m| at
    every decay time, against the fp64 run."""
    lam = 4 * FD_D * math.sin(math.pi / FD_N) ** 2
    steps = int(math.ceil(ne / lam))
    marks = [int(round(x / lam)) for x in range(1, ne + 1)]
    out = []
    for prec in PRECS:
        for m in FD_M:
            for rnd in ("sr", "rne"):
                u = _fd_init(prec, m, reps, 1000 + int(4 * m))
                e = u.copy()
                st = np.array([987654321 + int(4 * m) + (0 if rnd == "sr" else 7)], dtype=np.uint64)
                rows, t = [], 0
                for mk in marks:
                    _ftcs(u, mk - t, _FMT[prec], 1 if rnd == "sr" else 0, FD_D, st)
                    _ftcs(e, mk - t, F64, 0, FD_D, st)
                    t = mk
                    fl = np.sqrt(((u - u.mean(1, keepdims=True)) ** 2).mean(1))
                    fl64 = np.sqrt(((e - e.mean(1, keepdims=True)) ** 2).mean(1))
                    rows.append({"lamt": lam * mk, "rms": float(np.sqrt((fl**2).mean())),
                                 "rms64": float(np.sqrt((fl64**2).mean())),
                                 "mean_dev": float(np.sqrt(((u.mean(1) - e.mean(1)) ** 2).mean()))})
                out.append({"prec": prec, "m": m, "rounding": rnd, "steps": steps, "rows": rows})
    return out


def _boot_sd(x, idx):
    return np.std(x[idx], axis=1, ddof=1)


def _slope_ci(groups, xs, B=1000, seed=SEED_BOOT):
    """OLS slope of ln sd(values) on ln x over the groups, with a replica bootstrap (resampled within each group)."""
    rng = np.random.default_rng(seed)
    lx = np.log(np.asarray(xs, float))
    y = np.log([np.std(g, ddof=1) for g in groups])
    s0 = float(np.polyfit(lx, y, 1)[0])
    yb = np.empty((B, len(groups)))
    for i, g in enumerate(groups):
        idx = rng.integers(0, len(g), (B, len(g)))
        yb[:, i] = np.log(_boot_sd(g, idx))
    d = lx - lx.mean()
    bs = (yb - yb.mean(1, keepdims=True)) @ d / (d @ d)
    return s0, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], bs


def analyse_wp3():
    pred, runs = _load_all()
    p3 = json.load(gzip.open(os.path.join(ROOT, "results", "sr_law_wp3_predict.json.gz"), "rt", encoding="utf-8"))
    rng = np.random.default_rng(SEED_BOOT)
    res = {}
    # ---- F: equilibrium form
    P = {(r["prec"], r["chi0"], r["n"], round(r["r"], 2), r["variant"]): r for r in p3 if r["kind"] == "C"}
    R = {}
    for r in runs:
        if r["set"] in ("WP2", "WP3F"):
            R[(r["prec"], r["chi0"], r["n"], round(r["r"], 2), r["variant"])] = r
    pts = []
    for (prec, chi0, n, rr, v), p in sorted(P.items()):
        x = R.get((prec, chi0, n, rr, v))
        if x is None:
            continue
        b = _vals(x["beta"])
        se = b.std(ddof=1) / math.sqrt(len(b))
        pts.append({"prec": prec, "chi0": chi0, "n": n, "r": rr, "variant": v, "omega": x["omega_hat"],
                    "kn": 1 / x["omega_hat"] - 0.5, "reps": len(b), "mean": float(b.mean()), "se": float(se),
                    "sd": float(b.std(ddof=1)), "sd_pred": p["beta_sd"], "bias_pred": p["beta_bias"],
                    "kappa": _kap(p), "z": float((b.mean() - p["beta_bias"]) / se),
                    "ratio": float(b.std(ddof=1) / p["beta_sd"]), "beta": b.tolist()})
    F = {}
    for v in VARIANTS:
        q = [x for x in pts if x["variant"] == v]
        F[v] = {"n": len(q), "gm_ratio": _gm([x["ratio"] for x in q]),
                "frac_sd": float(np.mean([0.8 <= x["ratio"] <= 1.25 for x in q])),
                "frac_z3": float(np.mean([abs(x["z"]) <= 3 for x in q]))}
        F[v]["pass_F1"] = F[v]["frac_sd"] >= 0.8 and 0.9 <= F[v]["gm_ratio"] <= 1.11
        F[v]["pass_F2"] = F[v]["frac_z3"] >= 0.9
    # paired against horner
    H = {(x["prec"], x["chi0"], x["n"], x["r"]): x for x in pts if x["variant"] == "horner"}
    for v in ("split", "linear"):
        for prec in PRECS + ("all",):
            pr = [(x, H[(x["prec"], x["chi0"], x["n"], x["r"])]) for x in pts if x["variant"] == v and
                  (prec == "all" or x["prec"] == prec) and (x["prec"], x["chi0"], x["n"], x["r"]) in H]
            if not pr:
                continue
            meas = np.log([a["sd"] / h["sd"] for a, h in pr])
            prd = np.log([a["sd_pred"] / h["sd_pred"] for a, h in pr])
            bs = []
            for _ in range(1000):
                ii = rng.integers(0, len(pr), len(pr))
                lr = []
                for i in ii:
                    a, h = pr[i]
                    ba, bh = np.asarray(a["beta"]), np.asarray(h["beta"])
                    lr.append(math.log(np.std(rng.choice(ba, len(ba)), ddof=1) /
                                       np.std(rng.choice(bh, len(bh)), ddof=1)))
                bs.append(np.mean(lr))
            dm = [a["mean"] - h["mean"] for a, h in pr]
            F[f"{v}/horner|{prec}"] = {
                "n": len(pr), "gm_meas": float(np.exp(meas.mean())),
                "ci": [float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))],
                "gm_pred": float(np.exp(prd.mean())), "mean_dbeta": float(np.mean(dm)),
                "max_abs_dbeta_nodrift": float(max(abs(d) for d, (a, h) in zip(dm, pr)
                                                   if not (a["r"] > 10 and a["omega"] > 1.85)))}
            F[f"{v}/horner|{prec}"]["pass_F3"] = abs(F[f"{v}/horner|{prec}"]["gm_meas"] /
                                                     F[f"{v}/horner|{prec}"]["gm_pred"] - 1) <= 0.10
    drift = [x for x in pts if x["r"] > 10 and x["omega"] > 1.85 and x["chi0"] <= 0.3]
    F["drift"] = [{k: x[k] for k in ("prec", "chi0", "n", "omega", "variant", "mean", "se", "bias_pred", "z", "sd",
                                     "sd_pred")} for x in sorted(drift, key=lambda x: (x["prec"], x["chi0"], x["n"],
                                                                                       VARIANTS.index(x["variant"])))]
    res["F"] = F
    res["F_points"] = [{k: v for k, v in x.items() if k != "beta"} for x in pts]
    # ---- S: scalings from WP1 (U = 0.01, 32 replicas)
    w1 = [r for r in runs if r["set"] == "WP1"]
    pw = {(p["prec"], p["n"], round(p["omega_hat"], 3)): p for p in pred.values() if p.get("set") == "WP1"}
    S = {"kn": [], "n": []}
    pool = {"kn": {}, "n": {}}
    for prec in PRECS:
        for n in WP1_N:
            rs = sorted([r for r in w1 if r["prec"] == prec and r["n"] == n and r["omega_hat"] > 1.05],
                        key=lambda r: r["omega_hat"])
            kn = [1 / r["omega_hat"] - 0.5 for r in rs]
            for est in ("beta", "dA_1"):
                s0, ci, bs = _slope_ci([_vals(r[est]) for r in rs], kn)
                pp = [pw[(prec, n, round(r["omega_hat"], 3))] for r in rs]
                ysd = [p["beta_sd"] if est == "beta" else math.sqrt(p["V_end"]) for p in pp]
                sp = float(np.polyfit(np.log(kn), np.log(ysd), 1)[0])
                S["kn"].append({"prec": prec, "n": n, "est": est, "slope": s0, "ci": ci, "pred": sp,
                                "in": ci[0] <= sp <= ci[1]})
                pool["kn"].setdefault(est, []).append((bs, sp))
        for om in OMEGAS:
            rs = sorted([r for r in w1 if r["prec"] == prec and abs(r["omega_hat"] - om) < 0.01],
                        key=lambda r: r["n"])
            ns = [r["n"] for r in rs]
            for est in ("beta", "dA_1"):
                s0, ci, bs = _slope_ci([_vals(r[est]) for r in rs], ns)
                pp = [pw[(prec, r["n"], round(r["omega_hat"], 3))] for r in rs]
                ysd = [p["beta_sd"] if est == "beta" else math.sqrt(p["V_end"]) for p in pp]
                sp = float(np.polyfit(np.log(ns), np.log(ysd), 1)[0])
                S["n"].append({"prec": prec, "omega": om, "est": est, "slope": s0, "ci": ci, "pred": sp,
                               "in": ci[0] <= sp <= ci[1]})
                pool["n"].setdefault(est, []).append((bs, sp))
    S["pooled"] = {}
    for kind in ("kn", "n"):
        for est, lst in pool[kind].items():
            bs = np.mean([b for b, _ in lst], axis=0)
            S["pooled"][f"{kind}|{est}"] = {"slope": float(np.mean([np.median(b) for b, _ in lst])),
                                           "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                           "pred": float(np.mean([s for _, s in lst])),
                                           "frac_in": float(np.mean([x["in"] for x in S[kind] if x["est"] == est]))}
    res["S"] = S
    # ---- P: FP32
    PD = {(r["n"], round(r["omega_hat"], 2)): r for r in p3 if r["kind"] == "D"}
    Pl = []
    for r in runs:
        if r["set"] != "WP3P":
            continue
        p = PD[(r["n"], round(r["omega_hat"], 2))]
        d1 = _vals(r["dA_1"])
        b = _vals(r["beta"])
        lo, hi = chi2_interval(len(d1) - 1)
        Pl.append({"n": r["n"], "omega": r["omega_hat"], "reps": len(d1), "var_ratio": float(d1.var(ddof=1) / p["V_end"]),
                   "lo": lo, "hi": hi, "kappa_pred": _kap(p), "sd_ratio": float(b.std(ddof=1) / p["beta_sd"]),
                   "mean_beta": float(b.mean()), "se": float(b.std(ddof=1) / math.sqrt(len(b))),
                   "bias_pred": p["beta_bias"]})
    res["P"] = sorted(Pl, key=lambda x: (x["n"], x["omega"]))
    # ---- L: mean flow and floor
    M = {(r["prec"], r["n"], round(r["omega_hat"], 2), round(r["r"], 2)): r for r in p3 if r["kind"] == "M"}
    Ll = []
    for r in runs:
        if r["set"] != "LT":
            continue
        p = M.get((r["prec"], r["n"], round(r["omega_hat"], 2), round(r["r"], 2)))
        if p is None:
            continue
        eps, lam = EPS[r["prec"]], r["lam_an"]
        q0, kap = float(np.mean(p["q0x"])), _kap(p)
        u0p = r["U"] * math.sqrt(q0 / (2 * lam))
        late = [s for s in r["lt"] if s["lamt"] >= 5 - 1e-9]
        u0m = float(np.sqrt(np.mean([np.mean(_vals(s["umean"]) ** 2) for s in late])))
        fl = [s for s in r["lt"] if s["lamt"] >= 9 - 1e-9]
        flm = float(np.sqrt(np.mean([np.mean(_vals(s["urms"]) ** 2) for s in fl])))
        f64 = float(np.sqrt(np.mean([np.mean(_vals(s["urms64"]) ** 2) for s in fl])))
        fac = math.sqrt(kap / (2 * r["n"] * lam))
        Ll.append({"prec": r["prec"], "n": r["n"], "omega": r["omega_hat"], "r": r["r"], "new": "tag3" in r,
                   "u0_meas": u0m, "u0_pred": u0p, "u0_ratio": u0m / u0p, "floor_meas": flm, "floor64": f64,
                   "floor_pred_u0meas": eps * u0m * fac, "floor_pred_u0pred": eps * u0p * fac,
                   "ratio_u0meas": flm / (eps * u0m * fac), "ratio_u0pred": flm / (eps * u0p * fac)})
    res["L"] = sorted(Ll, key=lambda x: (x["prec"], x["n"], x["omega"], -x["r"]))
    # ---- FD
    fdp = next(r for r in p3 if r["kind"] == "FD")
    fdr = fd_run()
    FDl = []
    for x in fdr:
        pr = next(e for e in fdp["rows"] if e["prec"] == x["prec"] and e["m"] == x["m"])
        late = [s for s in x["rows"] if s["lamt"] >= 9 - 1e-9]
        flm = float(np.sqrt(np.mean([s["rms"] ** 2 for s in late])))
        FDl.append({"prec": x["prec"], "m": x["m"], "rounding": x["rounding"], "floor_meas": flm,
                    "floor64": float(np.sqrt(np.mean([s["rms64"] ** 2 for s in late]))),
                    "floor_pred": pr["floor"] if x["rounding"] == "sr" else None,
                    "mean_dev": late[-1]["mean_dev"], "rows": x["rows"]})
    res["FD"] = FDl
    json.dump(res, open(os.path.join(ROOT, "results", "sr_law_wp3.json"), "w"), indent=1, default=float)
    report_wp3(res)
    return res


def report_wp3(res):
    F, S = res["F"], res["S"]
    L = ["# WP3: equilibrium form, scalings, FP32, mean flow (scripts/sr_law.py analyse3)\n",
         "Predictions: results/sr_law_wp3_predict.md (registered before the runs).  beta and its prediction as in "
         "WP2; horner = the WP2 runs at the same points.\n", "## F: equilibrium form under SR\n",
         "| variant | points | gm sd / sd_pred | within 0.8-1.25 | |z| <= 3 | F1 | F2 |", "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        f = F[v]
        L.append(f"| {v} | {f['n']} | {f['gm_ratio']:.3f} | {100 * f['frac_sd']:.0f} % | {100 * f['frac_z3']:.0f} % "
                 f"| {_ok(f['pass_F1'])} | {_ok(f['pass_F2'])} |")
    L += ["\nPaired against horner (same points): measured gm of sd_v / sd_horner (95 % bootstrap over points and "
          "replicas) against the predicted sqrt(kappa_v / kappa_horner); mean of beta_v - beta_horner.\n",
          "| pair | prec | points | gm measured | 95 % | gm predicted | F3 | mean d beta | max |d beta| (no drift) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, f in F.items():
        if "/" not in k:
            continue
        pair, prec = k.split("|")
        L.append(f"| {pair} | {prec} | {f['n']} | {f['gm_meas']:.3f} | {f['ci'][0]:.3f}-{f['ci'][1]:.3f} | "
                 f"{f['gm_pred']:.3f} | {_ok(f['pass_F3'])} | {f['mean_dbeta']:+.4f} | {f['max_abs_dbeta_nodrift']:.4f} |")
    L += ["\nDrift corner (r = 20.48, omega > 1.85, chi <= 0.3):\n",
          "| prec | chi | N | omega | variant | mean beta | se | V/3 | z | sd | sd pred |", "|" + "---|" * 11]
    for x in F["drift"]:
        L.append(f"| {x['prec']} | {x['chi0']:g} | {x['n']} | {x['omega']:.3f} | {x['variant']} | {x['mean']:+.4f} | "
                 f"{x['se']:.4f} | {x['bias_pred']:.4f} | {x['z']:+.1f} | {x['sd']:.4f} | {x['sd_pred']:.4f} |")
    L += ["\n## S: scalings (WP1 runs, U = 0.01, 32 replicas; 95 % replica bootstrap)\n"]
    for k, p in S["pooled"].items():
        kind, est = k.split("|")
        L.append(f"* pooled d ln sd({est}) / d ln {'Kn (fixed N, omega > 1.05)' if kind == 'kn' else 'N (fixed omega)'}"
                 f": {p['slope']:.3f} ({p['ci'][0]:.3f} to {p['ci'][1]:.3f}), predicted {p['pred']:.3f}; lines whose "
                 f"interval contains their prediction {100 * p['frac_in']:.0f} %")
    L += ["\n| prec | line | estimator | slope | 95 % | predicted |", "|---|---|---|---|---|---|"]
    for x in S["kn"]:
        L.append(f"| {x['prec']} | N = {x['n']} | {x['est']} | {x['slope']:.3f} | {x['ci'][0]:.3f} to {x['ci'][1]:.3f} "
                 f"| {x['pred']:.3f} |")
    for x in S["n"]:
        L.append(f"| {x['prec']} | omega = {x['omega']} | {x['est']} | {x['slope']:.3f} | {x['ci'][0]:.3f} to "
                 f"{x['ci'][1]:.3f} | {x['pred']:.3f} |")
    L += ["\n## P: FP32 (U = 0.01, 64 replicas)\n",
          "| N | omega | Var(dA_1) / V | chi^2 95 % | kappa pred | sd beta / pred | mean beta | se | V/3 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in res["P"]:
        L.append(f"| {x['n']} | {x['omega']:.3f} | {x['var_ratio']:.2f} | {x['lo']:.2f}-{x['hi']:.2f} | "
                 f"{x['kappa_pred']:.2f} | {x['sd_ratio']:.2f} | {x['mean_beta']:+.2e} | {x['se']:.1e} | "
                 f"{x['bias_pred']:.1e} |")
    L += ["\n## L: mean flow and long-time floor (late = lambda t >= 5 for u0, >= 9 for the floor)\n",
          "| prec | N | omega | r | new | u0 meas | u0 pred | ratio | floor meas | floor fp64 | floor pred (u0 meas) | "
          "ratio | floor pred (u0 pred) | ratio |", "|" + "---|" * 14]
    for x in res["L"]:
        L.append(f"| {x['prec']} | {x['n']} | {x['omega']:.2f} | {x['r']:g} | {'yes' if x['new'] else ''} | "
                 f"{x['u0_meas']:.3g} | {x['u0_pred']:.3g} | {x['u0_ratio']:.2f} | {x['floor_meas']:.3g} | "
                 f"{x['floor64']:.2g} | {x['floor_pred_u0meas']:.3g} | {x['ratio_u0meas']:.2f} | "
                 f"{x['floor_pred_u0pred']:.3g} | {x['ratio_u0pred']:.2f} |")
    L += ["\n## FTCS control (late = lambda t >= 9)\n",
          "| prec | m | rounding | floor meas | floor fp64 | floor pred | ratio | rms(mean - mean_64) |",
          "|---|---|---|---|---|---|---|---|"]
    for x in res["FD"]:
        pr = x["floor_pred"]
        ps = "" if pr is None else f"{pr:.3g}"
        rs = f"{x['floor_meas'] / pr:.2f}" if pr else ""
        L.append(f"| {x['prec']} | {x['m']:g} | {x['rounding']} | {x['floor_meas']:.3g} | {x['floor64']:.2g} | "
                 f"{ps} | {rs} | {x['mean_dev']:.2g} |")
    open(os.path.join(ROOT, "results", "sr_law_wp3.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def _ok(b):
    return "PASS" if b else "FAIL"


def report_wp1(w1, lt):
    L = ["# WP1: ghost statistics under SR against the linear prediction (scripts/sr_law.py analyse)\n",
         "SR, U = 0.01, 32 replicas, deviation d = (SR run) - (fp64 companion from the same state), normalised by "
         "the companion amplitude.  Ghost rms in eps_u A; prediction in parentheses.  Snapshot 0.6 decay times "
         "unless stated.\n", "## Tests\n"]
    T1, T2, T3, T4, T5 = (w1[k] for k in ("T1", "T2", "T3", "T4", "T5"))
    L.append(f"* T1 shear random walk: Var(delta_k)/V geometric mean {T1['gm']:.3f}, {100 * T1['frac_in_chi2']:.0f} % "
             f"of {T1['n']} inside the chi^2 interval {T1['interval'][0]:.2f}-{T1['interval'][1]:.2f}: {_ok(T1['pass'])}")
    for nm in ("Pi", "Q"):
        s = "; ".join(f"{g}: gm {v['gm']:.2f}, within 20 % {100 * v['frac20']:.0f} %, max dev {v['max_dev']:.2f} (n {v['n']})"
                      for g, v in T2[nm].items())
        L.append(f"* T2 {nm} node rms / predicted: {s}")
    L.append(f"* T2: {_ok(T2['pass'])}")
    L.append("* T3 lag-one autocorrelation, |meas - pred| <= 0.05: " +
             "; ".join(f"{k} {100 * T3[k]['frac05']:.0f} % (max {T3[k]['max_abs']:.3f})" for k in ("Pi", "Q", "ghost_k"))
             + f": {_ok(T3['pass'])}")
    L.append(f"* T4 momentum spectrum j = 2..8: gm {T4['gm']:.3f}, configurations within 0.75-1.33 "
             f"{100 * T4['frac_cfg']:.0f} % (range {T4['min']:.2f}-{T4['max']:.2f}): {_ok(T4['pass'])}")
    L.append(f"* T5 N exponent of sd(delta_k): {100 * T5['frac']:.0f} % of {len(T5['lines'])} lines contain the "
             f"prediction: {_ok(T5['pass'])}")
    L += ["\n## Per configuration\n",
          "| prec | omega | N | chi | Var d/V (0.2, 0.6, 1) | Pi rms | rho1 Pi | Q rms | rho1 Q | rho1 ghost k | spec gm | "
          "g half-step Pi | beta mean | beta sd |", "|" + "---|" * 14]
    for o in w1["rows"]:
        b = o["bursts"]["0.6"]
        vr = ", ".join(f"{o['bursts'][lt]['var_delta'] / o['bursts'][lt]['V_pred']:.2f}" for lt in ("0.2", "0.6", "1"))
        L.append(f"| {o['prec']} | {o['omega']:.3f} | {o['n']} | {o['chi']:.3g} | {vr} | "
                 f"{b['Pi']['rms']:.1f} ({b['Pi']['pred']['rms']:.1f}) | {b['Pi']['rho1']:+.2f} ({b['Pi']['pred']['rho1']:+.2f}) | "
                 f"{b['Q']['rms']:.1f} ({b['Q']['pred']['rms']:.1f}) | {b['Q']['rho1']:+.2f} ({b['Q']['pred']['rho1']:+.2f}) | "
                 f"{b['ghost_k']['rho1_re']:+.2f} ({b['ghost_k']['pred']['rho1_re']:+.2f}) | {b['spec_gm']:.2f} | "
                 f"{b['Pi']['g_half_step']:.1f} ({b['Pi']['pred']['g_half_step']:.1f}) | {o['beta_mean']:+.2g} | "
                 f"{o['beta_sd']:.3g} ({o['beta_sd_pred']:.3g}) |")
    L += ["\n## T5 lines\n", "| prec | omega | slope meas (95 %) | pred |", "|---|---|---|---|"]
    for ln in T5["lines"]:
        L.append(f"| {ln['prec']} | {ln['omega']} | {ln['slope']:.3f} ({ln['ci'][0]:.3f}-{ln['ci'][1]:.3f}) | {ln['pred']:.3f} |")
    L += ["\n## RtN contrast (same configuration, same instrumentation; SR prediction in parentheses)\n",
          "| prec | omega | N | Var d/V_SR (1) | Pi rms | rho1 Pi | Q rms | rho1 ghost k | g half-step Pi | beta mean | beta sd |",
          "|" + "---|" * 11]
    for o in w1["rne"]:
        b = o["bursts"]["0.6"]
        L.append(f"| {o['prec']} | {o['omega']:.3f} | {o['n']} | {o['bursts']['1']['var_delta'] / o['bursts']['1']['V_pred']:.2f} | "
                 f"{b['Pi']['rms']:.1f} ({b['Pi']['pred']['rms']:.1f}) | {b['Pi']['rho1']:+.2f} ({b['Pi']['pred']['rho1']:+.2f}) | "
                 f"{b['Q']['rms']:.1f} ({b['Q']['pred']['rms']:.1f}) | {b['ghost_k']['rho1_re']:+.2f} ({b['ghost_k']['pred']['rho1_re']:+.2f}) | "
                 f"{b['Pi']['g_half_step']:.1f} ({b['Pi']['pred']['g_half_step']:.1f}) | {o['beta_mean']:+.3g} | {o['beta_sd']:.3g} |")
    L.append("\nRest state (U = 0, 10000 steps): nonzero populations " +
             ", ".join(f"{x['prec']} {x['nonzero']}" for x in w1["rest"]))
    L += ["\n## Long-time state (LT: N = 32, 12 decay times)\n",
          "| prec | omega | r | lambda t | sd(A/A64 - 1) | pred (linear in t) | mean(A/A64 - 1) | u rms | u rms fp64 | "
          "|mean u| | zero frac | subnormal frac |", "|" + "---|" * 12]
    for x in sorted(lt, key=lambda x: (x["prec"], x["omega"], -x["r"])):
        for s in x["rows"]:
            if round(s["lamt"]) in (1, 3, 5, 7, 9, 12):
                L.append(f"| {x['prec']} | {x['omega']:.3f} | {x['r']:g} | {s['lamt']:.1f} | {s['sd_d']:.3g} | {s['sd_pred']:.3g} | "
                         f"{s['mean_d']:+.3g} | {s['urms']:.3g} | {s['urms64']:.3g} | {s['umean_rms']:.2g} | "
                         f"{s['zero_frac']:.3f} | {s['sub_frac']:.3f} |")
    open(os.path.join(ROOT, "results", "sr_law_wp1.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:12]))


def report_wp2(w2):
    T6, T7, T8, T9 = (w2[k] for k in ("T6", "T7", "T8", "T9"))
    L = ["# WP2: shear-wave decay rate under SR against the linear prediction (scripts/sr_law.py analyse)\n",
         "beta = window-fit rate [0.2, 1] / fp64 companion rate - 1, per replica.  Prediction: sd = "
         "sqrt(1.5 V), mean = V/3, V = sum of the sampled per-step mode variance over one decay time.\n", "## Tests\n",
         f"* T6 scatter: sd/sd_pred geometric mean {T6['gm']:.3f}, within 0.8-1.25 at {100 * T6['frac']:.0f} % of "
         f"{T6['n']} points; Var(A/A64 - 1 at one decay time)/V gm {T6['gm_var_d1']:.3f}, "
         f"{100 * T6['frac_var_d1']:.0f} % inside chi^2 intervals: {_ok(T6['pass'])}",
         f"* T7 bias: |mean - V/3| <= 3 se at {100 * T7['frac3']:.0f} % of {T7['n']} points: {_ok(T7['pass'])}",
         f"* T8 amplitude independence: sd(r = 2.56)/sd(r = 20.5) gm {T8['gm']:.3f}, within 0.8-1.25 at "
         f"{100 * T8['frac']:.0f} % of {T8['n']} pairs: {_ok(T8['pass'])}",
         f"* T9 95 % single-run thresholds: {T9['n']} columns with both crossings, within a factor 1.5 at "
         f"{100 * (T9['frac15'] or 0):.0f} %: {_ok(T9['pass'])}",
         "\n## sd ratio by omega\n", "| prec | omega | gm sd/sd_pred | points |", "|---|---|---|---|"]
    for k, v in T6["by_omega"].items():
        p, om = k.split("|")
        L.append(f"| {p} | {om} | {v['gm']:.2f} | {v['n']} |")
    L += ["\n## Points\n", "| prec | chi | N | omega | r | R | mean beta | se | bias pred | z | sd | sd pred | ratio | "
          "Var d1/V | P(|b|<=0.1) meas (pred) | P(|b|<=0.05) meas (pred) | post hoc mean / sd / rms phi |", "|" + "---|" * 17]
    for o in w2["points"]:
        L.append(f"| {o['prec']} | {o['chi0']:g} | {o['n']} | {o['omega']:.3f} | {o['r']:g} | {o['reps']} | {o['mean']:+.3g} | "
                 f"{o['se']:.2g} | {o['bias_pred']:.2g} | {o['z_bias']:+.1f} | {o['sd']:.3g} | {o['sd_pred']:.3g} | "
                 f"{o['ratio_sd']:.2f} | {o['var_d1'] / o['V_pred']:.2f} | {o['frac10']:.2f} ({o['p10_pred']:.2f}) | "
                 f"{o['frac05']:.2f} ({o['p05_pred']:.2f}) | "
                 + (f"{o['mc_mean']:+.3g} / {o['mc_sd']:.3g} / {o['mc_phi']:.2f} |" if "mc_mean" in o else "- |"))
    L += ["\n## T9 columns\n", "| prec | omega | r | tol | chi_95 meas | chi_95 pred | ratio |", "|---|---|---|---|---|---|---|"]
    for c in T9["cols"]:
        f = lambda v: "-" if v is None else f"{v:.3g}"  # noqa: E731
        L.append(f"| {c['prec']} | {c['omega']} | {c['r']:g} | {c['tol']} | {f(c['chi_meas'])} | {f(c['chi_pred'])} | {f(c['ratio'])} |")
    open(os.path.join(ROOT, "results", "sr_law_wp2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:10]))


def figures():
    """uv run --with matplotlib python scripts/sr_law.py figures"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d1 = json.load(open(os.path.join(ROOT, "results", "sr_law_wp1.json")))
    w1, lt = d1["wp1"], d1["lt"]
    w2 = json.load(open(os.path.join(ROOT, "results", "sr_law_wp2.json")))
    col = {16: "#1b9e77", 32: "#d95f02", 64: "#7570b3", 128: "#e7298a"}
    mk = {"fp16": "o", "bf16": "s"}

    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for o in w1["rows"]:
        b = o["bursts"]["0.6"]
        for nm, a0, fill in (("Pi", ax[0, 0], "full"), ("Q", ax[0, 0], "none")):
            a0.plot(o["omega"], b[nm]["rms"], mk[o["prec"]], color=col[o["n"]], fillstyle=fill, ms=5)
        ax[0, 1].plot(o["omega"], b["Pi"]["rho1"], mk[o["prec"]], color=col[o["n"]], ms=5)
        ax[0, 1].plot(o["omega"], b["ghost_k"]["rho1_re"], mk[o["prec"]], color=col[o["n"]], ms=5, fillstyle="none")
        for lt_ in ("0.2", "0.6", "1"):
            ax[1, 0].plot(o["bursts"][lt_]["V_pred"], o["bursts"][lt_]["var_delta"], mk[o["prec"]], color=col[o["n"]],
                          ms=4, alpha=0.7)
    for prec, ls in (("fp16", "-"), ("bf16", "--")):
        ref = sorted([o for o in w1["rows"] if o["prec"] == prec and o["n"] == 64], key=lambda o: o["omega"])
        om = [o["omega"] for o in ref]
        b = [o["bursts"]["0.6"] for o in ref]
        ax[0, 0].plot(om, [x["Pi"]["pred"]["rms"] for x in b], "k" + ls, lw=1)
        ax[0, 0].plot(om, [x["Q"]["pred"]["rms"] for x in b], "0.5", ls=ls, lw=1)
        ax[0, 0].plot(om, [x["Pi"]["pred"]["ar1"] for x in b], "r", ls=ls, lw=0.8)
        ax[0, 1].plot(om, [x["Pi"]["pred"]["rho1"] for x in b], "k" + ls, lw=1)
        ax[0, 1].plot(om, [x["ghost_k"]["pred"]["rho1_re"] for x in b], "0.5", ls=ls, lw=1)
    oo = np.linspace(0.55, 1.99, 100)
    ax[0, 1].plot(oo, 1 - oo, "r:", lw=0.8, label="1 - omega")
    for o in w1["rne"]:
        b = o["bursts"]["0.6"]
        ax[0, 0].plot(o["omega"], b["Pi"]["rms"], "kx", ms=8)
        ax[0, 1].plot(o["omega"], b["Pi"]["rho1"], "kx", ms=8)
    ax[0, 0].set(yscale="log", xlabel="omega", ylabel="node ghost rms / (eps_u A)",
                 title="(a) Pi (filled), Q (open); lines: prediction (N=64); red: AR(1); x: RtN")
    ax[0, 1].set(xlabel="omega", ylabel="lag-one autocorrelation",
                 title="(b) Pi at node (filled), ghost at k (open); lines: prediction")
    ax[0, 1].legend(fontsize=8)
    v = [o["bursts"][x]["V_pred"] for o in w1["rows"] for x in o["bursts"]]
    lim = [min(v) / 2, max(v) * 2]
    ax[1, 0].plot(lim, lim, "k-", lw=0.8)
    ax[1, 0].set(xscale="log", yscale="log", xlabel="predicted V(t)", ylabel="measured Var(delta_k)",
                 title="(c) shear-mode random walk (0.2, 0.6, 1 decay times)")
    for o in w1["rows"]:
        if o["n"] == 64 and abs(o["omega"] - 1.5) < 0.01 or (o["n"] == 128 and abs(o["omega"] - 1.9) < 0.01):
            b = o["bursts"]["0.6"]
            j = np.arange(len(b["spec_meas"]))
            ax[1, 1].plot(j[1:], np.array(b["spec_meas"])[1:], mk[o["prec"]], color=col[o["n"]], ms=4,
                          label=f"{o['prec']} N={o['n']} omega={o['omega']:.2f}")
            ax[1, 1].plot(j[1:], np.array(b["spec_pred"])[1:], "-", color=col[o["n"]], lw=0.8)
    ax[1, 1].set(xscale="log", yscale="log", xlabel="j (wavenumber index)", ylabel="E|alpha_j|^2 / (eps_u A)^2",
                 title="(d) shear-mode (momentum) spectrum; lines: prediction")
    ax[1, 1].legend(fontsize=7)
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_sr_law_wp1.{ext}"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    pts = w2["points"]
    cm = plt.get_cmap("viridis")
    for o in pts:
        c = cm((o["omega"] - 0.6) / 1.4)
        fill = "full" if o["r"] > 10 else "none"
        ax[0, 0].plot(o["sd_pred"], o["sd"], mk[o["prec"]], color=c, fillstyle=fill, ms=5)
        ax[0, 1].plot(o["chi0"] * (1.06 if o["r"] < 10 else 0.94), o["z_bias"], mk[o["prec"]], color=c, fillstyle=fill, ms=5)
        ax[1, 0].plot(o["p10_pred"], o["frac10"], mk[o["prec"]], color=c, fillstyle=fill, ms=5)
    lim = [min(o["sd_pred"] for o in pts) / 2, max(o["sd_pred"] for o in pts) * 2]
    ax[0, 0].plot(lim, lim, "k-", lw=0.8)
    ax[0, 0].plot(lim, [0.8 * x for x in lim], "k:", lw=0.6)
    ax[0, 0].plot(lim, [1.25 * x for x in lim], "k:", lw=0.6)
    ax[0, 0].set(xscale="log", yscale="log", xlabel="predicted sd(beta) = sqrt(1.5 V)", ylabel="replica sd(beta)",
                 title="(a) scatter (colour: omega 0.6 -> 1.98; open: r = 2.56)")
    ax[0, 1].axhline(3, color="k", lw=0.6, ls=":")
    ax[0, 1].axhline(-3, color="k", lw=0.6, ls=":")
    ax[0, 1].set(xscale="log", xlabel="chi", ylabel="(mean beta - V/3) / se", title="(b) bias against the prediction")
    ax[1, 0].plot([0, 1], [0, 1], "k-", lw=0.8)
    ax[1, 0].set(xlabel="predicted P(|beta| <= 0.1)", ylabel="fraction of replicas", title="(c) single-run accuracy")
    # thresholds against Kn, with the RtN contours of amp_order_wp4
    kn = np.logspace(np.log10(0.0026), np.log10(1.17), 100)
    prs = json.load(gzip.open(os.path.join(ROOT, "results", "sr_law_predict.json.gz"), "rt", encoding="utf-8"))
    for prec, ls in (("fp16", "-"), ("bf16", "--")):
        eps = EPS[prec]
        ref = sorted([p for p in prs if p["set"] == "WP1" and p["prec"] == prec and p["n"] == 64], key=lambda p: p["kn"])
        kap = np.interp(kn, [p["kn"] for p in ref], [np.mean(p["kappa"]) for p in ref])  # predicted kappa(Kn), N = 64
        ax[1, 1].plot(kn, 3 * (576 * kap) ** 2 * eps**3 / (4 * math.pi**2 * kn), "b" + ls, lw=1,
                      label=f"SR pred chi_95(0.1) {prec}")
        ax[1, 1].plot(kn, 3 * (2305 * kap) ** 2 * eps**3 / (4 * math.pi**2 * kn), "c" + ls, lw=1,
                      label=f"SR pred chi_95(0.05) {prec}")
    try:
        cont = json.load(open(os.path.join(ROOT, "results", "amp_order_wp4.json")))["contours"]
        for c in cont:
            if c["abs"] and c["level"] == 0.1 and c["r"] in (2.56, 20.48):
                ls = "-" if c["prec"] == "fp16" else "--"
                ax[1, 1].plot(kn, c["X0"] * kn ** c["q"], color="r" if c["r"] > 10 else "m", ls=ls, lw=0.8,
                              label=f"RtN |mean beta|=0.1 {c['prec']} r={c['r']:g}")
    except (OSError, KeyError):
        pass
    for c in w2["T9"]["cols"]:
        if c["chi_meas"] and c["tol"] == 0.1:
            ax[1, 1].plot(1 / c["omega"] - 0.5, c["chi_meas"], mk[c["prec"]], color="b",
                          fillstyle="full" if c["r"] > 10 else "none", ms=5)
    ax[1, 1].set(xscale="log", yscale="log", xlabel="Kn_Delta", ylabel="chi", ylim=(1e-3, 1e2),
                 title="(d) SR 95 % single-run threshold vs RtN contour")
    ax[1, 1].legend(fontsize=6)
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_sr_law_wp2.{ext}"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for x in lt:
        lts = [s["lamt"] for s in x["rows"]]
        lab = f"{x['prec']} omega={x['omega']:.2f} r={x['r']:g}"
        line, = ax[0].plot(lts, [s["sd_d"] for s in x["rows"]], mk[x["prec"]] + "-", ms=4, label=lab)
        ax[0].plot(lts, [s["sd_pred"] for s in x["rows"]], ":", color=line.get_color())
        ax[1].plot(lts, [s["urms"] for s in x["rows"]], mk[x["prec"]] + "-", ms=4, color=line.get_color(), label=lab)
        ax[1].plot(lts, [s["urms64"] for s in x["rows"]], ":", color=line.get_color())
    ax[0].set(yscale="log", xlabel="decay times", ylabel="sd(A/A_64 - 1)", title="(a) relative scatter; dotted: prediction")
    ax[1].set(yscale="log", xlabel="decay times", ylabel="rms u_x (column mean removed)",
              title="(b) long-time residual velocity; dotted: fp64")
    ax[0].legend(fontsize=6)
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_sr_law_lt.{ext}"), dpi=150)
    plt.close(fig)
    print("figures -> results/fig_sr_law_{wp1,wp2,lt}.{pdf,png}")


def figures3():
    """uv run --with matplotlib python scripts/sr_law.py figures3"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(ROOT, "results", "sr_law_wp3.json")))
    pj = json.load(open(os.path.join(ROOT, "results", "sr_law_wp3_predict.json")))
    vcol = {"horner": "#1b9e77", "split": "#d95f02", "linear": "#7570b3"}
    mk = {"fp16": "o", "bf16": "s"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    # (a) kappa(omega) by form: prediction (lines) and kappa_pred (sd / sd_pred)^2 per point (markers)
    a = ax[0, 0]
    w = np.linspace(0.55, 2.0, 100)
    a.plot(w, 3 * w**2, "k:", lw=1, label="3 omega^2")
    for prec, ls in (("fp16", "-"), ("bf16", "--")):
        for v in VARIANTS:
            pts = sorted((float(k.split("|")[1]), x) for k, x in pj["kappa"].items()
                         if k.startswith(prec + "|") and k.endswith("|" + v))
            a.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=vcol[v], lw=1,
                   label=f"pred {v}" if prec == "fp16" else None)
    for x in res["F_points"]:
        a.plot(x["omega"], x["kappa"] * x["ratio"] ** 2, mk[x["prec"]], color=vcol[x["variant"]], ms=3, alpha=0.6)
    a.set(xlabel="omega", ylabel="kappa", yscale="log", title="(a) kappa by equilibrium form (markers: measured)")
    a.legend(fontsize=7)
    # (b) operation groups, horner, bf16
    a = ax[0, 1]
    oms = sorted({k.split("|")[1] for k in pj["ops"]}, key=float)
    bot = np.zeros(len(oms))
    for g, name in enumerate(GROUPS):
        fr = np.array([pj["ops"][f"bf16|{o}|horner"][g] / sum(pj["ops"][f"bf16|{o}|horner"]) for o in oms])
        a.bar(range(len(oms)), fr, bottom=bot, label=name)
        bot += fr
    a.set_xticks(range(len(oms)), oms)
    a.set(xlabel="omega", ylabel="share of kappa", title="(b) kick sources (bf16, horner; predicted)")
    a.legend(fontsize=7, ncol=2)
    # (c) exponents: measured (95 %) against predicted, sd(beta)
    a = ax[1, 0]
    i = 0
    for kind, lab in (("kn", "d ln sd / d ln Kn (fixed N)"), ("n", "d ln sd / d ln N (fixed omega)")):
        for x in res["S"][kind]:
            if x["est"] != "beta":
                continue
            c = "#1b9e77" if kind == "kn" else "#d95f02"
            a.errorbar(x["pred"], x["slope"], yerr=[[x["slope"] - x["ci"][0]], [x["ci"][1] - x["slope"]]],
                       fmt=mk[x["prec"]], color=c, ms=4, label=lab if i == 0 else None)
            i += 1
        i = 0
    lim = [-1.2, 1.0]
    a.plot(lim, lim, "k-", lw=0.8)
    a.set(xlabel="predicted slope", ylabel="measured slope (95 %)", title="(c) registered scalings, sd(beta)")
    a.legend(fontsize=7)
    # (d) floors: LBM long time and FTCS, measured against predicted
    a = ax[1, 1]
    for x in res["L"]:
        a.plot(x["floor_pred_u0meas"], x["floor_meas"], mk[x["prec"]], color="#7570b3" if x["new"] else "#bbbbbb",
               ms=6, label=None)
    for x in res["FD"]:
        if x["rounding"] == "sr" and x["floor_pred"]:
            a.plot(x["floor_pred"], x["floor_meas"], mk[x["prec"]], color="#e7298a", ms=6, fillstyle="none")
    lim = [1e-9, 1e-2]
    a.plot(lim, lim, "k-", lw=0.8)
    a.plot([], [], "s", color="#7570b3", label="LBM, new (u0 measured)")
    a.plot([], [], "s", color="#bbbbbb", label="LBM, WP2 LT (seen before)")
    a.plot([], [], "s", color="#e7298a", fillstyle="none", label="FTCS, m = 0.25, 1")
    a.set(xscale="log", yscale="log", xlabel="predicted floor", ylabel="measured floor (lambda t >= 9)",
          title="(d) long-time floor")
    a.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_sr_law_wp3.{ext}"), dpi=150)
    print("figures -> results/fig_sr_law_wp3.{pdf,png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--set", default="WP1,WP2")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    sets = set(a.set.split(","))
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "estimate":
        estimate(sets)
    elif a.cmd == "predict":
        predict_all(a.jobs, a.out)
        predict_report(a.out)
    elif a.cmd == "predict-report":
        predict_report(a.out)
    elif a.cmd == "predict3":
        predict_wp3(a.jobs, a.out)
        predict_wp3_report(a.out)
    elif a.cmd == "predict3-report":
        predict_wp3_report(a.out)
    elif a.cmd == "run":
        run(sets, a.raw, a.jobs)
    elif a.cmd == "compact":
        compact(a.raw)
    elif a.cmd == "posthoc":
        posthoc(a.jobs)
    elif a.cmd == "analyse":
        analyse()
    elif a.cmd == "figures":
        figures()
    elif a.cmd == "analyse3":
        analyse_wp3()
    elif a.cmd == "figures3":
        figures3()


if __name__ == "__main__":
    main()
