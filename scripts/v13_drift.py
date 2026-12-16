"""v13 drift: the round-off random walk of the conserved cross-flow and the phase diffusion of the shear wave
(notes/v13-drift-prereg.md, notes/v13-drift.md).

    uv run python scripts/v13_drift.py smoke                          # quick checks (M5 reproduction at a small point)
    uv run python scripts/v13_drift.py cand [--jobs 6]                # sampled d and predictions on the candidate grid
    uv run python scripts/v13_drift.py predict --design T [--jobs 6]  # predictions of a design -> results/v13d_pred.jsonl
    uv run python scripts/v13_drift.py run --design T [--jobs 6] [--raw DIR]   # -> DIR/v13d_runs.jsonl
    uv run python scripts/v13_drift.py estimate --design T            # core-hours (estimate)
    uv run python scripts/v13_drift.py compact [--raw DIR]            # -> results/v13d_runs.jsonl.gz
    uv run python scripts/v13_drift.py analyse                        # -> results/v13d_*.{md,json,png}

The law.  Let xi_s be the SR kick of the k = 0 cross-flow momentum J_y = sum_y sum_i c_iy G_i at step s (zero mean,
independent between steps, variance d(s), sampled from single SR steps of stored states as kappa is).  The mean
cross-flow of (SR - companion) is V(t) = sum_{s<=t} xi_s / (36 N) and the wave is advected by
X(t) = sum_{s<=t} V(s) = sum_s xi_s (t - s + 1) / (36 N), so its phase theta = k X has
    Var theta(t) = (k / 36 N)^2 sum_{s<=t} d(s) (t - s + 1)^2,
i.e. k^2 d t^3 / (3 (36 N)^2) for a constant rate.  The sin-projected amplitude is A (1 + delta) cos theta (minus a
perpendicular term), the modulus A |1 + delta + i eps| is unaffected at first order.

Designs (``DESIGNS``): T1 = the M5 runs with the phase recorded (Tests 1, 2); T3 = out-of-sample points (std, proj);
T4a remove the walk, T4b impose a synthetic walk in fp64, T4c linear equilibrium; T5 RZ and RtN.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

import counterexamples as cx  # noqa: E402
import sr_law as sl  # noqa: E402
import v11_controls as vc  # noqa: E402
import v13_mrt as m13  # noqa: E402
from v13_drift_kernel import CST, DIV, PR, SUM, U2, _colz  # noqa: E402

RES = vc.RES
EPS = vc.EPS
F64 = vc.F64
ALLM = vc.ALLM
CXA = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)
CYA = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
LAMTS_D = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
GROUPS = {"all": ALLM, "sum": SUM, "div": DIV, "u2": U2, "poly": PR, "rel": 2, "sto": 4,
          "all_cst": ALLM | CST, "sto_cst": 4 | CST}
MDRAW = 512
NREP_MC = 4000
SUB = 5  # per-replica phase records every SUB-th mark
COLL_COST = {"std": 1.0, "proj": 1.3, "irb": 1.6}
NS_NODE = 2.3e-6  # host B, SR + fp64 companion, std (M5: 638 s for 25600 x 172 x 64)


# --- runner ---------------------------------------------------------------------------------------------------------

class ZCol(vc.XCol):
    """``vc.XCol`` stepped by ``_colz`` (bit-identical to ``_colx`` for masks 1..7; finer masks for kernel_one)."""

    def _go(self, F, k, fm, sr, st, mask):
        _colz(F, np.empty_like(F) if F is not self.f else self.g, k, fm, sr, st, self.K, self.sigma, self.sigma_m,
              self.c45, self.c15, self.qmode, self.coll, mask, vc.MLL, vc.NLL, vc.ODDK, self.MI)

    def step(self, k):
        if k > 0:
            self._go(self.f, k, self.fm, self.sr, self.st, getattr(self, "runmask", ALLM))
            self.t += k


def zcol(j, rounding=None, init="dither", reps=None, mask=ALLM):
    """``m13.w2col`` with the equilibrium variant of ``j`` and ``ZCol``: state, coefficients and SR stream of the
    ``sr_law.Column`` with salt ``j['set']`` (the WP2 runs for set WP2)."""
    rnd = rounding or j["rounding"]
    R = reps or j["reps"]
    var = j.get("variant", "horner")
    c = sl.Column(j["prec"], j["n"], j["nu"], j["U"], R, rounding="sr" if rnd in ("rz", "rne") else rnd,
                  variant=var, salt=j["set"], init=init)
    om = 2.0 - c.sigma
    x = ZCol(j["prec"], j["n"], om, j["U"], R, rnd, var, c.sigma if j["rates"] == "l4" else None, j["coll"],
             mask=mask)
    x.f, x.g, x.st = c.f, c.g, c.st
    x.K, x.sigma, x.c45, x.c15 = c.K, c.sigma, c.c45, c.c15
    x.nu, x.lam, x.seed, x.mode = j["nu"], c.lam, c.seed, c.mode
    x.runmask = ALLM | CST if j.get("cst") else ALLM
    return x


def jy_raw(f):
    return (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]).sum(-1)


def jx_raw(f):
    return (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]).sum(-1)


def fourier(x, f):
    """Complex Fourier coefficient of u_x at k = 2 pi / N per replica: A N e^{-i k X} / (2 i) for A sin(k(y - X))."""
    m = f.sum(axis=0)
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / (36.0 + m)
    e = np.exp(-2j * math.pi * np.arange(x.n) / x.n)
    return (ux * e).sum(-1)


def add_jy(f, D, n):
    """Add a uniform cross-flow momentum D (raw units, per replica, total over the column) as the linear
    equilibrium increment dG_i = 3 w_i c_iy D / N (no mass, no j_x)."""
    f += (3.0 * W * CYA)[:, None, None] * (D[None, :, None] / n)


# --- single-step sampling of d ----------------------------------------------------------------------------------

def sample_d(j, groups=("all",), lamts=LAMTS_D, M=MDRAW):
    """Per-step variance of the SR kick of the k = 0 momentum (J_x, J_y; eps^2), with only the operation groups of
    each mask rounded, at ``lamts`` decay times.  States as ``cx.sample_q``: the fp64 trajectory from the exact
    initial state, rounded to the format by SR; kick = (one SR step) - (one fp64 step), M draws."""
    prec = j["prec"]
    eps = EPS[prec]
    c = zcol(j, "fp64", "exact", 1)
    c._kst = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    out = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), prec, c.seed + c.t + 1)
        A = float(np.abs(fourier(c, S)[0])) * 2 / c.n
        E = S.copy()
        c.mask = ALLM
        c.kernel_one(E, 0, F64)
        row = {"lamt": lt, "t": c.t, "A": A}
        for g in groups:
            c.mask = GROUPS[g]
            F = np.ascontiguousarray(np.repeat(S, M, axis=1))
            c.kernel_one(F, 1, _FMT[prec])
            k = F - E
            row[g] = [float(np.var(jx_raw(k) / eps, ddof=1)), float(np.var(jy_raw(k) / eps, ddof=1))]
        out.append(row)
    return out


# --- the law: Var theta(t) and the Monte Carlo of the estimators ---------------------------------------------------

def d_steps(lam_an, steps, lamts, d):
    """d(s) per step s = 1..steps (interpolated linearly in decay time between the snapshots)."""
    s = np.arange(1, steps + 1)
    return np.interp(lam_an * s, lamts, d)


def var_theta(j, lamts, d, marks):
    """Var theta at ``marks`` (steps) from the per-step d (eps^2): (k eps / 36 N)^2 sum_{s<=t} d(s) (t - s + 1)^2."""
    n, eps = j["n"], EPS[j["prec"]]
    lam_an = j["nu"] * (2 * math.pi / n) ** 2
    T = int(max(marks))
    ds = d_steps(lam_an, T, lamts, d)
    s = np.arange(1, T + 1, dtype=float)
    S0 = np.concatenate([[0.0], np.cumsum(ds)])
    S1 = np.concatenate([[0.0], np.cumsum(ds * s)])
    S2 = np.concatenate([[0.0], np.cumsum(ds * s * s)])
    t = np.asarray(marks, int)
    tp = t + 1.0
    vx = tp * tp * S0[t] - 2 * tp * S1[t] + S2[t]
    kc = (2 * math.pi / n) * eps / (36.0 * n)
    return kc * kc * np.maximum(vx, 0.0)


def mc(j, lam, lamts, d, qsnaps, nrep=NREP_MC, seed=1):
    """Monte Carlo of the window-fit beta of the sin and modulus estimators: theta = k X from the walk with per-step
    variance d(s); delta, eps: amplitude random walks along and across the wave with the sampled q (relative
    variance per step, ``cx.sample_q``; the across part assumed equal).  sin amplitude ((1 + delta) cos theta -
    eps sin theta) a^t, modulus |1 + delta + i eps| a^t."""
    rng = np.random.default_rng(seed)
    n, eps = j["n"], EPS[j["prec"]]
    lam_an = j["nu"] * (2 * math.pi / n) ** 2
    t, steps = sl.sample_times(lam_an)
    ds = d_steps(lam_an, steps, lamts, d)
    qs = np.interp(lam_an * np.arange(1, steps + 1), [s["lamt"] for s in qsnaps], [s["q"] for s in qsnaps])
    kc = (2 * math.pi / n) * eps / (36.0 * n)
    nm = len(t)
    V = np.zeros(nrep)
    X = np.zeros((nrep, nm))
    Q = np.zeros(nm)
    for i in range(1, nm):
        a, b = int(t[i - 1]), int(t[i])
        s = np.arange(a + 1, b + 1)
        dd = ds[s - 1]
        w = b - s + 1.0
        c0, c1, c2 = dd.sum(), (dd * w).sum(), (dd * w * w).sum()
        ev, evec = np.linalg.eigh(np.array([[c0, c1], [c1, c2]]))
        z = rng.normal(size=(nrep, 2)) @ (evec * np.sqrt(np.maximum(ev, 0.0))).T
        X[:, i] = X[:, i - 1] + V * (b - a) + z[:, 1]
        V = V + z[:, 0]
        Q[i] = Q[i - 1] + qs[a:b].sum()
    th = kc * X
    dQ = np.diff(Q, prepend=0.0)
    dl = np.cumsum(rng.normal(size=(nrep, nm)) * np.sqrt(dQ), 1)
    ep = np.cumsum(rng.normal(size=(nrep, nm)) * np.sqrt(dQ), 1)
    a_t = math.exp(-lam) ** t
    sel = (lam_an * t >= sl.WIN[0] - 1e-12) & (lam_an * t <= sl.WIN[1] + 1e-12)
    g = sl.ols_weights(t[sel])
    out = {}
    for name, amp in (("sin", (1 + dl) * np.cos(th) - ep * np.sin(th)), ("mod", np.hypot(1 + dl, ep))):
        amp = amp * a_t
        with np.errstate(invalid="ignore", divide="ignore"):
            la = np.log(amp[:, sel])
        ok = np.all(np.isfinite(la), 1)
        b = (-(la[ok] @ g)) / lam - 1
        out[name] = {"mean": float(b.mean()), "sd": float(b.std()), "lost": float(1 - ok.mean())}
    out["theta_rms_T"] = float(np.sqrt(np.mean(th[:, -1] ** 2)))
    out["thetam_rms_T"] = float(np.sqrt(np.mean((th[:, -1] + ep[:, -1]) ** 2)))
    return out


def model_lam(j):
    return zcol(j, "fp64", "exact", 1).model().lam


def predict_one(j, groups=tuple(GROUPS)):
    """Sampled d (J_x, J_y) at LAMTS_D, sampled q (``cx.sample_q``), the analytic Var theta at the marks and the
    Monte Carlo of the estimators (for interventions: none)."""
    t0 = time.time()
    dsn = sample_d(j, groups)
    lt = [r["lamt"] for r in dsn]
    dy = [r["all_cst" if j.get("cst") else "all"][1] for r in dsn]

    def make(rounding, init, reps):
        return zcol(j, rounding, init, reps)
    qsn, lam, _ = cx.sample_q(make, j["prec"])
    lam_an = j["nu"] * (2 * math.pi / j["n"]) ** 2
    t, steps = sl.sample_times(lam_an)
    vt = var_theta(j, lt, dy, t)
    wp = cx.window_pred(qsn, lam_an, lam)
    vperp = np.concatenate([[0.0], np.cumsum(np.interp(lam_an * np.arange(steps), [s["lamt"] for s in qsn],
                                                       [s["q"] for s in qsn]))])[t]
    out = {"key": key(j), "spec": j, "d": dsn, "q": qsn, "lam": lam, "lam_an": lam_an, "steps": steps,
           "theta_rms_T": float(math.sqrt(vt[-1])), "theta_marks": [int(x) for x in t[::SUB]],
           "var_theta": [float(x) for x in vt[::SUB]], "vperp": [float(x) for x in vperp[::SUB]],
           "window": wp, "mc": mc(j, lam, lt, dy, qsn)}
    out["seconds"] = time.time() - t0
    return out


# --- runs -----------------------------------------------------------------------------------------------------------

def work(j):
    """One run: ``m13.m5_work`` (same marks, sin and modulus amplitudes, window rates) stepped one step at a time,
    with the Fourier phase of (SR vs companion) at every mark and the displacement X = sum of the mean cross-flow
    of (SR - companion) at every step.  iv: 'remove' subtracts the k = 0 J_y of (SR - companion) from the SR state
    every step (exact arithmetic); 'impose' replaces the SR run by an fp64 run with a synthetic walk of J_y of
    per-step variance j['d_y'] (eps^2) at j['d_lamts']."""
    t0 = time.time()
    iv = j.get("iv", "none")
    a = zcol(j, "fp64" if iv == "impose" else None)
    b = zcol(j, "fp64")
    n, eps, lam = j["n"], EPS[j["prec"]], a.lam
    steps = math.ceil(1.0 / lam)
    every = max(1, int(1 / (lam * sl.SPD)))
    marks = sorted(set(range(0, steps + 1, every)) | {steps})
    mset = set(marks)
    R = j["reps"]
    rng = np.random.default_rng(cx.seed_of("v14impose|" + key(j)))
    dsched = d_steps(lam, steps, j["d_lamts"], j["d_y"]) if iv == "impose" else None
    X = np.zeros(R)
    th = np.zeros(R)
    A, A64, M, M64, TH, KX, VX, VY = [], [], [], [], [], [], [], []
    removed = 0.0
    for tt in range(0, steps + 1):
        if tt > 0:
            a.step(1)
            b.step(1)
            if iv == "remove":
                D = jy_raw(a.f) - jy_raw(b.f)
                removed += float(np.mean((D / eps) ** 2))
                add_jy(a.f, -D, n)
            elif iv == "impose":
                add_jy(a.f, rng.normal(size=R) * math.sqrt(dsched[tt - 1]) * eps, n)
            X += (jy_raw(a.f) - jy_raw(b.f)) / (36.0 * n)
        if tt in mset:
            ca, cb = fourier(a, a.f), fourier(b, b.f)
            dphi = -np.angle(ca * np.conj(cb))
            th = th + np.angle(np.exp(1j * (dphi - th)))
            A.append(a.amp())
            A64.append(b.amp())
            M.append(m13._amod(a, a.f))
            M64.append(m13._amod(b, b.f))
            TH.append(th.copy())
            KX.append((2 * math.pi / n) * X.copy())
            dx, dy = (jx_raw(a.f) - jx_raw(b.f)) / eps, (jy_raw(a.f) - jy_raw(b.f)) / eps
            VX.append(float(np.mean(dx ** 2)))
            VY.append(float(np.mean(dy ** 2)))
    t = np.array(marks, float)
    TH, KX = np.array(TH), np.array(KX)
    r64 = sl._rates(t, np.array(A64), lam)
    res = {**j, "key": key(j), "steps": steps, "chi": lam / eps,
           "beta": sl._f(sl._rates(t, np.array(A), lam) / r64 - 1), "r64": sl._f(r64),
           "beta_mod": sl._f(sl._rates(t, np.array(M), lam) / sl._rates(t, np.array(M64), lam) - 1),
           "marks": marks, "var_th": sl._f(TH.var(1)), "mean_th": sl._f(TH.mean(1)),
           "var_kx": sl._f(KX.var(1)), "mean_kx": sl._f(KX.mean(1)),
           "rms_th_minus_kx": sl._f(np.sqrt(np.mean((TH - KX) ** 2, 1))),
           "k0_var_x": sl._f(VX), "k0_var_y": sl._f(VY),
           "th_sub": [sl._f(r, 5) for r in TH[::SUB].tolist() + [TH[-1].tolist()]],
           "kx_sub": [sl._f(r, 5) for r in KX[::SUB].tolist() + [KX[-1].tolist()]],
           "nonfinite": int(np.sum(~np.isfinite(a.f)))}
    if iv == "remove":
        res["removed_per_step"] = removed / steps
    res["seconds"] = time.time() - t0
    return res


# --- designs --------------------------------------------------------------------------------------------------------

def key(j):
    return sl.jkey({k: v for k, v in j.items() if k not in ("d_lamts", "d_y")})


def m5_specs():
    return [{k: v for k, v in s.items() if k != "m5"} for s in m13.m5_specs()]


def point(prec, n, om, U, coll="std", rates="bgk", **kw):
    """A new point (set V14): nu from the target omega, 64 replicas."""
    eps = EPS[prec]
    nu = cx.nu_of(om)
    return {"set": "V14", "prec": prec, "n": n, "nu": nu, "U": U, "r": round(U / eps, 4), "reps": 64,
            "rounding": "sr", "variant": "horner", "chi0": round(nu * (2 * math.pi / n) ** 2 / eps, 5),
            "coll": coll, "rates": rates, **kw}


def cand_points():
    """Candidate grid for Test 3 (one variable at a time around BF16 U 0.08 omega 1.95 N 38, and FP16 U 0.08)."""
    out = []
    for U in (0.02, 0.04, 0.16):
        out.append(("U", point("bf16", 38, 1.95, U)))
        out.append(("U", point("bf16", 54, 1.9, U)))
    for n in (28, 32, 48, 56, 80):
        out.append(("N", point("bf16", n, 1.95, 0.08)))
    for om in (1.8, 1.85, 1.9, 1.97):
        out.append(("om", point("bf16", 38, om, 0.08)))
    for om, ns in ((1.95, (64, 96, 128)), (1.98, (48, 64, 96))):
        for n in ns:
            out.append(("fp16", point("fp16", n, om, 0.08)))
    res = []
    for line, p in out:
        for coll in ("std", "proj"):
            res.append(dict(p, coll=coll, line=line))
    return res


def worst():
    """The intervention cells: BF16 r 20.48, chi0 0.01 and 0.03, omega 1.9, 1.95, 1.98 (M5 spec dicts)."""
    return [s for s in m5_specs() if s["prec"] == "bf16" and s["r"] == 20.48 and s["chi0"] in (0.01, 0.03)
            and 1 / (3 * s["nu"] + 0.5) > 1.85]


def design_T1():
    return m5_specs()


def design_T3():
    sel = json.load(open(os.path.join(RES, "v13d_T3_points.json"), encoding="utf-8"))
    return [dict(p, line=p["line"]) for p in sel]


def design_T4a():
    return [dict(s, iv="remove") for s in worst() if s["rates"] == "bgk" and s["coll"] in ("std", "proj")]


def design_T4b():
    return [dict(s, iv="impose") for s in worst() if s["rates"] == "bgk" and s["coll"] in ("std", "proj")]


def design_T4c():
    return [dict(s, variant="linear") for s in worst() if s["rates"] == "bgk" and s["coll"] in ("std", "proj")]


def design_T4d():
    return [dict(s, cst=1) for s in worst() if s["rates"] == "bgk" and s["coll"] == "proj"]


def design_T5():
    out = []
    for s in m5_specs():
        if s["prec"] == "bf16" and s["r"] == 20.48 and s["chi0"] == 0.03 and abs(s["nu"] - 0.004286) < 1e-4 \
                and s["rates"] == "bgk" and s["coll"] in ("std", "proj"):
            out += [dict(s, rounding="rz"), dict(s, rounding="rne")]
    return out


DESIGNS = {"T1": design_T1, "T3": design_T3, "T4a": design_T4a, "T4b": design_T4b, "T4c": design_T4c, "T4d": design_T4d,
           "T5": design_T5}


def specs(names):
    out = []
    for nme in names.split(","):
        out += DESIGNS[nme]()
    return out


def cost(j):
    lam = j["nu"] * (2 * math.pi / j["n"]) ** 2
    f = 0.35 if j.get("iv") == "impose" else COLL_COST[j["coll"]]
    return math.ceil(1 / lam) * j["n"] * j["reps"] * NS_NODE * f


# --- drivers ----------------------------------------------------------------------------------------------------

def _pjob(a):
    j, groups = a
    return predict_one(j, groups)


def predict(names, njobs, groups=tuple(GROUPS), out="v13d_pred.jsonl"):
    path = os.path.join(RES, out)
    done = cx.load(path)
    js = {key(j): j for j in (specs(names) if isinstance(names, str) else names)}
    todo = [j for k, j in js.items() if k not in done]
    print(f"{len(js)} points, {len(todo)} to predict", flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(_pjob, (j, groups)) for j in todo]):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            s = r["spec"]
            print(json.dumps({k: s.get(k) for k in ("prec", "n", "U", "coll", "rates", "variant")}
                             | {"om": round(2 - zcol(s, "fp64", "exact", 1).sigma, 4),
                                "theta_T": round(r["theta_rms_T"], 4), "mc_sin": r["mc"]["sin"],
                                "s": round(r["seconds"], 1)}), flush=True)


def attach_d(j, preds):
    """Impose: the sampled d_y of the SR collision of the same point (iv removed)."""
    base = {k: v for k, v in j.items() if k != "iv"}
    p = preds[key(base)]
    return dict(j, d_lamts=[r["lamt"] for r in p["d"]], d_y=[r["all"][1] for r in p["d"]])


def run(names, raw, njobs):
    path = os.path.join(raw, "v13d_runs.jsonl")
    js = specs(names)
    if any(j.get("iv") == "impose" for j in js):
        preds = cx.load(os.path.join(RES, "v13d_pred.jsonl"))
        js = [attach_d(j, preds) if j.get("iv") == "impose" else j for j in js]
    done = cx.load(path)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} runs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h (estimate)",
          flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            print(json.dumps({k: r.get(k) for k in ("prec", "r", "n", "coll", "rates", "iv", "variant", "rounding")}
                             | {"thT": round(math.sqrt(r["var_th"][-1]), 4) if r["var_th"][-1] is not None else None,
                                "lost": sum(x is None for x in r["beta"]), "s": round(r["seconds"], 1)}), flush=True)


def smoke():
    """M5 reproduction at the cheapest cell point (bf16 r 20.48 chi 0.1 N 13) for the four collisions, and the
    agreement of theta with k X there."""
    m5 = cx.load(os.path.join(RES, "v13_m5.jsonl.gz"))
    for s in m5_specs():
        if s["prec"] == "bf16" and s["r"] == 20.48 and s["n"] == 13:
            r = work(s)
            ref = m5[m13.m5_key(dict(s, m5=1))]
            same = r["beta"] == ref["beta"] and r["beta_mod"] == ref["beta_mod"]
            print(s["coll"], s["rates"], "reproduces M5:", same, "theta_rms_T", math.sqrt(r["var_th"][-1]),
                  "rms(theta - kX)_T", r["rms_th_minus_kx"][-1], "s", round(r["seconds"], 1), flush=True)
            assert same
    p = predict_one(dict(s, coll="proj", rates="bgk"), tuple(GROUPS))
    print(json.dumps({"theta_rms_T": p["theta_rms_T"], "mc": p["mc"], "d0": p["d"][0]}), flush=True)


def compact(raw):
    rows = cx.load(os.path.join(raw, "v13d_runs.jsonl"))
    with gzip.open(os.path.join(RES, "v13d_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for k in sorted(rows):
            fh.write(json.dumps(rows[k], separators=(",", ":")) + "\n")
    print(len(rows), "rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("smoke", "cand", "decomp", "predict", "run", "estimate", "compact", "analyse"))
    ap.add_argument("--design", default="T1")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(vc.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke()
    elif a.cmd == "cand":
        predict(cand_points(), a.jobs, out="v13d_cand.jsonl")
    elif a.cmd == "decomp":
        predict([s for s in m5_specs() if s["prec"] == "bf16"], a.jobs, tuple(GROUPS), out="v13d_decomp.jsonl")
    elif a.cmd == "predict":
        predict(a.design, a.jobs)
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        run(a.design, a.raw, a.jobs)
    elif a.cmd == "estimate":
        js = specs(a.design)
        print(len(js), "runs", f"{sum(cost(j) for j in js) / 3600:.2f} core-h")
    elif a.cmd == "compact":
        compact(a.raw)
    elif a.cmd == "analyse":
        import v13_drift_analysis as an
        an.analyse()


if __name__ == "__main__":
    main()
