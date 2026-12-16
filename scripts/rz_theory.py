"""Where the RZ over-decay comes from: per-operation accounting of the decay of the shear mode.

    uv run python scripts/rz_theory.py [--jobs 10] [--out results]

Writes ``<out>/rz_theory.{json,md}``.

The decaying shear wave (one column, shifted storage, sigma form, int36) is
stepped with every operation rounded toward zero, in a numpy copy of the
kernel's operation chain (checked bit for bit against :class:`D2Q9`).  Each
step records the rounding error ``e_k = RZ(y_k) - y_k`` of every operation
site k (y_k: the exact result of the rounded operands).  Re-running the step
in fp64 with only ``e_k`` injected gives its effect ``Delta_k`` on the next
state; projecting on the left eigenvector of the linear fp64 step map for the
shear mode gives its share of the extra decay per step,

    c_k = -Re(Delta a_k / a) / eps_u,     sum_k c_k = c  (first order).

Each c_k is then split into ``kappa_k s_k``: ``kappa_k = -<e_k y_k> /
(eps_u <y_k^2>)``, the mean relative shrink of that operation's result
(0.72 for a Benford-distributed mantissa, 0.69 for a uniform one), and
``s_k``, the decay of the mode per unit relative shrink of y_k (fp64
injection of ``-eta y_k``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import CX, CY, D2Q9, W_INT36, Config, coefficient_values  # noqa: E402
from lbmlp.flows import Case  # noqa: E402
from lbmlp.precision import FORMATS  # noqa: E402
from lbmlp.predict import nu_of_omega  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

EPS = {"fp16": 2.0 ** -11, "bf16": 2.0 ** -8}
OMEGAS = (1.5, 1.8, 1.9, 1.95, 1.99)
N = 32
REPS = 4
MAX_STEPS = 400
SENS_EVERY = 25
ETA = 1e-7


class Chain:
    """The shifted, sigma-form, int36 step of D2Q9 as a sequence of named operations.

    ``mode="rz"``: round every op toward zero (via Arith) and record errors.
    ``mode="fp64"``: exact fp64 ops, with an optional perturbation ``(name, fn)``
    added to the result of the op ``name`` (``fn(y)`` returns the increment)."""

    def __init__(self, s: D2Q9):
        self.s = s
        self.ar = s.ar

    def op(self, name, ufunc, a, b):
        if self.mode == "rz":
            fa, fb = (np.asarray(x, dtype=np.float64) for x in (a, b))
            y = ufunc(fa, fb)
            r = {np.add: self.ar.add, np.subtract: self.ar.sub, np.multiply: self.ar.mul,
                 np.divide: self.ar.div}[ufunc](a, b)
            self.rec[name] = (np.asarray(r, dtype=np.float64) - y, y)
            return r
        y = ufunc(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
        if self.pert is not None and self.pert[0] == name:
            y = y + self.pert[1](y)
        return y

    def step(self, f, mode, pert=None):
        self.mode, self.pert, self.rec = mode, pert, {}
        s = self.s
        c = (lambda x: x) if mode == "rz" else (lambda x: np.float64(x))
        add = lambda n, a, b: self.op(n, np.add, a, b)  # noqa: E731
        sub = lambda n, a, b: self.op(n, np.subtract, a, b)  # noqa: E731
        mul = lambda n, a, b: self.op(n, np.multiply, a, b)  # noqa: E731
        div = lambda n, a, b: self.op(n, np.divide, a, b)  # noqa: E731
        m = f[0]
        for i in range(1, 9):
            m = add(f"m{i}", m, f[i])
        js = []
        for name, cc in (("jx", CX), ("jy", CY)):
            acc = None
            for i in range(1, 9):
                if cc[i] == 0:
                    continue
                if acc is None:
                    acc = f[i]
                else:
                    acc = (add if cc[i] > 0 else sub)(f"{name}{i}", acc, f[i])
            js.append(acc)
        jx, jy = js
        R = add("R", c(s.R_ref), m)
        drho = div("drho", m, c(s.D))
        rho = div("rho", R, c(s.D))
        ux = div("ux", jx, R)
        uy = div("uy", jy, R)
        usq = add("usq", mul("uxux", ux, ux), mul("uyuy", uy, uy))
        b = mul("b", c(s.c15), usq)
        feq = []
        for i in range(9):
            if CX[i] == 0:
                cu = mul(f"cuy{i}", c(s.cy[i]), uy)
            elif CY[i] == 0:
                cu = mul(f"cux{i}", c(s.cx[i]), ux)
            else:
                cu = add(f"cu{i}", mul(f"cux{i}", c(s.cx[i]), ux), mul(f"cuy{i}", c(s.cy[i]), uy))
            a = add(f"a{i}", mul(f"45cu{i}", c(s.c45), cu), c(s.c3))
            a = mul(f"acu{i}", a, cu)
            P = sub(f"P{i}", a, b)
            feq.append(mul(f"K{i}", c(s.K[i]), add(f"eq{i}", drho, mul(f"rhoP{i}", rho, P))))
        post = []
        for i in range(9):
            neq = sub(f"neq{i}", f[i], feq[i])
            post.append(add(f"post{i}", feq[i], sub(f"bq{i}", mul(f"sneq{i}", c(s.sigma), neq), neq)))
        out = np.stack(post)
        for i in range(9):
            out[i] = np.roll(out[i], (int(CX[i]), int(CY[i])), axis=(-2, -1))
        return out


def left_mode(omega, k):
    """(left eigenvector l, right r) of the 9x9 Fourier symbol of the linear step for the shear mode."""
    K = np.array(W_INT36, dtype=float)
    E = np.array([[K[i] * (1 + 3 * (CX[i] * CX[j] + CY[i] * CY[j])) / 36 for j in range(9)] for i in range(9)])
    S = np.diag(np.exp(-1j * k * CY))
    M = S @ (omega * E + (1 - omega) * np.eye(9))
    mu, Rv = np.linalg.eig(M)
    shear = np.abs(CX @ Rv) > 0.1 * np.linalg.norm(Rv, axis=0)  # carries j_x
    target = 1 - nu_of_omega(omega) * k * k
    idx = int(np.argmin(np.where(shear, np.abs(mu - target), np.inf)))
    mu_l, L = np.linalg.eig(M.conj().T)
    jl = int(np.argmin(np.abs(mu_l.conj() - mu[idx])))
    return L[:, jl], Rv[:, idx], mu[idx]


def amp(f, l, k):
    """Complex mode amplitude per replica: l^H g_hat(k), g_hat = sum_y G(y) e^{-iky}."""
    y = np.arange(f.shape[-1])
    gh = (np.asarray(f, dtype=np.float64)[..., 0, :] * np.exp(-1j * k * y)).sum(axis=-1)  # (9, R)
    return l.conj() @ gh


def work(cfg):
    prec, omega = cfg["prec"], cfg["omega"]
    eps = EPS[prec]
    nu = nu_of_omega(omega)
    seed = zlib.crc32(f"{prec}|{omega}".encode())
    conf = Config(prec, True, "sigma", "int36", 0, "rz", seed=seed)
    rho, ux, uy, _ = Case("shear", N, 0.01, nx=1).fields(1)
    exact = D2Q9(Config("fp64", True, "sigma", "int36"), nu, rho, ux, uy).f
    pop = np.broadcast_to(exact.astype(np.float64), (9, REPS) + exact.shape[2:])
    s = D2Q9(conf, nu, *(np.broadcast_to(v, (REPS,) + v.shape[1:]) for v in (rho, ux, uy)))
    s.f = dither(pop, prec, seed).astype(s.ar.dtype)
    ref = D2Q9(conf, nu, *(np.broadcast_to(v, (REPS,) + v.shape[1:]) for v in (rho, ux, uy)))
    ref.f = s.f.copy()
    om_eff = float(coefficient_values(conf, nu)["omega_eff"])
    k = 2 * math.pi / N
    l, _, mu = left_mode(om_eff, k)
    ch = Chain(s)
    f = s.f
    a0 = amp(f, l, k)
    contrib, kap_num, kap_den, sens, total, steps = {}, {}, {}, {}, [], 0
    n_exact, n_all = {}, {}
    bit_ok = True
    for t in range(MAX_STEPS):
        new = ch.step(f, "rz")
        rec = ch.rec
        if t < 3:  # the copy of the chain must be the kernel's chain
            ref.step(1)
            bit_ok &= bool(np.array_equal(np.asarray(new, dtype=np.float64), ref.f.astype(np.float64)))
        f64 = np.asarray(f, dtype=np.float64)
        base = ch.step(f64, "fp64")
        a1 = amp(base, l, k)
        total.append(-np.real((amp(new, l, k) - a1) / a1) / eps)
        for name, (e, y) in rec.items():
            if not np.any(e):
                d = 0.0
            else:
                pert = ch.step(f64, "fp64", (name, lambda yy, e=e: e))
                d = -np.real((amp(pert, l, k) - a1) / a1) / eps
            contrib[name] = contrib.get(name, 0.0) + np.mean(d)
            kap_num[name] = kap_num.get(name, 0.0) - float(np.sum(e * y))
            kap_den[name] = kap_den.get(name, 0.0) + float(np.sum(y * y))
            n_exact[name] = n_exact.get(name, 0) + int(np.sum(e == 0))
            n_all[name] = n_all.get(name, 0) + int(e.size)
            if t % SENS_EVERY == 0:
                pert = ch.step(f64, "fp64", (name, lambda yy: -ETA * yy))
                sv = float(np.mean(-np.real((amp(pert, l, k) - a1) / a1) / ETA))
                sens.setdefault(name, []).append(sv)
        f = new
        steps += 1
        if np.all(np.abs(amp(f, l, k)) < math.exp(-1) * np.abs(a0)):
            break
    ops = {}
    for name in contrib:
        kap = kap_num[name] / eps / kap_den[name] if kap_den[name] > 0 else 0.0
        ops[name] = {"c": contrib[name] / steps, "kappa": kap, "s": float(np.mean(sens.get(name, [0.0]))),
                     "exact": n_exact[name] / n_all[name], "count": n_all[name]}
    return {"prec": prec, "omega": omega, "omega_eff": om_eff, "nu": nu, "N": N, "reps": REPS, "steps": steps,
            "mu": [mu.real, mu.imag], "bit_identical": bit_ok, "c_total": float(np.mean(total)),
            "c_total_se": float(np.std(np.mean(np.array(total), axis=1), ddof=1) / math.sqrt(steps)) if steps > 1
            else None, "c_sum": float(sum(o["c"] for o in ops.values())), "ops": ops}


GROUPS = [("moment sums m", r"^m\d$"), ("j_x sums", r"^jx\d$"), ("j_y sums", r"^jy\d$"), ("R = 36 + m", r"^R$"),
          ("drho = m / 36", r"^drho$"), ("rho = R / 36", r"^rho$"), ("u_x = j_x / R", r"^ux$"),
          ("u_y = j_y / R", r"^uy$"), ("u^2, 1.5 u^2", r"^(usq|uxux|uyuy|b)$"), ("c.u (diagonal add)", r"^cu\d$"),
          ("c.u (x +-1 products)", r"^cu[xy]\d$"), ("4.5 c.u", r"^45cu\d$"), ("a = 4.5 c.u + 3", r"^a\d$"),
          ("a c.u", r"^acu\d$"), ("P = a c.u - 1.5 u^2", r"^P\d$"), ("rho P", r"^rhoP\d$"),
          ("drho + rho P", r"^eq\d$"), ("K (...)", r"^K\d$"), ("neq = G - G_eq", r"^neq\d$"),
          ("sigma neq", r"^sneq\d$"), ("sigma neq - neq", r"^bq\d$"), ("post = G_eq + (...)", r"^post\d$")]


def grouped(ops):
    import re
    out = []
    for label, pat in GROUPS:
        names = [n for n in ops if re.match(pat, n)]
        c = sum(ops[n]["c"] for n in names)
        ks = sum(ops[n]["kappa"] * ops[n]["s"] for n in names)
        s = sum(ops[n]["s"] for n in names)
        cnt = sum(ops[n]["count"] for n in names)
        ex = sum(ops[n]["exact"] * ops[n]["count"] for n in names) / cnt if cnt else None
        out.append({"group": label, "sites": len(names), "c": c, "sum_s": s, "sum_kappa_s": ks,
                    "kappa_eff": ks / s if abs(s) > 1e-9 else None, "exact": ex})
    return out


def report(rows):
    L = ["# Per-operation accounting of the RZ over-decay (scripts/rz_theory.py)\n",
         f"Shear wave N = {N}, U = 0.01, {REPS} iid replicas, shifted sigma int36, every op RZ; accounted over the "
         "first e-fold.  c = extra decay per step in units of eps_u, projected on the left eigenvector of the "
         "linear fp64 step for the shear mode.  c_total: measured (RZ step minus fp64 step from the same state); "
         "c_sum: sum of the single-op injections (first order).  Per group: c = sum of c_k; sum s = summed "
         "sensitivity to a relative shrink of the op's result; kappa_eff = sum kappa_k s_k / sum s_k; exact = fraction of "
         "results that needed no rounding.\n",
         "| prec | omega | steps | bit-identical | c_total | s.e. | c_sum |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['prec']} | {r['omega']} | {r['steps']} | {r['bit_identical']} | {r['c_total']:.2f} | "
                 f"{r['c_total_se']:.2f} | {r['c_sum']:.2f} |")
    for r in rows:
        L += [f"\n## {r['prec']}, omega = {r['omega']}\n", "| op group | sites | c | sum s | sum kappa s | kappa_eff | exact |",
              "|---|---|---|---|---|---|---|"]
        for g in r["groups"]:
            if g["sites"] == 0:
                continue
            ke = "-" if g["kappa_eff"] is None else f"{g['kappa_eff']:.2f}"
            L.append(f"| {g['group']} | {g['sites']} | {g['c']:+.2f} | {g['sum_s']:+.2f} | {g['sum_kappa_s']:+.2f} "
                     f"| {ke} | {g['exact']:.2f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    cfgs = [{"prec": p, "omega": om} for p in ("fp16", "bf16") for om in OMEGAS]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(work, cfgs))
    for r in rows:
        r["groups"] = grouped(r["ops"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "rz_theory.json"), "w") as fo:
        json.dump(rows, fo, indent=1)
    with open(os.path.join(args.out, "rz_theory.md"), "w") as fo:
        fo.write(report(rows))
    print(report(rows))


if __name__ == "__main__":
    main()
