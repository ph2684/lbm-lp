"""v14 diagnosis (post hoc, not registered): what grows, with field snapshots.

    uv run python scripts/v14_diag.py A     # fp64 alone on N x N: Fourier content and moments of the growing part
    uv run python scripts/v14_diag.py B     # 16-bit on 1 x N_y: which moments carry the growing difference
    -> results/v14_diagA.json, v14_diagB.json (tables: v14_diag_tables)

Flow: decaying shear wave (unforced Kolmogorov-type flow) u_x = U sin(k y), k = 2 pi / N_y, D2Q9, shifted storage.
Moments: the Lallemand-Luo basis of ``v11_controls.MLL`` (rho, e, eps, j_x, q_x, j_y, q_y, p_xx, p_xy); the
non-equilibrium part of a non-conserved moment is m_k - m_k^eq(rho, u) with m^eq as in the increment-form MRT kernel.
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import v11_controls as vc  # noqa: E402
import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402

RES = os.path.join(HERE, "..", "results")
MN = ("rho", "e", "eps", "j_x", "q_x", "j_y", "q_y", "p_xx", "p_xy")
NONCONS = (1, 2, 4, 6, 7, 8)


def neq_moments(G):
    """(9, R, NX, NY): conserved moments as they are, non-conserved ones minus their equilibrium (G units)."""
    mom = np.einsum("ki,irxy->krxy", vc.MLL, G)
    m, jx, jy = mom[0], mom[3], mom[5]
    R = 36.0 + m
    ux, uy = jx / R, jy / R
    t3 = 3.0 * R * (ux * ux + uy * uy)
    eq = {1: t3 - 2 * m, 2: m - t3, 4: -jx, 6: -jy, 7: R * (ux * ux - uy * uy), 8: R * ux * uy}
    out = mom.copy()
    for kk, v in eq.items():
        out[kk] = mom[kk] - v
    return out


def spectrum(u, v):
    """Energy of the x-dependent part per (k_x, k_y) index (units 2 pi / N_x, 2 pi / N_y), replica 0."""
    du = u[0] - u[0].mean(0, keepdims=True)
    dv = v[0] - v[0].mean(0, keepdims=True)
    E = (np.abs(np.fft.fft2(du)) ** 2 + np.abs(np.fft.fft2(dv)) ** 2) / du.size**2
    return E


def diag_A(case):
    N, U, d, coll, rates = case
    j = c13.P("DIAG", "shear", "bf16", N, N, h.om_of(d), U, 1, coll, rates, "fp64", ne=0.0, nta=20, salt="hw14stab")
    a = h.HWLat(j, rounding="fp64", reps=1, init="dither")
    Ta = N / U
    Esig = U * U / 2
    rows, snaps = [], []
    targets = [1e-4, 1e-3, 1e-2, 1e-1]
    t_cross = {}
    while a.t < 20 * Ta:
        a.step(max(1, int(Ta / 50)))
        _, _, _, u, v = h.fields(a.f)
        if not np.isfinite(u).all():
            break
        e2 = float((((u - u.mean(1, keepdims=True)) ** 2 + (v - v.mean(1, keepdims=True)) ** 2).mean()) / Esig)
        rows.append((a.t, e2))
        for th in targets:
            if th not in t_cross and e2 >= th:
                t_cross[th] = a.t
                E = spectrum(u, v)
                idx = np.dstack(np.unravel_index(np.argsort(E.ravel())[::-1][:6], E.shape))[0]
                tot = E.sum()
                kx = np.fft.fftfreq(N, 1.0 / N)
                top = [{"kx": int(kx[i]), "ky": int(kx[jj]), "frac": float(E[i, jj] / tot)} for i, jj in idx]
                # spectral centroid of |k| (units of 2 pi / N) and the fraction at |k_x| >= N / 4
                KX, KY = np.meshgrid(kx, kx, indexing="ij")
                kabs = np.sqrt(KX**2 + KY**2)
                nm = neq_moments(a.f - a.f.mean(2, keepdims=True))  # x-dependent part of every moment
                men = {MN[kk]: float((nm[kk] ** 2).mean() / vc.NLL[kk]) for kk in range(9)}
                snaps.append({"t": a.t, "t_Ta": a.t / Ta, "E2D_over_Esig": e2, "top": top,
                              "kabs_mean": float((E * kabs).sum() / tot),
                              "frac_kx_ge_quarter": float(E[np.abs(KX) >= N / 4].sum() / tot),
                              "moment_energy": men})
        if e2 > 1:
            break
    g = None
    if 1e-4 in t_cross and 1e-2 in t_cross:
        g = math.log(100) / (t_cross[1e-2] - t_cross[1e-4])
    return {"Nx": N, "Ny": N, "flow": "decaying shear wave u_x = U sin(k y)", "k": 2 * math.pi / N, "k_units": 1,
            "U": U, "two_minus_omega": d, "collision": f"{coll}/{rates}", "format": "fp64 (BF16-dither seed)",
            "growth_per_step": g, "growth_per_Ta": None if g is None else g * Ta, "growth_over_Uk": None if g is None
            else g / (U * 2 * math.pi / N), "snaps": snaps, "series": rows[::5]}


def diag_B(case):
    prec, rnd, d, coll, rates = case
    N, U = 24, 0.08
    j = c13.P("DIAG", "shear", prec, 1, N, h.om_of(d), U, 8, coll, rates, rnd, ne=0.0, nta=40, salt="hw14col")
    a = h.HWLat(j)
    b = a.companion()
    Ta = N / U
    eps = h.EPS[prec]
    out = []
    times = sorted({1, 2, 5, 10, 30, 100} | {int(x) for x in np.arange(0.5, 40.01, 0.5) * Ta})
    for t in times:
        a.step(t - a.t)
        b.step(t - b.t)
        D = neq_moments(a.f) - neq_moments(b.f)
        if not np.isfinite(D).all():
            fin = np.isfinite(D).all((0, 2, 3))
            if not fin.any():
                out.append({"t": t, "t_Ta": t / Ta, "finite": 0})
                break
            D = D[:, fin]
        var = {MN[kk]: float((D[kk] ** 2).mean() / eps**2) for kk in range(9)}  # per node, eps^2, G units
        # Fourier content in k_y of the largest non-conserved moment
        kk = max(NONCONS, key=lambda q: var[MN[q]])
        sp = (np.abs(np.fft.fft(D[kk][:, 0, :], axis=-1)) ** 2).mean(0)
        out.append({"t": t, "t_Ta": t / Ta, "finite": int(np.isfinite(a.f).all((0, 2, 3)).sum()), "var": var,
                    "top_moment": MN[kk], "top_moment_ky": int(np.argmax(sp[: N // 2 + 1]))})
    return {"Nx": 1, "Ny": N, "flow": "decaying shear wave u_x = U sin(k y)", "k": 2 * math.pi / N, "k_units": 1,
            "U": U, "two_minus_omega": d, "format": prec, "rounding": rnd, "collision": f"{coll}/{rates}",
            "rows": out}


def ghost_pred(q, d, t):
    """Variance after t steps of a moment kicked with variance q per step and multiplied by (1 - omega) = -(1 - d)
    per step: q (1 - (1 - d)^(2t)) / (1 - (1 - d)^2); q t when d = 0."""
    if d == 0:
        return q * t
    a = (1 - d) ** 2
    return q * (1 - a**t) / (1 - a)


def tables():
    A = json.load(open(os.path.join(RES, "v14_diagA.json"), encoding="utf-8"))
    L = ["# v14 diagnosis tables (post hoc; `scripts/v14_diag.py tables`)", "",
         "Flow: decaying shear wave (unforced Kolmogorov-type flow) u_x = U sin(k y), k = 2 pi / N_y (the fundamental), "
         "D2Q9, shifted storage. Wavenumbers of perturbations in units of 2 pi / N_x and 2 pi / N_y.", "",
         "## A. fp64 alone on N_x × N_y = N × N (seeded by the BF16 dither): the growing part", "",
         "| N_x | N_y | k | U | 2 − omega | collision | growth per step | per T_a = N/U | / (U k) | dominant (k_x, k_y) "
         "and energy fraction (at E2D/Esig = 1e-2) | moments carrying the 2D part |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in A:
        s = next((x for x in c["snaps"] if x["E2D_over_Esig"] >= 1e-2), c["snaps"][-1])
        top = ", ".join(f"({t['kx']}, {t['ky']}) {t['frac']:.2f}" for t in s["top"][:4])
        me = s["moment_energy"]
        tot = sum(me.values())
        mom = ", ".join(f"{k} {v / tot:.2f}" for k, v in sorted(me.items(), key=lambda kv: -kv[1]) if v / tot >= 0.05)
        L.append(f"| {c['Nx']} | {c['Ny']} | 2π/{c['Ny']} = {c['k']:.4f} | {c['U']} | {c['two_minus_omega']:.0e} | "
                 f"{c['collision']} | {c['growth_per_step']:.4f} | {c['growth_per_Ta']:.2f} | {c['growth_over_Uk']:.2f} | "
                 f"{top} | {mom} |")
    import gzip
    st = [json.loads(x) for x in gzip.open(os.path.join(RES, "v14hw_stab.jsonl.gz"), "rt", encoding="utf-8")]
    L += ["", "## A'. Stability boundary of the fp64 scheme (records of `v14hw_stab.jsonl.gz`, dithered seeds, 100 T_a "
          "at U ≥ 0.04, 30 T_a below): U k / (2 − omega) against blown up (cases of both seeds)", "",
          "| collision | 2 − omega | U k / (2 − omega): stable | U k / (2 − omega): unstable |", "|---|---|---|---|"]
    for rates in ("bgk", "l4"):
        for d in (2e-2, 2e-3, 2e-4):
            sel = [r for r in st if r["rates"] == rates and r["delta"] == d and r["seed"] == "dither"]
            s_ok = sorted({round(r["U"] * 2 * math.pi / r["ny"] / d, 2) for r in sel if r["stopped"] is None})
            s_bad = sorted({round(r["U"] * 2 * math.pi / r["ny"] / d, 2) for r in sel if r["stopped"] is not None})
            L.append(f"| {rates} | {d:.0e} | {', '.join(map(str, s_ok)) or '-'} | {', '.join(map(str, s_bad)) or '-'} |")
    p = os.path.join(RES, "v14_diagB.json")
    if os.path.exists(p):
        B = json.load(open(p, encoding="utf-8"))
        L += ["", "## B. 16-bit on N_x × N_y = 1 × 24 (U = 0.08, k = 2π/24): variance per node of the difference "
              "16-bit minus fp64 by moment (eps_u^2, G units; non-conserved moments as non-equilibrium parts)", "",
              "Prediction for a non-conserved moment: q (1 − (1 − d)^(2t)) / (1 − (1 − d)^2), q its variance after one "
              "step, d = 2 − omega (d = 0, i.e. q t, for RtN where sigma n is lost, Rep-a).", "",
              "| format | rounding | collision | 2 − omega | t (T_a) | replicas finite | j_x | j_y | rho | e | eps | "
              "q_x | q_y | p_xx | p_xy | largest non-conserved / prediction | its k_y |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in B:
            rows = [r for r in c["rows"] if r.get("finite", 1)]
            if not rows:
                continue
            q = rows[0]["var"]
            lost = c["rounding"] == "rne" and (c["two_minus_omega"] <= 2e-4 or
                                                (c["format"] == "bf16" and c["two_minus_omega"] <= 2e-3))
            d = 0.0 if lost else c["two_minus_omega"]
            for r in rows:
                ta = r["t_Ta"]
                if not (r["t"] in (1, 10) or any(abs(ta - x) < 1e-9 for x in (1, 2, 4, 8, 12, 16, 20, 30, 40))):
                    continue
                v = r["var"]
                tm = r["top_moment"]
                pr = ghost_pred(q[tm], d, r["t"])
                L.append(f"| {c['format']} | {c['rounding']} | {c['collision']} | {c['two_minus_omega']:.0e} | "
                         f"{ta:.2f} | {r['finite']} | " + " | ".join(f"{v[m]:.3g}" for m in
                                                                    ("j_x", "j_y", "rho", "e", "eps", "q_x", "q_y",
                                                                     "p_xx", "p_xy")) +
                         f" | {tm} {v[tm] / pr:.3g} | {r['top_moment_ky']} |")
            last = c["rows"][-1]
            if last.get("finite", 1) == 0:
                L.append(f"| {c['format']} | {c['rounding']} | {c['collision']} | {c['two_minus_omega']:.0e} | "
                         f"{last['t_Ta']:.2f} | 0 (all non-finite) |" + " |" * 11)
    if os.path.exists(p):
        L += ["", "## B'. Growth of the variance of the non-equilibrium eps moment (16-bit minus fp64) on 1 × 24: "
              "d ln Var / d ln t (1 = linear accumulation of independent kicks) and d ln Var / dt per step, over windows "
              "in T_a (empty: a replica non-finite or the window not reached); level at 4 T_a over the white-noise "
              "prediction", "",
              "| format | rounding | collision | 2 − omega | slope 1–2 | 2–4 | 4–8 | 8–12 | 12–20 | 20–40 | rate per step 4–8 "
              "| 8–12 | rate / eps_u | eps / prediction at 4 T_a |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in B:
            byta = {round(r["t_Ta"], 6): r for r in c["rows"] if r.get("finite", 0) == c["rows"][0].get("finite")}
            eps_u = h.EPS[c["format"]]
            q = c["rows"][0]["var"]["eps"]
            lost = c["rounding"] == "rne" and (c["two_minus_omega"] <= 2e-4 or
                                                (c["format"] == "bf16" and c["two_minus_omega"] <= 2e-3))
            d = 0.0 if lost else c["two_minus_omega"]

            def sl(a, b, per_step=False):
                if a not in byta or b not in byta:
                    return ""
                va, vb = byta[a]["var"]["eps"], byta[b]["var"]["eps"]
                if per_step:
                    return f"{math.log(vb / va) / ((b - a) * c['Ny'] / c['U']):.2g}"
                return f"{math.log(vb / va) / math.log(b / a):.2f}"
            r48 = sl(4.0, 8.0, True)
            r812 = sl(8.0, 12.0, True)
            rr = f"{float(r812 or r48) / eps_u:.2g}" if (r812 or r48) else ""
            lev = ""
            if 4.0 in byta:
                lev = f"{byta[4.0]['var']['eps'] / ghost_pred(q, d, byta[4.0]['t']):.3g}"
            L.append(f"| {c['format']} | {c['rounding']} | {c['collision']} | {c['two_minus_omega']:.0e} | "
                     f"{sl(1.0, 2.0)} | {sl(2.0, 4.0)} | {sl(4.0, 8.0)} | {sl(8.0, 12.0)} | {sl(12.0, 20.0)} | "
                     f"{sl(20.0, 40.0)} | {r48} | {r812} | {rr} | {lev} |")
    open(os.path.join(RES, "v14_diag_tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    what = sys.argv[1]
    if what == "tables":
        tables()
        return
    if what == "A":
        cases = [(24, 0.08, 2e-4, "std", "bgk"), (48, 0.08, 2e-4, "std", "bgk"), (24, 0.02, 2e-4, "std", "bgk"),
                 (24, 0.08, 2e-6, "std", "bgk"), (24, 0.08, 2e-3, "std", "bgk"), (24, 0.08, 2e-4, "std", "l4")]
        fn, name = diag_A, "v14_diagA.json"
    else:
        cases = [(p, r, d, "std", "bgk") for p, r in (("bf16", "sr"), ("bf16", "rne"), ("fp16", "sr"))
                 for d in (2e-3, 2e-4, 2e-6)] + [("bf16", "sr", 2e-4, "irb", "bgk"), ("bf16", "sr", 2e-4, "std", "l4")]
        fn, name = diag_B, "v14_diagB.json"
    h._warm()  # compile once in the parent: parallel compiles in forked workers run out of memory
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(fn, cases))
    json.dump(res, open(os.path.join(RES, name), "w", encoding="utf-8"), indent=1)
    print("written", name)


if __name__ == "__main__":
    main()
