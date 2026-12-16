"""TGV crossover scan: the Taylor--Green vortex's own chi*(nu) in fp16 and bf16.

    uv run python scripts/tgv_crossover.py --estimate [--xmin 0.7]
    uv run python scripts/tgv_crossover.py [--jobs 18] [--raw DIR] [--xmin X] [--prec fp16,bf16]
                                                                        # -> DIR/tgv_crossover.jsonl
    uv run python scripts/tgv_crossover.py --compact [--raw DIR]        # -> results/tgv_crossover.json
    uv run --no-project --with numpy python scripts/tgv_crossover.py --analyse
                                                                        # -> results/tgv_crossover.md, _fit.json

The existing 16-bit TGV rows (``second_var_runs.py`` block T, 0.3 <= chi <= 3) never reach the stagnated
side (beta >= -0.18).  This scan goes to smaller chi / sqrt(nu) on a design in (X, N):

* chi = nu |k|^2 / eps_u with the TGV |k|^2 = 2 (2 pi / N)^2 [Eq. (3)], X = chi / sqrt(nu);
* X = 2^(i/2) / 4 (0.25 ... 32 in steps of sqrt 2), N in 8 ... 512, nu = (X N^2 eps_u / (8 pi^2))^2, kept
  where 1 <= omega <= 1.996; at fixed X, nu spans the whole omega range, so q is constrained;
* everything else as the shear crossover: U = 1e-2, RNE, sigma form, int36 weights, DDF shift, 16 replicas
  (sub-ulp stochastic rounding of the exact initial populations), NE = 2, beta per replica over
  lambda_64 t in [0.2, 1] (and [1, 2]) against one fp64 run of the same flow -- ``second_var_runs.work`` /
  ``analyse`` unchanged, block tag G (own seeds).

Cost at fixed X is independent of N and grows as X^-2 (1.5 us per cell-step for ``Fast`` on the TGV); fp16 below
X = 0.7 is opt-in (``--xmin``), ``--xmax`` splits the fp16 rows into batches.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
XGRID = [0.25 * 2 ** (i / 2) for i in range(15)]
NGRID = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
OMEGA_RANGE = (1.0, 1.996)
OMEGA_REGULAR = 1.9  # split runs start the configurations expected on the regular branch first (batch A)
QS = np.arange(-2.5, 2.51, 0.05)  # unrestricted grid of objections.py
NBOOT = 400
NBOOT_Q = 200
SHEAR60 = {"fp16": 3.26, "bf16": 5.15}  # X0 at q = 1/2, 60 shear configurations (notes/wide-crossover.md)


def nu_of_x(x, n, prec):
    return (x * n * n * EPS[prec] / (8 * math.pi**2)) ** 2


US_PER_CELL_STEP = 1.5  # Fast on the N^2 TGV, measured on host A (second_var_runs.cost assumes 0.25)


def cost(j):
    import second_var_runs as SV
    return SV.cost(j) * US_PER_CELL_STEP / 0.25


def design(prec, xmin, xmax=math.inf):
    out = []
    for x in XGRID:
        if x < xmin - 1e-9 or x > xmax + 1e-9:
            continue
        for n in NGRID:
            nu = nu_of_x(x, n, prec)
            if OMEGA_RANGE[0] <= 1 / (3 * nu + 0.5) <= OMEGA_RANGE[1]:
                out.append((x, n, nu))
    return out


def jobs(precs, xmin, xmax=None):
    from second_var_runs import job
    out = []
    for prec in precs:
        for _, n, nu in design(prec, xmin.get(prec, 0.0), (xmax or {}).get(prec, math.inf)):
            out.append(job("G", "tgv", prec, n, nu))
    refs = {(j["n"], j["nu"]): job("R", "tgv", "fp64", j["n"], j["nu"], reps=1) for j in out}
    return list(refs.values()) + out


def job_ref(j):
    from second_var_runs import job
    return job("R", "tgv", "fp64", j["n"], j["nu"], reps=1)


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


# --- per-replica split ---------------------------------------------------------------------------------------
# With RNE the kernel draws no random numbers and treats replicas independently, so replica r of a job run
# alone (from the same dithered initial state, same seed) is bit-identical to column r of the full run.

CKPT_SECONDS = 300


def work_rep(j, r, arith=None, ckpt=None, die_at=None):
    """Replica r of job j.  ``arith="fp64"``: the same dithered 16-bit initial state advanced in fp64
    arithmetic (seeded-fp64 diagnostic: is the irregular branch a scheme instability seeded by the dither?).
    ``ckpt``: directory for a checkpoint written every ``CKPT_SECONDS``; a rerun resumes from it bit for bit
    (the state is the stored populations and the step; RNE draws no random numbers).  ``die_at``: selftest only,
    stop without a result once a checkpoint past that step is written."""
    import time
    import zlib

    import second_var_runs as SV
    from lbmlp.d2q9 import D2Q9, Config
    from lbmlp.fast import Fast
    t0 = time.time()
    s, modes = SV.build(j, zlib.crc32(SV.key(j).encode()))
    if arith == "fp64":
        rho, ux, uy, _ = SV.fields(j, np.zeros(j["reps"]))
        f16 = s.f.astype(np.float64)
        s = D2Q9(Config("fp64", True, "sigma", "int36", j["scale_exp"]), j["nu"], rho, ux, uy)
        s.f = f16
    s.f = np.ascontiguousarray(s.f[:, r:r + 1])
    modes = tuple(m[r:r + 1] for m in modes)
    steps = math.ceil(SV.NE / SV.lam0(j))
    every = max(1, steps // SV.SAMPLES)
    ts, amps, spent = [0], [float(SV.amplitude(s, modes)[0])], 0.0
    path = os.path.join(ckpt, f"{zlib.crc32(SV.key(j).encode())}_{r}_{arith}.npz") if ckpt else None
    if path and os.path.exists(path):
        with np.load(path) as z:
            s.f = z["f"].astype(s.f.dtype)
            s.t, ts, amps, spent = int(z["t"]), z["ts"].tolist(), z["amps"].tolist(), float(z["spent"])
    fast = Fast(s)
    last = time.time()
    while s.t < steps:
        fast.step(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(float(SV.amplitude(s, modes)[0]))
        if path and s.t < steps and (time.time() - last > CKPT_SECONDS or die_at is not None):
            tmp = path[:-4] + ".tmp.npz"
            np.savez(tmp, f=s.f, t=s.t, ts=ts, amps=amps, spent=spent + time.time() - t0)
            os.replace(tmp, path)
            last = time.time()
            if die_at is not None and s.t > die_at:
                return None
    if path and os.path.exists(path):
        os.remove(path)
    return {"key": SV.key(j), "rep": r, "arith": arith, "t": ts, "amp": amps, "seconds": spent + time.time() - t0}


def merge(j, parts):
    """The record ``second_var_runs.work`` would have written, from the replica runs of ``j``."""
    import second_var_runs as SV
    parts = sorted(parts, key=lambda p: p["rep"])
    assert [p["rep"] for p in parts] == list(range(j["reps"])) and all(p["t"] == parts[0]["t"] for p in parts)
    amp = np.array([p["amp"] for p in parts]).T
    return {**j, "key": SV.key(j), "steps": math.ceil(SV.NE / SV.lam0(j)), "lam0": SV.lam0(j), "t": parts[0]["t"],
            "amp": amp.tolist(), "seconds": sum(p["seconds"] for p in parts), "split": True}


def selftest():
    import second_var_runs as SV
    j = SV.job("G", "tgv", "fp16", 16, nu_of_x(16.0, 16, "fp16"), reps=4)
    full = SV.work(j)
    m = merge(j, [work_rep(j, r) for r in range(4)])
    assert m["t"] == full["t"] and np.array_equal(np.array(m["amp"]), np.array(full["amp"])), "split differs"
    print(f"split = full, bit for bit ({len(full['t'])} samples x 4 replicas)")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        assert work_rep(j, 1, ckpt=d, die_at=full["steps"] // 2) is None and os.listdir(d)
        a = work_rep(j, 1, ckpt=d)
        assert not os.listdir(d)
    assert a["t"] == full["t"] and np.array_equal(np.array(a["amp"]), np.array(full["amp"])[:, 1]), "resume differs"
    print("checkpoint resume = full, bit for bit")


def run_split(js, raw, nworkers):
    import second_var_runs as SV
    reps_path = raw.replace("tgv_crossover.jsonl", "tgv_reps.jsonl")
    done = load(raw)
    parts = {}
    if os.path.exists(reps_path):
        for line in open(reps_path):
            p = json.loads(line)
            parts.setdefault(p["key"], {})[p["rep"]] = p
    byk = {SV.key(j): j for j in js}
    tasks = []
    for k, j in byk.items():
        if k in done:
            continue
        tasks += [(cost(j) / j["reps"], j, r) for r in range(j["reps"]) if r not in parts.get(k, {})]
    print(f"{len(js)} jobs, {len(tasks)} tasks, ~{sum(t[0] for t in tasks) / 3600:.1f} core-h, "
          f"longest task {max([t[0] for t in tasks] or [0]) / 3600:.2f} h", flush=True)
    ckpt = os.path.join(os.path.dirname(raw), "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    with ProcessPoolExecutor(nworkers) as ex, open(raw, "a") as fh, open(reps_path, "a") as fr:
        futs = [ex.submit(work_rep, j, r, None, ckpt)
                for _, j, r in sorted(tasks, key=lambda t: (t[1]["omega"] > OMEGA_REGULAR, -t[0]))]
        for fu in as_completed(futs):
            p = fu.result()
            fr.write(json.dumps(p) + "\n")
            fr.flush()
            got = parts.setdefault(p["key"], {})
            got[p["rep"]] = p
            j = byk[p["key"]]
            print(f"{p['key']} rep {p['rep']} ({p['seconds']:.0f} s)", flush=True)
            if len(got) == j["reps"]:
                fh.write(json.dumps(merge(j, list(got.values()))) + "\n")
                fh.flush()
                print(f"{p['key']} merged", flush=True)


# --- analysis -----------------------------------------------------------------------------------------------

def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def xs(rows, q=0.5):
    return np.array([r["chi"] / r["nu"] ** q for r in rows])


def bs(rows):
    return np.array([r["beta"] for r in rows])


def qfit(rows):
    from theory_fit import scan_q
    f = scan_q(np.array([r["chi"] for r in rows]), np.array([r["nu"] for r in rows]), bs(rows), qs=QS)
    # scan_q uses x = chi nu^q; Eq. (4) writes x = chi nu^-q
    return {**f, "q": -f["q"], "q_lo": -f["q_hi"], "q_hi": -f["q_lo"]}


def boot(rows, fn, seed=11, n=NBOOT):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(rows), len(rows))
        out.append(fn([rows[k] for k in i]))
    return np.array(out)


def shear60():
    return [p for p in rj("second_var.json")["points"]
            if p["prec"] in EPS and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]


def factor_fit(sh, tg):
    """One law in chi / sqrt(nu) for shear and TGV with a TGV factor c: x = X / c for the TGV rows."""
    from theory_fit import fit
    x = np.concatenate([xs(sh), xs(tg)])
    b = np.concatenate([bs(sh), bs(tg)])
    t = np.r_[np.zeros(len(sh)), np.ones(len(tg))].astype(bool)
    best = None
    for lc in np.linspace(-3, 3, 241):
        f = fit(np.where(t, x * math.exp(-lc), x), b)
        if best is None or f["rms"] < best[1]["rms"]:
            best = (lc, f)
    lc0 = best[0]
    for lc in np.linspace(lc0 - 0.025, lc0 + 0.025, 26):
        f = fit(np.where(t, x * math.exp(-lc), x), b)
        if f["rms"] < best[1]["rms"]:
            best = (lc, f)
    return math.exp(best[0]), best[1]


def classify(r):
    """regular: every replica finite and the mode decays monotonically in both windows, -1 <= beta <= 0
    within 3 s.e.; over: decays too fast in the fit window; growth: the fitted rate turns negative (beta < -1
    or the [1, 2] window below -1) or replicas are lost."""
    if r["beta"] is None or r["finite"] < r["reps"] or r["late"] is None:
        return "growth"
    if r["beta"] < -1 or r["late"] < -1:
        return "growth"
    if r["beta"] > 0.02 and (r["beta"] > 3 * r["se"] or r["beta"] > 0.1):
        return "over"
    return "regular"


def floor_fit(x, b):
    """beta = -b_inf / (1 + (x / x0)^p): Eq. (4) with a free plateau b_inf."""
    from theory_fit import fit
    best = None
    for binf in np.arange(0.2, 1.201, 0.01):
        f = fit(x, b / binf)
        rms = f["rms"] * binf
        if best is None or rms < best["rms"]:
            best = {**f, "rms": rms, "b_inf": float(binf)}
    return best


def fits(rs, nboot_q=NBOOT_Q):
    from theory_fit import fit
    fq = qfit(rs)
    qb = boot(rs, lambda s: qfit(s)["q"], n=nboot_q)
    fh = fit(xs(rs), bs(rs))
    xb = boot(rs, lambda s: fit(xs(s), bs(s))["x0"])
    ff = floor_fit(xs(rs), bs(rs))
    return {"n": len(rs), "q": fq["q"], "q_lr": [fq["q_lo"], fq["q_hi"]],
            "q_boot68": np.percentile(qb, [16, 84]).tolist(), "q_boot95": np.percentile(qb, [2.5, 97.5]).tolist(),
            "x0_q": fq["x0"], "p_q": fq["p"], "rms_q": fq["rms"], "X0": fh["x0"],
            "X0_boot68": np.percentile(xb, [16, 84]).tolist(), "p": fh["p"], "rms_half": fh["rms"],
            "floor": {k: ff[k] for k in ("b_inf", "x0", "p", "rms")}, "_xb": xb}


V9_BATCHES = ("E", "F")  # v9 extension to smaller X (host A E: fp16, host B F: bf16 + fp16)
NBOOT_FLOOR = 200


def floor_boot(rs):
    fb = boot(rs, lambda s: (lambda f: (f["b_inf"], f["x0"]))(floor_fit(xs(s), bs(s))), seed=13, n=NBOOT_FLOOR)
    return {"b_inf_boot68": np.percentile(fb[:, 0], [16, 84]).tolist(),
            "b_inf_boot95": np.percentile(fb[:, 0], [2.5, 97.5]).tolist(),
            "x0_boot68": np.percentile(fb[:, 1], [16, 84]).tolist(), "b_inf_at_cap": float(np.mean(fb[:, 0] >= 1.2))}


def v9_section(rows, L, J):
    """Plateau and Eq. (4) on the regular TGV rows with and without the v9 rows (X < 0.5 fp16, < 0.35 bf16)."""
    L += ["", "## v9: with and without the rows below X = 0.5 (fp16) / 0.35 (bf16)", "",
          f"v8: batches A, K, C3; v9 adds batches {', '.join(V9_BATCHES)}.  Plateau b_inf with bootstrap over "
          f"configurations ({NBOOT_FLOOR} resamples; b_inf grid 0.2 ... 1.2, 'cap' = share of resamples at 1.2).  "
          "Crossing: regular rows with beta + 3 s.e. < -1/2.", "",
          "| format | rows | n | q (95 % LR) | X0 at q = 1/2, p, rms | plateau b_inf (16-84 %; 2.5-97.5 %), cap | "
          "plateau X0 (16-84 %), p, rms | min beta (X, N) | rows below -1/2 |", "|---|---|---|---|---|---|---|---|---|"]
    J["v9"] = {}
    for prec in EPS:
        for tag, keep in (("v8", lambda r: r.get("batch") not in V9_BATCHES), ("v8 + v9", lambda r: True)):
            rs = [r for r in rows if r["prec"] == prec and r["cls"] == "regular" and keep(r)]
            f = fits(rs)
            f.pop("_xb")
            f["floor"].update(floor_boot(rs))
            lo = min(rs, key=lambda r: r["beta"])
            below = [r for r in rs if r["beta"] + 3 * r["se"] < -0.5]
            f.update({"min_beta": lo["beta"], "min_beta_X": lo["X"], "min_beta_n": lo["n"],
                      "n_below_half": len(below)})
            J["v9"][f"{prec} {tag}"] = f
            fl = f["floor"]
            L.append(f"| {prec} | {tag} | {f['n']} | {f['q']:.2f} [{f['q_lr'][0]:.2f}, {f['q_lr'][1]:.2f}] | "
                     f"{f['X0']:.2f}, {f['p']:.2f}, {f['rms_half']:.3f} | {fl['b_inf']:.2f} ({fl['b_inf_boot68'][0]:.2f}-"
                     f"{fl['b_inf_boot68'][1]:.2f}; {fl['b_inf_boot95'][0]:.2f}-{fl['b_inf_boot95'][1]:.2f}), "
                     f"{fl['b_inf_at_cap']:.2f} | {fl['x0']:.2f} ({fl['x0_boot68'][0]:.2f}-{fl['x0_boot68'][1]:.2f}), "
                     f"{fl['p']:.2f}, {fl['rms']:.3f} | {lo['beta']:+.3f} ({lo['X']:.2f}, {lo['n']}) | {len(below)} |")
    L += ["", "### Regular-branch boundary per X (largest irregular sigma, smallest regular sigma)", "",
          "| format | X | irregular sigma (class) | regular sigma | regular beta |", "|---|---|---|---|---|"]
    J["v9"]["boundary_per_X"] = []
    for prec in EPS:
        for X in sorted({round(r["X"], 3) for r in rows if r["prec"] == prec and r["X"] < 2.1}):
            at = [r for r in rows if r["prec"] == prec and round(r["X"], 3) == X]
            irr = [r for r in at if r["cls"] != "regular"]
            reg = [r for r in at if r["cls"] == "regular"]
            hi = max(irr, key=lambda r: r["sigma"]) if irr else None
            lo = min(reg, key=lambda r: r["sigma"]) if reg else None
            J["v9"]["boundary_per_X"].append({"prec": prec, "X": X, "sigma_irr": hi and hi["sigma"],
                                              "sigma_reg": lo and lo["sigma"]})
            L.append(f"| {prec} | {X:.3f} | " + (f"{hi['sigma']:.3f} ({hi['cls']})" if hi else "-") + " | "
                     + (f"{lo['sigma']:.3f}" if lo else "-") + " | "
                     + ", ".join(f"{r['beta']:+.3f} (N={r['n']})" for r in sorted(reg, key=lambda r: r["n"])) + " |")


def analyse(beta_max=None):
    from theory_fit import fit
    rows = rj("tgv_crossover.json")
    for r in rows:
        r["cls"] = classify(r)
        r["X"] = r["chi"] / math.sqrt(r["nu"])
        r["sigma"] = 2 - r["omega"]
    sh = shear60()
    L = ["# TGV crossover scan (scripts/tgv_crossover.py)", "",
         "TGV on N^2 nodes, U = 1e-2, RNE, sigma, int36, shift, beta over lambda_64 t in [0.2, 1] (late: [1, 2]).  "
         "chi = nu |k|^2 / eps_u with |k|^2 = 2 (2 pi / N)^2 (Eq. (3)), X = chi / sqrt(nu), sigma = 2 - omega.  "
         "Rows are classed regular (all replicas finite, -1 <= beta <= 0 within 3 s.e. and late >= -1), over "
         "(beta > 0.02 and beyond 3 s.e. or above 0.1) or growth (beta < -1, late < -1, or replicas lost).  Fits use the regular "
         f"rows only.  q on the unrestricted grid -2.5 ... 2.5 (95 % likelihood-ratio interval; bootstrap over "
         f"configurations, {NBOOT_Q} resamples); X0 = chi*/sqrt(nu) at q = 1/2 (16-84 %, {NBOOT} resamples); "
         "plateau fit beta = -b_inf / (1 + (X / X0)^p) at q = 1/2.  Shear: the 60 shear configurations of "
         "results/second_var.json (0.3 <= chi <= 3).", ""]
    from collections import Counter
    for prec in EPS:
        c = Counter(r["cls"] for r in rows if r["prec"] == prec)
        L.append(f"* {prec}: {sum(c.values())} rows, regular {c['regular']}, over {c['over']}, growth {c['growth']}; "
                 f"X = {min(r['X'] for r in rows if r['prec'] == prec):.2f} ... "
                 f"{max(r['X'] for r in rows if r['prec'] == prec):.1f}")
    J = {"formats": {}}
    L += ["", "## Thresholds (regular rows)", "",
          "| format | flow | n | q (95 % LR) | q boot 16-84 % (2.5-97.5 %) | chi*/nu^q at q | rms at q | "
          "X0 at q = 1/2 (16-84 %) | p | rms, q = 1/2 | plateau b_inf, X0, p, rms | min beta |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for prec in EPS:
        res = {}
        tgr = [r for r in rows if r["prec"] == prec and r["cls"] == "regular"]
        shr = [p for p in sh if p["prec"] == prec]
        for flow, rs in (("TGV", tgr), ("shear 60", shr)):
            res[flow] = r = fits(rs)
            fl = r["floor"]
            L.append(f"| {prec} | {flow} | {r['n']} | {r['q']:.2f} [{r['q_lr'][0]:.2f}, {r['q_lr'][1]:.2f}] | "
                     f"{r['q_boot68'][0]:.2f}-{r['q_boot68'][1]:.2f} ({r['q_boot95'][0]:.2f}-{r['q_boot95'][1]:.2f}) | "
                     f"{r['x0_q']:.3g} | {r['rms_q']:.3f} | {r['X0']:.2f} ({r['X0_boot68'][0]:.2f}-"
                     f"{r['X0_boot68'][1]:.2f}) | {r['p']:.2f} | {r['rms_half']:.3f} | {fl['b_inf']:.2f}, "
                     f"{fl['x0']:.2f}, {fl['p']:.2f}, {fl['rms']:.3f} | {min(bs(rs)):+.3f} |")
        tg, s6 = res["TGV"], res["shear 60"]
        rb = np.percentile(tg.pop("_xb") / s6.pop("_xb"), [16, 84])
        pooled = fit(np.concatenate([xs(shr), xs(tgr)]), np.concatenate([bs(shr), bs(tgr)]))
        c, fc = factor_fit(shr, tgr)
        n = len(shr) + len(tgr)
        res["compare"] = {
            "X0_ratio": tg["X0"] / s6["X0"], "X0_ratio_boot68": rb.tolist(), "pooled_X0": pooled["x0"],
            "pooled_p": pooled["p"], "pooled_rms": pooled["rms"], "factor_c": c, "factor_X0": fc["x0"],
            "factor_p": fc["p"], "factor_rms": fc["rms"], "n": n,
            "separate_rms": math.sqrt((len(shr) * s6["rms_half"] ** 2 + len(tgr) * tg["rms_half"] ** 2) / n),
            "dlnL_pooled_vs_factor": n * math.log(pooled["rms"] ** 2 / fc["rms"] ** 2),
            "tgv_rms_on_shear_law": float(np.sqrt(np.mean(
                (bs(tgr) + 1 / (1 + (xs(tgr) / s6["X0"]) ** s6["p"])) ** 2))),
            "tgv_resid_on_shear_law": float(np.mean(bs(tgr) + 1 / (1 + (xs(tgr) / s6["X0"]) ** s6["p"])))}
        J["formats"][prec] = res
    L += ["", "## One law for shear and TGV? (q = 1/2, per format, regular TGV rows)", "",
          "Pooled: one Eq. (4) in chi/sqrt(nu) for shear 60 + TGV.  Factor: the same with the TGV X divided by a "
          "fitted c.  Delta = n ln(rms_pooled^2 / rms_factor^2) (one extra parameter; > 3.84 rejects the single "
          "law at 5 %).  Mean residual: mean(beta_TGV - shear law at the same X).", "",
          "| format | X0 TGV / X0 shear (16-84 %) | TGV on the shear law: rms, mean residual | pooled X0, rms | "
          "factor c, X0, rms | separate rms | Delta |", "|---|---|---|---|---|---|---|"]
    for prec in EPS:
        cp = J["formats"][prec]["compare"]
        L.append(f"| {prec} | {cp['X0_ratio']:.2f} ({cp['X0_ratio_boot68'][0]:.2f}-{cp['X0_ratio_boot68'][1]:.2f}) | "
                 f"{cp['tgv_rms_on_shear_law']:.3f}, {cp['tgv_resid_on_shear_law']:+.3f} | {cp['pooled_X0']:.2f}, "
                 f"{cp['pooled_rms']:.3f} | {cp['factor_c']:.2f}, {cp['factor_X0']:.2f}, {cp['factor_rms']:.3f} | "
                 f"{cp['separate_rms']:.3f} | {cp['dlnL_pooled_vs_factor']:.1f} |")
    v9_section(rows, L, J)
    # where the regular branch ends
    L += ["", "## Where the TGV leaves the regular branch", "",
          "Per format: the regular rows with the smallest sigma and the irregular rows with the largest sigma, "
          "and the same in chi (chi = X sqrt(nu)).", ""]
    J["boundary"] = {}
    for prec in EPS:
        reg = [r for r in rows if r["prec"] == prec and r["cls"] == "regular"]
        irr = [r for r in rows if r["prec"] == prec and r["cls"] != "regular"]
        b = {"sigma_min_regular": min(r["sigma"] for r in reg), "sigma_max_irregular": max(r["sigma"] for r in irr),
             "chi_min_regular": min(r["chi"] for r in reg), "chi_max_irregular": max(r["chi"] for r in irr),
             "n_irregular_sigma_ge_0.1": sum(r["sigma"] >= 0.1 for r in irr),
             "n_regular_sigma_lt_0.1": sum(r["sigma"] < 0.1 for r in reg),
             "n_sigma_lt_0.1": sum(r["sigma"] < 0.1 for r in rows if r["prec"] == prec)}
        J["boundary"][prec] = b
        L.append(f"* {prec}: irregular rows {len(irr)}; sigma of the irregular rows up to {b['sigma_max_irregular']:.3f}, "
                 f"{b['n_irregular_sigma_ge_0.1']} of them with sigma >= 0.1; regular rows with sigma < 0.1: "
                 f"{b['n_regular_sigma_lt_0.1']} of {b['n_sigma_lt_0.1']}; chi of the irregular rows up to "
                 f"{b['chi_max_irregular']:.3g}, of the regular rows down to {b['chi_min_regular']:.3g}.")
    tag = {"regular": "", "over": " ↑", "growth": " ✕"}
    for prec in EPS:
        ns = sorted({r["n"] for r in rows if r["prec"] == prec})
        L += ["", f"### {prec}: beta per (X, N), omega in brackets (↑ over-decay, ✕ growth or lost replicas)", "",
              "| X | " + " | ".join(f"N = {n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
        by = {(round(r["X"], 3), r["n"]): r for r in rows if r["prec"] == prec}
        for X in sorted({round(r["X"], 3) for r in rows if r["prec"] == prec}):
            cells = []
            for n in ns:
                r = by.get((X, n))
                if r is None:
                    cells.append("")
                else:
                    bb = "lost" if r["beta"] is None else f"{r['beta']:+.3f}"
                    cells.append(f"{bb}{tag[r['cls']]} ({r['omega']:.3f})")
            L.append(f"| {X:.2f} | " + " | ".join(cells) + " |")
    J["rows"] = [{k: r[k] for k in ("prec", "n", "omega", "sigma", "nu", "chi", "X", "reps", "beta", "se", "late",
                                    "finite", "cls")} for r in rows]
    L += ["", "## All rows", "",
          "| format | X | N | omega | chi | beta | s.e. | beta [1, 2] | finite | class | shear law at X |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["prec"], r["X"], r["n"])):
        s6 = J["formats"][r["prec"]]["shear 60"]
        pred = -1 / (1 + (r["X"] / s6["X0"]) ** s6["p"])
        f = lambda v, s: "-" if v is None else format(v, s)  # noqa: E731
        L.append(f"| {r['prec']} | {r['X']:.2f} | {r['n']} | {r['omega']:.4f} | {r['chi']:.3g} | {f(r['beta'], '+.4f')} "
                 f"| {f(r['se'], '.4f')} | {f(r['late'], '+.4f')} | {r['finite']}/{r['reps']} | {r['cls']} | "
                 f"{pred:+.3f} |")
    with open(os.path.join(ROOT, "results", "tgv_crossover.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "tgv_crossover_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, indent=1)
    print("\n".join(L[:30]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--raw", default="results")
    ap.add_argument("--prec", default="fp16,bf16")
    ap.add_argument("--xmin", type=float, default=0.7, help="smallest fp16 X (bf16 always from 0.25)")
    ap.add_argument("--xmax", type=float, default=math.inf, help="largest fp16 X")
    ap.add_argument("--xset", default="", help="only these fp16 X values, comma separated (within --xmin/--xmax)")
    ap.add_argument("--xreps", default="", help="with --xset: replicas per fp16 X, e.g. 0.5:8")
    ap.add_argument("--configs", default="", help="explicit configurations prec:X:N, comma separated (replaces the "
                    "design; X is snapped to 0.25 * 2^(i/2), any integer i, so off-grid N and X < 0.25 are allowed)")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--split", action="store_true", help="one process per replica (bit-identical to whole jobs)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.analyse:
        analyse()
        sys.exit()
    if args.selftest:
        selftest()
        sys.exit()
    import second_var_runs as SV
    raw = os.path.join(args.raw, "tgv_crossover.jsonl")
    js = jobs(args.prec.split(","), {"fp16": args.xmin}, {"fp16": args.xmax})
    if args.xset:
        want = [float(v) for v in args.xset.split(",")]
        X = lambda j: math.sqrt(j["nu"]) * 8 * math.pi**2 / (j["n"] ** 2 * EPS[j["prec"]])  # noqa: E731
        js = [j for j in js if j["block"] == "G" and (j["prec"] != "fp16" or any(abs(X(j) / w - 1) < 0.01
                                                                                 for w in want))]
        if args.xreps:  # e.g. "0.5:8": fewer replicas at that X (a new key, hence a new seed)
            xr = {float(a): int(b) for a, b in (v.split(":") for v in args.xreps.split(","))}
            js = [dict(j, reps=next((n for w, n in xr.items() if abs(X(j) / w - 1) < 0.01), j["reps"]))
                  for j in js]
        js = [job_ref(j) for j in js] + js
    if args.configs:  # v9 extension below X = 0.5 (fp16) / 0.35 (bf16): same protocol, chosen (prec, X, N)
        js = []
        for c in args.configs.split(","):
            prec, x, n = c.split(":")
            x = 0.25 * 2 ** (round(2 * math.log2(float(x) / 0.25)) / 2)
            js.append(SV.job("G", "tgv", prec, int(n), nu_of_x(x, int(n), prec)))
        js = [job_ref(j) for j in js] + js
    if args.compact:  # --raw may list several batch directories, comma separated
        done = {}
        for d in args.raw.split(","):
            done.update(load(os.path.join(d, "tgv_crossover.jsonl")))
        have = list(done.values())
        refs = {(r["n"], r["nu"]) for r in have if r["block"] == "R"}
        have = [r for r in have if (r["n"], r["nu"]) in refs]
        res = SV.analyse(have)
        batch = {k: os.path.basename(os.path.normpath(d)) for d in args.raw.split(",")
                 for k in load(os.path.join(d, "tgv_crossover.jsonl"))}
        for r in res:
            r["batch"] = batch[SV.key(r)]
        json.dump(res, open(os.path.join(ROOT, "results", "tgv_crossover.json"), "w"), indent=0)
        print(f"{len(res)} rows -> results/tgv_crossover.json")
        sys.exit()
    if args.split and not args.estimate:
        run_split(js, raw, args.jobs)
        sys.exit()
    done = load(raw)
    todo = [j for j in js if SV.key(j) not in done]
    c = [cost(j) for j in todo]
    print(f"{len(js)} jobs, {len(todo)} to run, ~{sum(c) / 3600:.1f} core-h, longest {max(c or [0]) / 3600:.2f} h",
          flush=True)
    if args.estimate:
        sys.exit()
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(SV.work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['key']} ({r['seconds']:.0f} s)", flush=True)
