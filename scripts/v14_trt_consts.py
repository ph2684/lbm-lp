"""Effective odd relaxation rate and Lambda of the two-relaxation-time collision "at Lambda = 1/4" as it was run.

    uv run python scripts/v14_trt_consts.py   -> results/v14W_consts.md

Old form (rates "l4", v11-v14): the kernels store sigma = fl(2 - omega) for the even part and sigma_m = fl(omega)
(= fl(2 - omega_-) for omega_- = 2 - omega) for the odd part and relax the odd part as fl(fl(sigma_m g) - g), i.e.
with the effective rate omega_-_eff = 2 - fl(omega).  fl(omega) lies in [1, 2), where the spacing of the format is
2^-10 (FP16) or 2^-7 (BF16), so the small omega_- is resolved only to that spacing.  The fp64 companions and the
FP32-arithmetic control use the same constants.
New form (rates "l4w"): the odd part is fl(g - fl(som g)) with som = fl(omega_-) = fl(2 - omega) = sigma, so
omega_-_eff = sigma = 2 - omega_eff and Lambda is 1/4 exactly for the effective omega.
Lambda = (1/omega_eff - 1/2)(1/omega_-_eff - 1/2), omega_eff = 2 - sigma.
"""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from lbmlp.precision import round_scalar  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")


def consts(prec, om):
    sigma = float(round_scalar(2.0 - om, prec))
    sm = float(round_scalar(om, prec))
    om_e = 2.0 - sigma
    omm_old = 2.0 - sm
    lam = (lambda a, b: (1 / a - 0.5) * (1 / b - 0.5) if b > 0 else float("inf"))
    return {"sigma": sigma, "sigma_m": sm, "om_m_nominal": 2.0 - om, "om_m_old": omm_old,
            "rel_err_old": omm_old / (2.0 - om) - 1, "Lambda_old": lam(om_e, omm_old), "om_m_new": sigma,
            "rel_err_new": sigma / (2.0 - om) - 1, "Lambda_new": lam(om_e, sigma)}


def conditions():
    """(where used, format, omega) of every record with the Lambda = 1/4 rates."""
    out = {}

    def add(where, prec, om):
        out.setdefault((prec, round(om, 10)), set()).add(where)

    for name, where in (("v13_pred.json", "v13 single-step kappa, 1 x N_y"), ("v13_momentum.json", "v13 momentum per step")):
        d = json.load(open(os.path.join(RES, name), encoding="utf-8"))
        for r in (d["rows"] if isinstance(d, dict) else d):
            if r.get("rates") == "l4":
                add(where, r["prec"], r["om"])
    for name, where in (("v13s_runs.jsonl.gz", "v13 N x N"), ("v14P_runs.jsonl.gz", "control, SR store"),
                        ("v14M_runs.jsonl.gz", "control, RtN store"), ("v14U_runs.jsonl.gz", "control, mean flow")):
        with gzip.open(os.path.join(RES, name), "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = r.get("spec", r)
                if s.get("rates") == "l4":
                    add(where, s["prec"], s["om"])
    for prec in ("bf16", "fp16"):
        for d in (2e-3, 2e-4):
            add("probes at 2 - omega <= 2e-3", prec, 2.0 - d)
    return out


def main():
    L = ["# TRT \"at Lambda = 1/4\": the odd rate and Lambda as run (old form) and in the well-conditioned form",
         "", __doc__.split("\n\n", 2)[2].strip(), "",
         "| format | omega | 2 − omega (nominal omega_-) | old: fl(omega) | old: omega_- | old: error of omega_- | "
         "old: Lambda | new: omega_- | new: error | new: Lambda | used in |", "|" + "---|" * 11]
    for (prec, om), where in sorted(conditions().items()):
        c = consts(prec, om)
        L.append(f"| {prec.upper()} | {om:.6f} | {c['om_m_nominal']:.6f} | {c['sigma_m']:.6f} | {c['om_m_old']:.6f} | "
                 f"{100 * c['rel_err_old']:+.1f} % | {c['Lambda_old']:.4g} | {c['om_m_new']:.6f} | "
                 f"{100 * c['rel_err_new']:+.2f} % | {c['Lambda_new']:.4f} | {'; '.join(sorted(where))} |")
    open(os.path.join(RES, "v14W_consts.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
