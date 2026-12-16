"""Smoke of block W before its registration (not part of the design): the code paths of the single-step and the fp64
samplers and of the well-conditioned TRT form in the runner, on lattices that are not design conditions
(BF16 1 x 12 and 12 x 12, omega = 1.95, U = 0.02; fp64 12 x 12 at 2 - omega = 0.002, 2 flow-through times)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import v14_highomega as h  # noqa: E402
import v13_counter as c13  # noqa: E402


def main():
    h._warm()
    for rates in ("l4", "l4w"):
        r = h.wa_one(c13.P("WS", "shear", "bf16", 1, 12, 1.95, 0.02, 4, "std", rates, "sr", ne=0.0, salt="wsmoke"))
        print(json.dumps({k: r[k] for k in ("dM", "dJx", "dJy", "kappa", "sigma", "sigma_m", "seconds")} | {"rates": rates}),
              flush=True)
        r = h.m_one(c13.P("WS", "shear", "bf16", 12, 12, 1.95, 0.02, 4, "std", rates, "sr", ne=0.0, salt="wsmoke",
                          ndt=0.3, arith="fp32"))
        th = np.array(r["theta"][-1], float)
        print(json.dumps({"rates": rates, "theta_rms": float(np.sqrt((th**2).mean())), "nf": r["nf"][-1],
                          "us": 1e6 * r["seconds"] / (r["steps"] * 144 * 4)}), flush=True)
        r = h.we_one(c13.P("WS", "shear", "bf16", 12, 12, 1.998, 0.01, 2, "std", rates, "sr", ne=0.0, salt="wsmoke",
                           nta=2.0))
        print(json.dumps({"rates": rates, "stab": r["rows"][-1], "sigma_m": r["sigma_m"], "s": r["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
