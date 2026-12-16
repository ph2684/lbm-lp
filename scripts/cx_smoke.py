"""Smoke test of the counterexamples SR predictor on a few points (not part of the registered pipeline)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import counterexamples as cx  # noqa: E402

sel = sys.argv[1] if len(sys.argv) > 1 else "A"
js = [j for j in cx.specs([sel]) if j["kind"] in ("sr", "rz")]
step = max(1, len(js) // 10)
for j in js[::step]:
    t = time.time()
    p = cx._pred_job(j)
    print(j["scheme"], j["prec"], j["n"], j.get("kn_t"), j.get("chi_t"), "sd", round(p["beta_sd"], 4), "c", round(p.get("c", float("nan")), 3),
          "kappa", [round(x, 3) for x in p["kappa"]], round(time.time() - t, 1), flush=True)
