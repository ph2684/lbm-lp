"""Smoke of blocks Q and R (small lattice, salt qrsmoke; not part of any design) -> stdout (results/v14_qrsmoke.txt).

    uv run python scripts/v14_qrsmoke.py
"""
import sys, time
sys.path.insert(0, "scripts")
import numpy as np
import v14_highomega as h
import v13_counter as c13

for coll in ("proj", "std"):
    for q, qr in ((0, None), (1, "sr"), (16, "sr"), (256, "sr"), (1, "rne")):
        kw = {"qcorr": q, "qround": qr} if q else {}
        j = c13.P("QS", "shear", "bf16", 13, 13, c13.om_for(0.1, 13, "bf16"), 0.08, 16, coll, "bgk", "sr", ne=0.0,
                  nta=12.0, salt="qrsmoke", delta=0.0, **kw)
        r = h.work14(j)
        f = lambda k: np.array([np.nan if v is None else v for v in r[k][-1]], float)
        print("Q", coll, q, qr, "steps", r["t"][-1], "theta_rms", round(float(np.sqrt(np.nanmean(f("theta") ** 2))), 4),
              "dJy_rms", round(float(np.sqrt(np.nanmean(f("dJy") ** 2))), 2), "dM_rms",
              round(float(np.sqrt(np.nanmean(f("dM") ** 2))), 2), "dA_mean", round(float(np.nanmean(f("dA"))), 4),
              f"{r['seconds']:.0f}s", flush=True)
for coll in ("std", "proj"):
    j = c13.P("RS", "shear", "bf16", 13, 13, c13.om_for(0.1, 13, "bf16"), 0.08, 8, coll, "bgk", salt="qrsmoke")
    t0 = time.time()
    r = h.traj_one(j)
    th = np.array([np.nan if v is None else v for v in r["theta"]], float)
    print("R", coll, "theta_rms", round(float(np.sqrt(np.nanmean(th**2))), 4), "pred_traj", round(r["pred_traj"], 4),
          "pred_once", round(r["pred_once"], 4), [(d["lamt"], round(d["D_traj"] / d["D_once"], 2)) for d in r["D"]],
          f"{r['seconds']:.0f}s", flush=True)
