"""Smoke of the arms of section 7 (12 x 12 squares and a column, salt smoke2; not part of any design)."""
import sys
sys.path.insert(0, "scripts")
import numpy as np
import v14_highomega as h

def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)

for start in ("dither", "xinv"):
    for arm in h.ARMS16 + h.ARMS32:
        for d in (2e-2, 2e-4):
            j = h._arm("bf16", 12, d, 0.08, 4, "std", "bgk", arm, 8, "smoke2", "SMK", snap="lin", start=start)
            r = h.work14(j)
            e2a = [float(np.nanmax(arr(x))) for x in r["E2D_a"]]
            e2b = [float(np.nanmax(arr(x))) for x in r["E2D_b"]]
            fn = next((t / r["Ta"] for t, n in zip(r["t"], r["nf_a"]) if n), None)
            print(start, arm[0], d, "steps", r["t"][-1], "stopped", r["stopped"], "first nf", fn,
                  "E2D_a max at 1,4,8 T_a", [f"{e2a[min(i, len(e2a) - 1)]:.2g}" for i in (5, 20, 40)],
                  "E2D_b", [f"{e2b[min(i, len(e2b) - 1)]:.2g}" for i in (5, 20, 40)],
                  "Gneq_a end", f"{np.nanmean(arr(r['Gneq_a'][-1])):.3g}", f"{r['seconds']:.1f}s", flush=True)
for arm in h.ARMS16 + h.ARMS32:
    j = h._arm("fp16", 24, 2e-4, 0.08, 8, "irb", "bgk", arm, 5, "smoke2", "SMK", nx=1)
    r = h.work14(j)
    print("col", arm[0], "dA end", f"{np.nanmean(arr(r['dA'][-1])):.3g}", "theta", f"{np.sqrt(np.nanmean(arr(r['theta'][-1])**2)):.3g}",
          "Eoth_a/Esig", f"{np.nanmean(arr(r['Eoth_a'][-1])) / np.nanmean(arr(r['Esig'][-1])):.3g}", f"{r['seconds']:.1f}s", flush=True)
p = h.predict_one(h._arm("bf16", 24, 2e-2, 0.08, 8, "std", "bgk", h.ARMS32[2], 3, "smoke2", "SMK"))
q = h.predict_one(h._arm("bf16", 24, 2e-2, 0.08, 8, "std", "bgk", h.ARMS16[0], 3, "smoke2", "SMK"))
c = h.predict_one(h._arm("bf16", 24, 2e-4, 0.08, 8, "irb", "bgk", h.ARMS16[0], 3, "smoke2", "SMK", nx=1))
print("P-SR std D/floor", [round(x["Dy"] / x["floor_y"], 2) for x in p["D"]], "16-bit SR std D/floor",
      [round(x["Dy"] / x["floor_y"], 2) for x in q["D"]], "column irb theta_pred end", c["theta_pred"][-1],
      "noise_pred end", c["noise_pred"][-1])
