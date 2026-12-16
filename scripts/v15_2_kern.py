"""v15.2: route the run chain through kernels that numba caches on disk.

``v13_square._make_sq`` builds ``_sq`` (16-bit) and ``_sq64`` (double precision) as closures over the rounding
primitives; numba does not cache closures, so every process compiled the kernel again (about 9 GB of compiler heap).
``_sqc`` (scripts/v15_2_sqc.py, a file that is never edited) is the body of ``_sq`` copied mechanically (``sed`` from v13_square.py lines 77-233: one level of indent
removed, the literal ``1`` of every ``_r``/``_ra`` call replaced by the argument ``rnd``).  ``rnd = 1`` is ``_sq``,
``rnd = 0`` is ``_sq64`` (``v13_square._r``/``_ra`` with ``on = 0`` return the unrounded value, as ``_r64``/``_ra64``
do).  ``install()`` points ``v13_square._sq``/``_sq64`` and the small kernels of the run chain at cached versions.

    uv run python scripts/v15_2_kern.py compile    # compile once, in a throwaway process, into scripts/__pycache__
    uv run python scripts/v15_2_kern.py verify     # committed records reproduced bit for bit with the cached kernels
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT  # noqa: E402

from v15_2_sqc import _sqc  # noqa: E402


def _k16(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, coll, M, NM, ODD):
    return _sqc(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, coll, M, NM, ODD, 1)


def _k64(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, coll, M, NM, ODD):
    return _sqc(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, coll, M, NM, ODD, 0)


def _recache(mod, names):
    """Replace module-level numba dispatchers by the same Python functions jitted with cache=True."""
    for nm in names:
        d = getattr(mod, nm)
        opts = dict(d.targetoptions)
        opts.pop("nopython", None)
        opts.pop("boundscheck", None)
        setattr(mod, nm, nb.njit(cache=True, **opts)(d.py_func))


_DONE = False


def install():
    """Route the run chain of v13_square / v14_highomega / v15_1_mech / v15_1_mass through cached kernels."""
    global _DONE
    if _DONE:
        return
    import v11_controls as vc
    import v13_counter as c13
    import v13_square as sq
    import v14_highomega as h
    import v15_1_mech as mech
    sq._sq, sq._sq64 = _k16, _k64
    _recache(h, ("_store_round", "_mom_correct"))
    _recache(mech, ("_mm_correct", "_sqm"))
    _recache(vc, ("_rne_arr",))
    _recache(c13, ("_rne_arr",))
    import v15_1_mass as mass
    import v15_1_runs as runs
    _recache(mass, ("_tot32_seq",))
    _recache(runs, ("_tot32_seq",))
    _DONE = True


VERIFY = (  # committed keys of results/v15_1_mass.jsonl.gz, one per kind of arm of v15.2
    ("A", "bf16", 24, (0.08, 0.0), "sr", ""),      # increment collision, SR, mass and momentum restored
    ("A", "fp16", 24, (0.0, 0.0), "sr", "fp32"),   # the control: FP32 step, SR store
    ("C4", "bf16", 24, (0.0, 0.08), "rne", ""),    # RtN with the correction
    ("B", "bf16", 24, (0.0, 0.08), "sr", "proj"),  # projected collision, 2 - omega = 0.0203
)


def verify():
    """Run each key of VERIFY through the installed (cached) kernels and compare the whole record with the committed
    one: every recorded quantity of every replica at every mark, bit for bit."""
    import gzip
    import json
    install()
    import v15_1_mass as mass
    rows = [json.loads(x) for x in gzip.open(os.path.join(HERE, "..", "results", "v15_1_mass.jsonl.gz"), "rt")]
    ok = True
    for blk, prec, n, (u0x, u0y), rnd, tag in VERIFY:
        cand = [r for r in rows if r["spec"]["blk"] == blk and r["spec"]["prec"] == prec and r["spec"]["ny"] == n
                and r["spec"]["nx"] == n and (r["spec"].get("U0x") or 0.0) == u0x and (r["spec"].get("U0y") or 0.0) == u0y
                and r["spec"]["rounding"] == rnd and (r["spec"].get("arith") == "fp32") == (tag == "fp32")
                and (r["spec"]["coll"] == "proj") == (tag == "proj")]
        assert len(cand) == 1, (blk, prec, n, len(cand))
        ref = cand[0]
        new = mass.one(ref["spec"])
        keys = [k for k in ref if k not in ("seconds",)]
        bad = [k for k in keys if json.dumps(new.get(k)) != json.dumps(ref[k])]
        print(blk, prec, n, (u0x, u0y), rnd, tag or "16-bit", "equal" if not bad else f"DIFFER in {bad}",
              f"({new['seconds']:.0f} s)", flush=True)
        ok &= not bad
    print("VERIFY", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "compile":
        import v15_2_runs as r2  # installs the cached kernels; its warm() runs every kernel of the design
        r2.warm()
        print("compiled")
    else:
        sys.exit(0 if verify() else 1)
