# Demass and amplitude scans of the first-e-fold crossover (v8)

Two undisclosed factors raised by the mock referees: (a) the rounded collision conserves neither mass nor
momentum; (b) the threshold was measured at U = 1e-2 only, although U / eps_u differs 8x between formats.

## Runs

`scripts/demass_uscan.py`, host A, tsp, 9 workers, 792 rows (16 replicas each), about 1.5 core-h.  Kernel
`theory_lab.Col` with a new switch `demass` (`theory_lab.run_col`: after each step subtract K_i <m> / 36, one
rounding, <m> the column mean of m = sum_i f_i; bit-identical to the `lock_cause.py` kernel,
`tests/test_demass.py`; off by default, the `theory_lab` self-test still passes).  Raw rows:
`<data-root>/{demass_raw,uscan_raw}/runs.jsonl` (not committed).  Compact rows
`results/demass_crossover.json`, `results/u_scan.json`; tables `results/demass_crossover.md`,
`results/u_scan.md` (+ `_fit.json`); figure `results/fig_demass_uscan.{pdf,png}`.

* D: the 60 shear configurations (48 fp16, 12 bf16), plain and demass from the same initial state and seed.
  The plain fp16 rows equal the fp16 reruns of `wide_crossover.json` bit for bit (48/48); plain bf16 block-N
  rows match `second_var.json` to 1e-16.
* L: the four `lock_cause.py` configurations (U0 = 0.01, 14 e-folds), plain and demass: drift after the fit window.
* U: fixed-chi N grids, bf16 at U = 0.005 ... 0.08 and fp16 at U = 0.00125 ... 0.04 (steps of sqrt 2), plus wide
  fp16 at U <= 0.0025.  Fits use 0.3 <= chi <= 3 (bf16 15, fp16 24 configurations per U), the range of the
  60-configuration set.

## (a) Mass correction

| format | X0 plain (16-84 %) | X0 demass | X0 ratio, paired bootstrap (95 %) | paired d, [0.2, 1]: mean / median / max abs | q per format plain -> demass |
|---|---|---|---|---|---|
| fp16 | 3.26 (2.80-3.78) | 3.36 (2.84-3.87) | 1.03 (0.94-1.17) | -0.001 / -0.001 / 0.20 (7 of 48 > 3 s.e.) | 0.40 -> 0.60 |
| bf16 | 5.06 (4.69-5.41) | 5.83 (5.50-6.13) | 1.15 (1.04-1.26) | -0.083 / -0.036 / 0.19 (4 of 12 > 3 s.e.) | 0.65 -> 0.70 |

Pooled q 0.45 [0.40, 0.50] -> 0.45 [0.40, 0.55]; F = X0 bf16 / X0 fp16 1.55 (1.32-1.83) -> 1.74 (1.50-2.07).

Removing the mass offset does not remove the threshold.  It leaves fp16 unchanged and makes bf16 stagnate more
(d < 0 at 11 of 12 configurations), so the format factor grows.  This is the late-phase result of
`lock-cause.md` again: the mass offset acts as a small extra dither, not as a cause.

Drift of the plain runs (unit: ulp of the crest diagonal, 2 eps_u max|J_x| / 12; median over configurations;
"step" = rms one-step change of the column mean, "net" = net change per step over the window; "offset" =
|<m>| / 36 / crest and |<J_x>| / max|J_x| at the window end):

| set | format | lambda t | mass: step / net / offset | J_x: step / net / offset |
|---|---|---|---|---|
| D (60 configs) | fp16 | 0.2-1 (fit) | 1.24 / 0.078 / 0.36 % | 1.31 / 0.040 / 0.73 % |
| D | bf16 | 0.2-1 (fit) | 1.53 / 0.44 / 3.8 % | 1.56 / 0.11 / 3.0 % |
| L (long) | fp16 | 2-5 / 5-14 | 1.4 / 0.58 / 11 %; 4.5 / 0.87 / 55 % | 0.95 / 0.18 / 38 %; 1.4 / 0.16 / 89 % |
| L | bf16 | 2-5 / 5-14 | 8.4 / 0.43 / 109 %; 15 / 0.29 / 164 % | 2.1 / 0.31 / 57 %; 2.9 / 0.06 / 78 % |

In the fit window the drift is a random walk of about one ulp per step with a net bias of 0.04-0.4 ulp per step.
The accumulated offset stays below 4 % of the crest (bf16) and 1 % (fp16).  In the long runs the crest has decayed
by e^5 to e^14, so the offsets become comparable to it.  Demass brings the mass offset below 1e-4 of the crest.
It does not touch J_x, whose offset is the same with and without demass.  J_y drifts 5-10x less than J_x.  A
uniform J_x is orthogonal to the measured sine mode, so it does not enter beta directly.

## (b) Amplitude scan

| U / eps_u | 1.28 | 1.81 | 2.56 | 3.62 | 5.12 | 7.24 | 10.2 | 14.5 | 20.5 | 29 | 41 | 58 | 82 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X0 bf16 | 5.45 | 6.12 | 5.66 | 4.96 | 4.23 | 4.87 | 4.49 | 2.79 | 5.36 | | | | |
| X0 fp16 | | | 3.38 | 3.54 | 3.53 | 4.90 | 4.23 | 5.04 | 3.19 | 1.46 | 2.38 | 2.84 | 1.54 |

(16-84 % intervals in `results/u_scan.md`, typically +-10-20 %; wide fp16 equals fp16 within 0.17 at U <= 0.0025.)

* Overlap 2.56 <= U / eps_u <= 20.5: X0 does not depend on U in either format (pooled s = +0.02).  bf16 / fp16 =
  1.17 at equal U / eps_u (pooled fit; geometric mean of 7 matched pairs 1.16, 16-84 % 1.01-1.25).  A model with
  one A for both formats is disfavoured, ΔAIC = 6.  The U-to-U scatter of X0 (sd of ln X0 0.18 fp16, 0.24 bf16)
  matches or exceeds the configuration-bootstrap width (0.19, 0.14), so a single U gives F only to about +-25 %.
* The 1.55 at U = 1e-2 is the two formats compared at equal U.  It includes fp16 at U / eps_u = 20.5, where X0
  (3.19) sits at the low end of its overlap range.  The geometric mean of F at equal U is 1.88 (1.59-2.04).
  However, it is pulled up by fp16 at U >= 0.014, where X0 drops to 1.5-2.8.
* fp16 above U / eps_u = 20 (and both formats at chi = 0.1, near omega -> 2): configurations with beta > 0
  appear (decay faster than fp64, up to beta = +3 per replica).  The logistic model does not cover these, and they
  drive the apparent fp16 trend (d ln X0 / d ln U = -0.23 over the full range).

Conclusion (b): the format factor shrinks from about 1.6-1.9 at equal U to about 1.17 at equal U / eps_u.  It
does not collapse fully: the common-A model is disfavoured, and the overlap residual is close to the per-U
scatter.  Within the overlap X0 is flat in U, so U / eps_u is not a variable that X0 follows.  Rather, the
U = 1e-2 comparison pairs a high-U fp16 point with a mid-range bf16 point.

## Open

* The beta > 0 regime (faster-than-fp64 decay at large U / eps_u, small chi, omega near 2) is new and unexplained.
  It limits any statement above U / eps_u ~ 20 in fp16.
* The per-U X0 scatter exceeds the configuration bootstrap in bf16.  F at a single U should be quoted with the
  U-to-U scatter, not the bootstrap alone.
