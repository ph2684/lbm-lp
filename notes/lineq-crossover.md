# Linear-equilibrium crossover scan: the threshold without the u^2 terms

Question (v8, mock referees): is the LBM threshold chi* ~ sqrt(nu) set by the deterministic rounding of the
equilibrium's quadratic terms, or by the collide-stream dynamics itself?  One referee read the complete
linear-equilibrium stagnation at chi = 1.10 (chi/sqrt(nu) = 4.65) as "the no-dither baseline is not FTCS".

## Runs

`scripts/lineq_crossover.py`, 275 rows, about 0.1 core-h.  Host C (tsp job 146, 18 workers); raw
histories `<data-root>/lineq_raw/lineq_crossover.jsonl` (not committed).  A first pass of
202 rows ran on host A before the move (`<data-root>/lineq_raw/`); the host C rows agree with it
to 7e-15 in beta (polyfit round-off), so only the host C data are used.

* Linear equilibrium = `theory_lab.Col(linear=True)` (c45 = c15 = 0; bit-identical to `lock_cause.LC(quad=1)`,
  the "lin@e" switch), from the first collision.  BGK, RNE, shifted int36, column shear wave.
* Every configuration runs with both equilibria from the same dithered initial state and seed (16 replicas),
  so beta is paired replica by replica.  The full-equilibrium reruns reproduce `second_var.json` to 3.8e-15
  and the wide_crossover fp16 rerun replica by replica (48 / 48).
* S60: the 60 shear configurations of Appendix B (48 fp16 incl. the U scans 0.0025 ... 0.04, 12 bf16), NE = 2,
  window [0.2, 1].  EXT: N scans at fixed chi (U = 0.01), fp16 chi in {1.5, 2, 10, 30, 100}, bf16 in
  {1.5, 2, 3, 10, 30}.  TRT: linear only, omega = 1.5, N = 8 ... 128 (finer near the threshold),
  sigma_m in {0.1, 0.5, 1.0}.
* fp64 reference: each run against its own-equilibrium fp64 run, as asked.  For this flow the two are the same:
  the u^2 terms are even in c_x and cancel from J_x of a shear wave u_x(y), so the exact decay rates agree to
  1e-14 (97 configurations).  The linear equilibrium changes only what is rounded.

## Result (`results/lineq_crossover.md`, figure `results/fig_lineq_crossover.{pdf,png}`)

Crossover fit beta = -1/(1 + (x/X0)^p), x = chi / nu^q, q on the unrestricted grid, S60 + EXT rows:

| equilibrium | prec | n | q (95 % LR) | q boot 16-84 % | rms at q | rms q = 1/2 | rms q = 0 | chi* at omega = 1.5 | chi* (q = 0) |
|---|---|---|---|---|---|---|---|---|---|
| full | fp16 | 71 | 0.45 [0.40, 0.50] | 0.30-0.75 | 0.066 | 0.067 | 0.121 | 0.77 | 0.46 |
| full | bf16 | 26 | 0.45 [0.35, 0.50] | 0.35-0.50 | 0.107 | 0.109 | 0.199 | 1.06 | 0.78 |
| linear | fp16 | 71 | 0.30 [0.30, 0.30] | 0.25-0.35 | 0.140 | 0.192 | 0.337 | 2.44 | 1.59 |
| linear | bf16 | 26 | 0.20 [0.20, 0.25] | 0.15-0.25 | 0.085 | 0.189 | 0.165 | 1.93 | 1.81 |

S60 only: full fp16 q = 0.40, bf16 0.65 (12 rows); linear fp16 0.30, bf16 0.20.  X0(1/2): full 3.26 / 4.53,
linear 14.0 / 9.9 (fp16 / bf16).

Model-free check, N scans at fixed chi (U = 0.01): nu* where beta crosses -1/2.  Linear fp16: chi = 1, 1.5, 2
at nu* = 0.0028, 0.0113, 0.0283 (local q 0.29, 0.31); chi = 3 is above threshold at every nu (<= 0.15).
Linear bf16: chi = 1.5, 2 at nu* = 0.014, 0.080 (local q 0.17).  Full at chi = 1: nu* = 0.071 (fp16), 0.032
(bf16); at chi >= 1.5 full is above threshold at every nu of the grid.

Paired beta, linear - full (window [0.2, 1]): S60 fp16 mean -0.48 (40 / 48 below -3 s.e.), bf16 -0.34
(11 / 12); one configuration per format set above +3 s.e.  The linear runs freeze exactly (amplitude constant)
in 90 / 768 (fp16) and 76 / 192 (bf16) replicas, the full runs in 0 and 1.  Linear beta is as independent of U
as the full one (fp16 U scans 0.0025 ... 0.04 at (32, 1.8): -0.94 ... -0.995; at (16, 1.95): -0.13 ... -0.33,
not monotone in U).

TRT, linear, omega = 1.5: chi* = 1.66 / 2.30 / 2.10 (fp16) and 1.57 / 1.99 / 1.87 (bf16) for sigma_m = 0.1 /
0.5 / 1.0, steps (p at the grid edge 6).  Full equilibrium (block decouple): 0.38 / 0.60 / 0.83 and
0.57 / 1.17 / 1.48.  The odd rate moves the linear threshold by at most 1.4x and not monotonically, against
2.1-2.6x with the full equilibrium.

## Answer

* The threshold still scales with nu without the u^2 terms: q = 0.30 (fp16) and 0.20 (bf16) > 0, confirmed by
  the model-free fixed-chi crossings (local q 0.17-0.31).  So the nu dependence is not created by the rounding
  of the quadratic terms alone; it is weaker than with them (0.45).
* Without the u^2 terms the scheme stagnates much longer: chi* = 1.6-2.4 (2-5x above the FTCS bracket
  0.3-0.7, and 1.8-3.2x above the full equilibrium at omega = 1.5), with a step (p = 6) rather than the smooth
  crossover, and fp16 / bf16 nearly coincide on chi (format factor about 1, versus 1.3-1.6 with u^2 terms).
  The linear-equilibrium LBM is therefore not an FTCS-like baseline either: its threshold in chi is higher
  and nu-dependent.
* What the u^2 terms do: they lower chi* by a factor 2-5 (fp16: 2.9x at nu = 0.1, 5x at nu = 0.002 from the
  fits), steepen q from 0.2-0.3 to 0.45, smooth the step, and carry the TRT sensitivity and the format
  factor.  Read with the referee's reject scenario: the rounding of the equilibrium does shape the threshold
  strongly, but a nu-dependent threshold survives without it, from the collide-stream dynamics.

## Caveats

* The linear fits are poor (rms 0.14 fp16): the transition is a step whose position depends on nu with
  scatter; q of the linear set rests largely on the omega > 1.9 configurations.  bf16 has 26 rows.
* The initial state carries the full-equilibrium u^2 terms (shared with the paired run); they relax in a few
  steps and do not enter u_x.
* Exact freezing is common with the linear equilibrium (lock_cause: periodic orbits); beta = -1 there is a lock,
  not a slow decay.
