# Counterexamples to the kinetic-relaxation claim: a hostile referee's computations (tests A-F)

Script `scripts/counterexamples.py` (sub-commands selftest, predict, run, compact, analyse, figure; analysis in
`scripts/counterexamples_analysis.py`, figures in `scripts/counterexamples_figures.py`).  Registration:
`notes/counterexamples-prereg.md`, commit dc99bbf ("Register counterexamples A-F"), pushed before any run.  Tables
`results/counterexamples_{A..F}.{md,json}`, predictions `results/counterexamples_pred{,_A,_C,_D,_E,_F}.*`, runs
`results/counterexamples_runs.jsonl.gz`, figures `results/fig_counterexamples_{A..F}.{pdf,png}`, self-test
`results/counterexamples_selftest.log`.  Reference: main at ccd4554.  Notation as the prereg: Kn = 1/omega - 1/2 =
3 nu, chi = nu k^2 / eps, kappa_eff = Var(beta) N chi / (1.5 eps), chi50 = the RtN beta = -1/2 threshold of a dense N
scan at fixed rates.

## 0. Setup and deviations

* **Kernels.** `theory_lab.run_col` gained an `sr` switch; `ftcs_control._ftcs` gained modes 3 (w) and 4 (s6) and an
  optional `c0`; `sr_law.Model` takes an optional collision matrix.  Default paths are bit-identical
  (`theory_lab.selftest`, `sr_law selftest`, `ftcs_control --check` pass on host B; log in
  `results/counterexamples_selftest.log`).  New: D1Q3 kernel, TRT matrix `trt_C` (equal to the kernel's Jacobian),
  2D wrapper (bit-identical to the column when all columns are identical), generic SR predictor (within 10 % of
  `sr_law.predict_point`).
* **Deviation 1 (FTCS w, found in the first A run).**  The w kernel rounded c0 = 1 - 2 nu in the stepping format, so
  the fp64 companion used an unrounded c0 and beta measured the coefficient, not round-off.  Fixed (c0 is a stored
  coefficient, rounded once in the format, used by both runs); every w point of A and B was rerun with the fix.
* **Deviation 2 (FTCS w, post hoc).**  Even with a consistent companion the non-delta form is not a consistent
  solver at small chi: the stored fl(1 - 2 nu) changes the per-step decrement by a constant of order eps, which
  exceeds nu k_h^2 = chi eps when chi is small.  The scheme's own decrement / the nominal one is 0.17-18 (and
  negative, i.e. growth, at 3 points) on the A design, 1.14-2.2 (fp16) and about 4 (bf16) on the B design.  A w
  point is analysed only where that ratio lies in 0.8-1.25 (18 of 34 A points), with chi taken from the scheme's
  decrement; the B w rung is not interpretable (the ratio varies with N along the scan) and is excluded.  Not
  registered.
* **Concurrency.** For two minutes a C run shared host B with B (8 workers); it was killed and requeued; a cut line in
  the raw file is skipped by the loader and the point rerun.

## 1. Test A: finite differences under SR

Tables `results/counterexamples_A.md`; figure `results/fig_counterexamples_A.{pdf,png}`.  226 SR points, 64 replicas.

* **Question.** At fixed chi, does the FTCS SR scatter depend on Kn, as the LBM's kappa = c / (Kn + 1/2)^2 does
  (slope s = d ln kappa / d ln(Kn + 1/2) = -2)?
* **Theory check (registered: >= 80 % within 0.8-1.25).**
  * FTCS d: sd / sd_pred gm 1.026 (fp16) and 1.029 (bf16); 92 % and 97 % within 0.8-1.25.  PASS.
  * FTCS a: 0.999 / 1.048; 94 % / 81 %.  PASS.
  * FTCS w (valid points only): 1.049 / 1.031; 100 % / 88 %.  PASS.
  * D1Q3: 0.971 / 0.965; 98 % / 92 %.  PASS.
  * The sampled-kick theory, built for the LBM, predicts the SR scatter of all four schemes without a constant.
* **Kn dependence at fixed chi** (slope s per line, fp16 / bf16, 95 %):
  * FTCS d: chi 0.03: +1.81 (1.46-2.14) / +1.52 (1.20-1.87), kappa 0.04-0.08 at Kn 0.01 rising to 0.33-0.42 at
    Kn 1; chi 0.3: -0.10 (-0.40-0.21) / -0.03 (-0.39-0.34); chi 3: -0.02 / -0.09.  Pooled +0.565 (0.42-0.71).
    * As predicted (+1.93 / +1.99 at chi 0.03, about 0 above).  Mechanism: at small chi and large N the second
      difference is a few ulp, the update is quantised, and the SR variance of u + m is of order nu, not chi.  It is
      an N effect at fixed chi (block AN follows the prediction too).
  * FTCS a: the same pattern; pooled +0.684 (0.53-0.85).
  * FTCS w (valid points): -0.18 (fp16 chi 0.3), -0.01 (chi 3), -0.48 (-1.07-0.06, bf16 chi 3); pooled -0.17
    (-0.47-0.11).
  * D1Q3: -2.05, -2.28, -1.92 (fp16), -1.66, -1.91, -1.21 (bf16); pooled -1.89 (-2.04 to -1.72), against the LBM's
    -2.  kappa 5-9 at Kn 0.01, 0.7-0.9 at Kn 1 (c ≈ 1.6-2, against 3 for D2Q9).
* **Verdict.**
  * (S3) literal, "c_FD independent of Kn": **narrowed**.  It holds for chi >= 0.3 (FTCS d, a, w).  At chi = 0.03
    FTCS d and a depend on Kn by a factor 4-10 over 0.01 <= Kn <= 1, through N.
  * (S3) "opposite direction": **survives**.  No FD form has the LBM's sign: d and a have the opposite sign (s > 0,
    pooled intervals exclude 0 and -1), w has none.
  * "Kinetic": **supported**.  The minimal kinetic scheme for the linear PDE (D1Q3, BGK, no quadratic term, no D2Q9
    moments) carries the LBM's omega^2 (s = -1.89, interval inside -2.04 to -1.72).  Under SR the Kn dependence
    belongs to the kinetic relaxation, not to the D2Q9 arithmetic.

## 2. Test B: the factor two at omega = 1

Tables `results/counterexamples_B.md`; figure `results/fig_counterexamples_B.{pdf,png}`.  RtN, U = 0.01, 16
replicas; omega = 1: every integer N with 0.4 <= chi <= 3.5 (121 runs fp16, 43 bf16 per scheme).

* **The ladder at omega = 1** (chi50, run 95 %; f = chi50 / chi50(FTCS d)):

  | rung | fp16 chi50 | f | bf16 chi50 | f |
  |---|---|---|---|---|
  | FTCS d (delta form) | 0.714 (0.70-0.73) | 1 | 0.723 (0.71-0.74) | 1 |
  | FTCS a (naive second difference) | 0.714 | 1.00 (0.98-1.03) | 0.750 | 1.04 (0.98-1.09) |
  | FTCS s6 (integer-scaled sum, one division) | 1.11 | 1.55 (1.51-1.58) | 1.04 | 1.44 (1.38-1.59) |
  | D1Q3 at omega = 1 (rounded populations, sum, division) | 1.63 | 2.28 (2.23-2.34) | 1.59 | 2.20 (2.10-2.52) |
  | D2Q9 linear equilibrium | 2.25 | 3.16 (3.08-3.24) | 1.96 | 2.72 (2.51-2.89) |
  | D2Q9 split order | 1.53 | 2.14 (2.09-2.33) | 1.73 | 2.40 (2.20-2.55) |
  | D2Q9 standard (Horner) | 1.44 | 2.01 (1.96-2.06) | 1.45 | 2.01 (1.89-2.17) |

  * The FTCS values reproduce `results/short_tests_t2` (0.714 / 0.723) and the D2Q9 value reproduces
    `results/intmap_band` at U = 0.01 (1.455 / 1.437) with this estimator.
* **Reading against the registered criteria.**
  * Reproduced: f(D2Q9 standard) = 2.01 in both formats (criterion 1.7-2.3).
  * Not the quadratic term: removing it raises f to 2.7-3.2 (criterion for "quadratic term": <= 1.3).
  * The population/moment representation: f(D2Q9 linear) >= 1.6 and f(D1Q3) = 2.2-2.3 >= 1.6 in both formats.
    That is the registered outcome "produced by the population / moment representation".
  * Not the moment sum and division alone: f(s6) = 1.44-1.55 < 1.6.  The sum-and-divide arithmetic gives about half
    the factor in ln (ln 1.5 / ln 2.2 ≈ 0.5); rounding the populations fl(24 u), fl(6 u) gives the rest.
  * The quadratic term lowers the factor (3.2 -> 2.0 fp16; 2.7 -> 2.0 bf16).
* **B2: off omega = 1** (chi50 at omega 1, 1.2, 1.5, 1.9; q = OLS slope on ln Kn):
  * D1Q3: fp16 1.63, 1.94, 1.89, 1.22, q = 0.13 (0.06-0.17); bf16 1.59, 1.89, 1.80, 1.18, q = 0.13 (-0.29-0.17).
  * D2Q9 linear: fp16 2.25, 2.23, 2.40, 1.45, q = 0.16 (0.11-0.22); bf16 1.96, 2.20, 2.23, 1.30, q = 0.16 (-0.11-0.21).
  * D2Q9 standard: fp16 1.44, 1.42, 0.39, <= 0.135, q = 1.27 (0.92-1.87) from omega 1-1.5; bf16 1.45, 1.71, 0.92,
    0.44, q = 0.45 (0.42-0.48).
    * Correction to the interim report (q = 0.85 fp16): the omega 1.9 value 0.135 is the lower edge of the logistic
      grid (ln chi >= -2), i.e. a bound; it is now reported as such and left out of q.
  * The registered D1Q3 thresholds (>= 0.2: a linear kinetic scheme has the RtN dependence; <= 0.1: it needs the
    D2Q9 arithmetic) are both missed: q = 0.13 lies between them.  The D1Q3 threshold is non-monotone (it rises
    from omega 1 to 1.2-1.5 and falls only at 1.9).
  * The strong RtN Kn dependence appears only with the quadratic term: at omega 1.9 the standard scheme stalls
    below chi 0.14 (fp16) / 0.44 (bf16), the linear and D1Q3 schemes at 1.2-1.45.
* **Verdict.**
  * (R2) as a number survives: 2.0 in both formats.
  * (R2) as evidence for kinetic relaxation **falls**.  At omega = 1 the factor is produced by writing the 1:4:1
    update with rounded integer-scaled populations and a rounded moment sum (D1Q3: 2.2-2.3); the quadratic term
    reduces it and no non-equilibrium survives the collision.  The sentence the manuscript may keep: "At omega = 1,
    where the LBM update is exactly the 1:4:1 FTCS update, the LBM still needs about twice the chi of the
    first-difference FTCS (2.0); the factor comes from the population representation (integer-scaled populations
    rounded, summed and divided), not from relaxation, and a three-population D1Q3 shows it too (2.2-2.3)."
  * (R1) "kinetic" for RtN: **narrowed**.  A linear kinetic scheme (D1Q3) has only a weak, non-monotone RtN Kn
    dependence (q = 0.13); the strong rule (q 0.45-0.85 here) needs the rounded quadratic equilibrium term, as R3
    already says.  Under RtN the Kn dependence is therefore a property of the kinetic scheme's equilibrium
    arithmetic, not of the relaxation as such.

## 5. Test E: background state

Tables `results/counterexamples_E.md`; figure `results/fig_counterexamples_E.{pdf,png}`.  Column, wave U = 0.01;
RtN chi50 per omega (0.1 <= chi <= 20); SR at omega 1.5, chi 0.3, 64 replicas.  "<min": every run of the scan has
beta > -1/2 (no stall for chi >= 0.1); "<= 0.135": the crossing lies on the lower edge of the logistic grid.

* **SR (registered: >= 80 % of points within 0.8-1.25).** 12 of 14 (86 %): PASS.  Outside: bf16 U0x = 10U 0.76
  (kappa measured 1400 against 2850 predicted), bf16 rho0 = 1.1 0.85.
  * kappa / kappa_rest measured: U0x = U 5.3-6.5; U0x = 10U 196-424; U0y = U 0.86-0.93; U0y = 10U 12.5-17;
    rho0 = 1.01 1.03-1.09; rho0 = 1.1 2.6-3.7.
  * So the SR error is not independent of amplitude in general: it is set by the ratio of the wave to the stored
    background.  A cross flow ten times the wave makes sd(beta) 15-20 times larger (bf16: 0.79 at chi 0.3, a
    useless run).  The sampled-kick theory predicts this without change.
* **RtN chi50 (omega 1.2 / 1.5 / 1.9; q = slope on ln Kn).**

  | case | fp16 | bf16 |
  |---|---|---|
  | rest | 1.37 / 0.44 / <= 0.135 | 1.53 / 0.91 / 0.44, q 0.47 (0.43-0.52) |
  | U0x = U | 2.52 / 0.54 / <= 0.135 | 2.75 / 1.40 / 0.48, q 0.66 (0.33-1.01) |
  | U0x = 10U | > 7.4 / >= 7.39 / 4.06 | > 7.4 / > 7.4 / 1.24 (0.34-4.6) |
  | U0y = U (advected) | <min / <min / <min | 1.37 / 0.37 / 0.22, q 0.64 (0.59-0.68) |
  | U0y = 10U | <min / <= 0.135 / <= 0.135 | <min / 0.15 / <min |
  | rho0 = 1.01 | 2.37 / 1.87 / 0.22, q 0.99 (0.32-1.26) | 1.78 / 1.38 / 1.27, q 0.12 (0.04-0.27) |
  | rho0 = 1.1 | 1.27 / <= 0.135 / <min | 1.47 / <min / 0.16 |

* **Reading.**
  * A mean flow along the wave vector removes the stagnation in fp16 (no stall anywhere for chi >= 0.1 at U0 = U)
    and lowers it in bf16 (factor 0.4-0.9).  The wave travels across the grid, so the rounding pattern is not
    stationary at a node.
  * A cross flow (U0 along x) raises the threshold: x1.5-1.8 at U0 = U (omega 1.2), beyond the scan (> 7, x5) at
    U0 = 10U; the Kn dependence at U0 = 10U is reduced to what the scan can resolve.
  * A density offset of 1 % changes the Kn dependence: bf16 q drops from 0.47 to 0.12 (intervals do not overlap),
    fp16 thresholds rise x1.7-4.
  * A 10 % offset makes the threshold non-monotone in Kn (bf16 1.47 / no stall / 0.16; fp16 1.27 / <= 0.135 / no
    stall).
* **Verdict: the RtN part of the claim must be narrowed** (registered: q within 0.2 of rest or overlapping, and chi50
  increasing with Kn).  It fails for U0y (fp16: no threshold at all), rho0 = 1.01 bf16 (q 0.12 against 0.47,
  disjoint), rho0 = 1.1 (non-monotone) and U0x = 10U (out of range).  It holds roughly for a cross flow equal to the
  wave (bf16 q 0.66, interval overlapping rest; fp16 same pattern, thresholds x1.2-1.8).
  * The threshold rule chi* ≈ X0 Kn^q, and the size of its Kn dependence, is a result for a wave on a fluid at rest
    (with shifted storage, rho = 1 exactly).  With a background the threshold is set by the ratio of the wave to the
    background in the stored populations and by whether the pattern moves; it can rise by x5, vanish, or lose its Kn
    dependence.
  * The SR law survives a background with kappa computed at the background state; "independent of amplitude" must
    read "independent of U at rest, set by the wave-to-background ratio otherwise".

## 6. Test F: a second mode

Tables `results/counterexamples_F.md`; figure `results/fig_counterexamples_F.{pdf,png}`.  Column, slow mode U1 = 0.01
sin(ky) plus U2 sin(m k y); beta of the slow mode.  Reference: the single mode on the same design (test E 'rest').

* **SR (registered: >= 5 of 6 within 0.8-1.25).** 6 of 6 (0.91-1.15): PASS.  As predicted, the fast mode's early kicks
  (kappa up to x80 before 0.2 decay times) do not enter sd(beta), which sees only the increments in the window.
* **RtN chi50 ratio two modes / single** (34 of 51 cells estimable; the others are bounds: fp16 omega 1.9 lies below
  the scan, bf16 m = 8 needs N >= 32 where every run stalls):
  * m = 3: U2/U1 = 10: 0.39 (0.34-0.42) fp16 and 0.36 (0.31-0.40) bf16 at omega 1.2; 0.18 (0.14-0.24) bf16 at 1.5;
    fp16 at 1.5 drops from 0.44 to <= 0.135.  U2/U1 = 1: 0.85 (0.71-0.96) and 0.83 (0.68-0.99) at 1.2, 0.45 / 0.51
    at 1.5.  U2/U1 = 0.1: 0.95-1.04.
  * m = 8 (fp16): 0.98-1.11 at every ratio.
  * m = N/4 (wavelength 4): fp16 0.98-1.08; bf16 0.96-1.04 at omega 1.2 but 0.79 (0.72-0.87) at 1.9 (ratio 1) and
    0.74 / 0.66 at 1.5 / 1.9 (ratio 10).
  * 8 of 34 cells (24 %) lie outside 0.8-1.25 with intervals excluding 1, all below (stagnation relieved).
* **Verdict: narrowed** (registered: >= 20 % of cells outside).  The RtN threshold is a single-mode result.  A second
  mode of comparable or larger amplitude at a modest wavenumber (3 k) lowers the slow mode's threshold by a factor
  1.2-5 (it dithers the slow mode while it lives, and at 3 k it lives a ninth of the slow decay time, i.e. into the
  window); fast modes (8 k, wavelength 4) that die before the window leave it unchanged in fp16, and a large
  wavelength-4 mode still lowers it by 25-35 % in bf16.  The practical statements derived from the rule (safe chi for
  a given Kn) apply to a single resolved mode on a quiet state; in a flow with broadband content the stagnation
  threshold of a mode is lower, and set by the other modes' amplitudes.

## 3. Test C: kinetic relaxation or viscosity (TRT)

Tables `results/counterexamples_C.md`; figure `results/fig_counterexamples_C.{pdf,png}`.  omega+ (even, sets nu) x
omega- (odd, free) in {1.2, 1.5, 1.9}^2.

* **SR (33 points, 64 replicas).**
  * Theory check: sd / sd_pred gm 0.998, 100 % within 0.8-1.25 (registered >= 80 %): PASS.
  * Fit kappa = c omega+^a omega-^b: measured a = +0.01, b = +1.76; predicted a = -0.06, b = +1.94.
  * At fixed viscosity, changing the odd rate from 1.2 to 1.9 multiplies kappa by 2-3; at fixed odd rate, changing
    the viscosity over the same range leaves it unchanged.
  * **Verdict (SR): "free rate only".**  The omega^2 of BGK is the odd relaxation rate squared: equilibrium-side
    errors reach J and the odd ghost with weight omega-.  It is not a viscosity effect at all.
* **RtN chi50** (rows omega+, columns omega-):
  * fp16: 1.40, 1.03, 0.185 / 0.60, 0.41, 0.215 / 0.163, <= 0.135, <= 0.135.  ln-spans along omega- at fixed omega+:
    2.02 (1.80-2.44), 1.03 (0.44-1.76), (bounds); along omega+ at fixed omega-: 2.15 (1.53-2.51), 0.91 (0.54-1.46),
    0.15 (0.01-0.69).  Additive effects: omega+ 1.37, omega- 1.18.
  * bf16: 1.63, 1.21, 0.273 / 1.18, 0.92, 0.53 / 0.70, 0.65, 0.43.  Spans along omega-: 1.79 (1.71-1.89), 0.80
    (0.61-0.96), 0.48 (0.41-0.66); along omega+: 0.85 (0.70-0.95), 0.61 (0.41-0.73), 0.66 (0.56-0.75).  Additive
    effects: omega+ 0.35, omega- 1.02.
  * **Verdict (RtN): "both rates".**  Every span interval excludes 0 except fp16 along omega+ at omega- = 1.9.  At
    fixed viscosity the odd rate alone moves the threshold by x6 (fp16 and bf16, omega+ = 1.2); in bf16 the odd rate
    carries three times the effect of the viscosity.
* **Overall: narrowed (the name, not the existence).**  The dependence is not a viscosity effect.  Under SR it
  belongs to the odd (free) relaxation rate alone; under RtN to both rates, mostly the odd one in bf16.  "Kinetic
  relaxation (Kn_Delta)" is right for BGK, where one rate is both, but the manuscript should say which rate:
  "the relaxation rate of the odd non-equilibrium moments (in BGK the same number as Kn_Delta)".

## 7. Test H: rounding toward zero

Registered as the dated addendum (commit d1bac4e) before any H run.  Tables `results/counterexamples_H.md`; figure
`results/fig_counterexamples_H.{pdf,png}`.  136 runs, 8 replicas (fp32 4), about 0.15 core-h.

* **Inputs said explicitly.**  The per-operation count (`rz_theory.work`) measures every op's shrink and exact fraction
  on the RZ trajectory; it decomposes a measured single-step bias.  The point predictor is that single-step bias at
  each design point.  Neither is an a-priori number.
* **H1 count against the runs** (registered: within 0.9-1.1 at >= 80 % of evaluated points).
  * First passage (48 points with predicted beta < 3): 83 %, gm 1.02.  PASS.
  * Window fit (26 points with predicted beta in 0.01-0.5): 77 %, gm 1.05.  FAIL narrowly.
  * The two estimators agree: c_w / c_1 within 10 % at 26 of 26 (gm 1.01).
* **H1/H4 form of c(omega)** (window estimator; fp32 has beta 0.015-0.045 at every omega):
  * fp32: c = 4.58, 6.21, 9.71, 13.4 at omega 0.6, 1.0, 1.5, 1.9.  c / omega = 6.21-7.64 (±12 %): the proportional law
    FAILS (registered ±10 %).  B = (c - kappa_post) / omega = 6.21-6.71 (±4 %): the affine law HOLDS, over a factor 3.2
    in omega.
  * fp16 (omega 0.6-1.5): c / omega ±15 %, B 6.16-7.42 (±10 %, at the limit).  bf16 (omega 0.6-1.2, 1-3 points per
    omega, N 8-16): c / omega ±18 %, B 6.33-7.84 (±12 %, FAIL).  In 16 bits B rises by 15-20 % towards omega = 0.6 at
    the small N that small beta forces; fp32 at large N does not show it.
  * Why not proportional: kappa_post, the shrink of the post-collision store, vanishes at omega = 1 (the store is
    G_eq exactly) and is 0.35-0.75 elsewhere.
* **H4 format independence** (registered: fp32 within 10 % of 16-bit at the same omega): fp32 / fp16 = 0.92 (omega 0.6),
  0.93 (1.0), 1.01 (1.5).  PASS.
* **H2 FTCS d under RZ.**
  * c_FD = 0.42-0.83 on every line, against the LBM's 4.6-13.4: 4-17 % of the LBM value at the same Kn.
  * Slope d ln c_FD / d ln(Kn + 1/2): +0.07, +0.64, +0.09 (fp16), +0.16, +0.18 (bf16); pooled +0.21; the LBM's is
    about -0.9.  Registered criteria (below 0.2 c_LBM; pooled slope in -0.5 ... +0.5): PASS.
  * The point predictor overestimates c_FD by 9 % (gm 0.91; 19-25 % of points within 10 %).
* **H3 equilibrium form** (measured c_form / c_horner; predicted in brackets):
  * split: 0.80-0.95 (0.80-0.89); linear: 0.75-0.84 (0.55-0.78).
  * Registered: within 10 % of the prediction.  Split mostly yes; linear no (the predictor puts the linear effect at
    22-45 %, the runs at 16-25 %).  53 % (window) and 61 % (passage) of points within 10 %: FAIL.
  * Size: removing or reordering the quadratic term changes the RZ bias by 10-25 %, i.e. tens of per cent, the
    first-moment analogue of the operation count; under SR the same change moves the scatter by a few per cent
    (`notes/sr-law.md` §7.1).
* **Verdicts.**
  * "beta = c / chi with c = kappa_post + B omega": **survives** in the affine form down to omega = 0.6 (fp32 ±4 %,
    fp16 ±10 %), **must be narrowed** from any proportional reading (c ∝ omega fails by ±12-18 %), and B is known to
    ±10 % in 16 bits at small N.
  * "unlike finite differences" under RZ: **survives** (c_FD small and without the LBM's Kn trend).
  * The count is a decomposition of a measured single-step bias, good to a few per cent on the D2Q9 standard form
    (passage) but not on the linear form (it overstates the change by up to x2) or on FTCS (9 % high).

## 4. Test D: geometry

Tables `results/counterexamples_D.md`; figure `results/fig_counterexamples_D.{pdf,png}`.  Design cut registered before
any D result (2D cost x6): <= 15 N per scan, 4 replicas in 2D RtN, 16 in 2D SR.  About 7.5 core-h (plus 2.1 for
the stopped first attempt).

* **(i) 2D axis wave, every node dithered independently.**
  * SR (registered: >= 5 of 6 within 0.8-1.25 of sd_col(pred) / sqrt(N)): measured / predicted = 0.95 (fp16 omega
    1.2), 0.82 (1.5), 1.02 (1.9); 0.95, 0.97, 0.91 (bf16).  6 of 6: PASS.  The column law carries over with N -> N^2,
    with the same omega factor: sd ∝ 1/N at fixed chi (the Croci-Giles "essentially O(u)" in 2D).  The column runs at
    the same points: 0.88-1.20.
  * RtN chi50 (column / 2D on the same N lists):
    * fp16: omega 1.5: 0.67 (0.65-0.69) / no stall for chi >= 0.1; omega 1.9: <= 0.135 / no stall.
    * bf16: omega 1.2: 1.51 / 0.556; 1.5: 0.88 / 0.354; 1.9: 0.46 / 0.301.  2D / column = 0.37 (0.08-0.46), 0.40
      (0.19-0.56), 0.65 (0.52-0.92).  q = 0.44 (0.39-0.90) column, 0.21 (0.06-0.32) 2D.
  * Registered damage criterion (q below half the column's with an interval excluding the column's q): met in bf16
    (0.21 < 0.22, upper limit 0.32 below the column's 0.44).  In fp16 the 2D wave does not stall at all in the scanned
    range at omega 1.5 and 1.9, where the column stalls below chi 0.67.
  * The registered falsification rule (q interval containing 0 in both formats) is not met: bf16 keeps a Kn dependence
    (q 0.21, interval excluding 0); in fp16 there is no threshold to fit.
* **(ii) Oblique waves (bf16 at omega 1.2, 1.5, 1.9; fp16 at 1.9).**
  * RtN: k = (1, 1): no stall at omega 1.2, <= 0.135 at 1.5, 0.144 at 1.9; k = (1, 2): no stall at 1.2 and 1.5,
    <= 0.135 at 1.9; fp16 omega 1.9: no stall for either.  The stagnation of the one-column threshold is essentially
    absent for oblique waves within chi >= 0.1.
  * SR (registered: within 0.67-1.5 at >= 5 of 6, isotropic extension): (1, 1) 0.66, 0.75, 0.63; (1, 2) 1.07, 0.65,
    0.92 (omega 1.2, 1.5, 1.9).  3 of 6: FAIL.  The oblique scatter is 25-37 % below the isotropic estimate at four
    points; the omega ordering is preserved (sd rises with omega in both orientations).
* **Verdict.**
  * SR: **survives** in 2D for the axis wave (6/6); the isotropic extension to oblique waves is **narrowed** (kappa
    is anisotropic, 0.4-0.6 of the axis value along the diagonal, ordering in omega kept).
  * RtN: **must be narrowed, severely** (registered damage criterion met).  The stagnation threshold rule is a
    property of the one-column geometry, in which every row of the domain is the same column and the rounding
    errors are coherent across x.  With independently dithered nodes the threshold falls 1.5-2.7 times and q halves
    (bf16), or the stagnation disappears from the scanned range (fp16 axis wave, every oblique wave).  The rule may be
    stated only as "for the one-dimensional (x-invariant) shear wave"; a 2D or 3D statement of the RtN Kn dependence
    is not supported.

## 7b. Test R: rotation and reflection with the order of the sums unchanged

Registered as a dated addendum (commit 324eca7) before any R run.  Tables `results/counterexamples_R.md`; figure
`results/fig_counterexamples_R.{pdf,png}`.  444 runs, about 4 core-h (the estimate of 1.4 was low by x3: the Fast
kernel with its full-replica companion costs more than the theory_lab column).

* **Design in one line.** The column wave u_x(y), the wave rotated by 90 degrees (u_y(x) on NX = N, NY = 1) and the wave
  reflected (y -> -y) start from the same dithered state, mapped exactly, and are stepped by the same kernel
  (`lbmlp.fast`) with the same index order of every sum.  A paired difference is therefore the order of operations
  alone.
* **R4 (control).** Stepped in the correspondingly permuted index order, the rotated and the reflected wave are
  bit-identical to the column, population for population, in both formats.  In the kernel's own order 411-432 of 432
  populations differ after 200 RNE steps; in fp64 the three agree to 1e-15.  The kernel is therefore not
  rotation-symmetric bit for bit, and any difference below is the order of the sums.
* **R1 / R5 (RtN chi50; ratio to the column, 95 %).**
  * Rotated: fp16 0.96 (0.73-1.33) at omega 1.2, 0.71 (0.26-2.43) at 1.5; bf16 1.04 (0.82-1.17), 0.95 (0.68-1.39),
    1.04 (0.92-1.19).
  * Reflected: fp16 0.99 (0.77-1.38), 1.11 (0.47-3.06); bf16 1.01 (0.91-1.13), 1.01 (0.70-1.45), 1.04 (0.93-1.19).
  * fp16 at omega 1.9: all three below the scan floor (<= 0.135).
  * Every interval contains 1; none of the 10 estimable ratios lies outside 0.8-1.25 with an interval excluding 1
    (registered falsifier: >= 2 of 6 per transformation).  PASS.
  * Paired beta per configuration: median |d beta| 0-0.05, maximum 0.08-0.49.  The large values sit at fp16 omega 1.9,
    where the configurations lie below the threshold and beta of either run is near its sharp step.  0-21 % of the
    configurations differ by more than 2 se of the replica scatter.  This is the size of the realisation scatter
    from new seeds (`notes/v10-short-tests.md`: per-configuration sd 0.01-0.08), so the order of the sums acts as
    another realisation of the rounding, not as a systematic shift.
* **R2 (SR, sd_rot / sd_col).** 1.01, 1.09, 1.30 (fp16 omega 1.2, 1.5, 1.9); 0.96, 1.14, 0.84 (bf16); predicted
  0.95-1.03.
  * Registered: 0.85-1.18 at >= 5 of 6.  4 of 6: FAIL.  The two misses are at omega 1.9, in opposite directions
    (1.30 fp16, 0.84 bf16), and at both the 95 % intervals of the two sds overlap.
  * With 64 independent replicas each, the ratio of two sds has a 95 % range of about ±25 %; the registered ±15 %
    was tighter than the statistics allow.  This was not foreseen at registration.  No systematic rotation effect on
    the SR scatter is resolved; one larger than about 25 % at a single point is excluded.
* **R3 (RZ, c_rot / c_col, fp16).** 0.99, 1.00, 0.98 (first passage), 0.98, 1.00, 0.97 (window).  Registered:
  0.97-1.03 at 3 of 3.  PASS.  The single-step bias predicts 1.000-1.004.
* **Verdict: survives.**  Rotating or reflecting the wave with the order of the sums unchanged changes the RtN
  threshold by 0.71-1.11 (every interval containing 1), the SR scatter by 0.84-1.30 (no consistent sign, within the
  two-sd statistics), and the RZ bias by 0-3 %.  The rounded kernel is not rotation-symmetric bit for bit (R4), but
  the asymmetry acts as a different realisation of the rounding, not as a systematic change of the error.

## 8. Verdicts

| test | verdict | deciding numbers |
|---|---|---|
| A, FD under SR | survives (contrast), narrowed (literal "c_FD independent of Kn": chi >= 0.3 only) | FTCS d pooled s = +0.57 (0.42-0.71), w -0.17; D1Q3 -1.89 (-2.04 to -1.72) against LBM -2 |
| B, omega = 1 factor | number survives (2.01); kinetic reading falls; RtN "kinetic" narrowed | D1Q3 2.20-2.28, linear D2Q9 2.72-3.16, s6 1.44-1.55; D1Q3 q 0.13 |
| C, TRT | narrowed (name): SR = odd rate only; RtN = both rates | kappa ∝ omega+^0.01 omega-^1.76; RtN spans along omega- up to 2.0 (ln) at fixed nu |
| D, geometry | SR survives (axis 6/6; oblique narrowed 3/6); RtN rule narrowed severely to the 1D (x-invariant) wave | 2D bf16 chi50 x0.37-0.65, q 0.44 -> 0.21; fp16 2D and every oblique wave: no stall for chi >= 0.1 |
| E, background | RtN rule narrowed to a wave at rest; SR law survives with kappa at the background | U0y: no stall (fp16); rho0 1.01: bf16 q 0.47 -> 0.12; SR 12/14 |
| F, second mode | RtN threshold narrowed to a single mode; SR survives | 8/34 cells relieved (0.18-0.79); SR 6/6 |
| R, rotation / reflection | survives (no systematic change; R2 tolerance missed at two omega = 1.9 points, opposite signs) | RtN chi50 ratios 0.71-1.11, all intervals contain 1; SR 0.84-1.30; RZ 0.97-1.00; R4 bit-identical |
| H, RZ | affine c(omega) survives (fp32 ±4 %), proportional falls; FD contrast survives; forms change c by tens of per cent | B 6.21-6.71 fp32; c_FD 0.42-0.83, slope +0.21 |

No test falsified the claim outright by its registered falsification rule, but D comes close for RtN: the
stagnation threshold rule, and with it the RtN half of "in both rounding modes", is a one-dimensional result.  Under
SR the claim survives every test (A, C, D axis, E, F) with the name narrowed to the odd relaxation rate.  Two
sentences fall (the omega = 1 factor as evidence of kinetic relaxation; c proportional to omega under RZ).

## 9. What the manuscript may say, must narrow, may not say

### Sentences that survive

* SR: "Under stochastic rounding the decay-rate error is unbiased noise with sd(beta) = sqrt(1.5 kappa eps / (N chi)),
  kappa from the sampled per-step kick; no constant is fitted."  The same predictor holds for FTCS (three forms), D1Q3,
  TRT (33/33), a background state (12/14), a second mode (6/6), and 2D (section 4).
* SR: "In the LBM, unlike in a finite-difference solver, the SR scatter depends on the relaxation: kappa ∝ omega^2
  in BGK; FTCS has no dependence of the LBM's sign (pooled slope +0.57, d form; -0.17, non-delta form, against -2)."
* SR: "The dependence is kinetic: a three-population BGK scheme for the linear diffusion equation (D1Q3), with no
  quadratic term, reproduces it (slope -1.89 against -2)."
* RtN: "At omega = 1, where the LBM update is the 1:4:1 FTCS update, the LBM needs about twice the chi of the
  first-difference FTCS (2.0 in both formats)" — as a number, with the attribution below.
* RtN: "The threshold depends on the arithmetic of the quadratic equilibrium term" (R3): the linear D2Q9 and D1Q3 have
  q = 0.13-0.16 against 0.45-1.27 with it.
* RZ: "beta = c / chi with c = kappa_post + B omega, B ≈ 6.2-6.7, from omega = 0.6 to 1.9 (fp32 ±4 %), the same in
  fp16, bf16 and fp32 within 8 %; the first-passage and window estimators agree within 10 %."
* RZ: "FTCS under RZ has c_FD = 0.4-0.8, 4-17 % of the LBM's, without the LBM's Kn trend."
* Rotation: "The rounded kernel adds populations in index order and is not rotation-symmetric bit for bit (rotated in
  the permuted order it is bit-identical; in its own order nearly every population differs after 200 steps).  Yet
  rotating the wave by 90 degrees or reflecting it, with the order of the sums unchanged, changes the RtN stagnation
  threshold by a factor 0.71-1.11 (every interval containing 1), the SR scatter by 0.84-1.30 (no consistent sign,
  within the statistics of two 64-replica sds), and the RZ bias by 0-3 %: the order of the sums acts as another
  realisation of the rounding."

### Sentences that must be narrowed (narrowed wording)

* "The kinetic relaxation (Kn_Delta) enters the round-off error" -> "the relaxation rate of the odd non-equilibrium
  moments enters: under SR alone (TRT: kappa ∝ omega-^1.76, independent of omega+), under RtN together with the even
  (viscous) rate; in BGK both are Kn_Delta."
* "c_FD is independent of Kn_Delta" (SR) -> "for chi >= 0.3; at chi = 0.03 the first-difference FTCS scatter grows with
  Kn by a factor 4-10 through the quantised update at large N (opposite in sign to the LBM)."
* "chi* ≈ X0 Kn^q" (RtN) -> "for a single resolved, x-invariant shear wave (one-column geometry) on a fluid at rest,
  in the first decay time: in a 2D domain with independently rounded nodes the threshold falls 1.5-2.7 times and q
  halves (bf16), or the wave does not stall for chi >= 0.1 (fp16, every oblique wave); a mean flow
  along the wave vector removes the stagnation (fp16) or lowers it (bf16), a 1 % density offset flattens the Kn
  dependence in bf16 (q 0.12), a cross flow ten times the wave raises the threshold beyond chi 7, and a second mode at
  3 k of comparable amplitude lowers the threshold by 1.2-5 times."
* "The RtN Kn dependence is kinetic" -> "it is a property of the kinetic scheme's equilibrium arithmetic: a linear
  kinetic scheme (D1Q3) shows only a weak, non-monotone dependence (q = 0.13)."
* "Independent of amplitude" (SR) -> "independent of U for a wave at rest; with a background the scatter is set by the
  ratio of the wave to the background (x5 at U0 = U across k, x200-400 at 10 U)."
* "c = 6.9 omega" (RZ) -> "c = kappa_post + B omega (affine; kappa_post = 0 at omega = 1, 0.35-0.75 elsewhere)."
* Practical statements derived from the RtN rule (safe chi for a given Kn) -> "for a single mode on a quiet state; in a
  flow with background or broadband content the stagnation threshold is set by the other content and can be lower
  or higher".
* "The per-operation count predicts c" (RZ) -> "decomposes a measured single-step bias; within a few per cent for the
  standard form, not for the linear form (overstates the change up to x2) nor for FTCS (9 % high)."

### Sentences that fall

* "In both rounding modes" as a general statement about LBM simulations: under RtN the Kn-dependent stagnation
  threshold is a property of the one-column (x-invariant) wave; in 2D it weakens or vanishes (test D).

* Any reading of the omega = 1 factor two as evidence of kinetic relaxation.  At omega = 1 no non-equilibrium survives;
  the factor comes from writing the update with rounded integer-scaled populations and a rounded moment sum (D1Q3 at
  omega = 1: 2.2-2.3; the sum and division alone: 1.4-1.6); the quadratic term lowers it (linear: 2.7-3.2).
* "c is proportional to omega" under RZ (c / omega varies by ±12-18 % over omega 0.6-1.9).
* "The equilibrium form changes the error by a few per cent" as a statement for all modes: under RZ it changes c by
  10-25 % (it holds for SR only).

### RZ column for the three-mode comparison

| property | RtN | SR | RZ |
|---|---|---|---|
| error | threshold (stall) chi* ≈ X0 Kn^q, single mode at rest only | unbiased noise sd = sqrt(1.5 kappa eps/(N chi)) | bias beta = c / chi |
| omega dependence | via both rates (TRT), strong only with the quadratic term | kappa = c omega-^2 (odd rate) | c = kappa_post + B omega, B ≈ 6.2-6.7 (affine, not proportional) |
| FD control | 17-30 % over Kn 0.01-1/2 | no LBM-sign dependence (chi >= 0.3) | c_FD 0.4-0.8, no Kn trend |
| equilibrium form | X0 x1.5-5, q 1/2 -> 1/4 | a few per cent | 10-25 % |
| format | X0 format-specific | kappa format-independent (16-bit, fp32) | c format-independent within 8 % |
| background / second mode | threshold moves x0.2-x5 or vanishes | kappa computed at the state, law holds | not tested |
| 2D | threshold x0.4-0.65 (bf16), absent (fp16, oblique) | law holds with N -> N^2 (axis); oblique 25-37 % lower | not tested |
| rotation / reflection (same sum order) | chi50 x0.71-1.11, intervals contain 1 | sd x0.84-1.30, no consistent sign | c x0.97-1.00 |

## 10. Budget, cuts, what is left

* Compute on host B: A 0.67, B 0.94, C 1.32, D 8.15 (+ about 2.1 for the stopped first attempt), E 1.72, F 2.44, H 0.05,
  R 4.04 core-h of runs, plus about 1.2 core-h of predictions, self-tests and analyses: about 22.6 core-h of the 30
  core-h budget.  The estimates were right for the column (x0.8-1.0), high for FTCS and D1Q3 (x0.3-0.5) and low by x6 for
  the 2D kernel.
* Cut (each registered or reported before the affected results):
  * D: <= 15 N per scan (was 30), 2D RtN replicas 4 (was 8), 2D SR replicas 16 (was 32); fp16 2D at omega 1.2.
  * C, D: the `amp_order` chi-line design and "N in {32, 64} at fixed chi" replaced by fixed-rate scans (N is fixed
    by chi and nu).
  * A: "fixed (N, chi), varying Kn" replaced by fixed-chi lines plus a fixed-N block, for the same reason.
  * B: the FTCS non-delta rung (w) excluded: not a consistent solver at these chi (deviation 2).
  * G (finite random bits, unshifted storage under SR): not run (replaced by H at the coordinator's request).
* Left:
  * fp16 RtN at omega 1.9 lies below the scan floor (chi 0.1) in several tests, so fp16 q rests on omega 1.2 and 1.5.
  * Why 2D removes most of the RtN stagnation (coherence of rounding across identical columns is the obvious
    candidate; not tested), and whether a 2D wave with x-correlated initial rounding restores it.
  * RZ with a background state, a second mode and in 2D.
  * The anisotropy of the SR kappa for oblique waves (25-37 % below the axis value) is measured, not predicted.
