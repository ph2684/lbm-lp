# The omega > 1 threshold law against amplitude and order of operations

Script `scripts/amp_order.py`; tables in `results/amp_order_wp{1,2,3,4}.{md,json}`; new runs in
`results/amp_order_runs.jsonl.gz`; figures `results/fig_amp_order_wp{2,3,4}.{pdf,png}`.  Reference: main at bf4fc3c
(manuscript v9).  Notation:

* Kn = Kn_Delta = 1/omega - 1/2;
* r = U / eps_u, the amplitude relative to the unit roundoff;
* chi* = X0 Kn^q, the beta = -1/2 threshold; X0 is quoted at q = 1/2 (Table I convention, Kn units).

Every interval is a 95 % bootstrap (1000 resamples; 200 for sets over 300 rows) unless stated otherwise:

* 'design': over design points, as in Table I;
* 'line': over fixed-chi lines, i.e. clustered;
* 'profile': the q grid profile alone, which is too narrow and is only listed for comparison.

## 1. Setup

* **Fitter.** Same model as Table I, Eq. (4): beta = -1/(1 + (x/x0)^p) with x = chi / Kn^q.
  * q is profiled on -2.5 ... 2.5 in steps of 0.05.
  * (x0, p) are found by a coarse grid plus three zoom passes, which is 60 times faster than `paper/scripts/v8_numbers.py`.
  * The rms agrees with `theory_fit.fit` to 5e-6 and q is the same (`amp_order.py fitcheck`).
  * Table I is reproduced exactly: 58 / 36 rows, q 0.50 (0.40-0.70) and 0.55 (0.45-0.65), X0 2.09 / 2.83 against
    2.10 / 2.84 printed.
* **Existing rows (WP1).** Rows are de-duplicated by (format, N, chi to 1e-3), with the first source winning.  Sets:
  * earlier = second_var, every chi;
  * Q and R = q_pin;
  * W1 = omega_one, full;
  * EXT = lineq_crossover EXT, full, U = 1e-2;
  * KIN = kinetic_runs;
  * ADAPT = kinetic_adaptive;
  * PREREG = kinetic_prereg adaptive + stencil.
  * The row inventory is in `results/amp_order_wp1.md`.
* **New runs (WP2, WP3).** The Q-style design with fresh seeds (block tag AO), 3336 runs, about 16 core-h on host B.
  * **Lines.** 11 chi lines, 0.1 to 3.2 in steps of a factor of about 1.4.
  * **N.** A quarter-octave grid from 8 to 512, kept where 1.05 <= omega <= 1.99: 14-15 points per line in fp16,
    6-15 in bf16.
  * **Replicas and window.** 16 replicas; beta over [0.2, 1] decay times.  Runs go to 7 decay times, so the window
    can be extended (WP4).
  * **Exact chi.** chi is exact per line, since nu is set from N.  The measured fp64 decrement differs from chi by
    the lattice error only (ratio 1.000-1.052).  Every run's chi, measured chi and omega are in the jsonl.
  * **WP2.** fp16 and bf16 at r = 2.56, 5.12, 10.2, 20.5, 41, 82 (fp16 U = 1.25e-3 to 4e-2, bf16 U = 1e-2 to 0.32).
  * **WP3.** fp16 and bf16 at r = 20.5 and 2.56, four variants on the same configurations and seeds:
    * horner (the manuscript's mixed rounding);
    * split (qmode 3);
    * linear (quadratic terms dropped);
    * omega form: post = G - fl(omega)(G - G_eq), Horner equilibrium, its own numba kernel.  It is bit-identical to
      `D2Q9(relax="omega")` over 5 steps (`amp_order.py selftest`).  beta is taken against fp64 with the same
      fl(omega) and, separately, against the exact omega.
  * **FP32 skipped.** At matched r it needs N ~ 10^4 per line, which is not cheap.  Appendix fp32 already covers
    r = 20.5.
* **Chi window.** The new design reaches chi = 0.1, below the manuscript's fit range 0.3-3.  Every WP2-WP4 table is
  given twice:
  * on every line;
  * on the lines 0.28-3.2 (the Table I window widened to the nearest lines).

  The two differ for a reason (Sec. 3, first bullet).

## 2. WP1: Table I refitted on the existing rows

* **Row selection of Table I.**
  * The 'earlier 36' and the manuscript's 301 fit rows use a strict float test 0.3 <= chi.
  * This drops the chi = 0.3 rows stored as 0.29999...: 7 fp16 + 4 bf16 in Table I, 11 of 312 in the 301.
  * With a 1e-4 tolerance, earlier + Q has 65 / 40 rows: q 0.50 (0.40-0.70) / 0.50 (0.40-0.60), X0 2.03 / 2.89.
    The artifact is harmless to the numbers, but the counts in the text are those of a float accident.
* **fp16 q is stable in the 0.3-3 window.**
  * Over the unions earlier, Q, +R, +W1, +EXT, +KIN, +PREREG and +ADAPT (32 to 1637 rows), q = 0.45-0.55.  The
    design intervals lie within 0.25-0.85 and always contain 1/2.
  * Cuts on the base (earlier + Q + R + W1 + EXT, 102 rows):
    * omega >= 1.05 / 1.1 / 1.2: q = 0.50; omega >= 1.3: 0.45;
    * omega >= 1.5: 0.35 (design 0.25-0.45, line 0.30-0.40), which excludes 1/2;
    * omega < 1.95 / 1.9 / 1.8 / 1.7: 0.55 / 0.60 / 0.55 / 0.50;
    * N >= 16 / 24 / 32: 0.50;
    * chi 0.2-3, 0.5-3, 0.3-2: 0.50.
  * Clipping beta > 0 to 0 changes nothing in this window.
* **bf16 q is not stable.**
  * Over the same unions, q = 0.40-0.55.  On the base it is 0.40 (design 0.40-0.45, line 0.35-0.50), so the design
    interval excludes 1/2.
  * N >= 24: 0.10 (design -0.50 ... 0.55).
  * N >= 32: unconstrained (-2.35, design -2.50 ... 1.30).
  * omega < 1.7: 0.20 (design 0.05-0.40).
  * Table I's 0.55 (0.45-0.65) is a property of its 36 rows.  bf16 has few points at small Kn, and q rests on them.
* **Every chi.** Adding chi < 0.3 moves fp16 q to 1.50 (design 0.90-2.50) with rms 0.36.  These are the beta > 0
  rows of Sec. 3, which the crossover model cannot represent.  The manuscript's 0.3-3 window is therefore a
  necessity, not a convenience, and the text should say so.
* **u_scan (WP1 b).** Four lines (chi = 0.1, 0.3, 1, 3), 24 rows per (format, U) in the 0.3-3 window.
  * **fp16**, r = 2.56-82:
    * X0 runs from 0.84 to 2.91, a factor of 3.45;
    * d ln X0 / d ln r = -0.23 (-0.35 ... -0.08);
    * q per U lies between 0.30 and 1.45.
  * **bf16**, r = 1.28-20.5:
    * X0 runs from 1.61 to 3.54;
    * d ln X0 / d ln r = -0.14 (-0.30 ... -0.02);
    * dq / d ln r = +0.31 (+0.03 ... +0.41).
  * **The ±20 % claim.** On the u_scan rows it does not hold over the stated range U = 1.25e-3-8e-2.
    * fp16 at r <= 20.5 spans 1.85-2.91 (±25 %); at r >= 29 it falls to 0.84-1.64.
    * bf16 spans 1.61-3.54, or 2.44-3.54 (±20 %) without r = 14.5.
    * With 24 rows per U, q is barely constrained, so X0 at fixed q = 1/2 moves with q.  WP2 has 3-5 times more rows
      per amplitude and gives the cleaner answer (Sec. 3).
  * **BF16 / FP16 at matched r** (bf16 at U, fp16 at U/8): the geometric mean over 7 r is 1.15 (0.74-1.69); the
    values are 0.55-1.67.  At equal U: 1.88 (1.10-2.74).  The u_scan cannot separate an amplitude effect from a
    format effect (WP2 can).
* **Linear equilibrium (WP1 c).** On the paired S60 + EXT design, U = 1e-2, 0.3-3:

  | format | equilibrium | q | design 95 % | line 95 % | X0 (q = 1/2) |
  |---|---|---|---|---|---|
  | fp16 | full | 0.45 | 0.25-1.15 | 0.20-1.10 | 2.03 |
  | fp16 | linear | 0.25 | 0.20-0.40 | 0.20-0.50 | 7.15 |
  | bf16 | full | 0.45 | 0.25-0.60 | 0.25-0.65 | 2.61 |
  | bf16 | linear | 0.20 | 0.10-0.30 | 0.15-0.40 | 5.75 |

  * The linear equilibrium has q = 0.20-0.25.  The design interval excludes 1/2 in both formats; the line interval
    only just reaches it in fp16.  Its X0 is 2.2-3.5 times that of the full equilibrium.
  * On this design the full equilibrium's q has an interval too wide to tell 1/2 from 1/4.

## 3. WP2: matched amplitude r = U / eps_u

Tables: `results/amp_order_wp2.md`; figure `results/fig_amp_order_wp2.{pdf,png}` (chi window 0.28-3.2, with the
u_scan X0 for comparison).

* **Below chi = 0.3 the law does not apply.**
  * At some amplitudes the lines chi = 0.1-0.2 turn to beta > 0 at large omega: the mode decays faster than in fp64,
    with beta up to +1.9 (fp16) and +5.2 (bf16).
  * Rows with beta > +0.2 among the 45 / 44 rows with chi < 0.28:

    | r | 2.56 | 5.12 | 10.2 | 20.5 | 41 | 82 |
    |---|---|---|---|---|---|---|
    | fp16 | 0 | 0 | 2 | 24 | 18 | 0 |
    | bf16 | 0 | 0 | 14 | 2 | 0 | 29 |

    The branch comes and goes with r; it is not monotone.
  * At small r the same lines instead show beta < -1, i.e. the amplitude grows (14 fp16 rows at r = 2.56).
  * On every line the crossover fit then fails: q = 1.8-2.5 with rms 0.36-1.4 at fp16 r = 20.5 and 41 and at bf16
    r = 10.2 and 82.  The q = 0.50-0.60 found elsewhere is the same as in the 0.28-3.2 window.
  * Everything below uses the 0.28-3.2 window.
* **q against r** (crossover fit, design 95 %; line 95 % is similar):

  | r | 2.56 | 5.12 | 10.2 | 20.5 | 41 | 82 |
  |---|---|---|---|---|---|---|
  | fp16 q | 0.55 (0.50-0.65) | 0.60 (0.50-0.65) | 0.55 (0.45-0.70) | 0.80 (0.60-1.00) | 0.65 (0.45-0.85) | 1.50 (1.20-2.00) |
  | bf16 q | 0.45 (0.40-0.50) | 0.55 (0.50-0.65) | 0.65 (0.55-0.90) | 0.55 (0.45-0.65) | 0.30 (0.25-0.40) | 0.50 (0.30-0.70) |
  | fp16 X0 | 1.99 (1.85-2.15) | 2.07 (1.91-2.26) | 2.07 (1.88-2.29) | 1.77 (1.52-2.02) | 1.90 (1.64-2.20) | 1.01 (0.83-1.22) |
  | bf16 X0 | 2.74 (2.58-2.91) | 2.31 (2.16-2.45) | 2.28 (1.98-2.55) | 2.62 (2.41-2.84) | 3.15 (2.75-3.58) | 3.44 (2.79-4.18) |

  * **Range of q.** In 9 of 12 groups q lies in 0.45-0.65 and the interval contains 1/2 or touches it.
  * **Exceptions.**
    * fp16 at r = 20.5, the amplitude of Table I: 0.80 (0.60-1.00), against 0.50 (0.40-0.70) on the Table I rows.
      The intervals overlap, so the fresh design and seeds move q by 0.3.
    * fp16 at r = 82: 1.50 (1.20-2.00), and X0 halves.
    * bf16 at r = 41: 0.30 (0.25-0.40).
  * **Crossings agree** (model-free OLS slopes, line 95 %): fp16 0.63, 0.67, 0.43, 0.99, 0.60, 1.44; bf16 0.43, 0.73,
    0.88, 0.44, 0.33, 0.79.  There are 4-6 bracketed lines per group, so the line intervals are wide (e.g. 0.52-2.20
    at fp16 r = 20.5).
  * **Trend.** None in r for bf16 (dq / d ln r = -0.03; crossings +0.01, replica 95 % -0.08 ... +0.12).  fp16 rises
    by +0.21 per e-fold, almost all of it from r = 82.
* **X0 against r.**
  * fp16 is flat within ±8 % from r = 2.56 to 41 (1.77-2.07) and drops to 1.01 at r = 82.
  * bf16 runs from 2.28 to 3.44 (±20 %), with a minimum at r = 5-10 and a rise above.  The slope is +0.09 per e-fold
    (crossings +0.13, replica 95 % +0.11 ... +0.18).
  * The 4-line u_scan (WP1 b) scattered more because q was unconstrained there.
* **BF16 / FP16 at matched r.**

  | r | 2.56 | 5.12 | 10.2 | 20.5 | 41 | 82 |
  |---|---|---|---|---|---|---|
  | crossover fit X0 ratio | 1.38 | 1.12 | 1.10 | 1.48 | 1.66 | 3.41 |
  | crossings X0 ratio (replica 95 %) | 1.48 (1.37-1.56) | 1.12 (1.10-1.25) | 0.95 (0.93-1.26) | 1.61 (1.27-1.68) | 1.83 (1.37-2.24) | 3.07 (2.79-3.67) |

  * The geometric mean is 1.56 for both the fit and the crossings.
  * At equal U = 1e-2 (bf16 r = 2.56 against fp16 r = 20.5) the ratio is 2.74 / 1.77 = 1.55.
  * Matching r therefore does not remove the BF16 factor.  The factor is not constant either: 1.1 at r = 5-10, 1.4-1.8
    at r = 2.56, 20.5 and 41, and 3 at r = 82, where fp16 falls.  The replica intervals understate the uncertainty
    (one realisation of the design).
* **Joint model tests** (all 12 groups, 0.28-3.2).
  * **Crossover fit, AIC relative to q per (format, r):**
    * q per format: +105;
    * one common q (0.55): +144;
    * common q with (X0, p) shared by the formats at equal r: +550;
    * common q with (X0, p) per format and no r dependence: +381.
  * **Line crossings, F test against a free slope and intercept per group:**
    * q per format: p = 0.026;
    * one common q (0.50): p = 0.016;
    * common q with an intercept shared at equal r: p = 3e-6.
  * **Reading.**
    * A common q near 1/2 is a fair summary but is rejected at the 5 % level; the rejection is driven by fp16
      r = 82 and bf16 r = 41.
    * A common X0(r) for both formats is rejected decisively.
    * A per-format constant X0 fits better than a shared X0(r).
  * AIC treats the replica-mean rows as independent and overstates the differences.  The F test on the crossings is
    the conservative one.

## 4. WP3: order of operations and form of the collision

Tables: `results/amp_order_wp3.md`; figure `results/fig_amp_order_wp3.{pdf,png}` (crossings and their OLS lines per
variant).

* **Fits.** Chi window 0.28-3.2, design 95 %.  The paired columns resample the same design points for the variant and
  for horner.

  | format | r | variant | q | X0 | q - q_horner (paired) | X0 / X0_horner (paired) |
  |---|---|---|---|---|---|---|
  | fp16 | 20.5 | horner | 0.80 (0.60-1.00) | 1.77 (1.52-2.02) | | |
  | fp16 | 20.5 | split | 0.50 (0.45-0.55) | 3.54 (3.29-3.79) | -0.55 ... -0.05 | 1.74-2.36 |
  | fp16 | 20.5 | linear | 0.30 (0.25-0.35) | 8.07 (7.07-9.11) | -0.70 ... -0.25 | 3.77-5.62 |
  | fp16 | 20.5 | omega form | 0.80 (0.50-1.05) | 1.79 (1.51-2.08) | -0.15 ... +0.10 | 0.96-1.07 |
  | fp16 | 2.56 | horner | 0.55 (0.50-0.65) | 1.99 (1.85-2.15) | | |
  | fp16 | 2.56 | split | 0.45 (0.40-0.55) | 3.68 (3.42-3.90) | -0.20 ... 0.00 | 1.69-2.03 |
  | fp16 | 2.56 | linear | 0.35 (0.30-0.40) | 7.60 (6.75-8.47) | -0.30 ... -0.15 | 3.35-4.39 |
  | fp16 | 2.56 | omega form | 0.55 (0.50-0.65) | 1.99 (1.85-2.15) | -0.05 ... 0.00 | 0.99-1.01 |
  | bf16 | 20.5 | horner | 0.55 (0.45-0.65) | 2.62 (2.41-2.84) | | |
  | bf16 | 20.5 | split | 0.60 (0.50-0.75) | 3.78 (3.33-4.19) | -0.05 ... +0.20 | 1.26-1.62 |
  | bf16 | 20.5 | linear | 0.20 (0.10-0.30) | 6.34 (5.54-7.20) | -0.50 ... -0.20 | 2.06-2.78 |
  | bf16 | 20.5 | omega form | 0.50 (0.40-0.65) | 2.58 (2.31-2.92) | -0.10 ... +0.10 | 0.90-1.06 |
  | bf16 | 2.56 | horner | 0.45 (0.40-0.50) | 2.74 (2.58-2.91) | | |
  | bf16 | 2.56 | split | 0.50 (0.40-0.60) | 4.43 (4.10-4.76) | -0.10 ... +0.15 | 1.46-1.77 |
  | bf16 | 2.56 | linear | 0.20 (0.10-0.30) | 6.10 (5.37-6.88) | -0.35 ... -0.15 | 1.95-2.52 |
  | bf16 | 2.56 | omega form | 0.45 (0.40-0.50) | 2.73 (2.54-2.89) | -0.05 ... +0.05 | 0.97-1.02 |

* **Split order.**
  * q stays at 0.45-0.60, and three of four paired differences contain 0.  At fp16 r = 20.5 split gives 0.50, against
    horner's 0.80.
  * X0 is 1.5-2 times larger in every case.
  * So the evaluation order sets the prefactor, not the exponent.
* **Linear equilibrium.**
  * q = 0.20-0.35 in all four groups, with intervals that exclude 1/2, and X0 is 2-5 times larger.
  * This reproduces WP1 c on a new design and new seeds.
* **Omega-form collision** (fl(omega) stored, collision G - fl(omega)(G - G_eq)).
  * Indistinguishable from horner: paired dq contains 0 everywhere and X0 / X0_horner = 0.90-1.07.
  * Per configuration d beta is within 0.03 for 98 % of rows at fp16 r = 2.56 and for 87 % at r = 20.5 (74 % / 53 % in
    bf16).  The differences scatter both ways (mean |d beta| <= 0.008).
  * Against the exact-omega fp64 reference, beta changes by at most 0.03 in fp16 and 0.32 in bf16 (at
    omega > 1.95).  The fits do not change.
  * Under RtN the viscosity bias of fl(omega) is hidden by stagnation, as the manuscript says.
* **Answer to the question.**
  * q ≈ 1/2 is not a property of one evaluation order: it survives the split order and the omega-form collision.
  * It is a property of a rounded quadratic term.  Without the quadratic term (linear equilibrium), q is near 1/4 and
    the threshold is several times higher.
  * X0 depends on the order by a factor of about 2.  An 'empirical constant' is therefore specific to the arithmetic
    of the equilibrium.

## 5. WP4: accuracy contours and the measurement window

Tables: `results/amp_order_wp4.md`; figure `results/fig_amp_order_wp4.{pdf,png}`.

* **Accuracy contours** (every line of the WP2 design).
  * **Definition.** Per line, the first Kn, scanning down from omega = 1.99, where |beta| exceeds a.  The law is
    ln chi = ln A + q ln Kn_a by OLS, with replica-bootstrap 95 %.
  * **|beta| <= 0.1.** At r <= 41, q = 0.45-0.62 (fp16) and 0.37-0.56 (bf16).  The intervals contain 1/2 except
    bf16 r = 5.12 (0.54-0.65).  A = 4.7-8.1 (fp16) and 4.6-6.7 (bf16).
    * At Kn = 0.01 that is chi = 0.45-0.60 in both formats (fp16 r <= 41; bf16 0.45-0.86).
    * At Kn = 0.1 it is chi = 1.5-2.0.
  * **|beta| <= 0.05.** A = 4-10, q 0.25-0.68.  At Kn = 0.01, chi = 0.46-1.3; at Kn = 0.1, chi = 2.1-3.0.
  * **Bracketing.** Many lines are '<min' (already |beta| > a at omega = 1.99): 3-8 of 11.  The contour rests on 2-7
    lines and its q intervals are wide.
  * **Accuracy versus the stall.** The accuracy contours have about the same slope as the beta = -1/2 threshold.  They
    lie 2-3 times higher (|beta| = 0.1) and 3-4 times higher (|beta| = 0.05).  So the √Kn shape carries over from the
    stall to accuracy.
* **Finite-difference control at equal accuracy** (`results/ftcs_control.json`, variant d).
  * The control is coarse: chi grid 0.1, 0.3, 1, 3, 10.  Per N, the chi above which every row has |beta| <= a lies in
    (1, 3] for a = 0.1 and a = 0.05 at nearly every N, in both formats, independent of nu.  The stall step itself
    lies in (0.3, 1].
  * The LBM needs less chi than FTCS for a given accuracy only at small Kn: for |beta| <= 0.1, chi ≈ 0.5 at Kn = 0.01
    against > 1 for FTCS.  Near Kn ≈ 0.1 the two are comparable (LBM 1.5-2.0, FTCS 1-3).
  * The crossover Kn cannot be placed more finely than the FTCS grid allows.
  * The qualitative statement of the manuscript (LBM better at small Kn, worse at large) holds at equal accuracy.  The
    numbers (vnCross) are for the stall, not for accuracy.
* **Measurement window** (chi lines 0.28-3.2; beta over [0.2, T]):

  | format | r | X0 / X0[0.2,1] at T = 2, 4, 7 | q at T = 1, 2, 4, 7 |
  |---|---|---|---|
  | fp16 | 2.56 | 1.05, 1.54, 2.64 | 0.55, 0.40, 0.15, 0.15 |
  | fp16 | 5.12 | 0.99, 1.05, 1.63 | 0.60, 0.55, 0.40, 0.25 |
  | fp16 | 10.2 | 0.95, 1.04, 1.29 | 0.55, 0.65, 0.45, 0.30 |
  | fp16 | 20.5 | 0.79, 0.75, 1.04 | 0.80, 1.20, 1.45, 0.55 |
  | fp16 | 41 | 0.82, 0.70, 0.92 | 0.65, 1.05, 1.25, 0.50 |
  | fp16 | 82 | 1.03, 1.10, 1.48 | 1.50, 1.50, 1.30, 0.20 |
  | bf16 | 2.56 | 0.99, 1.19, 1.54 | 0.45, 0.40, 0.25, 0.25 |
  | bf16 | 5.12 | 1.03, 1.14, 1.46 | 0.55, 0.50, 0.40, 0.40 |
  | bf16 | 10.2 | 0.89, 1.01, 1.36 | 0.65, 0.80, 0.55, 0.40 |
  | bf16 | 20.5 | 0.92, 0.92, 1.17 | 0.55, 0.60, 0.55, 0.45 |
  | bf16 | 41 | 0.92, 0.85, 1.04 | 0.30, 0.35, 0.45, 0.45 |
  | bf16 | 82 | 0.53, 0.55, 0.96 | 0.50, 1.15, 0.85, 0.40 |

  * **Up to 2 decay times** X0 moves by -21 % ... +5 % (fp16) and -11 % ... +3 % (bf16; -47 % at r = 82).
  * **Up to 4 and 7 decay times** it moves by up to ×1.5 and ×2.6.  At small r, q falls towards 0.15-0.25 at T = 7,
    because more and more runs stall late.
  * **Late stalls.** Of the configurations with beta > -1/2 over [0.2, 1], 36-48 of 88-102 per fp16 group (≈ 40 %)
    and 20-41 of 32-50 per bf16 group (≈ 55-80 %) have beta < -1/2 over [6, 7].
  * The threshold is a first-decay-time quantity.  Its exponent is stable to T = 2 at r <= 10 and drifts beyond.

## 6. What it means for the manuscript

No change to `paper/` was made.  The v9 statements, sorted:

* **Statements that stand.**
  * "For omega > 1 the threshold grows as √Kn_Delta" stands as an empirical statement for the full equilibrium in the
    fit window 0.3 <= chi <= 3 and the first decay time:
    * fp16 q = 0.55-0.65 across r = 2.56-41 except 0.80 (0.60-1.00) at r = 20.5, and 0.45-0.55 over every union and
      cut of the existing rows but one (omega >= 1.5: 0.35);
    * bf16 q = 0.45-0.65 at 5 of 6 amplitudes (0.30 at r = 41).
    * A common q is 0.55 (crossover fit) or 0.50 (crossings), but is rejected against a q per (format, r) at p = 0.016.
  * "Over longer times every run above threshold eventually stalls" stands and generalises: 40-80 % of the
    configurations that decay over [0.2, 1] stall by the seventh decay time.
  * Table I's numbers are reproduced exactly from the repository.
  * The omega-form collision gives the same q and X0 as the sigma form under RtN (paired X0 ratio 0.90-1.07).
  * The recommendation to store sigma-hat is untouched: it rests on the stochastic-rounding bias, which RtN hides.
  * At equal accuracy (|beta| <= 0.1) the LBM tolerates smaller chi than the finite-difference control at Kn ~ 0.01
    (chi ≈ 0.5 against > 1).  The comparison is comparable near Kn ~ 0.1, so the qualitative safe-region statement
    stands.
* **Statements that must change.**
  * **"The prefactor scatters by about ±20 % over U = 1.25e-3-8e-2" (Sec. III, end).**
    * Contradicted by the u_scan rows themselves (fp16 0.84-2.91) and, on the denser WP2 design, by fp16 X0 = 1.01 at
      U = 4e-2.
    * What holds: fp16 X0 is flat within ±8 % for U/eps_u = 2.6-41 (U = 1.25e-3-2e-2); bf16 X0 varies by ±20 % for
      U/eps_u = 2.6-82 (U = 1e-2-0.32), with a minimum near 5-10.
    * Above U/eps_u ≈ 40 in fp16 the law changes (q = 1.5, X0 halves).
  * **"The larger value in bf16 is unexplained" (Discussion), and the implied hope that U/eps_u explains it.**
    * Still unexplained, but now an amplitude explanation is excluded: at matched U/eps_u the ratio is 1.1-1.8 for
      r <= 41 (geometric mean 1.56).
    * A common X0(U/eps_u) for both formats is rejected (crossings F test p = 3e-6).
    * The sentence should say that the factor is a format effect not removed by matching U/eps_u.
  * **"Derived: ... the exponent 1/2" and "the square root follows from the round-off ... mostly through the rounding
    of the quadratic part of the equilibrium" (abstract, Sec. V).**
    * The exponent is derived only in the sense that the ghost amplitude has a square root.  The threshold exponent is
      measured, and it depends on the equilibrium: 0.20-0.35 without the quadratic term (two independent designs),
      0.45-0.60 with it in either evaluation order.
    * The text should present 1/2 as the full-equilibrium value and give the linear-equilibrium exponent alongside.
  * **"X0 is the empirical prefactor" (Sec. IV, Table I).**
    * The split order raises X0 by a factor of 1.5-2 at the same q.  X0 belongs to one arithmetic of the equilibrium,
      and the table caption should say which (the mixed-rounding Horner form, Eq. (P)).
  * **The fit window 0.3 <= chi <= 3.**
    * It is necessary, not a convenience.  Below chi = 0.3 a beta > 0 branch appears at some amplitudes (fp16 r = 20.5:
      24 of 45 rows), not monotone in r, and with it q is 1.5-2.5.  The methods should state why the window is used.
    * Table I's 'earlier 36' and the 301 fit rows exclude the chi = 0.3 rows stored as 0.29999... by a strict float
      test (7 + 4 rows in Table I, 11 of 312 in the 301).  The fit values barely move (fp16 q 0.50 -> 0.50, bf16
      0.55 -> 0.50; X0 2.09 -> 2.03, 2.83 -> 2.89), but the counts should be recomputed with a tolerance.
  * **The quoted bf16 interval** "0.55 (0.45-0.65)".
    * It is set-dependent.  The base union gives 0.40 (0.40-0.45) and N >= 24 gives 0.10 (-0.50 ... 0.55).
    * The text should quote the interval of the largest set or the range over sets.
  * **"Measured exponents" at the Table I amplitude.**
    * A fresh design at the same fp16 amplitude gives q = 0.80 (0.60-1.00) against Table I's 0.50 (0.40-0.70).
    * Between-design variation of about ±0.2 in q is part of the uncertainty and is larger than the bootstrap
      intervals suggest.
* **What the law should be called.**
  * Not a scaling law and not derived.  The fitting name is an empirical threshold rule:
    chi* ≈ X0 Kn_Delta^(1/2) for omega > 1, valid in the first decay time, for 0.3 <= chi <= 3, U/eps_u ≲ 40, with the
    full equilibrium.
  * State the exponent as "about 1/2 (0.45-0.65 across amplitudes and evaluation orders)".
  * State X0 as a format- and arithmetic-specific constant: fp16 about 2.0 (1.8-2.1 over U/eps_u = 2.6-41); bf16 2.3-3.4.
  * Its theoretical motivation (the ghost amplitude √(1/Kn)) should be called a motivation, consistent with the
    sibling finding that the integer-recursion picture does not explain the omega dependence.
* **Not done.**
  * FP32 at matched r beyond the existing appendix (needs N ~ 10^4).
  * A second fresh design at fp16 r = 20.5, to measure the between-design scatter of q directly.
  * A finer FTCS chi grid (0.5, 0.7, 1.4, 2), to place the equal-accuracy crossover Kn.
