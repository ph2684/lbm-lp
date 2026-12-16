# v11 controls: results (tests K1-K7)

**First line: K1 removes the title claim.**  With a collision that conserves the stored momentum (moment space, or
the non-equilibrium projected to zero momentum), the omega dependence of the SR noise vanishes (pooled d ln kappa /
d ln omega = -0.15 to +0.11, all intervals inside [-0.7, 0.7]; standard collision +1.89 / +1.95).  The omega^2 of
kappa is the momentum defect of the rounded equilibrium written into the conserved momentum with weight omega_-
(identity (I) of the registration), not a property of the odd ghost moments.  The same holds under RZ: with a
conserving collision c no longer depends on omega (c(1.9)/c(0.6) 0.81-1.39; standard 2.3-3.0).

Registration: `notes/v11-controls-prereg.md`, commit c6d4080 (K1-K7), addendum 1 commit 9f0e6ce (correction of the
`proj` increment, self-test, per-point predictions), both pushed before any run of their designs.  Code
`scripts/v11_controls.py`, analysis `scripts/v11_analysis.py`, runs `results/v11_runs.jsonl.gz`, tables
`results/v11_K*.md|json`, figures `results/fig_v11_K*.{pdf,png}`.  Data reference main 5d1336b.  Runs on host B
(≤ 4 workers, about 13 core-hours of the 30 budgeted).  All registered designs were run in full; no block was cut.

## K1: momentum-conserving collisions (SR, RZ, RtN)

**Question.** Does kappa(omega) survive a collision that conserves the stored density and momentum up to the store?

**Prediction.** Identity: the omega^2 term goes.  Sampled kick (addendum 1): kappa_mrt ≈ 2.6-3.2 and kappa_proj ≈
0.15 at every omega and both TRT rates; kappa_std 1.3 → 12.7.

**Result** (`results/v11_K1.md`, `fig_v11_K1`; 183 points x 64 replicas, no replica lost anywhere).
* K1-SR-1 (the law with the sampled kick, ≥ 80 % within 0.8-1.25): std 57/61 (gm 0.98), mrt 60/61 (0.996), proj
  57/61 (0.947).  **Pass** for all three: the sampled kick predicts the noise of the conserving collisions as well
  as of the standard one.
* K1-SR-2, BGK, pooled slope d ln kappa_eff / d ln omega over 0.6-1.98 (both blocks), 95 %:

  | coll | fp16 | bf16 | kappa_eff range | ratio kappa(1.98)/kappa(0.6) per line |
  |---|---|---|---|---|
  | std | +1.95 (1.74-2.14) | +1.89 (1.69-2.07) | 1.07-17.1 | 8.5, 10.5, 10.0, 13.7 |
  | mrt | +0.11 (-0.08-0.28) | -0.10 (-0.30-0.07) | 1.95-4.05 | 0.88, 1.28, 0.53, 1.12 |
  | proj | -0.10 (-0.29-0.08) | -0.15 (-0.36-0.04) | 0.087-0.22 | 1.33, 0.74, 0.94, 0.89 |

  Criterion (pooled interval inside [-0.7, 0.7] and the ratio in [0.5, 2] on ≥ 75 % of lines) met for both conserving
  collisions in both formats (4 of 4 lines each).  **Verdict as registered: the omega dependence vanishes with a
  conserving collision; the title claim falls.**
* K1-TRT (chi = 0.3, kappa_eff ∝ omega_+^a omega_-^b, both formats): std b = 1.85 (1.42-2.30), a = 0.04; mrt b =
  0.10 (-0.35-0.57); proj b = 0.47 (0.07-0.91), with kappa_eff 0.09-0.19 over the whole grid.  Criterion (b in [-0.5,
  0.5] for a conserving collision) met by both point estimates (proj's interval reaches 0.91, on a kappa that is 1/30
  to 1/80 of the standard one).  **"The free odd rate carries the noise" falls with the title claim.**
* Cost and size: proj makes the SR noise 7-80 times smaller in variance than the standard collision (kappa 0.09-0.22
  against 1.1-17), i.e. the standard collision's noise is almost entirely the momentum defect; mrt leaves it of the
  standard size at omega ≈ 1 (≈ 3) and larger than standard below omega 1.  In fp64 both are the standard scheme
  (self-test: 1.1e-14 over 2000 steps).
* K1-RZ (c = beta chi, first passage; fp32 chi = 300, fp16 / bf16 N = 12; 36 points, no replica lost).  std: c
  4.52 → 13.4 (fp32), 5.24 → 12.6 (fp16), 5.33 → 12.5 (bf16) from omega 0.6 to 1.9, ratio 2.34-2.96.  mrt: c
  4.6-5.9, ratio c(1.9)/c(0.6) 0.81-0.99.  proj: c 0.50-0.76, ratio 1.00-1.39 (fp32 0.70-0.71 at every omega; the
  single-step prediction was 0.73).  Criterion (ratio in [0.67, 1.5] for a conserving collision) **met** for both
  in all three formats: the B omega term of the RZ law is the same momentum defect, and "affine in the relaxation
  rate" falls in favour of "c = kappa_post + B omega_- for population-space collisions" (see K6(c)).  proj makes the
  RZ drift 6-20 times smaller than the standard collision; mrt leaves it at the standard value of omega ≈ 0.6.
* K1-RtN (chi* by logistic chi50; 16 replicas, ≤ 40 N).  proj / std: 0.094 (0.089-0.10) at bf16 omega 1.2, 0.146
  (0.126-0.154) at fp16 omega 1.2; at omega 1.5 and 1.9 proj stays below the scan floor (chi* < 0.10) where std has
  0.42-0.91 (fp16 1.9: both below the floor).  mrt / std: 0.55-0.67 at four resolved lines (changed), 0.80
  (0.56-1.28) at fp16 omega 1.5 (not changed).  The conserving collisions lower the RtN stagnation threshold; proj
  by an order of magnitude.  (No law asserted, as registered.)

## K2: finite differences in relaxation form

**Question.** Does FD written as "recompute a rounded target, relax towards it" acquire an omega dependence?

**Prediction.** Identity estimate kappa_relax / kappa_d ≈ omega^2 + [omega ≠ 1]; the sampled kick (addendum 1)
already departed from it (1.0-2.6 at chi 0.3, non-monotone at chi 3).

**Result** (`results/v11_K2.md`, `fig_v11_K2`; 56 points x 64).  The sampled-kick law holds (53/56 within 0.8-1.25).
kappa_relax / kappa_d rises from ≈ 1 at omega = 1 to 2.3-3.9 at omega 1.98 (and 1.0-2.3 at 0.6); 25/48 points within
x1.33 of omega^2 + [omega ≠ 1] (criterion 75 %: not met); pooled slope over omega ≠ 1: +0.65 (0.53-0.77)
(criterion ≥ 0.8: not met; "no" needs ≤ 0.3: not met either).  **Verdict as registered: inconclusive** for the
identity estimate; what the data show is that the FD scheme in relaxation form does acquire an omega dependence of
the same sign (kappa x2-4 between omega 1 and 2, slope 0.65), weaker than omega^2 + 1 because its target carries one
full-amplitude rounding and the LBM equilibrium about eleven (K3).

## K3: kappa a priori (single steps only)

**Result** (`results/v11_K3.md`, `fig_v11_K3`, samples `results/v11_K3_samples.json`; 192 configurations: fp16,
bf16 x Horner, split, linear x N 16-128 x 8 omegas, 512 draws at 0, 0.2, 0.6, 1, 2 decay times).
* (a) Momentum share of the sampled kick: 0.989-1.001 at all 144 configurations with N ≥ 32 (criterion: ≥ 0.8 at
  ≥ 80 %: **met**; the ghost part and the cross term are below 1 %).  Groups (Horner, N ≥ 32, median): equilibrium side
  kappa_EQ / omega^2 = 2.7-3.3; relaxation ops 0.000; store 0.13-0.19; the three add to 0.98-1.12 of all-rounded.  So
  kappa = omega^2 kappa_eq + kappa_store with kappa_eq ≈ 3.0-3.3, kappa_store ≈ 0.15 (the direct fit over omega gives
  kappa_eq 2.2-3.4, kappa_store -0.3-0.8, residuals up to 26 % (Horner) and 64 % (linear, N 16); the group masks are
  the cleaner estimate).  kappa_store equals the proj collision's whole kappa (K1).
* (b) Second-moment count (sensitivity^2 x Var of each rounding, summed): exact-p count / sampled gm 0.993, 100 % of
  384 within 25 % (linearity and additivity hold).  A priori with the measured exact fractions: with the registered
  <1/m^2> = 1/(2 ln 2), gm 1.10, 86 % within 25 % (criterion ≥ 80 %: **met**); with the correct log-uniform value
  3/(8 ln 2) (the registered constant is an arithmetic slip, see deviations), gm 0.83, 80 % within 25 % (at the
  threshold).  Without exact fractions (f = 0): gm 1.35, 33 % within 25 %.  Measured input: the exact fraction of
  each operation (fraction of results that need no rounding).  Derived: sensitivities and result magnitudes from the
  fp64 trajectory.  The count reproduces the sampled kappa to about 20 % rms; the 2.95 of "2.95 omega^2" is not
  derived by it to better than that.
* (c) kappa / omega^2 (Horner) spans 2.1-3.8 along the run (0-2 decay times) and over N 16-128 (descriptive).

## K4: kappa sampled at the two-dimensional state

**Result** (`results/v11_K4.md`, `fig_v11_K4`; no new runs, the measured sd of test D re-scored).  Axis (D2S): 6 of
6 within 0.8-1.25 with the registered and with the 2D-sampled kappa.  Oblique (DOS): registered prediction 3 of 6
within 0.67-1.5 (ratios 0.63-1.06); with kappa sampled at the 2D state 6 of 6 (0.81-1.34).  kappa_2D of the
oblique waves is 1.7-8.2 against 3.3-12 on the axis at the same omega: the oblique state has a smaller kick, which
the column kappa did not see.  **Verdict as registered: the oblique exception disappears**; "with one measured
exception, oblique waves under SR" (L39) and the last sentence of L254 fall, Table II row becomes P.

## K5: the SR mean and the estimator

* (a) Powered mean test (`results/v11_K5.md`, `fig_v11_K5`; 12 points, 23552-524288 replicas).  Pooled g = mean /
  predicted bias = **1.018 ± 0.166** (95 %): contains 1, excludes 0 and excludes V/3 (0.667).  Per point |mean -
  pred| ≤ 3 se at 6 of 6 points in each format (largest |z| 2.17).  bf16 resolves the mean at every point (z
  against zero 2.7-6.4); fp16 does not (z ≤ 1.4, as the addendum expected).  **Verdict as registered: the mean V/2
  is resolved and confirmed.**  WP2 outside the drift corner: g = 2.49 ± 1.14 (reported, not decisive as registered;
  its interval excludes 1, so the WP2 means are larger than V/2 there, which the 16-64 replicas of WP2 cannot place).
* (b) The registered model's Monte Carlo puts the log-fit sd at 1.00-1.17 of sqrt(1.5 V) for V ≤ 0.3 and censors
  ≤ 0.4 % of walks at the V of the re-run points.  Re-runs of the 12 WP2 points above the band or with lost
  replicas (64 new replicas each): sd ratio 1.02-3.67 (WP2: 0.96-3.43), the linear estimator (defined for every
  replica) 1.02-4.01, replicas lost 0-53 of 64 (model: ≈ 0).  The logarithm explains ≤ 8 % of the excess at 10 of
  12 points (0.82 at bf16 N 41 omega 1.98 U/eps 2.56, whose excess is 0.20).  **As registered, the remainder is
  attributed to the drift**: the excess and the lost replicas are a property of the run (the amplitude reverses
  sign), not of the estimator.  Two points come back near the band with new seeds (bf16 N 172 omega 1.7: 2.93 →
  1.51; fp16 N 488: 1.32 → 1.02).

## K6: rounding toward zero

* (a) fp32, chi = 300, 18 omegas (`results/v11_K6.md`, `fig_v11_K6`).  B = (c - kappa_post) / omega with kappa_post
  from the per-operation count: 6.17-6.83 (±5.0 %; criterion ±10 %: **met**), so c = kappa_post(sigma_hat) + B
  omega holds in fp32 with measured kappa_post.  The literal affine fit c = 0.21 + 6.59 omega has an intercept
  interval -0.52-0.79 (includes 0) and a largest residual 8.9 % (> 5 %); the proportional fit c = 6.73 omega has
  10.7 %.  **As registered, "affine in the relaxation rate" falls.**  kappa_post is 0 at sigma_hat = 1, 0.36 at 1/2
  and 0.52-0.53 at 1/4, 3/4, 5/4 against 0.55-0.75 at generic values: the bit pattern of sigma_hat sets it only at 1
  and 1/2 (prediction "small at 1/4, 3/4, 5/4" not met).
* (b) FD forms under RZ (H2 design, 16 points).  c_w / c_d 1.75-3.30 (13 of 16 in the predicted [2, 5]); c_a / c_d
  1.00-1.51 (16 of 16 in [1, 2.5]).  c_w / c_LBM (LBM fp32 c at omega = 1/(Kn + 1/2)) 0.09-0.30, ≥ 0.3 at 0 of 16
  (criterion at ≥ half: not met).  **The L124 contrast stands as worded**; an FD scheme that rebuilds its state
  reaches 9-30 % of the LBM value instead of 4-17 %.
* (c) TRT under RZ (9 rate pairs, fp32 and fp16).  c rises with omega_- (8.2-9.3 → 12.5-13.5) at any omega_+.
  Single-step groups: relaxation 0.00-0.05, store 0.72-0.80 at every pair, equilibrium side the rest.  OLS of
  ln(c - c_store): exponent of omega_- 1.01 (fp32) / 0.87 (fp16), of omega_+ -0.01 / -0.00.  **Met as predicted**:
  c = kappa_post + B omega_-, "the rate the collision applies to the momentum defect of the equilibrium".

## K7: RtN thresholds at generic relaxation rates

`results/v11_K7.md`, `fig_v11_K7`; bf16 and fp16, 30 lines, no theory.  chi* (run interval): three-population (D1Q3)
1.51-1.82 up to omega 1.7 and 1.15-1.21 at 1.85; standard LBM 1.55-1.65 at omega 1.15 falling to 0.47 (bf16) and
≤ 0.135 (fp16, omega ≥ 1.7) at 1.85; linear equilibrium 1.38-2.49, non-monotone.  As registered, the "exponent of
Kn" sentences of L138 are replaced by this table whatever its shape; it shows no single exponent.

## K5 (c): censored replicas (from the committed records)

Points losing replicas: WP2 8 of 196 (1-48 of 64), WP3F 1 of 108 (29/64), WP1 3 of 72, test E 1 of 14 (16/64), test A
2 FTCS-w points (already excluded); none in C, D, F, R.  Counting points that lost > 10 % as failures: WP2 T6 182 →
181/196 (92.3 %), T7 183 → 182; WP3 F1, E, and all others unchanged.  **No registered verdict changes.**

## Deviations (after registration)

1. `proj` increment: the registered text wrote fl(fl(sigma neq') - neq'), which is not the standard scheme; corrected to
   fl(fl(sigma neq') - 2 neq') before any run (addendum 1), caught by the fp64 self-test.
2. K3(b): the registered <1/m^2> = 1/(2 ln 2) is wrong for a log-uniform significand (3/(8 ln 2)); both are reported,
   the verdict uses the registered one.  A code bug that treated zero results as subnormal (variance ulp^2/6 instead of
   0) was fixed after the first K3 pass; zero results of rounded operands are exact by definition, so the fix follows
   the registered method.
3. The first K3 analysis overwrote the raw samples file of the same name; recovered from host B and renamed
   `v11_K3_samples.json`.

## Errata in merged notes (not edited here)

* `notes/sr-law-predictions.md` §2, `notes/sr-law.md` §7.2, Eq. (5) of v10: the mean is V/2 (= Var/3), as the
  registered code computes, not V/3.
* `notes/registered-verdicts.md` lists the remaining discrepancies of the earlier registrations (20 items).

## What the manuscript may say

Following the standing instruction: what each result lets the manuscript remove or state more simply; where a claim
is weakened, the narrowed sentence; nothing added in its defence.  Line numbers refer to `paper/main.tex` (not in this public snapshot) at main
5d1336b.

**The claim.**  Withdrawn as a kinetic claim, kept as a narrower statement about the collision form (K1 SR, RZ;
K6(c)).  The title loses "Kinetic relaxation in" ("The round-off error of lattice Boltzmann simulations under
directed, stochastic and round-to-nearest rounding", or similar).  L18, L25 ("We show that this rate enters the
round-off error"), L35 last three sentences, L39 first two, L105 ("What makes the law kinetic is the factor
kappa"), L170 first sentence and L182 first sentence are replaced by one sentence:

> "In a population-space BGK or TRT collision the rounding defect of the recomputed equilibrium's momentum is
> written into the conserved momentum with weight omega_-; it sets both the SR noise variance (∝ omega_-^2) and the
> RZ drift (∝ omega_-), and a collision that conserves the stored momentum removes both."

**What goes out, or becomes one line.**
* "kappa ≈ 2.95 omega^2" and the TRT exponents (0.01, 1.76) → "kappa = omega_-^2 kappa_eq + kappa_store" (K3(a)),
  no fitted exponent.  The TRT scan, the three-population scheme and the "free odd rate" sentences (L25, L105-L107,
  L182) follow from the identity: out, or one appendix line.
* "Affine in the relaxation rate" (L25, L109, L124, L182) → "c = kappa_post + B omega_-" (K6(a) literal affine fit
  fails its criterion; K6(c), K1-RZ say which rate).  The bit-pattern dependence of kappa_post needs no sentence.
* The "exponent of Kn" sentences of L138 (K7) → out; if an RtN threshold is needed, the K7 table as an appendix
  table, without exponents.
* The oblique exception (L39 "with one measured exception, oblique waves under SR", L254 last sentence, Table II
  row) → out; Table II row P (K4).  The 2D sampling itself needs no main-text sentence.
* "Without fitted constants" (L25, L39) → "with the kick variance sampled from single steps" (K3: the operation count
  reproduces kappa only to about 20 %; it belongs in no more than an appendix line).
* The mean: Eq. (5) and L101, L136, L209, L246 → V/2 (erratum); "the mean within three standard errors" → "the mean
  V/2 is confirmed (g = 1.02 ± 0.17)" (K5(a)), one clause.
* The excess sd in the drift corner (K5(b)): not an estimator artefact; the law's domain sentence narrows to
  "outside the drift corner (bf16, omega ≥ 1.9, chi ≤ 0.1)", no explanation of the log estimator added.

**FD contrast.**  SR (L25 "Finite-difference schemes show no comparable dependence", L105, L170): narrowed to
"finite differences in increment form show no such dependence" (K2 is inconclusive as registered but shows a
same-sign dependence in relaxation form).  RZ (L124): stands as worded (K6(b)); nothing to add.

**What becomes simpler and survives.**  One sentence, if any: the projected (momentum-conserving) collision, the
same scheme in exact arithmetic, makes the SR noise variance 7-80 times smaller, the RZ drift 6-20 times smaller and
the RtN stagnation threshold chi* about ten times smaller than the standard collision (K1).  The cost of the
moment-space collision is no gain at omega ≈ 1 and a loss below it; it needs no sentence beyond "conserving".

**Not for the paper.**  K3(b) count, K5(b) Monte Carlo, K5(c) re-scoring (no verdict changes), K6 kappa_post bit
table: these notes and `notes/registered-verdicts.md` only.
