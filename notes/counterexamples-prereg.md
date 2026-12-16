# Preregistration: computations a hostile referee would run against the kinetic-relaxation claim (tests A-F)

Registered before any run of this set.  The registration is the commit "Register counterexamples A-F" that
completes this file (earlier commits on the branch hold drafts); it is pushed on its own before the first run, and
its hash is recorded in `notes/counterexamples.md`.  Code: `scripts/counterexamples.py`
(designs `design_A` ... `design_F`, kernels, estimators, the SR predictor `sample_q` / `window_pred`) and
`scripts/counterexamples_analysis.py` (statistics named below), in the commits up to and including the registration.
SR predictions per point: `results/counterexamples_pred_{A,C,D,E,F}.json` and tables
`results/counterexamples_pred.md`, committed with this note.  Reference: main at ccd4554.  Anything changed after a
run has started is reported as a deviation in `notes/counterexamples.md`.

## The claim under attack

In the LBM, unlike in a finite-difference (FD) solver of the same linear PDE, the kinetic relaxation
(Kn = Kn_Delta = 1/omega - 1/2 = 3 nu) enters the round-off error, in both rounding modes and in opposite directions:

* (R1) RtN: the stagnation threshold follows chi* ≈ X0 Kn^q for omega > 1, q ≈ 1/2-0.7, over the first decay
  time, 0.3 <= chi <= 3, r <= 40; the FTCS threshold (first-difference form) moves only 17-30 % over
  0.01 <= Kn <= 1/2 and is invariant under U -> 2^k U.
* (R2) at omega = 1 (the exact LBM shear wave is the 1:4:1 FTCS update) LBM/FTCS = 2.0.
* (R3) the rule depends on the arithmetic of the quadratic equilibrium term (linear: q ≈ 1/4, X0 x2-5; split
  order: X0 x1.5-2).
* (S1) SR: sd(beta) = sqrt(1.5 kappa eps / (N chi)), kappa = c omega^2 = c / (Kn + 1/2)^2, c ≈ 3, bias V/3,
  sampled-kick theory registered before the runs.
* (S2) SR: independent of amplitude; the form of the quadratic term changes the SR error by a few per cent.
* (S3) unlike FD: the FD control has no Kn dependence of this kind.

## Conventions common to all tests

* Formats fp16 (eps = 2^-11) and bf16 (2^-8); U = 0.01 (r = 20.5 fp16, 2.56 bf16) unless stated.
* chi = nu |k|^2 / eps with k = 2 pi / N (LBM, D1Q3) or k_h^2 = 4 sin^2(pi / N) (FTCS, as `ftcs_fine`); Kn = 3 nu.
* beta: every replica has an fp64 companion with the same stored coefficients from the identical dithered state;
  beta = window-fit rate over [0.2, 1] decay times / companion rate - 1 (`sr_law` estimator, `counterexamples.measure`).
  The amplitude is the sin(k . x) projection of the velocity component along the wave's polarisation (the modulus of
  the sin and cos projections when the wave is advected, test E 'Uy').
* RtN threshold: chi50 = the beta = -1/2 crossing of the logistic fit of replica-mean beta against ln chi over a
  dense scan of integer N at fixed relaxation rates (`ftcs_fine.chi50`, the estimator of `results/intmap_band`),
  95 % run bootstrap and replica bootstrap (500 each).  A scan whose rows all lie on one side reports a bound.
* Exponent q from three or four rates: OLS slope of ln chi50 on ln Kn, 95 % from the per-rate run bootstraps.
* SR scatter: replica sd of beta, 95 % replica bootstrap; kappa_eff = Var(beta) N_nodes chi / (1.5 eps).
* SR prediction: the per-step kick covariance sampled from single steps of a stored state on the fp64 trajectory
  (512 draws at 0.2, 0.6, 1 decay times; test F also at 0, 0.01, 0.03, 0.1, 0.4), projected on the measured mode
  with the linear model (LBM, D1Q3: `sr_law.Model.shear_k`; TRT: the same with the TRT collision matrix `trt_C`;
  FTCS: the exact sin projection), then the window formula of `sr_law.predict_point`.  No constant is fitted.
* Disclosed before registration: the self-test (`results/counterexamples_selftest.log`: default paths bit-identical,
  new kernels against numpy / exact references, the generic predictor within 10 % of `sr_law.predict_point`) and
  the predictions themselves (single-step kick sampling only).  No beta of any design point below has been run.
* Verdict per test: "claim survives", "claim must be narrowed (how)", or "claim falsified", by the criteria below.

## Test A: finite differences under SR

* **Question.** Is "unlike finite differences" true under SR: at fixed chi, does the FTCS SR scatter depend on Kn?
* **What it attacks.** (S3) and the SR half of the claim.  The LBM law is kappa = c / (Kn + 1/2)^2, i.e. slope
  s = d ln kappa / d ln(Kn + 1/2) = -2 at fixed chi (a factor 8.6 between Kn = 0.01 and 1).
* **Design note.** With dx = dt = 1, (N, chi) fixes nu and hence Kn: "fixed (N, chi), varying Kn" is not possible.
  The law's Kn dependence is a dependence of kappa = Var(beta) N chi / (1.5 eps) on Kn at fixed chi (N following),
  so the test runs on fixed-chi lines (block AC: Kn in {0.01, 0.03, 0.1, 0.25, 0.5, 1.0} x chi in {0.03, 0.3, 3},
  N = nearest integer, nu recomputed so that chi is exact; points with N < 8 dropped).  The requested N axis is
  block AN: Kn x N in {16, 32, 64, 128}, chi following (kept for 0.003 <= chi <= 30).
* **Schemes.** FTCS d (first-difference/delta form, the control used so far), FTCS a (naive second difference, delta
  form), FTCS w (non-delta weighted form, the "other reasonable arithmetic"), and D1Q3 (added: the minimal kinetic
  scheme for the same linear PDE, BGK, three populations, no quadratic term) as a kinetic control.
  64 replicas, SR, U = 0.01, both formats.
* **Prediction (sampled kick; every point in `results/counterexamples_pred.md`; slope s of ln kappa_pred on
  ln(Kn + 1/2) per chi line, fp16 / bf16).**
  * FTCS d: chi 0.03: kappa 0.06 (Kn 0.01) -> 0.44 (Kn 1), s = +1.93 / +1.99; chi 0.3: 0.52 -> 0.45, s = -0.10 /
    -0.15; chi 3: s = +0.07 / +0.76 (bf16 only Kn >= 0.09).  So c_FD is predicted independent of Kn at chi >= 0.3,
    but to grow with Kn by a factor 7 at chi = 0.03, the opposite direction to the LBM.  Mechanism (from the
    sampling, not a fit): at small chi and large N the second difference is a few ulp, so the update m = nu t is
    quantised and the SR of u + m has p(1 - p) of order nu rather than of order chi.
  * FTCS a: the same pattern (chi 0.03: s = +1.85 / +1.89; chi 0.3: -0.08 / +0.11; chi 3: +0.26 / +0.90).
  * FTCS w: kappa 0.7-1.1 everywhere, s = -0.23 ... +0.10 on every line: no Kn dependence.
  * D1Q3: kappa 6.3 -> 0.93 (chi 0.03), s = -1.83 / -1.80, -1.81 / -1.83 (chi 0.3), -1.67 / -1.54 (chi 3): the
    kinetic linear scheme is predicted to carry the LBM's omega^2 (c ≈ 1.6 against D2Q9's 3).
* **Criteria.**
  * Theory check: sd / sd_pred within 0.8-1.25 at >= 80 % of the points of each scheme.
  * Slope s per chi line and pooled per scheme (per-line intercepts, both formats, block AC; 95 % from the
    per-point intervals).
  * (S3) in its literal form ("c_FD independent of Kn") survives if FTCS d has |s| <= 0.5 on every chi line; it is
    narrowed to the chi range where that holds otherwise (predicted: chi >= 0.3).
  * The "opposite direction" form survives if FTCS d has |s| <= 0.5 pooled, or s > 0 (the FD dependence, if any, has
    the other sign), with the 95 % interval excluding -1.
  * (S3) falsified for SR if FTCS d has s <= -1 (an FD scheme with a Kn dependence of the LBM's sign and at least
    half its strength).  Between: narrowed (state the measured factor).
  * If FTCS a or w has |s| > 0.5 with an interval excluding 0, the FD/LBM contrast depends on the FD arithmetic:
    reported as "between arithmetics, not between kinetic and macroscopic schemes" for that sign and strength.
  * D1Q3: s <= -1 means a kinetic scheme without a quadratic term reproduces the LBM's direction (supports
    "kinetic"); |s| <= 0.5 means the LBM's omega^2 needs the D2Q9 arithmetic (narrows "kinetic").

## Test B: the factor two at omega = 1

* **Question.** At omega = 1 the collision erases all non-equilibrium; is the LBM/FTCS factor two produced by the
  quadratic term's rounding, by the population/moment representation, or by neither?
* **What it attacks.** (R2), and any reading of (R2) as evidence for kinetic relaxation.
* **Design.** RtN, U = 0.01, both formats, omega = 1 (nu = 1/6), every integer N with 0.4 <= chi <= 3.5 (fp16
  N 61-188, bf16 22-66), 16 replicas, one chi50 per scheme.  The ladder:
  * FTCS d, FTCS a, FTCS w (macroscopic forms);
  * FTCS s6: fl(fl(fl(4u + u[-1]) + u[+1]) / 6), integer-scaled moment sum and one division, no populations;
  * D1Q3 at omega = 1: populations fl(24 u), fl(6 u) streamed, rounded moment sum, fl(m / 36) (the hand-written
    three-population 1:4:1);
  * D2Q9 column with the linear equilibrium, the split order, and the standard (Horner) scheme.
  * B2 (added): chi50 of D1Q3, D2Q9 linear and D2Q9 standard at omega 1.2, 1.5, 1.9 (0.1 <= chi <= 6, <= 40 N per
    scan), giving q for a kinetic linear scheme on the same design as the two D2Q9 forms.
* **Expectation.** Existing: D2Q9 standard 1.46 (fp16) / 1.44 (bf16) against FTCS d 0.71 / 0.72 (ratio 2.0).  No
  prediction for the intermediate rungs.
* **Criteria** (f = chi50 / chi50(FTCS d), same format, 95 % from independent run bootstraps).
  * The factor is reproduced if f(D2Q9 standard) lies in 1.7-2.3.
  * "Produced by the quadratic term's rounding": f(D2Q9 linear) <= 1.3 in both formats.
  * "Produced by the population / moment representation": f(D2Q9 linear) >= 1.6 and f(D1Q3) >= 1.6 in both
    formats; "by the moment sum and division alone" if also f(FTCS s6) >= 1.6.
  * Otherwise "neither alone"; the numbers are reported per rung.
  * In every case the omega = 1 factor may not be offered as evidence for kinetic relaxation (no non-equilibrium
    survives the collision); what the manuscript may say is fixed by the rung where the factor appears.
  * B2: a D1Q3 q >= 0.2 with an interval excluding 0 means a linear kinetic scheme has an RtN Kn dependence;
    |q| <= 0.1 means the RtN Kn dependence needs the D2Q9 arithmetic (narrows "kinetic" in R1).

## Test C: kinetic relaxation or viscosity (TRT)

* **Question.** In BGK, Kn and nu are one number.  With TRT, which rate carries the dependence: the even rate
  omega+ (sets nu), or the odd ("free") rate omega-?
* **Design.** `theory_lab.run_col` TRT path (the code of the earlier TRT runs), omega+ x omega- in {1.2, 1.5, 1.9}^2,
  both formats.
  * RtN: one dense-N chi50 scan per pair (0.1 <= chi <= 5, <= 36 N, 16 replicas): rows at fixed nu with three odd
    rates, columns at fixed odd rate with three nu.  (Deviation from the brief: dense-N scans at fixed rates instead
    of the `amp_order` chi-line design, because at fixed rates a scan gives chi50 directly from 20-36 runs.)
  * SR: chi in {0.3, 3}, N from (omega+, chi), 64 replicas.  N is fixed by chi and nu, so the requested
    "N in {32, 64}" cannot be combined with fixed chi and omega+; two chi values and two formats instead.
* **SR prediction.** Equilibrium-side errors enter the post-collision state as omega+ times their symmetric part plus
  omega- times their antisymmetric part.  In the x-odd sector the symmetric part is Pi_xy alone; J_x and the odd
  ghost are antisymmetric.  So the J-kicks, which dominate the shear random walk, should scale with omega-, and the
  BGK omega^2 should become mostly omega-^2.  Sampled (33 points; bf16 at omega+ 1.9, chi 3 has N < 8): kappa =
  4.1-4.4 (omega- 1.2), 6.2-7.1 (1.5), 9.7-11.2 (1.9), whatever omega+; the fit kappa = c omega+^a omega-^b gives
  a = -0.06, b = +1.94.  Prediction: under SR the dependence is carried entirely by the odd (free) rate.
* **Criteria.**
  * Theory check: sd / sd_pred within 0.8-1.25 at >= 80 % of the SR points.
  * Fit kappa = c omega+^a omega-^b, measured and predicted; report which exponent carries BGK's 2.
  * RtN: ln chi50 spans along omega- at fixed omega+ (S-) and along omega+ at fixed omega- (S+), with 95 %.
    * "Viscosity only": the S- intervals contain 0 at every omega+ and S+ >= 0.3 (a factor 1.35) at every omega-.
    * "Free rate only": the reverse.
    * Otherwise "both rates", with the additive effects (ranges of row and column means) reported.
  * "Viscosity only" or "free rate only" in either mode narrows the claim: "kinetic relaxation" must be renamed to
    the rate that carries the effect in that mode.

## Test D: geometry

* **Question.** Is the one-column geometry special?
* **(i) 2D N x N, axis wave, every node dithered independently.**
  * SR, 6 points (fp16 omega 1.5 chi 1, omega 1.9 chi 0.3, omega 1.2 chi 3; bf16 omega 1.2 chi 0.3, omega 1.5
    chi 0.3, omega 1.9 chi 0.03), 32 replicas, plus the column at the same (N, omega), 64 replicas.  Prediction:
    the column law with N -> N^2 in the averaging, sd_2D = sd_col(pred) / sqrt(N), same omega factor.  Predicted
    sd (column / 2D): fp16 omega 1.5 chi 1, N 67: 0.0085 / 0.0010; fp16 omega 1.9 chi 0.3, N 49: 0.023 / 0.0033;
    fp16 omega 1.2 chi 3, N 55: 0.0043 / 0.00059; bf16 omega 1.2 chi 0.3, N 61: 0.038 / 0.0048; bf16 omega 1.5
    chi 0.3, N 43: 0.056 / 0.0085; bf16 omega 1.9 chi 0.03, N 54: 0.19 / 0.026.  Oblique (bf16): (1, 1) N 87, 61,
    42: 0.0035, 0.0060, 0.020; (1, 2) N 137, 97, 67: 0.0021, 0.0038, 0.012 (omega 1.2, 1.5, 1.9).
  * RtN: chi50 at omega 1.5, 1.9 (fp16) and 1.2, 1.5, 1.9 (bf16), N <= 96 (0.1 <= chi <= 5, <= 30 N; 8 replicas in
    2D, 16 in the column on the same N list).  fp16 at omega 1.2 needs N ~ 100-170: cut for cost.
* **(ii) Oblique waves** k = (1, 1) and (1, 2), velocity perpendicular: bf16 chi50 at omega 1.2, 1.5, 1.9 and fp16
  at omega 1.9 (N <= 96); SR at bf16 omega 1.2, 1.5 (chi 0.3) and 1.9 (chi 0.1) per orientation, predicted by the
  isotropic extension (kappa of the column at the same omega and chi, averaged over N^2 nodes).  The requested "two
  chi lines" are replaced by the three fixed-omega scans, as in C.
* **Expectation (RtN).** Under the rule, the 2D and oblique thresholds have the column's q.
* **Criteria.**
  * SR: sd / sd_pred within 0.8-1.25 at >= 5 of 6 axis points (survives: the law carries over with N -> N^2);
    oblique within 0.67-1.5 at >= 5 of 6, with the omega ordering of sd preserved.
  * RtN: per format and geometry, q against the column's q (same N lists).  Damage: q below half the column's with
    an interval excluding the column's q, or q <= 0, in the 2D axis or an oblique wave.  2D/column chi50 ratios
    reported per omega.
  * Falsified as a general statement if the RtN Kn dependence vanishes (q interval containing 0) for the 2D axis
    wave in both formats; otherwise narrowed to the geometries where it holds.

## Test E: background state

* **Question.** Do the threshold rule and its Kn dependence survive a mean flow or a density offset?
* **Design.** Column, wave U = 0.01 on: U0 = U, 10 U along x (across k: u_x = U0 + U sin ky); U0 = U, 10 U along y
  (along k: the wave is advected; amplitude = modulus of the sin and cos projections); rho0 = 1.01, 1.1; the rest
  state.  RtN: chi50 at omega 1.2, 1.5, 1.9 per case and format (0.1 <= chi <= 20, 8 <= N <= 400, <= 36 N).  SR:
  omega 1.5, chi 0.3, 64 replicas, every case and format (14 points).
* **SR prediction.** The kick scales with the ulp of the stored populations, so kappa grows as the populations grow
  relative to the wave; sampled at the background state (rest-state propagation model; for the advected case the
  sin and cos functionals are averaged).  Sampled kappa at 0.2 / 0.6 / 1 decay times (rest: 5.9-7.5):
  * U0x = U: 22-25, 30-34, 56-61 (fp16 / bf16); U0x = 10 U: 960-1040, 2000-2100, 5500 (sd 0.22 fp16, 1.04 bf16);
  * U0y = U: 4.4-5.8 (below rest); U0y = 10 U: 39-41, 83, 174;
  * rho0 = 1.01: 8-11; rho0 = 1.1: 21-45.
  * kappa grows during the decay whenever the background is fixed and the wave decays (the ratio wave/background
    falls), so "independent of amplitude" is predicted to hold only at rest.
* **RtN expectation.** From the rule's amplitude dependence (d ln X0 / d ln r = -0.23 fp16, -0.14 bf16), a
  background that lowers the wave-to-ulp ratio raises X0; q is expected to stay.
* **Criteria.**
  * SR: sd / sd_pred within 0.8-1.25 at >= 80 % of points; kappa / kappa_rest reported.
  * RtN: survives if per case q lies within 0.2 of the rest q of the same format (or the intervals overlap) and
    chi50 increases with Kn.  Narrowed if q differs by more than 0.2 with non-overlapping intervals, or chi50 is
    flat or decreasing in Kn, in a case; the backgrounds are named.

## Test F: a second mode

* **Question.** Is the RtN threshold of a mode a property of the mode in isolation?
* **Design.** Column, slow mode U1 = 0.01 sin(ky) plus U2 sin(m k y), m in {3, 8, N/4} (N/m >= 4), U2/U1 in
  {0.1, 1, 10}; beta of the slow mode (its sin projection; the modes are orthogonal on the grid).  RtN chi50 at omega
  1.2, 1.5, 1.9 per (m, ratio, format) (0.1 <= chi <= 6, <= 36 N) against the single mode (test E 'rest', same
  design).  SR: 6 points (fp16 m 3 ratio 10 and 1, m 8 ratio 10, m N/4 ratio 10; bf16 m 3 and N/4 ratio 10) at
  omega 1.5, chi 0.3, 64 replicas.
* **SR prediction.** Variances add: the kicks of the two-mode state projected on the slow mode, snapshots from t = 0
  because the fast mode lives early.  The fast mode raises kappa by up to x80 before 0.2 decay times (m 3,
  ratio 10: 435 at t = 0, 16 at 0.2), but only the increments inside the [0.2, 1] window enter sd(beta), so the
  predicted sd is the single-mode one within 5 % at all six points (fp16 0.011-0.0116, bf16 0.054-0.055).
* **RtN expectation.** If the rule is a property of the slow mode alone, chi50 is unchanged.
* **Criteria.**
  * SR: sd / sd_pred within 0.8-1.25 at >= 5 of 6.
  * RtN: survives if chi50(two modes) / chi50(single) lies within 0.8-1.25 (or its interval overlaps that band) in
    >= 80 % of the (m, ratio, omega, format) cells.  Narrowed ("single-mode result") if >= 20 % of the cells, or
    every ratio-10 cell, fall outside with intervals excluding 1; the direction is stated (stagnation relieved
    < 0.8, aggravated > 1.25).

## Test G

Only if budget remains; not registered here.

## Budget

* `counterexamples.py estimate` (per replica-node-step constants guessed from `sr_law.COST_NS`): A 1.5, B 1.25,
  C 1.2, D 5.1, E 2.4, F 3.2 core-h, 14.5 in all; doubled for the known underestimate, about 29 core-h against the
  30 core-h ceiling.  The constants are recalibrated on the A and B runs before C-F are queued; if the projection
  exceeds the ceiling, designs are thinned (fewer N per scan first, then the D oblique fp16 scans), never tests,
  and every cut is reported.
* Runs on host B through the private tsp queue, at most 4 workers per job.

## Addendum, 2026-11-13: test H (rounding toward zero), registered before any H run

Requested after the A-F registration (it replaces the optional G).  Written after the A, B, E results were seen; no H
point has been run.  Code: `design_H`, `sample_c`, `predict_ops`, `measure(..., ne > 1)` (first-passage estimator of
`rz_scan.passage`) in `scripts/counterexamples.py`.  RZ = `lbmlp.fast._round` mode 2 (truncation) in every kernel
(the `_radd` exponent-gap correction of `rz_scan` is not applied; it matters only for bf16 sums with an exponent
gap beyond fp64, i.e. never here).  Predictions: `results/counterexamples_pred_H.json` (136 points) and
`results/counterexamples_pred_H_ops.json` (per-operation count).

* **Claim under test (from `notes/rz-scan.md`).** beta = c / chi with c = kappa_post + B omega, B ≈ 6.6, counted per
  operation, measured only at omega 1.5-1.99, with the first-passage estimator, no FD control, no form control.
* **Two predictors, both with measured inputs (said explicitly).**
  * Per-operation count (`rz_theory.work`, unchanged, N = 32, 4 replicas, first e-fold): every op's shrink
    kappa_k and its exact fraction are measured on the RZ trajectory itself; the sensitivities s_k are injected in
    fp64.  So the count is a decomposition of a measured single-step bias, not an a-priori number.
  * Point predictor (`sample_c`): the mean single-step RZ bias projected on the measured mode, from 32 stored states
    on the fp64 trajectory at 0.2, 0.6, 1 decay times (the total that the count decomposes, to 0.3 % in rz_theory),
    at every design point and for every scheme.  Predicted beta = c / chi.
* **Count results (fp16 / bf16).**
  * c_total = 4.56 / 4.72 (omega 0.6), 5.75 / 5.79 (0.8), 6.30 / 6.54 (1.0), 8.50 / 8.42 (1.2), 9.43 / 9.62 (1.35),
    10.01 / 10.19 (1.5), 13.06 / 13.00 (1.9); c_sum within 0.3 % of c_total everywhere.
  * kappa_post = 0.53 / 0.71, 0.55 / 0.51, 0 / 0 (omega = 1: the post store is G_eq exactly), 0.74 / 0.49, 0.73 / 0.73,
    0.35 / 0.34, 0.63 / 0.60.
  * B = (c - kappa_post) / omega = 6.31-6.73 (fp16), 6.54-6.70 (bf16): constant within ±3.5 %.
  * c / omega = 6.3-7.6 (fp16), 6.5-7.9 (bf16): varies by 20 %.
  * **Prediction:** the affine law holds down to omega = 0.6 with B constant; the proportional law c ∝ omega fails
    (because kappa_post is not proportional to omega: it vanishes at omega = 1).
* **Design.**
  * H1: D2Q9 standard, omega in {0.6, 0.8, 1.0, 1.2, 1.35, 1.5, 1.9} x N in {8, 12, 16, 32, 64} (chi follows; N = 8,
    12 added because RZ needs large chi for small beta), kept where chi >= 0.3, both formats, 8 replicas.  Requested
    0.01 < beta < 0.5 cannot be met at high omega with N >= 8 (fp16 omega 1.9: beta >= 1.1; bf16 omega >= 1.35:
    beta >= 0.7), so: the window estimator is evaluated where the predicted beta lies in 0.01-0.5 (26 points), the
    first-passage estimator where it is below 3, and fp32 (H4) supplies small beta at every omega.
  * H2: FTCS d on fixed-chi lines chi in {3, 10, 30} over Kn in {0.01, 0.1, 0.5, 1.0} (N follows, N >= 8; 16 points).
    (Same (N, chi) for all Kn is impossible, as in A.)
  * H3: split and linear at omega 1, 1.5, 1.9 on the H1 points.
  * H4: fp32 at omega 0.6, 1.0, 1.5, 1.9, chi = 300 (N 139-927), 4 replicas (2 points requested; 4 for the c(omega)
    line at small beta).
* **Predictions for H2-H4 (point predictor).**
  * H2: c_FD = 0.51-0.85 (fp16), 0.25-0.66 (bf16); along each chi line it moves by up to x1.3 (fp16) and x2.5 (bf16 chi 3,
    Kn 0.1 -> 0.5) without a monotone trend.  The LBM's c falls by x2.7 from Kn = 0.01 to 1 (omega 1.96 -> 0.67).
    Prediction: c_FD is 10-20 times smaller than the LBM's and has no systematic Kn dependence.
  * H3: c_split / c_horner = 0.85-0.87, c_linear / c_horner = 0.66-0.75 (fp16 and bf16, omega 1-1.9).  Prediction: the
    arithmetic of the equilibrium changes the RZ bias by 15 % (split) and 25-35 % (linear), i.e. by tens of per cent,
    in proportion to the rounded operations removed, against a few per cent under SR.
  * H4: fp32 c = 4.86, 6.65, 10.58, 13.47 at omega 0.6, 1.0, 1.5, 1.9: within 2-7 % of the 16-bit count.
* **Criteria.**
  * H1 count: measured c (both estimators) / predicted c within 0.9-1.1 at >= 80 % of the evaluated points.  Fails if
    the count misses by more than 10 % at more than 20 % of points.
  * H1 form: proportional law survives if c / omega (fp32 and the fp16 points with beta < 0.5) varies by <= 10 %
    over omega 0.6-1.9; affine law survives if B_meas = (c_meas - kappa_post) / omega varies by <= 10 % (kappa_post
    from the count at the same omega and format).
  * Both estimators: the window fit and the first passage agree within 10 % where both are evaluated.
  * H2: "unlike FD" survives for RZ if c_FD is below 0.2 c_LBM at the same Kn on every line and the pooled slope
    d ln c_FD / d ln(Kn + 1/2) lies in -0.5 ... +0.5 (the LBM's is about -0.9); narrowed if only the size, not the Kn
    independence, holds.
  * H3: measured ratios within 10 % of the predicted ratios.  "Tens of per cent" (first-moment analogue) if the
    measured ratio departs from 1 by >= 10 %; "a few per cent" if within 5 %.
  * H4: fp32 c within 10 % of the 16-bit c at the same omega (format independence).

## Addendum, 2026-11-13: cut of the test D design (before any D result)

The first D run was stopped after 32 minutes, before any D point had finished (no D result exists).  Timing on host B:
the 2D kernel with its full-replica fp64 companion costs 3.2 us per replica-node-step, against the 0.5 us assumed in
the estimate, so D as registered would have cost about 27 core-h and broken the 30 core-h ceiling.  Cut (design, not
test; criteria unchanged): RtN scans in 2D and the column scans on the same N lists from <= 30 to <= 15 N per scan;
2D RtN replicas 8 -> 4; 2D SR replicas 32 -> 16 (the 95 % interval of an sd widens from about ±25 % to ±35 %).
Projected D cost about 10 core-h.

## Addendum, 2026-11-13: test R (rotation and reflection of the wave), registered before any R run

Requested after the A-H results.  No R point has been run; the self-test and the predictions below were.  Code:
`TCol`, `tf_forward`, `tf_backward`, `design_R`, `selftest_R` in `scripts/counterexamples.py`.

* **Question.** The lattice is symmetric under a 90-degree rotation and under y -> -y in exact arithmetic, but the
  kernel adds populations in index order (moments, equilibrium), and rounded sums are not associative.  Does the
  round-off error of the shear wave change when the wave is rotated (u_y(x) on NX = N, NY = 1 instead of u_x(y) on
  NX = 1, NY = N) or reflected, with the same code path (`lbmlp.fast._run` for all three) and the same index order?
* **Design.** The column, the rotated and the reflected wave start from the same dithered column state, mapped
  exactly (populations relabelled by the rotation / reflection, nodes moved); beta is measured after mapping the
  state back, against each run's own fp64 companion.  So a paired difference is the order of operations alone.
  * R1 / R5 (RtN): chi50 at omega 1.2, 1.5, 1.9, both formats, every integer N with 0.1 <= chi <= 6 thinned to <= 24,
    16 replicas, for col, rot and ref on the same N lists and the same initial states; beta paired per (N, omega).
  * R2 (SR): 6 points (fp16, bf16; omega 1.2, 1.5, 1.9; chi 0.3), 64 replicas, col and rot.
  * R3 (RZ): fp16 at (omega, N) = (0.8, 16), (1.2, 16), (1.5, 12), 8 replicas, col and rot.
  * R4 (control, done in the self-test): the rotated and the reflected wave stepped in the correspondingly permuted
    index order (map back, step the column kernel, map forward) are bit-identical to the column, population for
    population, in both formats (`results/counterexamples_selftest.log`).  In the kernel's own order 411-432 of 432
    populations differ from the column after 200 RNE steps (24 nodes, 2 replicas).  In fp64 the three agree to 1e-15.
* **Predictions.**
  * R2: sd_rot / sd_col = 0.95-1.03 (the sampled kick; the spread is the sampling error of the predictor).
    Expectation: kappa changes by a few per cent at most.
  * R3: c_rot / c_col = 1.000-1.004 from the single-step bias.
  * R1 / R5: no prediction from a theory.  Expectation from the realisation scatter seen before (new seeds on the same
    configurations moved beta by sd 0.01-0.08 per configuration and q by up to 0.1-0.3, `notes/v10-short-tests.md`):
    a different order of the sums is a different realisation of the rounding, so paired d beta of that size and
    chi50 ratios within about ±20 % are expected; a systematic shift beyond that would mean the order itself matters.
* **Criteria.**
  * R1 / R5: "rotation (reflection) symmetric in the RtN threshold" if every chi50 ratio rot / col (ref / col) has a
    95 % interval containing 1 or lies within 0.8-1.25.  The paired |d beta| is compared with the replica scatter
    (2 se of the paired difference): reported as the fraction of configurations beyond it, and the median |d beta|.
    Falsified (order matters) if >= 2 of the 6 ratios per transformation lie outside 0.8-1.25 with intervals
    excluding 1.
  * R2: sd_rot / sd_col within 0.85-1.18 at >= 5 of 6 points.
  * R3: c_rot / c_col within 0.97-1.03 at 3 of 3.
* **Budget.** `estimate`: 1.4 core-h (444 runs), column-type runs on host B, single tsp slot, 4 workers.
