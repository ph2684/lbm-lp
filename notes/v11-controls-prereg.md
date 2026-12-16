# Preregistration: the controls asked for by the v10 referees (tests K1-K7)

Registered before any run of this set.  The registration is the commit that adds this file; it is pushed on its own
before the first run.  Per-point predictions that need code (sampled kicks, counts) are committed as dated addenda
(`results/v11_pred_*.json` and a section "Addendum" below), each pushed before the runs it predicts.  Code:
`scripts/v11_controls.py` (sub-commands per test).  Data reference: main at 5d1336b.  Referee reports:
`paper/referee-v10-{A1,A2,B1,B2}.md`.  Anything changed after a run has started is reported as a deviation in
`notes/v11-controls.md`.  `paper/main.tex` (not in this public snapshot) is not edited here; line numbers below refer to it at 5d1336b.

## The claim and the identity that threatens it

The title and conclusion (L18, L25, L39, L182): the round-off error reaches the flow "through the relaxation of the
odd non-equilibrium moments", a rate absent from the macroscopic equation; under SR the variance carries the odd
rate (kappa ≈ 3 omega^2 in BGK, ∝ omega_+^0.01 omega_-^1.76 in TRT).

The coded collision is G* = G_eq + (sigma_+ - 1) sym(G - G_eq) + (sigma_- - 1) antisym(G - G_eq), sigma = 2 - omega,
with G_eq rebuilt from rounded moments.  Its first moment is

    j* = j + omega_- (j_eq,computed - j),                                                     (I)

so every rounding that makes the momentum of the computed equilibrium differ from the stored momentum is written into
the conserved momentum with weight omega_- (BGK: omega).  To first order the per-step kick variance on the shear mode is

    kappa ≈ omega_-^2 kappa_eq + kappa_store,                                                  (II)

kappa_eq from the equilibrium-side roundings (moment sums, division, polynomial, assembly), kappa_store from the
roundings after the equilibrium (non-equilibrium, relaxation, store).  The existing group budget
(`notes/sr-law.md` §7.2: relaxation group 14 % of kappa at omega 0.6, 1 % at 1.98) gives kappa_store ≈ 0.12-0.15 and
kappa_eq ≈ 2.8 for the Horner BGK column, i.e. kappa ≈ 2.8 omega^2 + 0.13.  If (II) is the whole mechanism, the
omega dependence is a loss of discrete momentum conservation of a population-space collision with recomputed
moments, not a property of the odd ghost moments.  K1-K3 decide this.

## Conventions common to all tests

* Formats fp16 (eps = 2^-11), bf16 (2^-8), fp32 (2^-24 where stated); U = 0.01; shifted int36 storage; N_x = 1
  column unless stated.  chi = nu k^2 / eps (LBM), nu k_h^2 / eps with k_h^2 = 4 sin^2(pi/N) (FD).
* Estimators: those of `scripts/counterexamples.py` (`measure`: every replica has an fp64 companion with the same
  stored coefficients from the identical dithered state; beta = window-fit rate over [0.2, 1] decay times / companion
  rate - 1; RZ also the first-passage beta_1; RtN chi* = chi50 of the logistic fit, `ftcs_fine.chi50`, run and
  replica bootstrap, bounds reported as bounds).  kappa_eff = Var(beta) N chi / (1.5 eps).  Any replica whose
  amplitude changes sign in the window (beta = NaN) is counted and reported per point; for every sd criterion below
  a point that loses more than 10 % of its replicas counts as a failure.
* SR prediction: `counterexamples.sample_q` / `window_pred` (512 single SR steps of a stored state on the fp64
  trajectory at 0.2, 0.6, 1 decay times, projected on the measured mode with the left eigenvector of the exact
  linear step).  Nothing fitted.  The mean prediction is V/2 (= Var/3), as the registered code always computed; the
  "V/3" printed in Eq. (5) (L98), L101, L136, L209, L246 and in `notes/sr-law*.md` is an erratum.
* Seeds carry the tag "V11" and do not depend on the collision switch, so the collisions of one design start from
  identical dithered states (paired).
* Exponents of omega are OLS slopes of ln kappa on ln omega with a bootstrap over the per-point replica resamples;
  they are descriptive, with the full table of points beside them.

## K1: momentum-conserving collisions

**Question.** Does the omega (omega_-) dependence of the SR noise survive a collision that conserves the stored
density and momentum up to the rounding of the store, i.e. without the term omega_- (j_eq,computed - j)?

**Collisions** (switch `coll` of a column kernel in `v11_controls.py` that is a copy of `theory_lab.run_col` on the
shifted path; `coll = 0` is bit-identical to `run_col` under RNE, SR and RZ for BGK and TRT, Horner / split /
linear; self-test before the runs):

* (a) `mrt`: moment space.  The nine moments of Lallemand-Luo (rho, e, eps, j_x, q_x, j_y, q_y, p_xx, p_xy; integer
  rows) are summed once from the stored populations (rounded, in population index order).  rho, j are passed
  through unrelaxed.  Equilibrium moments of the shifted int36 populations: e = 3 R u^2 - 2 m, eps = m - 3 R u^2,
  q = -j, p_xx = R (u_x^2 - u_y^2), p_xy = R u_x u_y (R = 36 + m; u, u^2 rounded as in the standard kernel).  Each
  non-conserved moment relaxes in sigma form, m* = m_eq + (sigma m_neq - m_neq), with sigma_+ for e, eps, p_xx, p_xy
  and sigma_- for q_x, q_y (BGK: sigma_+ = sigma_-).  Back-transform G*_i = sum_k M_ki fl(m*_k / n_k) with
  n = (9, 36, 36, 6, 12, 6, 12, 4, 4), the sum in moment order k = 0..8, every add rounded; multiplications by
  M_ki in {±1, ±2, ±4} are exact.  Rounded: every sum, product, quotient and add above.
* (b) `proj`: population space with the non-equilibrium projected to zero density and momentum before relaxation.
  m, j, R, rho, u and G_eq exactly as the standard kernel; neq_i = fl(G_i - G_eq,i); dm, dj_x, dj_y summed from neq
  in the order of m, j; p_m = fl(dm/36), p_x = fl(dj_x/12), p_y = fl(dj_y/12); neq'_i = fl(neq_i - fl(K_i fl(p_m +
  c_i . p))) (c_i . p exact on the axes, one rounded add on the diagonals); then the standard relaxation of neq'
  (BGK: v = fl(fl(sigma neq') - neq'); TRT: the sym / antisym split of `run_col`) added to the stored population,
  G* = fl(G + v).  In exact arithmetic neq' has zero density and momentum and G - omega neq' = G_eq + (1 - omega) neq,
  so the scheme is the standard one.  Rounded: every operation above.
* Both are the same scheme as the standard collision in exact arithmetic: verified in fp64 (max relative difference
  of the populations after 2000 steps ≤ 1e-12, BGK and TRT) before the runs.

**Prediction (identity).** (a) The momentum is the rounded sum, passed through, plus the back-transform roundings,
all with weight 1: the omega^2 kappa_eq term goes and is replaced by an omega-independent term of the same order
(the moment sums carry 54-64 % of kappa_eq in BGK); predicted kappa_mrt nearly constant in omega, of order 1-6,
slope d ln kappa / d ln omega in [-0.5, 0.5] over 0.6-1.98.  (b) The equilibrium-side momentum defect is projected
out; what reaches the momentum is the store rounding (weight 1) and the ghost part of the equilibrium error (weight
omega, projected on the wave only through the ghost components of the left eigenvector, O(k)); predicted kappa_proj
≈ kappa_store, of order 0.1-0.5, slope in [-0.5, 0.7], and kappa_proj(1.98) ≤ 0.1 kappa_std(1.98).  Per-point
sampled-kick predictions for all three collisions: addendum before the runs.

**Design.**
* SR, BGK: omega in {0.6, 1, 1.2, 1.5, 1.9, 1.98} x fp16, bf16 x {block K1c: chi in {0.3, 3}, N = nearest integer
  (N ≥ 8); block K1n: N in {32, 64}, chi following, kept for 0.01 ≤ chi ≤ 30} x coll in {std, mrt, proj}; 64
  replicas.
* SR, TRT: omega_+ x omega_- in {1.2, 1.5, 1.9}^2, chi = 0.3 (N from omega_+), both formats, three collisions, 64
  replicas.
* RZ: omega in {0.6, 1, 1.5, 1.9}, fp32 at chi = 300 (N following, 4 replicas, as test H4) and fp16, bf16 at N = 12
  (8 replicas); three collisions; beta (window) and beta_1 (first passage), c = beta chi.  Single-step RZ
  prediction of c (`counterexamples.sample_c`) per point in the addendum.
* RtN: omega in {1.2, 1.5, 1.9}, both formats, three collisions, dense N scan with chi in [0.1, 6] (≤ 40 N, 16
  replicas; the B2 design of `notes/counterexamples-prereg.md` with the V11 seeds, the standard collision re-run in
  the same design).

**Criteria and consequences** (kappa_eff from the measured sd(beta); pooled slope per collision and format over
the BGK points, both blocks):
* K1-SR-1 (does the law hold for the new collisions?): ≥ 80 % of points within 0.8-1.25 of the sampled-kick sd,
  per collision.  Failure means the comparison below uses measured kappa_eff only.
* K1-SR-2 (the decisive one): for a conserving collision, pooled slope s = d ln kappa_eff / d ln omega with its 95 %
  interval inside [-0.7, 0.7], and kappa_eff(1.98) / kappa_eff(0.6) in [0.5, 2] per (format, block) line at ≥ 75 %
  of lines → **the omega dependence vanishes with a conserving collision; the title claim falls**: the finding is a
  property of the population-space collision with recomputed moments (identity (I)).  Then L18, L25 ("We show that
  this rate enters the round-off error"), L35 last three sentences, L39 first two sentences, L105 ("What makes the
  law kinetic is the factor kappa"), L170 first sentence and L182 first sentence fall; L105-L107 TRT and
  three-population sentences survive only as statements about population-space collisions.  If s ≥ 1.5 for both
  conserving collisions → the claim survives this control.  Otherwise (one collision in each class, or 0.7 < s <
  1.5) → narrowed to "population-space collisions with recomputed equilibrium", with the measured slopes stated.
* K1-TRT: exponent of omega_- of kappa_eff in [-0.5, 0.5] for a conserving collision → "the free odd rate carries the
  noise" (L25, L105, L182) falls with it; exponent ≥ 1.2 → survives.
* K1-RZ: c_conserving(1.9) / c_conserving(0.6) in [0.67, 1.5] → the B omega term of Eq. (6) is the same momentum
  defect (first moment); the RZ law is then also a property of the collision form, and "affine in the relaxation
  rate" (L25, L109, L124, L182) falls in favour of "c = kappa_post + B omega_- for population-space collisions".
* K1-RtN (no theory): chi*_conserving / chi*_std per (omega, format) with its interval; "the threshold changes" if the
  interval excludes [0.8, 1.25].  Reported as the cost of the conserving collision under RtN (no law asserted).
* Exact-arithmetic identity: if the fp64 check fails, the collision is not a control and is dropped.

## K2: finite differences in relaxation form

**Question.** Does an FD scheme acquire kappa ∝ omega^2 when written as "recompute a rounded target and relax
towards it"?

**Scheme.** u_tilde = fl(u + fl(d' fl(fl(u_+ - u) - fl(u - u_-)))) (the Croci-Giles first-difference update with
mesh ratio d'), delta = fl(u_tilde - u) (exact by Sterbenz), u_new = fl(u + fl(omega delta)), with stored
coefficients omega_hat = fl(omega), d' = fl(d / omega_hat).  Exact algebra: u_new = u + omega_hat d' Delta^2 u, the
FTCS scheme with mesh ratio d_eff = omega_hat d' = d (1 + O(eps)) for every omega; the companion uses the same stored
coefficients, chi uses d_eff.  At omega = 1 the scheme is the first-difference form (delta is exact and u + delta =
u_tilde).

**Prediction (identity).** The rounding of u_tilde (one full-amplitude rounding, variance kappa_1) enters u_new with
weight omega; the final add is one more full-amplitude rounding with weight 1, exact at omega = 1; the product
omega delta is increment-sized.  Hence kappa_relax ≈ kappa_1 (omega^2 + [omega ≠ 1]), kappa_1 ≈ kappa of the
first-difference form at the same point: kappa_relax / kappa_d ≈ 1.36, 1, 2.44, 3.25, 4.61, 4.92 at omega = 0.6, 1,
1.2, 1.5, 1.9, 1.98.  Sampled-kick predictions per point in the addendum.

**Design.** d in {0.05, 0.25} x chi in {0.3, 3} (N from chi, N ≥ 8) x omega in {0.6, 1, 1.2, 1.5, 1.9, 1.98} x fp16,
bf16, 64 replicas; the first-difference form (`ftcs_d`) at the same (d, chi, format) as reference (8 points).

**Criteria and consequences.**
* K2-1: measured kappa_relax / kappa_d within a factor 1.33 of omega^2 + [omega ≠ 1] at ≥ 75 % of the 48 points,
  and the pooled slope of ln kappa_relax on ln omega over omega ≠ 1 ≥ 0.8 → **yes, an FD scheme in relaxation form
  shows the omega dependence**: the contrast drawn in the manuscript (L25 "Finite-difference schemes show no
  comparable dependence", L39, L105 FD sentence, L170 first sentence) is between "recompute a target and relax
  towards it" and "increment", not between kinetic and macroscopic; those sentences must be rewritten so.
* Slope ≤ 0.3 with the ratio ≈ 1 → no; the FD contrast survives this control.  Otherwise inconclusive (stated).

## K3: kappa a priori (single-step sampling and counting only; no long runs)

**Questions and predictions.**
* (a) Decomposition of the sampled kick on the shear mode: momentum (J) part vs ghost part (Pi_xy, Q) of the
  pre-streaming x-odd kick, with the cross term; and by rounding groups (equilibrium side: moments, division, u^2,
  polynomial, assembly; relaxation side: neq and relaxation products; store: the final add), from single steps with
  only that group rounded (mask; the sum vs all-rounded reported).  Fit kappa = omega^2 kappa_eq + kappa_store over
  omega per format, N and equilibrium form.  Prediction from (I): the J part carries ≥ 80 % of kappa and of its
  omega dependence at N ≥ 32; kappa_store ≈ 0.1-0.2; kappa_eq ≈ 2.5-3.2.
* (b) Second-moment per-operation count.  For each rounded operation k at node y: s_k(y) = the response of the
  wave amplitude (left-eigenvector functional) to a unit error in that result (fp64 linear response, derived),
  y_k(y) = the exact result of the rounded operands on the stored state (derived from the fp64 trajectory, operands
  rounded RNE).  Three counts: (i) exact-p: Var = ulp(y_k)^2 p(1 - p) with p the exact fractional position (a
  linearity and additivity check; expected to reproduce the sampled kappa within its sampling error, ±10 %);
  (ii) a priori: Var = (1 - f_k) (2/3) <1/m^2> eps^2 y_k^2 for normal results, with <1/m^2> = 1/(2 ln 2) (log-uniform
  significand) and f_k the measured exact fraction of that operation (measured input, as the RZ count uses measured
  shrinks), ulp_min^2 (1 - f_k)/6 for subnormal results; (iii) as (ii) with f_k = 0 for every operation.
  kappa_count = (N / eps^2) sum_{k,y} s_k(y)^2 Var_k(y) / (a A)^2.  Prediction: (ii) within ±25 % of the sampled
  kappa at ≥ 80 % of the configurations; (iii) overestimates where sums of 16-bit numbers are often exact.
* (c) kappa against N (16-128) and along the run (0, 0.2, 0.6, 1, 2 decay times).  Prediction: kappa / omega^2
  varies by ≤ ±20 % with N at fixed omega (the referees found 2.4-3.5 over the registered design; no theory for the
  N trend).

**Design.** omega in {0.6, 0.8, 1, 1.2, 1.5, 1.7, 1.9, 1.98} x N in {16, 32, 64, 128} x fp16, bf16 x Horner, split,
linear; 512 draws per snapshot.  (a) and (c) on all; (b) on all at the 0.6 decay-time snapshot and at N = 32 on all
snapshots.

**Criteria and consequences.**
* K3-a: J fraction ≥ 0.8 of kappa at ≥ 80 % of N ≥ 32 configurations → the "odd non-equilibrium moment" that
  carries the noise is the conserved momentum (L35 "its odd part by the free one" must say "the momentum defect of
  the rounded equilibrium"); < 0.5 → the ghost moments carry it and the kinetic reading gains support.
* K3-b: count (ii) within ±25 % at ≥ 80 % → kappa is derived a priori from magnitudes, exact fractions and
  sensitivities, and "without fitted constants" (L25, L39) can stand with "measured exact fractions" stated; else the
  abstract must say that kappa is sampled from the scheme's own arithmetic.  The fit "kappa ≈ 2.95 omega^2" is a fit
  at N = 64 in any case (L105 must say so).
* K3-c: report only (descriptive).

## K4: kappa sampled at the two-dimensional state

**Question.** Is the "oblique exception" (L39, L107, L254, Table II) an unsampled kappa?

**Prediction method.** The kick of one SR step of the stored N x N state (lbmlp.fast kernel, every node dithered
independently) minus the fp64 step, 512 draws at 0.2, 0.6, 1 decay times, projected on the measured mode with the
left eigenvector of the 9 x 9 Fourier symbol of the linear BGK step at the wave vector (both +-k, combined into the
sin projection of the polarised velocity as `sr_law.Model.shear_k`); window formula as before; kappa_2D = q N^2 /
eps^2.  Self-test: on identical columns the functional equals the column functional; it is a left eigenvector of
the fp64 linear step.  No new beta runs: the measured sd of the six oblique (block DOS) and six axis (D2S) points of
`results/counterexamples_D.json` are re-scored.  No theory predicts the anisotropy.

**Criteria (the registered ones of test D, unchanged).** Axis: ≥ 5 of 6 within 0.8-1.25.  Oblique: ≥ 5 of 6 within
0.67-1.5 → the oblique exception disappears; "with one measured exception, oblique waves under SR" (L39) and L254
last sentence fall, Table II row becomes P.  Fewer → the exception stands with the sampled kappa.

## K5: the SR mean and the estimator

* (a) Correct statement: <beta> = V/2.  Powered test: the variance z^2 of "mean = V/2 vs 0" per replica is V/6 and
  the cost per replica ∝ N^3 / nu, so small N is cheapest.  Design: bf16 and fp16, N in {8, 12}, omega in {1.2, 1.5,
  1.9} (chi follows, ≥ 0.3 everywhere: outside the drift corner), standard BGK column, replicas chosen per point so
  that the expected z of V/2 against zero is ≥ 5 (≤ 2^19 replicas, in chunks with independent seeds); prediction
  per point = the sampled-kick bias.  Criteria: pooled g = sum(m b / se^2) / sum(b^2 / se^2) (m measured mean, b
  predicted bias) with 95 % interval: contains 1 and excludes 0 → **mean V/2 resolved and confirmed**; excludes 1 →
  the mean prediction fails (report g); per point |m - b| ≤ 3 se at ≥ 5 of 6 points per format.  Also the pooled g
  over the WP2 points outside the drift corner (expected z only 1.7 from the predictions: reported, not decisive).
  Consequence: Eq. (5) and L101, L136, L209, L246 become V/2 in any case; if resolved, "the mean within three
  standard errors" is replaced by the powered result; if not, by "consistent with zero, not resolved".
* (b) Nonlinearity of the logarithm vs mean-flow drift.  Monte Carlo of the registered model (Gaussian random walk
  of the relative amplitude, window fit of ln(1 + delta), 2 x 10^4 walks per V) gives sd/sd_lin and the fraction of
  sign changes against V; the WP2 points above the band and the eight censored points are re-run (new seeds, 64
  replicas, amplitude series saved) and analysed with (i) the registered log fit and (ii) an estimator defined for
  every replica: beta_lin = -slope of (A/A_64 - 1) on t over the window / r_64 (linear in the kicks: Var = 1.5 V,
  mean 0 under the model).  Criterion: the part of the excess sd ratio explained by the logarithm = MC factor at the
  point's V; the remainder is attributed to the drift.  Report only.
* (c) Re-scoring with censored points as failures: every registered SR test (WP1, WP2, WP3, tests A, C, D, E, F, R)
  from the committed records; a point that lost > 10 % of its replicas counts as a failure.  Report the changed
  fractions and verdicts.

## K6: rounding toward zero

* (a) fp32 c(omega) at omega in {0.6, 0.7, 0.75 (sigma_hat = 5/4), 0.8, 0.9, 1 (1), 1.1, 1.2, 1.25 (3/4), 1.3, 1.4,
  1.5 (1/2), 1.6, 1.7, 1.75 (1/4), 1.8, 1.9, 1.95}, chi = 300, 4 replicas (design H4), beta and beta_1; kappa_post
  and B from the per-operation count of `rz_theory.work` run in fp32 (N = 32, first 400 steps), shown against the
  number of significant bits of sigma_hat.  Prediction: kappa_post tracks the bit pattern of sigma_hat (0 at 1,
  small at 1/2, 1/4, 3/4, 5/4; ≈ 0.5-0.75 at generic values); B constant within ±10 % (the registered criterion of
  H1, unchanged).  Criteria: B within ±10 % over the grid → "c = kappa_post(sigma_hat) + B omega" holds in fp32 with
  measured kappa_post; the literal affine fit c = a + b omega and the proportional fit reported with residuals
  either way; "affine in the relaxation rate" falls unless the literal affine fit has residuals ≤ 5 % and an
  intercept whose interval excludes 0.
* (b) FD forms under RZ: non-delta `ftcs_w` and naive second-difference `ftcs_a` on the H2 design (Kn x chi in
  {3, 10, 30}).  Prediction from the count of full-amplitude roundings: c_w / c_d in [2, 5], c_a / c_d in [1, 2.5].
  Criterion: c_w / c_LBM at the same Kn; if ≥ 0.3 at ≥ half of the points, "c is 3-17 % of the LBM value" (L124)
  is a contrast of delta form vs rebuild-the-state form and must be restated so.
* (c) TRT under RZ: omega_+ x omega_- in {1.2, 1.5, 1.9}^2, fp32 at chi = 300 (4 replicas) and fp16 at N = 12 (8
  replicas); single-step decomposition by groups (equilibrium side / relaxation / store) for each rate pair.
  Prediction from (I): the equilibrium-side c is ∝ omega_- (exponent of omega_- 1 ± 0.2, of omega_+ within ±0.2).
  Criterion: OLS of ln(c - c_store) on ln omega_+, ln omega_-: exponents as predicted → the law is
  c = kappa_post + B omega_-: "the rate the collision applies to the momentum defect of the equilibrium", to be named
  so; an omega_+ exponent ≥ 0.5 → the viscous rate carries it.

## K7: RtN thresholds at generic relaxation rates (if budget remains)

omega in {1.15, 1.35, 1.55, 1.7, 1.85} (sigma_hat generic in both formats), schemes standard, linear equilibrium,
three-population (D1Q3), one design (B2 scan: chi in [0.1, 6], ≤ 40 N, 16 replicas), bf16 first, fp16 if budget
remains.  No theory; reported as chi* with run and replica intervals per (scheme, omega), bounds as bounds, no
exponents.  Consequence: L138 "exponent of Kn" sentences are replaced by the table whatever the outcome.

## Budget and order

About 30 core-hours on host B, ≤ 4 workers per job.  Order: self-tests and predictions (addendum, pushed) → K1 SR, K2,
K3 → interim report → K1 RZ / RtN, K4, K5, K6 → K7.  One configuration of each kind is timed before its set is
queued; sets that do not fit are cut by dropping whole blocks (stated as deviations).

## Addendum 1 (2026-11-14, before any run of K1, K2, K5): corrections, self-test, predictions

* **Correction of the `proj` relaxation (caught by the fp64 self-test before any run).**  The text above writes the
  increment as v = fl(fl(sigma neq') - neq') added to G; that is G + (1 - omega) neq', not the standard scheme.  The
  registered collision is G* = fl(G + v) with v = fl(fl(sigma neq') - 2 neq') (BGK) and, for TRT, vs = fl(fl(sigma_+
  sp) - 2 sp), va = fl(fl(sigma_- am) - 2 am), v = fl(vs + va); the doubling is exact.  In exact arithmetic
  G - omega neq' = G_eq + (1 - omega) neq.  The standard path keeps its own operations (factor 1, bit-identical).
* **Self-test** (`results/v11_selftest.log`, also run on host B): (1) `coll = std` bit-identical to
  `theory_lab.run_col` (populations and RNG state, 300 steps; fp16/bf16 x RNE/SR/RZ x Horner/split/linear x
  BGK/TRT); (2) `mrt` and `proj` equal `std` in fp64 to 1.1e-14 of the initial amplitude over 2000 steps (BGK omega
  0.6, 1.5, 1.98; TRT (1.2, 1.9), (1.9, 1.2); Horner and linear); (3) rms change of the column momentum in one SR
  step at omega 1.9, in eps: std 4.2 / 3.6, mrt 1.9 / 1.9, proj 0.38 / 0.34 (fp16 / bf16); (4) `fd_relax` at
  omega = 1 bit-identical to the first-difference form, fp64 = FTCS with d_eff; (5) the estimator `measure_x`
  reproduces `counterexamples.measure`; (6) the 2D functional (K4) equals the column functional on x-invariant kicks
  and is a left eigenvector of the fp64 step for the oblique waves.
* **Per-point predictions** (sampled kicks, single steps only; no beta of any K design point has been run):
  `results/v11_pred_K1.json` (183 SR points), `results/v11_pred_K1rz.json` (36 RZ points),
  `results/v11_pred_K2.json` (56), `results/v11_pred_K5.json` (12).  Summary at N = 32 (kappa at 0.6 decay times):

  | coll | fp16 omega 1 / 1.5 / 1.98 | bf16 omega 0.6 / 1 / 1.5 / 1.98 |
  |---|---|---|
  | std | 3.50 / 7.19 / 12.7 | 1.32 / 3.10 / 6.93 / 9.96 |
  | mrt | 2.92 / 2.86 / 3.21 | 2.74 / 2.79 / 2.60 / 2.60 |
  | proj | 0.155 / 0.162 / 0.172 | 0.183 / 0.154 / 0.147 / 0.159 |

  TRT fp16, chi = 0.3: std kappa 4.3-4.9 at omega_- = 1.2, 6.7-7.2 at 1.5, 10.2-11.3 at 1.9 (any omega_+); mrt
  2.8-3.5 and proj 0.14-0.16 everywhere.  RZ single-step c (fp32): std 4.86 / 6.66 / 10.6 / 13.5 at omega 0.6 / 1 /
  1.5 / 1.9; mrt 4.9-5.2; proj 0.73.  So the sampled kick already predicts the outcome "the omega dependence
  vanishes" for both conserving collisions; the runs test whether the measured noise and bias follow it.  K2: the
  sampled kappa_relax / kappa_d is 1.0-2.6 at chi = 0.3 (rising with omega) and non-monotone at chi = 3 (largest at
  omega 1.2-1.5): it departs from the identity estimate omega^2 + 1, whose criterion (K2-1) stays as registered.
* **K5a replicas** (`k5_reps`, from the registered bias and sd, z = 5, cap 2^19): bf16 N 8: 524288 / 378880 / 45056
  at omega 1.2 / 1.5 / 1.9; N 12: 524288 / 342016 / 23552; fp16: 524288 at all six points (the cap; expected z only
  0.4-2.7 per point, about 3.7 pooled, so the fp16 half is reported but cannot decide).
* **K5b design** (the WP2 points above the band or with lost replicas; new seeds, 64 replicas, `measure_x`): bf16
  (N, omega, U/eps) = (41, 1.98, 20.48), (41, 1.98, 2.56), (66, 1.95, 20.48), (94, 1.9, 20.48), (172, 1.7, 20.48),
  (24, 1.98, 20.48), (38, 1.95, 20.48), (54, 1.9, 20.48), (13, 1.98, 20.48), (21, 1.95, 20.48); fp16 (117, 1.98,
  20.48), (488, 1.7, 20.48).  The three WP2 points below the band are not re-run.  Reference: the WP2 predicted sd.
* **Timing on host B**: one configuration of each K1 SR kind took 0.96-1.36 x the estimate; estimated totals K1 SR 1.3,
  K1 RZ 0.5, K1 RtN 1.5, K2 0.04, K5 1.1 + 1.9, K6 0.7, K7 1.5 core-hours.
