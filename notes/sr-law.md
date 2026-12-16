# The linear white-noise law under stochastic rounding

Script `scripts/sr_law.py` (sub-commands predict, run, analyse, figures, posthoc); predictions registered first in
`notes/sr-law-predictions.md` (commit c7a7258, pushed before any run); tables `results/sr_law_{wp1,wp2}.{md,json}`,
`results/sr_law_predict.{md,json}`; runs `results/sr_law_runs.jsonl.gz`; post-hoc Monte Carlo
`results/sr_law_posthoc.json.gz`; figures `results/fig_sr_law_{wp1,wp2,lt}.{pdf,png}` (prediction and measurement on
the same axes).  Reference: main at 9c268f6.  Notation as in the predictions note:

* V(t) = sum of the per-step shear-mode variance q = kappa eps^2 / N, in units of the amplitude A^2;
* beta = window-fit rate over [0.2, 1] decay times / fp64 companion rate - 1, per replica;
* r = U / eps_u.

## 1. Setup

* **Kernel.** D2Q9 BGK, shifted storage, Horner equilibrium, 1D column (the x-odd sector of the shear wave), copied
  from `theory_lab.run_col` with a rounding switch; SR uses `lbmlp.fast._round` (splitmix64).
  * Cross-checks against `lbmlp.fast` and the disclosed smoke run are in the predictions note, section 0.
* **Companion.** Every SR replica has an fp64 companion started from the identical dithered state.
  * The deviation d = SR - fp64 is measured per replica, so the initial-condition noise cancels.
* **Runs.** 280 runs on host B for WP1/WP2/LT (WP3: 114 more, section 7), about 13 core-h of the 25 core-h budget (WP2 12.5 core-h, WP1 + LT the rest).
  * WP1: 72 SR configurations (2 formats x 9 omega x N 16-128, U = 0.01, 32 replicas).
    * Plus 2 RtN contrasts and 2 rest-state (U = 0) runs.
  * WP2: 196 points on the six chi lines x omega 0.6-1.98 x r in {20.48, 2.56}, 64 replicas everywhere.
  * LT: 8 runs, N = 32, omega 1.5 and 1.9, both r, 12 decay times.
* **Cut.**
  * fp16 chi = 0.01 at omega <= 1.2 (N 948-1773): over the 1 h per point cap.
  * WP3 cuts: section 9.
  * 2D domain: not run.

## 2. WP1: ghost statistics (`results/sr_law_wp1.md`, `fig_sr_law_wp1`)

* **T1 shear random walk: PASS.**
  * Var(delta_k)/V geometric mean 1.008.
  * 90 % of the 216 ratios lie inside the chi^2 interval (pass needs >= 90 %).
* **T2 ghost node rms: FAIL, narrowly.** Measured above prediction everywhere.
  * Pi: gm 1.09 for omega < 1 and for omega > 1, 1.18 at omega = 1.
  * Within 20 %: 88 % of configurations below 1, 98 % above 1 (needs 90 % on both sides).
  * Largest deviation 0.75, at bf16 omega = 1.98 N = 128, the drift corner of section 4; the limit is 0.40.
  * Q: the same picture, with gm 1.06-1.17.
* **T3 lag-one autocorrelation: FAIL.**
  * Within 0.05: node Pi 88 %, node Q 76 %, ghost at k 51 %.
  * The predicted signs and sizes are right: node Pi near -0.27 at high omega; ghost at k near 1 - omega.
  * With 32 replicas the ghost-at-k estimator scatters by about 0.1 (estimate), so the 0.05 tolerance was tighter
    than the statistics allow.  This was not foreseen when the tolerance was registered.
* **T4 momentum spectrum: FAIL** by one configuration.
  * Pooled gm 1.03 (pass needs 0.85-1.18).
  * 97 % of configurations within 0.75-1.33; the outlier is bf16 omega = 1.98 N = 128 at 2.00.
* **T5 N exponent: FAIL.** 78 % of the 18 lines contain the predicted slope (pass needs 80 %).
  * The misses are the fp16 lines at omega = 0.8 and 1.98.
* **RtN contrast.** The ghosts are smaller than the SR prediction (0.57-0.70 of it in node rms).
  * Mean beta -0.16 (fp16 omega 1.9) and -0.78 (bf16 omega 1.5).
  * In the same configurations SR is unbiased to within its sd.
* **Rest state (U = 0, 10000 steps).** Every population stays exactly zero in both formats.
  * SR does not create noise from a quiescent state.

## 3. WP2: beta of the shear wave (`results/sr_law_wp2.md`, `fig_sr_law_wp2`)

* **T6 scatter: PASS.**
  * sd(beta)/sqrt(1.5 V): gm 1.028; within 0.8-1.25 at 93 % of 196 points.
  * Var(A/A64 - 1 at one decay time)/V: gm 1.064; 88 % inside the chi^2 intervals.
  * By omega: gm 0.93-1.07 for every fp16 column and for bf16 omega <= 1.7.
  * bf16 at omega = 1.9, 1.95, 1.98 is high: 1.18, 1.31, 1.28.  This is the drift corner.
* **T7 bias: PASS overall, FAIL in the drift corner.**
  * |mean - V/3| <= 3 se at 93 % of points.
  * The over-damping at chi <= 0.03 is the predicted V/3 at r = 2.56: |z| <= 2.3 for every omega <= 1.95 (both
    formats); at omega 1.98 bf16 gives z 3.5 and 3.1.
  * At r = 20.48 it is far larger than V/3 in bf16 for omega >= 1.7 at chi <= 0.03, and at omega 1.98 up to chi 0.3
    (z 5.0-5.8); in fp16 only at chi 0.01 omega 1.98 (+0.084 against 0.002).
    * Example: bf16 chi 0.01 omega 1.95, mean +0.77 against a predicted 0.034.
    * Example: bf16 chi 0.03 omega 1.98, mean +0.65 against 0.028.
* **T8 amplitude independence: PASS.** sd(r = 2.56)/sd(r = 20.48) gm 0.945; within 0.8-1.25 at 81 % of 98 pairs.
* **T9 single-run thresholds: FAIL.**
  * Only 29 columns cross the 95 % levels inside the chi grid.
  * Of those, 72 % are within a factor 1.5 of 576 (2305) kappa eps/N (pass needs 90 %); the ratios run 0.28-1.88.
  * The chi grid steps by a factor of about 3, so the interpolated crossing alone carries roughly that uncertainty.
* **SR threshold beside RtN** (fig. wp2 (d)).
  * The SR 95 % levels fall with Kn: chi_95 ∝ eps^3 / Kn at fixed kappa.
  * The RtN |mean beta| = 0.1 contour (`amp_order_wp4.json`) rises with Kn.
  * They cross near Kn 0.1 for bf16 at the 0.1 level.
  * Below Kn 0.1, the SR single-run requirement is less strict than the RtN bias requirement.

## 4. Deviations (every change after the WP0 commit)

* **Post-hoc phase-drift model** (`posthoc`, `sample_uy0`, `drift_mc`). This was not in the predictions.
  * The conserved column-mean u_y performs an SR random walk and advects the wave.
  * The sin-projected amplitude then becomes A cos(kX), which gives over-damping, negative skew and sign flips.
  * The phase-kick variance is sampled per step; a Monte Carlo then combines it with the registered V.
  * Against the measurements: the MC sd is within 0.8-1.25 of the measured sd at 94 % of points (gm 0.98), and
    |mean - MC mean| <= 3 se at 99 %.
  * rms phase exceeds 0.3 rad at 11 points, all with r = 20.48 and omega >= 1.7.
  * The drift scales with U rather than with chi, so chi alone does not collapse this corner.
* **Long-time state: the registered "no floor" prediction FAILS.**
  * sd(A/A64 - 1) follows the linear prediction up to 3-5 decay times, then grows without bound.
  * The residual velocity rms stops decaying while fp64 keeps decaying.
    * bf16: 4e-5 (omega 1.5, r 20.48) and 2.3e-4 (omega 1.9).
    * fp16: 1.6e-7 to 8.7e-7.
  * The conserved mean u_x random-walks to 1.6 % of U (bf16 r 20.48).
  * Post-hoc estimate eps u0 sqrt(kappa/(2 N lambda)) = 3.5e-5, against 4e-5 measured for bf16 omega 1.5.
  * In fp16 up to 99 % of the populations are subnormal at late times.
* **T3 tolerance.** The estimate of its sampling error (above) was added after the data were seen.  The verdict is
  still reported against the registered 0.05.

## 5. What holds, what fails

* **Holds.** The linear white-noise model with the sampled kick covariance predicts the following within 10 % on
  average, for omega 0.6-1.98, N 8-627, chi 0.01-3, both 16-bit formats and r 2.56-20.5:
  * the shear-mode random walk;
  * the beta scatter;
  * the V/3 bias.
* **Holds.** SR is unbiased in the sense of the theory.  The RtN contrasts are biased by -0.16 and -0.78 in the same
  configurations.
* **Fails, small.** Ghost amplitudes are 6-18 % above prediction.  T3-T5 miss their registered tolerances by a few
  percent of configurations.
* **Fails, structural.** Two effects lie outside the linear fluctuating-mode model:
  * near omega -> 2 at r = 20.48 and small chi (bf16 mostly), the mean-flow phase drift dominates beta;
  * after about 5 decay times, the conserved-mean random walk sets a noise floor.
  * Both are conserved-mode effects.

## 6. What a manuscript could claim

* Under SR the decay-rate error of a 16-bit LBM shear wave is unbiased noise of sd sqrt(1.5 V), with
  V = kappa(omega) eps^2 / N over one decay time and kappa from 1.2 (omega 0.6) to 11.7 (omega 1.98).
  * This holds to within 0.8-1.25 at 93 % of 196 points, for chi 0.01-3, both formats and r 2.56-20.5.
* The SR error does not depend on the amplitude: sd ratio 0.95 between r = 2.56 and 20.5.
  * This contrasts with RtN, whose bias depends on chi and Kn.
* A single SR run meets |beta| <= 0.1 with 95 % probability above chi_95 ≈ 576 kappa eps/N.
  * Measured within a factor 1.5 at 72 % of the testable columns; ratio range 0.3-1.9.
* The linear theory breaks down near omega 2 at large U/eps_u: the conserved-mean phase drift dominates in bf16 for
  omega >= 1.7, chi <= 0.03 (omega 1.98: up to chi 0.3), r = 20.5.
* In long runs SR leaves a non-decaying floor after about 5 decay times: about 4e-5 in bf16 at omega 1.5 and
  r = 20.5, and about 1e-7 in fp16.

## 7. WP3: equilibrium form, scalings, FP32, the two structural deviations

Predictions were registered first as the addendum in `notes/sr-law-predictions.md` (commit 45d439b, pushed before the
runs; `results/sr_law_wp3_predict.{md,json}`).  Tables `results/sr_law_wp3.{md,json}`, figure
`results/fig_sr_law_wp3.{pdf,png}`.  114 runs on host B, 9.7 core-h (the estimate was 4.9).

### 7.1 Does the arithmetic of the quadratic term change the SR error?

* **Kick covariance (predicted, sampled).** kappa_split / kappa_horner = 0.94-0.98; kappa_linear / kappa_horner =
  0.76-0.96 over omega 0.6-1.98, both formats.
* **Measured on 54 points per form** (omega 0.8-1.98, chi 0.03-3, r 2.56 and 20.5, both formats, 64 replicas).
  * F1 scatter: gm sd/sd_pred 1.000 (horner), 1.033 (split), 1.046 (linear); 91-96 % within 0.8-1.25.  PASS for all.
  * F2 bias: |mean - V/3| <= 3 se at 93 / 94 / 100 % of points.  PASS for all.
  * F3 paired form effect (pooled, as registered): sd_split / sd_horner gm 1.010 (0.965-1.062) against 0.978
    predicted; sd_linear / sd_horner gm 0.972 (0.903-1.038) against 0.930.  PASS.
    * Per format (not registered): linear/horner fp16 1.025 (0.948-1.111) against 0.925, outside 10 %; bf16 0.919
      (0.818-1.014), lowered by the drift corner where horner is inflated.
  * Paired mean beta_v - beta_horner: split -0.0007 (fp16) and -0.007 (bf16); linear -0.001 and -0.041.  Outside the
    drift corner the largest paired |d beta| is 0.007 (fp16) and 0.06 (bf16), within the replica scatter.
* **Answer.** Under SR the form of the quadratic term changes the scatter by a few percent at most: the measured
  intervals exclude effects larger than about 6 % (split) and 10 % (linear), and the bias is V/3 for every form.
  * Under RtN the same change moves the threshold by factors: split X0 x1.5-2; linear q from 1/2 to about 1/4 and X0
    x2-5 (`notes/amplitude-order.md` §4).
  * The one place where the form matters under SR is the drift corner (7.4), and there the cause is the advection
    term, not the arithmetic.

### 7.2 Registered scalings (WP1 runs, U = 0.01, 32 replicas, 95 % replica bootstrap)

* **d ln sd / d ln Kn at fixed N** (omega > 1.05).
  * Pooled sd(beta): -0.665 (-0.692 to -0.631); sd(dA_1): -0.660 (-0.688 to -0.630); predicted -0.61.
  * Lines whose interval contains their prediction: 62 % (beta), 75 % (dA_1); the tolerance is 80 %.  **FAIL.**
  * The slope steepens with N: about -0.60 at N 16-32, -0.74 to -0.79 at N 128.  The N = 128 lines reach omega 1.98
    in bf16, the drift corner of T2/T4, so part of the excess is likely the mean-flow drift (not separated).
* **d ln sd / d ln N at fixed omega.**
  * Pooled sd(beta): 0.516 (0.474 to 0.556); sd(dA_1): 0.511 (0.474 to 0.545); predicted 0.40-0.53 per line, 0.50
    pooled.
  * Lines inside: 83 % (beta), 78 % (dA_1).  **FAIL narrowly** (dA_1 one line short).
  * Under diffusive scaling dt ∝ N^-2 at fixed omega, so sd ∝ dt^(-0.258) (-0.278 to -0.237), in agreement with the
    Croci-Giles dt^(-1/4).
* **The SR law in the manuscript's variables.**
  * sd(beta) = sqrt(1.5 kappa eps / (N chi)), bias V/3 = sd^2 / 4.5, kappa(omega) = c omega^2 = c / (Kn + 1/2)^2.
  * So sd(beta) = sqrt(1.5 c eps / (N chi)) / (Kn + 1/2), with c = 2.95 (fp16), 3.03 (bf16), 2.6 (linear); the fit
    is within 9-13 % of the sampled kappa over omega 0.6-1.98.
  * Eliminating N = 2 pi sqrt(Kn / (3 chi eps)): sd ∝ c^(1/2) eps^(3/4) chi^(-1/4) Kn^(-1/4) / (Kn + 1/2).
  * kappa as a power of Kn fits badly (p ≈ -0.40, deviations up to 50 %); the omega^2 form has a mechanism (below).
* **Which kicks dominate** (horner, one operation group rounded at a time; the sum is 1.02-1.12 of all-rounded).
  * Moments 54-64 %, division (rho, u) 14-18 %, polynomial 12-14 %, feq assembly 6 %; relaxation 14 % at omega 0.6
    falling to 1 % at 1.98; u^2 and f_neq about 0.
  * Every group except relaxation perturbs feq, and post = omega feq + (1 - omega) f carries it with weight omega,
    hence kappa ∝ omega^2.  The group split is sampled from the kick covariance, not measured by beta runs per group.

### 7.3 FP32 (N 32 at omega 1, 1.5, 1.9; N 64 at omega 1.5; 64 replicas)

* kappa_fp32 = 2.77, 6.32, 9.90, 6.66: the 16-bit values within 10 %, so the noise scales as kappa eps^2.
* Var(dA_1)/V = 0.70, 0.80, 0.92, 0.79, all inside the chi^2 interval 0.68-1.38.
* sd(beta)/sd_pred = 0.94, 0.93, 0.97, 0.796.  **FAIL by 0.004** at N 64 (the tolerance is 0.8-1.25 at all four).
  * All four lie below 1 (Var gm 0.80), against gm 1.03 at 16 bits.  Not explained.
* Mean beta is zero within 1.3 se at all four (V/3 is about 1e-13).

### 7.4 The two structural deviations

* **(a) Phase drift: it vanishes with the linear equilibrium.**  Registered as F2 for linear in the drift corner;
  PASS at all 12 points.
  * bf16 chi 0.03 omega 1.98: mean beta +0.645 (horner, z +4.7), +0.607 (split), +0.006 (linear, z -0.7); sd 0.84 /
    0.83 / 0.29 against 0.29 predicted.
  * bf16 chi 0.03 omega 1.90: +0.179 / +0.150 / -0.029.
  * The linear equilibrium has no u_x u_y term, so a mean u_y does not advect the wave.  This confirms the post-hoc
    mechanism of section 4: the drift is the SR random walk of the mean flow acting through the advection term.
* **(b) The floor at a new configuration (N 64, omega 1.2, r 20.48).**
  * bf16: u0 measured 1.12e-3 against 1.02e-3 predicted (ratio 1.10, PASS).  Floor 3.65e-5 against
    eps u0 sqrt(kappa / (2 N lambda)) = 2.44e-5 with the measured u0 (ratio 1.496, PASS at the edge of 0.67-1.5).
    * All five bf16 configurations give 1.38-1.65: the formula is low by about 1.5 throughout.
  * fp16 (reported only): u0 ratio 0.99; floor 4.8e-7, equal to the fp64 companion's 4.7e-7.  The predicted 4.4e-8
    lies below what the measurement resolves, so the fp16 floor is not measured.
* **(b) Is the floor generic to SR with a conserved mean?  No.**  FTCS control (N 32, d 0.25, A 0.01, background m).
  * Registered: the same floor estimate for FTCS.  Measured / predicted 0.20 and 0.13 (fp16, m 0.25 and 1), 0.08 and
    0.06 (bf16).  **FAIL.**
  * The FTCS SR fluctuation keeps decaying instead of levelling off.  The conserved mean does random-walk (rms
    3e-4 to 5e-3 of A), but a uniform state is an exact fixed point of FTCS: the update adds a zero difference to u,
    which rounds exactly.  The kicks stop once the wave has decayed.
  * m = 0 under SR stays at the fp64 measurement level (4.5e-7): fp16 1.6 % and bf16 0.5 % of the m = 0.25 value
    (registered < 1 %: fp16 FAIL, but both values are the measurement floor).
  * RtN FTCS stagnates at 6-7e-3 for m != 0.
  * In the LBM the collision of a uniform moving state is inexact (division, polynomial), so it keeps receiving
    kicks, and the floor is stationary (bf16: 6.5e-5, 4.0e-5, 4.0e-5 at lambda t 7, 9, 12).  The floor is therefore a
    property of schemes whose update of the uniform background is inexact, such as the LBM collision, not of SR with
    a conserved mean as such.

### 7.5 Verdicts (registered tolerances unchanged)

| test | result |
|---|---|
| F1 scatter per form | PASS (3/3) |
| F2 bias per form; linear in the drift corner | PASS (3/3; 12/12) |
| F3 form effect, pooled | PASS (split, linear) |
| S Kn slope | FAIL (62 %, 75 % of lines) |
| S N slope | FAIL narrowly (83 %, 78 %) |
| P FP32 | FAIL by 0.004 (sd ratio 0.796 at one point; Var inside chi^2 at 4/4) |
| L bf16 new configuration | PASS (u0 1.10, floor 1.496) |
| FD floor in FTCS | FAIL (0.06-0.20) |

## 8. SR beside RtN

| property | RtN (existing notes) | SR (this work) |
|---|---|---|
| bias | beta = -1/(1 + (x/X0)^p) down to -1 (stagnation), X0 ≈ 2-3 at q = 1/2 (`amplitude-order.md` §2-3); -0.16 and -0.78 in the WP1 contrasts | +V/3 = sd^2/4.5; T7 holds at 93 % of 196 points |
| scatter | none: deterministic, one run is the ensemble | sd = sqrt(1.5 kappa eps/(N chi)); T6 gm 1.03, 93 % within 0.8-1.25 |
| dependence on amplitude r | d ln X0 / d ln r = -0.23 (fp16), -0.14 (bf16) (`amplitude-order.md` §2) | sd(r 2.56)/sd(r 20.5) = 0.945 (T8); none, except the drift corner, which scales with U |
| dependence on Kn | threshold chi* = X0 Kn^q, q ≈ 1/2: more chi needed at larger Kn | sd ∝ 1/(Kn + 1/2) at fixed (N, chi); d ln sd / d ln Kn = -0.665 (-0.692 to -0.631) at fixed N: less chi needed at larger Kn |
| dependence on the equilibrium's arithmetic | split X0 x1.5-2; linear q ≈ 1/4, X0 x2-5 (`amplitude-order.md` §4) | sd ratio split 1.010 (0.965-1.062), linear 0.972 (0.903-1.038); kappa ratio 0.76-0.98 predicted |
| long-time behaviour | stagnation: the decay stops (FTCS rms 6-7e-3 at A 0.01) | linear random walk up to 3-5 decay times, then a stationary floor eps u0 sqrt(kappa/(2 N lambda)) (bf16 4e-5, formula low by x1.5); no floor in FTCS |

## 9. Budget and what was cut

* Used: about 13 core-h (WP1/WP2/LT) plus 9.7 core-h (WP3) on host B.  The FTCS control and the predictions ran
  locally in minutes.
* Cut:
  * 2D domain;
  * fp16 chi = 0.01 at omega <= 1.2 (as before);
  * the dt study uses the WP1 runs (N 16-128) instead of new runs at larger N;
  * the operation-group split of kappa is sampled, not measured by beta runs per group;
  * FP32 at four points only: no FP32 drift-corner or long-time runs.
