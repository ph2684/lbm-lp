# SR law: predictions registered before the runs (WP0)

Script `scripts/sr_law.py` (`selftest`, `predict`); predictions per design point in
`results/sr_law_predict.json.gz`, tables in `results/sr_law_predict.md`, summary in `results/sr_law_predict.json`.
Reference: main at 9c268f6.  This note and those files are committed and pushed before any run of WP1 and WP2.
Anything changed after the runs is listed in `notes/sr-law.md` as a deviation.

Notation:

* eps = eps_u (2^-11 fp16, 2^-8 bf16);
* Kn = 1/omega - 1/2;
* chi = nu k^2 / eps;
* r = U / eps;
* A(t) = the sin(ky) projection of u_x = j_x / (36 + m), the amplitude every earlier script fits;
* beta = the window-fit rate over [0.2, 1] decay times, divided by the rate of the fp64 companion run, minus 1.
  * The companion uses the same stored coefficients (sigma_hat, c45, c15) and the same dithered initial state.
  * So beta measures arithmetic round-off only.

## 0. Kernel and smoke checks

* `_col` is `theory_lab.run_col` (shift, sigma form, Horner or split) with a rounding switch for `_round`.
  * RtN: bit-identical to `theory_lab.Col` (horner, split, linear; fp16, bf16; 300 steps).
  * SR: agrees with `lbmlp.fast` in distribution (64 replicas, decay rate over one decay time).
    * |z| <= 1.5 and KS p >= 0.08 at fp16 / bf16, omega 1.5 / 1.9.
    * This is the `results/sr_equiv.md` check.
  * The rest state (U = 0) stays exactly zero under SR (shifted storage: every operation is exact on zeros).
* Linear model:
  * one-step linear map: agrees with the fp64 kernel to 1e-10 (omega 0.6, 1, 1.5, 1.98);
  * shear projector: idempotent to 2e-15;
  * Lyapunov doubling: matches the plain recursion to 2e-16.
* **Disclosed smoke run of the measurement path (one configuration):** fp16, N = 64, omega = 1.9, U = 0.01,
  64 replicas, local.
  * Measured replica variance of A/A_64 - 1 at 0.2 / 0.6 / 1 decay times: 8.8e-5 / 2.2e-4 / 4.0e-4.
  * Predicted variance at the same times: 9.8e-5 / 2.9e-4 / 4.7e-4.
  * Nothing in the model was changed after this run.
* **Known before the predictions:** the SR rows of `results/rz_scan.md`.
  * fp16 N = 128, omega = 1.99, chi = 0.004: beta_1 = +0.24 with replica sd 0.25.
  * bf16 at omega = 1.99: beta of order +1 to +5.
  * The model was not tuned to them.  Sec. 3 states what it predicts there.

## 1. (a) Noise model: what is derived, what is sampled

* **Derived.**
  * One SR operation with exact result y between neighbours lo < hi errs by hi - y or lo - y.
    * The error is zero-mean, with variance p(1 - p) ulp^2, p = (y - lo)/ulp.
    * It is independent of every other operation (fresh random bits).
  * So to first order the per-step kick on the stored populations is zero-mean and white in time.
  * Kicks at different nodes are independent, since no operation is shared between nodes.
  * The size of every error is set by the ulp of its operands.  In shifted storage all operands are proportional
    to the local wave amplitude.
    * The constants 36 (R = 36 + m) and 3 (a = 4.5 c.u + 3) are not proportional to it.
    * Their errors still enter the populations multiplied by u: the R error cancels between u and rho, and the
      a error is multiplied by c.u.
  * So the kick covariance is proportional to A(t)^2.
    * Exception: below the fp16 normal range (|G| < 2^-14), where the ulp stops shrinking.
  * Rest state: there is no noise at all.  The rest state is an exact fixed point, so U = 0 gives an identically zero
    deviation; there is no rest-state noise floor.
  * Second-order means are O(eps^2) relative per operation, and partly cancel (the same rounded R enters u and
    rho).  Example: E[1/R] != 1/E[R].
    * Their effect on beta is O(eps^2 u / lambda) = O(eps u / chi): below 1e-4 on this design.
    * They are taken as zero.
* **Sampled (input, not outcome).**
  * Q~(y), the 3x3 covariance per node of the pre-streaming kick on the x-odd populations (a0, a+, a-) =
    (G1 - G3, G5 - G6, G8 - G7), in units of A^2.
  * It is sampled from single steps (512 draws of (SR step) - (fp64 step) from one stored state).
  * The state is the fp64 trajectory rounded to the format by SR, taken at 0.2, 0.6 and 1 decay times of each
    design point.
  * This keeps the exact distribution of p(1 - p) and of the exact (p = 0) results that `results/rz_theory.md`
    found to matter: rho exact 67-75 %, the store 28-56 % exact.
  * The sampled mean kick on the shear mode is consistent with 0: over the 804 snapshots, mean/se has mean 0.01 and sd 0.97.  Its standard error is
    too large to bound a bias of the size that matters, so the zero-mean assumption is theory, not measurement.
* **Result of the sampling.**
  * kappa = q N / eps^2, with q the per-step variance of the relative mode amplitude.
  * kappa is a function of omega:
    * 1.15-1.5 at omega = 0.6;
    * 2.0 at 0.8 and 2.8-3.0 at 1;
    * 4.3-4.7 at 1.2 and 6.2-7.0 at 1.5;
    * 8.4-9.2 at 1.7;
    * 10.2-11.1 at 1.9;
    * 11.2-11.7 at 1.98.
  * It is close to 3 omega^2: the equilibrium-side errors enter the post-collision state with weight omega.
  * It changes by up to 35 % with N (8-1024) at fixed omega, by <= 21 % for omega >= 0.8 (largest at small N).
  * It is independent of the amplitude: kappa(r = 2.56) / kappa(r = 20.5) has median 1.03 over the WP2 points,
    range 0.94-1.18.

## 2. (b) Linear response

* **Model.** The x-odd sector (a0, a+, a-) carries u_x and is closed under the linearised step.
  * Streaming: a0 stays, a+ moves +1, a- moves -1.
  * Collision: C = (sigma_hat - 1) I + (2 - sigma_hat) e 1^T, with e = (2/3, 1/6, 1/6).
  * Per wavenumber this is a 3x3 block: one shear branch and two ghosts.
* **Normalised frame.** In x~ = x / A(t) the kicks have the constant covariance Q~, and:
  * the shear mode at k has eigenvalue exactly 1, so it is a random walk;
  * everything else follows P~(t + 1) = (L/a) P~(t) (L/a)^T + Q~ from P~(0) = 0.
    * a is the shear eigenvalue at k.
    * This is solved by doubling, time-dependent rather than only stationary, because at small chi some modes
      relax on the decay time.
* **Shear mode at k (the measured wave).**
  * The relative amplitude error delta = A/A_64 - 1 is a random walk.
    * Var delta(t) = V(t) = sum_{s < t} q(s).
    * q = w_s^T Q~ w_s / a^2, with w_s the left eigenvector for A.
  * With q ~ kappa eps^2 / N: V(one decay time) = kappa eps / (N chi).
  * Window fit [0.2, 1] of ln A:
    * sd(beta) = sqrt(1.5 V(1/lambda)) = sqrt(1.5 kappa eps / (N chi));
    * mean(beta) = +V/3 (over-damping): E ln(1 + delta) = -V/2 grows linearly in t.
  * There is no adjustable constant.
  * Numbers per point: `results/sr_law_predict.md`.  For example, fp16 N = 64, omega = 1.9, chi = 0.17:
    sd 0.027, bias 2.3e-4.
* **Ghosts.** The predicted rms is in units of eps A; one ulp of the diagonal populations at the crest is 6 eps A.
  * Pi at a node, shear modes projected out: 6.1-7.1 (omega = 0.6), 7.3-8.1 (1), 10.9-12.1 (1.5), 31-34 (1.9),
    74-79 (1.98).
  * The AR(1) formula s / sqrt(omega (2 - omega)), with s the rms Pi kick per step, overestimates it.
    * Ratio 0.92-0.96 at omega = 0.6.
    * Ratio 0.69-0.82 for omega >= 1.5.
    * Cause: part of each kick lands on the slowly decaying shear modes, and the node mixes all wavenumbers.
  * Q at a node: 4.7-5.5 (0.6), 8.7-9.6 (1), 18-19 (1.5), 46-48 (1.9), 104-111 (1.98).
* **Lag-one autocorrelation.**
  * Ghost content at k (eigenmode level): Re rho_1 = 1 - omega_hat to 0.01 at every omega.
  * At a node it is not 1 - omega:
    * Pi: 0.00 (omega <= 1), -0.07 (1.2), -0.21 (1.5), -0.25 (1.7), -0.28 to -0.30 (1.9-1.98);
    * Q: -0.05 to +0.21.
  * The node signal sums ghosts of all wavenumbers, whose streaming phases decorrelate it.
  * The RtN measurement (+0.63 at a node, `paper/reserve/`) is therefore not the SR expectation either way.
* **Momentum noise spectrum.** E|alpha_j|^2 of the shear modes, in eps^2 A^2, is listed per WP1 point in the json.
  * It falls as 1/(j^2 - 1) for j >= 2 (fp16 N = 128 omega = 1.5: (j^2 - 1) E|alpha_j|^2 = 124-134 for j = 2-11): the stationary balance q_j / (1 - a_j^2 / a^2).
  * j = 0 (mean flow) and j = 1 grow linearly in t.
  * The noise floor of the velocity relative to the wave is eps sqrt(sum_j E|alpha_j|^2).
  * In absolute units (eps c) it is that times A(t), so it decays with the wave.
* **Long-time state (LT runs, qualitative).**
  * bf16: no floor; A/A_64 - 1 keeps an sd of sqrt(V(t)) with V linear in t (q held at its 1-decay-time value).
  * fp16: the same until the diagonal populations reach 2^-14, i.e. lambda t ~ ln(3 U / 2^-14) = 6.2 (r = 20.5)
    and 4.1 (r = 2.56).
    * Beyond that the noise is additive (fixed subnormal ulp), and the relative scatter must exceed the
      extrapolation.
    * No quantitative floor is registered.
* **SR threshold (from the same law).**
  * beta ~ Normal(V/3, 1.5 V) gives P(|beta| <= 0.1) = 0.95 at Var(beta) = 2.60e-3, and P(|beta| <= 0.05) = 0.95
    at Var(beta) = 6.51e-4.
  * Hence chi_95(0.1) = 576 kappa(omega) eps / N and chi_95(0.05) = 2305 kappa(omega) eps / N.
  * Eliminating N on a chi line, N = 2 pi sqrt(nu / (chi eps)), gives chi_95 = 3 (576 kappa)^2 eps^3 / (4 pi^2 Kn)
    ~ Kn^-1 kappa^2.
  * The RtN rule is chi* ~ X0 sqrt(Kn).  The SR "threshold" is not a stagnation: it is the replica scatter, and it
    falls as chi^-1/2.

## 3. (c) Scaling against Croci-Giles

* Fixed omega with diffusive scaling: N ~ dt^-1/2, and a fixed physical time is a fixed number of decay times.
  * Then sd(delta) ~ eps sqrt(kappa N).
  * The predicted d ln sd / d ln N is 0.43-0.53 (fp16 and bf16, every omega; 0.50 +- 0.03 for omega >= 0.8).
  * That is sd ~ eps dt^-1/4 for the one-dimensional column: the same exponent as the Croci-Giles 1D bound for
    FTCS.
  * Against RtN's dt^-1 with stagnation.
  * A 2D N x N domain averages over N^2 nodes and gives O(eps): their "essentially O(u)" in 2D.  It is not run.
* Fixed N: sd(delta) at one decay time ~ sqrt(kappa(omega) / Kn).  The predicted d ln sd / d ln Kn is -0.60 to -0.61
  for omega > 1.05 at every N and format.
* Small chi at omega -> 2 (the rz-scan over-damping): the model predicts mean beta = +V/3, which is small.
  * fp16 N = 128, omega = 1.98, chi = 0.0083: sd 0.09, bias +0.003.
  * bf16 N = 128, omega = 1.98, chi = 0.001: sd 0.74, bias +0.18.
  * A measured over-damping above 3 standard errors of these is "something else".

## 4. (d) Tolerances: what counts as failure

WP1 (SR, U = 0.01, 32 replicas; every omega of 0.6-1.98 counts):

* **T1 shear random walk.** Replica variance of delta_k = w_s . d~ (and of A/A_64 - 1) at 0.2, 0.6, 1 decay times
  against V(t).
  * Pass: pooled geometric-mean ratio within 0.9-1.11.
  * Pass: >= 90 % of the 72 x 3 ratios inside the 95 % chi-square interval for 31 dof (0.55-1.56).
* **T2 ghost amplitude.** Node rms of Pi and Q (shear projected out).
  * Pass: within 20 % of the prediction in >= 90 % of configurations, and never off by more than 40 %.
  * Required on both 0.5 <= omega < 1 and 1.05 <= omega <= 1.99 separately.
* **T3 autocorrelation.**
  * Ghost at k (Re rho_1): within 0.05.
  * Node Pi and Q rho_1: within 0.05.
  * Pass in >= 90 % of configurations.
* **T4 momentum spectrum.** The replica-mean E|alpha_j|^2, j = 2 ... min(8, N/2).
  * Pass: pooled geometric-mean ratio within 0.85-1.18.
  * Pass: each configuration's mean ratio within 0.75-1.33.
* **T5 N exponent.** Of sd(delta_k) at one decay time, at fixed omega.
  * Pass: the measured slope's 95 % bootstrap interval (over replicas) contains the predicted slope.
  * Pass in >= 80 % of the 18 (format, omega) lines.

WP2 (SR, 64 or 32 replicas):

* **T6 scatter.**
  * Pass: replica sd of beta / predicted sd within 0.8-1.25 at >= 80 % of points.
  * Pass: pooled geometric mean within 0.9-1.11.
  * The same test applies to Var(A/A_64 - 1) at one decay time against V.
* **T7 bias.**
  * Pass: |mean beta - V/3| <= 3 se at >= 90 % of points.
  * Over-damping at chi <= 0.03 counts as "predicted" only if it passes this test there.
* **T8 amplitude independence.**
  * Pass: sd(beta, r = 2.56) / sd(beta, r = 20.5) at matched points within 0.8-1.25 at >= 80 % of pairs.
  * Prediction: 1.00 +- 0.05.
* **T9 thresholds.** The empirical chi at which 95 % of single runs have |beta| <= 0.1 (and 0.05), from the
  replicas on each (format, omega) column interpolated in ln chi.
  * Pass: within a factor 1.5 of 576 (2305) kappa eps / N.

**Failure.**

* A failed T1, T2, T6 or T7 over a contiguous omega range is a failure of the linear theory in that range.
* It is reported as such, and the prediction is not refitted.
* T3-T5, T8 and T9 are secondary.

RtN contrast (fp16 N = 32 omega = 1.9; bf16 N = 32 omega = 1.5): measured only.  No SR prediction applies.

## Addendum, 2026-11-13: WP3 predictions (registered before the WP3 runs)

Written after the WP1/WP2 results (`notes/sr-law.md`) and before any WP3 run.  Numbers from
`scripts/sr_law.py predict3` → `results/sr_law_wp3_predict.{md,json,json.gz}`.  Kernel change: `_col` takes a mask
of rounded operation groups (moments, divide, usq, poly, feq, neq, relax); with every group on it is bit-identical
to the WP1/WP2 kernel (one stored WP2 run reproduced exactly; `selftest` passes).

### E. Equilibrium form under SR

* **kappa by form** (N = 64, U = 0.01, omega 0.6-1.98).
  * split / horner = 0.94-0.98.
  * linear / horner = 0.76-0.96, typically 0.87.
* **Predicted beta scatter, paired at the WP3F points** (same (prec, chi, N, r) as WP2):
  * sd_split / sd_horner: gm 0.978 (range 0.93-1.01).
  * sd_linear / sd_horner: gm 0.930 (range 0.84-1.07).
* **Prediction.**
  * Under SR the arithmetic of the quadratic term changes the error by a few percent, not by a factor.
  * Bias = V/3 for every form.
  * Contrast with RtN (`notes/amplitude-order.md` §4): X0 ×1.5-2 (split) and ×2-5 (linear), and q from about 1/2
    to about 1/4 without the quadratic term.
* **Drift corner.** Prediction: the phase drift needs the u_x u_y term of the equilibrium, so it vanishes with the
  linear equilibrium.
  * Points: r = 20.48, omega > 1.85, chi <= 0.3.
  * There the linear-form mean beta is V/3 within 3 se, while horner and split keep the WP2 over-damping.
* **Tolerances.**
  * **F1 scatter.** Per form, sd/sd_pred within 0.8-1.25 at >= 80 % of points, and pooled gm within 0.9-1.11 (as T6).
  * **F2 bias.** Per form, |mean - V/3| <= 3 se at >= 90 % of points (as T7).
    * For linear, this must also hold at every drift-corner point.
  * **F3 form effect.** Measured paired gm of sd_v / sd_horner within 10 % of the predicted gm (0.978, 0.930), both
    formats pooled; the 95 % bootstrap interval is reported.
    * The predicted effects are smaller than this tolerance.  So F3 tests "no large effect", and the interval gives
      the bound.

### K. Where kappa comes from, and its form

* **Operation groups** (only one group rounded; horner; the sum is 1.02-1.12 of all-rounded, so the groups are close
  to additive).
  * moments 54-64 %;
  * divide (rho, u) 14-18 %;
  * poly (projection and polynomial) 12-14 %;
  * feq assembly 6 %;
  * relax 14 % at omega 0.6, falling to 1 % at 1.98;
  * usq and neq about 0.
* **Mechanism.** Every group except relax perturbs the equilibrium.  post = omega feq + (1 - omega) f carries those
  errors with weight omega, so their variance scales as omega^2.
* **Closed form.**
  * kappa = c omega^2 with c = 2.95 (fp16) and 3.03 (bf16) for horner, 2.6 for linear; max relative deviation 9-13 %.
  * A power of Kn fits badly: p ≈ -0.40 with max deviation about 50 %.
* **The SR law in manuscript variables.**
  * With Var(beta) = 1.5 V and V = kappa eps / (N chi):
    sd(beta) = sqrt(1.5 c eps / (N chi)) / (Kn + 1/2), with c ≈ 3.
  * Eliminating N = 2 pi sqrt(Kn / (3 chi eps)):
    sd(beta) ∝ c^(1/2) eps^(3/4) chi^(-1/4) Kn^(-1/4) / (Kn + 1/2).

### S. Registered scalings, measured on the WP1 runs

* **Data.** The WP1 runs (U = 0.01, 32 replicas) already contain beta and dA_1.  Their slopes have not been computed.
* **Predictions** (per line, from the WP0 prediction file; registered in WP0 §3):
  * d ln sd / d ln Kn at fixed N (omega > 1.05): -0.60 to -0.61;
  * d ln sd / d ln N at fixed omega: 0.43-0.53.  Under diffusive scaling that is dt^(-1/4) (Croci-Giles 1D).
* **Tolerance.** The measured slope's 95 % replica-bootstrap interval contains the line's prediction for >= 80 % of
  lines (as T5), for both sd(beta) and sd(dA_1).  The pooled slope and interval are reported.

### P. FP32 (N = 32, omega 1, 1.5, 1.9; N = 64, omega 1.5; U = 0.01; 64 replicas)

* **kappa_fp32** = 2.77, 6.32, 9.90 and 6.66.  It is the same as at 16 bits within 10 %: kappa does not depend on
  eps, so V scales as eps^2.
* **Tolerances.**
  * Var(dA_1)/V inside the chi^2_63 interval at all four points.
  * sd(beta)/sd_pred within 0.8-1.25 at all four points.

### L. Mean flow and the long-time floor

* **Mean flow.** The column-mean u_x random-walks while the wave decays, with per-step variance q0 A(t)^2.  Hence
  u0 = U sqrt(q0 / (2 lambda)), with q0 sampled.
  * Predicted u0/U: bf16 0.015 (N 32, omega 1.5), 0.051 (N 32, omega 1.9), 0.013 (N 64, omega 1.2).
  * fp16 is 8 times smaller.
* **Floor.** The SR kicks of a state carrying u0 are damped by viscosity.  The (post-hoc, now registered) estimate is
  floor = eps u0 sqrt(kappa / (2 N lambda)).
* **New configuration.** N = 64, omega = 1.2, r = 20.48, both formats, 12 decay times.
  * bf16: u0_meas / u0_pred within 0.67-1.5 (late, lambda t >= 5).
  * bf16: floor_meas / floor_pred(u0_meas) within 0.67-1.5 (lambda t >= 9).
  * fp16: reported only.  Late fp16 states are largely subnormal, so their absolute spacing should push the floor
    above the relative-noise formula.  WP2 showed ratios of about 3 at N 32.
* **The WP2 LT configurations.** Their u0 and floor were seen before this prediction.  They are listed as
  consistency checks, not tests.

### FD. Is the floor generic? FTCS control

* **Setup.** 1D diffusion, N = 32, d = 1/4 (exact in both formats).  Every operation is rounded.  Initial
  u = m + 0.01 sin(2 pi y / N), with m in {0, 0.25, 1}.  64 replicas, 12 decay times, SR and RtN.
* **Prediction.** A non-decaying SR floor whenever the stored field has a background m != 0:
  floor = sqrt((q_node / N) sum_k 1 / (1 - g_k^2)), with q_node sampled at a late state of m plus a few ulps.
  * fp16: 1.4e-4 (m 0.25) and 5.4e-4 (m 1).
  * bf16: 1.1e-3 and 4.3e-3.
  * The floor is proportional to m: a ratio of 4.
  * For m = 0 there is no floor: the measured value should be below 1 % of the m = 0.25 value.
* **Tolerance.** Measured / predicted floor within 0.67-1.5 at m != 0, for both formats.
* **Meaning.** If this holds, the floor belongs to SR in any scheme that stores a non-zero background (a conserved
  mean, or a mean flow), not to the LBM.  In the LBM the shifted storage removes the rest density, so only the
  round-off mean flow is left as a background.
