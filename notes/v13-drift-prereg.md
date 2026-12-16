# v13 drift: registration (the supporting side of H3)

Committed before any long run (file names changed from v14 to v13 on instruction before the push; the seed salts "V14" and "v14impose" of the new points are kept, they fix the frozen predictions).  Only the single-step samples of d and q at the Test 3 candidates (`results/v13d_cand.jsonl`,
minutes) and the smoke check (M5 reproduced bit for bit at the four collisions of bf16 r 20.48 N 13) were run before.
Code `scripts/v13_drift.py`, kernel `scripts/v13_drift_kernel.py` (`_colz` = `_colx` with finer masks and a compensated store;
bit-identical to `_colx` for the coarse masks, `tests/test_v13_drift_colz.py`, 219 cases).  Column N_x = 1 only.

H3: "In fully rounded LBM, round-off makes the conserved mean flow random-walk; the walk advects the flow structures,
so the dominant low-viscosity failure at finite amplitude is a phase diffusion growing as t^{3/2}, not an amplitude
error; its rate has a part that no choice of collision removes."

## The law

L1 (walk).  J_y = sum_y sum_i c_iy G_i is conserved by the exact scheme.  The SR kick xi_s of one step has zero mean,
is independent between steps, and has variance d(s) (eps^2), **sampled** per collision from single SR steps of stored
states (the fp64 trajectory rounded by SR, 512 draws, at lambda t = 0, .1, .2, .4, .6, .8, 1; as kappa is sampled).
Var J_y(SR - companion)(t) = sum_{s<=t} d(s).

L2 (phase).  The mean cross-flow V(t) = sum_{s<=t} xi_s / (36 N) advects the wave: X(t) = sum_{s<=t} V(s),
theta = k X, so
  Var theta(t) = (k eps / 36 N)^2 sum_{s<=t} d(s) (t - s + 1)^2  ->  k^2 eps^2 d t^3 / (3 (36 N)^2)  (constant d).
The kicks are SR roundings of quantities of size U, so d follows A(t)^2; for d = d0 e^{-2 lambda t} the factor 1/3
becomes I = (1 - e^{-2}) / 4 = 0.216 at one decay time T = 1 / lambda.  The prediction uses the sampled d(s) with no
fitted parameter.

L3 (estimators).  The sin-projected amplitude is A ((1 + delta) cos theta - eps sin theta), delta, eps the along/across
amplitude walks (sampled q; the across part assumed equal); for Gaussian theta <cos theta> = exp(-Var theta / 2).  For
small theta the mean of beta_sin is (1 / 2 lambda) x the window OLS slope of Var theta(t) (positive: apparent
damping), its sd is about sqrt 2 times that, and a replica is lost when cos theta changes sign in the window.  The
modulus A |1 + delta + i eps| does not depend on theta: beta_mod follows the kappa law (no first-order effect).  Mean,
sd and lost fraction are predicted by a Monte Carlo of exactly these walks (4000 replicas, the run's marks and window).

L4 (scaling, closed form).  The store rounding of the four diagonal populations (|G| ~ 3 u_x) gives
d_y^STO ~ (2/3) <1/m^2> sum |G_i|^2 ~ 6.5 N A^2 (eps^2).  With g_c = d_y / (6.5 N U^2):
  theta_rms(T) = 8.3e-4 sqrt(g_c) eps U N^{3/2} nu^{-3/2}   (theta ~ sqrt(d) T^{3/2} / N^2).
Hence a walk K times slower gives theta sqrt(K) times smaller (16-47 -> 4-6.9).  theta_rms(T) = 0.3 at N = nu (0.3 /
(8.3e-4 sqrt(g_c) eps U))^{2/3}; for BF16 U 0.08 at omega 1.9 / 1.95 / 1.98: N = 96 / 47 / 18 (g_c = 1), 39 / 19 / 7
(g_c = 15); FP16 U 0.08: 385 / 188 / 74 and 156 / 76 / 30; the displacement is theta N / 2 pi lattice spacings.

L5 (what feeds d_y).  Single-step d_x, d_y with only one group rounded (SUM moment sums, DIV division chain, U2 u^2
terms, PR rest of the polynomial incl. u_x u_y, REL relaxation, STO store) for std, proj, irb, std/l4 at the 24 BF16
M5 points.  Predictions: (a) proj and irb: STO alone >= 70 % of d_y(all), the equilibrium groups < 5 % (the projection
removes them); (b) std: SUM + DIV + PR >= 70 % of d_y(all), d_y(all) / d_y(STO) = 10-20 (g_c ~ 15); (c) the STO part
is within a factor 2 of 6.5 N A^2 for every collision; this is the part of H3 that no collision removes.  (d) A cheap
change that does remove it: a compensated store (round seven populations, add the y-momentum of their errors half to
G_2 and minus half to G_4, then round those two; mass and j_x unchanged): d_y(proj, irb) falls >= 10x; std unchanged.

## Tests and pass criteria (all registered now; "points" = runs with predicted theta_rms(T) >= 0.05 unless stated)

T1, phase measured directly (design T1 = the 112 M5 runs, same seeds, with the Fourier phase of SR vs companion at
every mark and X from the recorded mean flow at every step).  (1a) beta, beta_mod reproduce M5 at 112 / 112.  (1b)
advection: pooled over points, corr(theta(T), k X(T)) >= 0.95 per replica, and rms(theta - kX) <= 0.3 rms(theta) at
>= 80 % of points.  (1c) law: Var theta(T) / (predicted + V_perp(T)) in [0.67, 1.5] at >= 80 % of points; Var J_y(T)
/ sum d in [0.67, 1.5] at >= 80 % of all 112 runs; local log-slope of Var kX over [0.25, 1] T within 0.4 of the
predicted one at >= 80 % of points.

T2, estimator (the 112 T1 runs): sd(beta_sin) / MC sd in [0.8, 1.25] and |mean - MC mean| <= 3 se at >= 80 % of all
runs; per run, lost within 3 binomial sd (+1) of 64 x MC lost at >= 80 %.  One curve, measured vs predicted.

T3, out of sample (design T3, 21 new points x std, proj, set V14, 64 replicas; `results/v13d_T3_points.json`;
predictions frozen in `results/v13d_cand.jsonl`): measured theta_rms(T) (Fourier phase) within a factor 1.5 of the
prediction at >= 80 % of the 38 (point, collision) pairs with predicted 0.05 <= theta <= 2 (all but std N 80 and proj
U 0.02 N 54, proj omega 1.8, 1.85).

| line | format | U | N | omega | steps / T | d_y(0) std / proj | theta(T) std | proj |
|---|---|---|---|---|---|---|---|---|
| U | bf16 | 0.02, 0.04, 0.16 | 38 | 1.95 | 8560 | 1.04, 5.16, 102 / 0.071, 0.30, 7.4 | 0.206, 0.418, 1.757 | 0.054, 0.108, 0.449 |
| U | bf16 | 0.02, 0.04, 0.16 | 54 | 1.9 | 8421 | 1.38, 6.65, 135 / 0.12, 0.41, 10.5 | 0.114, 0.230, 0.966 | 0.031, 0.061, 0.256 |
| N | bf16 | 0.08 | 28, 32, 48, 56, 80 | 1.95 | 4647-37935 | 14.5-52 / 1.0-3.2 | 0.523, 0.653, 1.157, 1.449, 2.481 | 0.141, 0.166, 0.305, 0.387, 0.656 |
| omega | bf16 | 0.08 | 38 | 1.8, 1.85, 1.9, 1.97 | 1976-14412 | 18-22 / 1.4-1.6 | 0.088, 0.140, 0.276, 1.865 | 0.024, 0.038, 0.074, 0.474 |
| FP16 | fp16 | 0.08 (r 164) | 48, 64, 96 | 1.98 | 34667-138666 | 29-57 / 1.9-3.6 | 0.603, 0.934, 1.769 | 0.159, 0.236, 0.430 |
| FP16 | fp16 | 0.08 | 64, 96, 128 | 1.95 | 24279-97113 | 33-75 / 2.7-5.9 | 0.227, 0.419, 0.641 | 0.058, 0.108, 0.167 |

T4, interventions at BF16 r 20.48, chi0 0.01 and 0.03, omega 1.9, 1.95, 1.98 (6 cells), std and proj (12 runs each).
(a) remove the walk (subtract the k = 0 J_y of SR - companion each step, exact arithmetic): theta_rms(T) <= 0.05 at 12 /
12, and the sin estimator back in the kappa band (sd ratio [0.8, 1.25], |z| <= 3) at >= 80 %.  (b) impose the walk
(fp64 run plus a synthetic Gaussian J_y walk with the sampled d of that collision): mean beta_sin within 3 combined se
of the 16-bit run (T1) and theta_rms within a factor 1.5 of it at >= 80 %.  (c) linear equilibrium: Var J_y(T) within
[0.67, 1.5] of its own sum d, and rms theta(T) <= 0.2 rms kX(T) at >= 80 % of the runs with rms kX >= 0.1.  (d)
compensated store, proj (6 runs): theta_rms(T) <= 0.3 x proj's T1 value at >= 80 %, sin estimator in band at >= 80 %.

T5 (report only): RZ and RtN at BF16 r 20.48 chi0 0.03 omega 1.95, std and proj: mean and variance of theta(t), the
log-slope of |mean theta| (RZ: a drift of J_y should give t^2).

## What falsifies H3 (or the law)

F1 theta and kX disagree (pooled corr < 0.8): the drift is not advection by the mean flow.  F2 Var theta grows with a
log-slope < 2 over [0.25, 1] T at > 50 % of points: not a phase diffusion.  F3 removing the walk leaves the sin
estimator out of band at > 50 %: the failure is not the walk.  F4 the imposed walk misses the 16-bit mean beta_sin at >
50 %.  F5 beta_mod out of the kappa band at > 50 % of runs with theta >= 0.3: the modulus is affected at first order.
F6 any collision with d_y < 0.5 d_y(STO only): the store part is not a floor.  F7 T3 below 60 %: the law does not
predict.  If (d) removes the store part, H3's "no choice of collision" stands but "no scheme" does not.

Budget: estimate 12 core-hours (T1 6.1, T3 4.4, T4 1.7, T5 0.1); x3 = 36; cap 90; 6 cores on host B, one tsp job at a
time.  Order: T4, T5, T3, then T1.
