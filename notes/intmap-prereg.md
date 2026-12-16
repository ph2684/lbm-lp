# Preregistration: where does beta step in omega, if the collision is the integer map j* = RN((sigma_hat - 1) j)?

Registered before any run of this set.  The commit that adds this file is the registration; its hash is recorded in
`notes/integer-recursion.md`.  The code that produces every position, job and score is in the same commit:
`scripts/intmap.py`, functions `thresholds`, `step_positions`, `step_jobs`, `step_score`, `step_verdicts`.  Nothing
below may change after a run of this set has started; any deviation will be reported as one.

## (a) What the prediction is derived from (WP1, this session)

* Census of the collision (`scripts/intmap.py census`, 104 configurations, fp16 and bf16, omega 0.6-1.9, chi 0.5-2):
  * the kernel's G* equals the single-rounded BGK update RN(G_eq + (sigma_hat - 1)(G - G_eq)) for 84-100 % of
    populations x steps (100 % at sigma_hat = 1); inside the integer domain (G, G_eq, G* in one binade: 65-93 % in
    fp16, 51-79 % in bf16) the identity G* - G_eq = RN((sigma_hat - 1) j) ulp holds for 88-100 %;
  * |j| = |G - G_eq| / ulp is not small in general: median 17-48 in fp16, 2-7 in bf16;
  * the forcing of the recursion along a characteristic, d = (G_eq(t, y - c) - G_eq(t + 1, y)) / ulp, is of the
    same size as j (|d| <= 1 for only 8-36 %), so the recursion is not zero-input.
* For one j, j* = RN(x j), x = sigma_hat - 1, jumps by one unit where x j crosses a half-integer.  A value
  x = a / (2c) (a odd, gcd(a, 2c) = 1) is a jump point for every j in c x (odd), and for no other j.  A given
  x0 therefore makes a fraction of the population flip at once; a generic x0 makes only the few large |j| with
  |j| dx > 1 flip, dx the spacing of the stored sigma.
* Share of non-zero j that flips, from the census histograms (|j| <= 64 counted exactly), each flip weighted by
  1/|j| (the relative change of that population's non-equilibrium), pooled over configurations:

  | c | x = sigma_hat - 1 | fp16 | bf16 |
  |---|---|---|---|
  | 1 | +-1/2 | 0.69 | 0.68 |
  | 2 | +-1/4, -3/4 | 0.23 | 0.23 |
  | 3 | +-1/6, -5/6 | 0.10 | 0.11 |
  | 4 | +-1/8, +-3/8, -5/8, -7/8 | 0.06 | 0.06 |
  | 5 | +-1/10, +-3/10, -7/10, -9/10 | 0.03 | 0.04 |

  Unweighted shares are close to 1/(2c) (bf16 0.50, 0.25, 0.15, 0.11, 0.07).
* Prediction: discontinuities of beta(omega) at x = a / (2c), with a size that falls with c.  The registered data
  (notes/kinetic-prereg.md) detect halves and quarters and not eighths; scaled by the weights above, c = 3 has
  about 0.45 of the quarters' strength and c = 4 about 0.26.  The cut between "predicted to step" and "predicted
  not to step (at this detection threshold)" is therefore placed between c = 3 and c = 4.  This cut is the weakest
  part of the prediction; the graded test (e1) does not depend on it.
* Sign: not predicted.  The naive effective-viscosity reading (sigma_eff = E[j* j] / E[j^2] falls at each jump as
  omega increases, so nu_eff and beta should jump down) is opposite to the upward steps registered before; the
  primary test is therefore two-sided.
* Ties: where x0 = a / (2c) is representable (halves, quarters, eighths), the flipping populations are exact ties
  on the plateau of the stored sigma and split by ties-to-even; where it is not (sixths, tenths), the jump falls at
  one edge of the plateau.  Tested in (e2).

## (b) Positions (per format; the same on every line)

* omega range [0.35, 1.95]; positions sigma0 = 1 + a / (2c) inside it.
* **Predicted to step (S, c <= 3)**, 8 positions: sigma0 = 1/2, 3/2 (c = 1); 1/4, 3/4, 5/4 (c = 2); 1/6, 5/6,
  7/6 (c = 3), i.e. omega = 1.5, 0.5, 1.75, 1.25, 0.75, 1.8333, 1.1667, 0.8333.
* **Predicted not to step (controls)**:
  * c = 4 (eighths), 7 positions: sigma0 = 1/8, 3/8, 5/8, 7/8, 9/8, 11/8, 13/8;
  * c = 5 (tenths), 6 positions: sigma0 = 1/10, 3/10, 7/10, 9/10, 11/10, 13/10;
  * 6 random-omega positions per format, uniform in omega over [0.35, 1.95], drawn with numpy seed
    [20261112, format index], rejected within 0.02 in sigma of any c <= 5 position and of sigma = 1 (so that no
    stencil reaches a threshold plateau).  Drawn values: fp16 omega = 0.4328, 0.5452, 0.5549, 0.5617, 1.7700,
    1.7774; bf16 omega = 0.5621, 1.0366, 1.0471, 1.4425, 1.4700, 1.7923.
* sigma = 1 (omega = 1) is not a position here; it is WP2's subject.

## (c) Lines, stencil, runs

* Lines: chi0 = 0.6, 1.1, 1.6, 2.4 in fp16 and in bf16 (8 lines, none used before).
* Protocol: BGK column shear wave, full equilibrium, U = 1e-2, shifted storage, RNE, 16 replicas, beta over
  lambda t in [0.2, 1] against the fp64 run of the same flow; new seeds (tag "S" in the job key).
* N is fixed per (position, line): N = round(2 pi (nu(omega0) / (chi0 eps_u))^1/2).  (Deviation from
  notes/kinetic-prereg.md, where N followed omega: a change of N between the two points of the statistic changes
  chi and the N pattern, which a referee showed can flip beta.)
* Stencil: [a, b] = the omega plateau of the stored sigma at omega0 (as `kinetic_collapse.plateau`); points at
  a - 5e-3, a - 2e-3, a - 1e-3, omega0, b + 1e-3, b + 2e-3, b + 5e-3.  54 positions x 4 lines x 7 = 1512 runs.

## (d) Statistic and decision rule

* Detrended jump: J = beta(b + 1e-3) - beta(a - 1e-3) - w [beta(a - 1e-3) - beta(a - 5e-3) + beta(b + 5e-3) -
  beta(b + 1e-3)], w = (b - a + 2e-3) / 8e-3, i.e. the jump across the plateau minus the background slope of the
  outer pairs times the span.  s.e. from the replica standard errors of the four points.
* **Saturated** (position x line): beta <= -0.95 at all four outer points (a fully stalled stretch).  There is no
  upper-saturation clause (beta can exceed 0, and the upper clause of notes/kinetic-prereg.md excluded a control
  that steps).
* **Positive** (position x line): not saturated, |J| > 0.05 and |J| > 3 s.e.
* **Unit of evidence: the position.**  A position *steps* if it is positive on >= 2 lines and on at least half of
  its non-saturated lines; *no step* otherwise; *undetermined* with fewer than 2 non-saturated lines.
* Verdict per format (determined positions only):
  * **supported**: >= 75 % of S positions step, and <= 25 % of control positions (c = 4, c = 5, random) step;
  * **refuted**: < 50 % of S positions step, or > 50 % of control positions step;
  * **partly supported** otherwise.
  * Overall: supported if supported in both formats; refuted if refuted in both; partly supported otherwise.
* Reported with the verdict, not changing it: the same rule with the control set c = 5 + random only (eighths
  left out); and with the raw 2e-3 jumps (no detrending).
* Reported: a position x line table (J, s.e., outcome).  No pooled Fisher p-values are used for any verdict.

## (e) Secondary analyses (fixed now)

1. **Graded strength.**  Per format, Spearman correlation between c (random = 6) and the median |J| over the
   non-saturated lines of each determined position; expected negative; one-sided permutation p < 0.05.
2. **Ties.**  Over the positive (position, line) pairs: phi = (beta(omega0) - beta(a - 1e-3)) / (beta(b + 1e-3) -
   beta(a - 1e-3)).  Expected: median phi in [0.2, 0.8] for representable positions (halves, quarters, eighths);
   median phi outside [0.2, 0.8] for non-representable ones (sixths, tenths).
3. **Sign.**  Share of positive pairs with J > 0, per class; reported, no prediction.
