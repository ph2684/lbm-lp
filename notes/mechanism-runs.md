# Mechanism runs: the four checks of the v6 objections (E1, A1, J1, I1)

Status: data and analysis.  Objections are those of `notes/letter-v6-objections.md` (not in this public snapshot) on
branch `claude/letter-v6-6261ee` (letters A–J there).  All numbers come from
`results/mechanism_fit.md` (`scripts/mechanism_fit.py`), which reads the compact rows
`results/mechanism_runs.json` (`scripts/mechanism_runs.py --compact`).  Figure:
`results/fig_mechanism.{pdf,png}` (`scripts/mechanism_figure.py`).

Runs: `scripts/mechanism_runs.py`, host A, tsp, 18 workers; 335 rows, 0.38 core-h for the final set
(about 1.2 core-h including two full reruns after fixes).  Raw rows with amplitude histories:
`<data-root>/mech_raw/mechanism_runs.jsonl` (47 MB, not committed).
Every row: column shear wave, RNE, 16 i.i.d. replicas (dithered initial state), beta over
lambda_64 t in [0.2, 1].

## Code changes (old results unchanged)

* `theory_lab.run_col`: `pimode` (one Gaussian per node, added as (+xi, -xi, +xi, -xi) to
  f5..f8: Pi_xy only, mass and J exact up to the final rounding; std chosen so that the Pi
  variance added at the node equals that of the old per-population injection) and
  `shift=False` (full populations; bit-identical to `D2Q9(Config(shift=False))`, selftest).
  The 56 old rows rerun with the new code (per-population noise and base, same seeds) give
  the old beta to 6e-15.
* The old docstring ("enters Pi_xy only, mass, J untouched") is wrong for the default mode
  and now says so.
* Series statistics (`window_stats`): the level moments a0, a+, a- (x-momentum per c_y level)
  are recorded every step in an early window (from t = 2/sigma to lambda t = 0.2) and a mid
  window (lambda t = 0.5–0.8).  The collide-stream map of these moments is exactly linear
  (the odd part of G_eq is 3 K c_x J / 36), so the round-off kick of each step is obtained
  exactly as e = a(t+1) - M a(t) (in fp64 it is zero).

Two estimator issues found on the way:

* The equilibrium initial state has no non-equilibrium part, so the free modes at the wave
  number k start with the full slaved Pi (about k/eps_u ulp, 1600 ulp for fp16 N = 8) and decay
  only as e^{-sigma t}.  This deterministic transient inflates the raw half-difference g of
  `theory_lab.decay` for small N (early windows up to 30x; late windows up to 1.13x).  All
  series statistics below use the fluctuation about the replica mean, which removes the
  transient and the slaved part.
* Overlapping windows (early ending after the mid start) gave garbage for 6 short
  rows in the first pass; fixed before the final run.

## Run 1 (E1): Pi-only injection — objection E (and C)

Eight points of `theory_runs.py`, a = 0.25 ... 8 ulp, same initial states as the old rows.

* beta rises monotonically with a at 5 of the 8 points for both injections; at equal a the
  Pi-only injection lifts less (e.g. bf16 N = 32, omega = 1.5: a = 2: -0.42 vs -0.27;
  a = 8: -0.07 vs -0.03).  At bf16 N = 32, omega = 1.9 (chi_h = 0.09) the Pi-only injection does
  not lift the stall (-0.78 at a = 8; per-population -0.41).  The fp16 omega >= 1.9 points are
  on the positive-beta branch (no monotonic trend for either).
* Out of sample (curves from the old base crossover): chi g rms 0.143 against 0.301 for
  chi/sqrt(nu) (37 rows, beta <= 0.1).  For the old injection the same numbers were 0.095 / 0.34.
* The measured Pi kick obeys s^2 = s0^2 + 2a^2 (per-population: s = 11.5 at a = 8) and
  s0^2 + a^2 (Pi-only: 8.2): after streaming, half of the coherent Pi kick lands at each
  neighbour.  The old "factor 0.43" in g (`objections.md` A) is not a defect of the injection:
  the a^2/sigma prediction assumed per-node AR(1) (see A1); the linear model with the measured
  kicks reproduces g at a = 8 to 4–6 %.

Verdict E: the causal test survives with a clean intervention.  Noise in the non-conserved
Pi mode alone, with mass and momentum exact, reduces the stall, and chi g predicts it at
twice the accuracy of chi/sqrt(nu).  The Letter's sentence on the injection can say "Pi only;
mass and momentum exact" once it cites this run instead of the old one.

## Run 2 (A1): free-part series — objections A, B, C

121 base rows with new i.i.d. replicas (`series`), 20 TRT rows, plus the 96 noise rows.

Exact kicks: a+ and a- 1.26 ulp [0.88, 1.40], a0 4.9 (four times, as K = 4 for the axial
populations), mutually uncorrelated, white in space (lag-1 0.00); white in time for
sigma <~ 0.3 but correlated up to 0.4–0.5 at sigma >= 0.5 and in TRT with sigma_m >= 1.

AR(1) tests (early window, medians over rows):

| test | series | noise a = 8 |
|---|---|---|
| per node, lag-1 autocorrelation of Pi against gamma = sigma - 1 (-0.83) | +0.63 | – |
| per node, of Q | +0.12 | – |
| per node, var / (s^2 / (sigma(2 - sigma))) for Q | 0.66 | – |
| per node, var_d / (2 s^2 / sigma) for Pi, Q | 0.28, 0.31 | – |
| per Fourier eigenmode, abs(r1 - lambda(q)) | 0.051 | 0.01 |
| per eigenmode, var / (kick^2 / (1 - abs(lambda)^2)) | 0.86 | 1.00 |
| kick-state correlation kz | -0.048 | 0.00 |
| measured g / linear-model g with the measured kicks | 0.55 | 1.04 |

* Per node the free parts are not AR(1) with gamma = sigma - 1: streaming moves a+ up and a-
  down each step, so the free modes rotate (eigenvalues of the collide-stream symbol
  ~ abs(gamma) e^{i phi(q)}), and successive values at one node are nearly uncorrelated.
  Both the v5 derivation and objection A's re-derivation of `g = s/sqrt(2 sigma)` rest on the
  per-node AR(1) and are wrong as derivations.
* Per Fourier eigenmode of the exact linear map the free parts are AR(1) with the complex
  eigenvalue lambda(q) (lag-1 within 0.05).  With injected white kicks the variances match too
  and the linear model gives g exactly.
* With self-generated round-off the variance per mode is 0.86 of the AR(1) value and g is 0.55
  of the linear-model value for the same kick size: the round-off kicks are weakly
  anti-correlated with the mode they hit (kz = -0.05 per step, accumulated over 1/(1 - abs
  lambda) steps).  This is the closed-loop feedback that `objections.md` D asks for, measured.
* Empirically gP = 0.54 sP / sqrt(2 sigma) with no residual sigma trend (slope -0.01 over
  sigma = 0.01–1; [sigma(2 - sigma)]^-1/2 leaves -0.07, the linear model -0.10).  So the
  (2 sigma)^-1/2 scaling of objection A holds as a measured law, not for the stated reason.

Verdict A: the estimator g is the per-node half step change of a superposition of rotating
free modes; it is not the stationary rms and not s/sqrt(2 sigma) of an AR(1).  Its scaling
with sigma at fixed kick is (2 sigma)^-1/2 empirically, with a prefactor set by the round-off
feedback.  The Letter should define g operationally (the half rms step change per node,
measured) and drop the AR(1) derivation; the kick s is still about 1.3 ulp per level and fixed.

Verdict B (a priori collapse; 54 crossover rows each):

| x | old rows | new i.i.d. rows |
|---|---|---|
| chi/sqrt(nu) | 0.101 | 0.098 |
| chi (2 sigma)^-1/2 | 0.108 | 0.105 |
| chi [sigma(2 - sigma)]^-1/2 | 0.125 | 0.123 |
| chi D_lin (linear model, unit kicks) | 0.122 | 0.120 |
| chi g, late (measured) | 0.058 | 0.054 |
| chi g, late, about the replica mean | – | 0.055 |
| chi g, early window (before lambda t = 0.2) | – | 0.063 |
| chi m, early window (stationary rms) | – | 0.083 |

The a priori `chi (2 sigma)^-1/2` collapses as well as `chi/sqrt(nu)` on fresh replicas
(0.105 vs 0.098); the first-principles linear model (D_lin) does not (0.120), because it misses
the feedback.  The sqrt(nu) shift therefore follows from a fixed kick and the measured
(2 sigma)^-1/2 law, not from a derivation.

Verdict C (endogeneity): g measured before the decay window (early, lambda t < 0.2) collapses
at 0.063, against 0.055 for the late g and 0.098–0.105 for the a priori variables; late/early g
is 1.03–1.12 in every beta bin, including fully stalled rows (1.12).  The stall does not
depress g over time; configurations that stall have a small g from the start.  The "gP at 0.37
of the prediction in stalled runs" of `objections.md` C is a cross-configuration statement,
not a time effect.  The measured-g gain is therefore mostly not circular in time; it remains
an outcome of the same configuration, so the a priori variable should still lead.

## Run 3 (J1): ten e-folds — objection J

24 configurations, chi_h/sqrt(nu) = 3, 4.5, 6, 9 (threshold 4.3), fp16 (populations scaled by
2^10, subnormal-free) and bf16, omega = 1.5–1.95; J1b: four of them at U = 0.0025, 0.01, 0.04,
12 e-folds, with the mean mass offset.

* No configuration decays persistently.  Every row with x >= 4 locks (beta < -0.5, locked
  fraction >= 0.5) after 3–8 e-folds (median 6), including x = 9 (twice the threshold;
  e.g. fp16 omega = 1.5: beta = 0.00, -0.00, -0.00, -0.01, -0.05, -0.10, -0.63, -0.86, -0.90, -0.92).
  The first four e-folds agree with `stagnation.json` (persistent above the threshold).
* The onset moves with the amplitude: d ln U_eff / d ln U = 0.28, i.e. mostly a fixed
  absolute velocity amplitude, U_eff = 2.5e-5 [1.2e-5, 3.9e-5] at onset in both formats.
  A plausible mechanism (not tested): the u^2 terms of the equilibrium break the
  plus/minus symmetry of the diagonal roundings, and they fall below an ulp as U -> 0, where
  the linear-equilibrium kernel is known to freeze completely.
* The non-conserving rounding of the mass leaves a mean density offset that grows relative to
  the decaying signal (0.1–1.7 crest diagonals by the end), but its value at onset spans 10x, so
  it is not the trigger.

Verdict J: the threshold chi* ~ 4 sqrt(nu) describes the first ~4 e-folds at U = 0.01; it is
not asymptotic.  Below a velocity amplitude of order 1e-5 every run locks, whatever chi.  The
Letter's persistence sentence must be bounded ("for at least four e-folds at U = 0.01; all
runs lock once the amplitude has fallen to ~1e-5").

## Run 4 (I1): unshifted with measured g — objection I

fp16 and bf16, N = 16, 32, 64, omega = 1.5, 1.8, 1.9, 1.99, unshifted and shifted (same seeds).

* Unshifted g (in ulp of the deviation, as for shifted) is 12–600 ulp, 7–40x the shifted
  value, as expected from rounding at ulp(w_i).
* chi g does not predict the unshifted runs: rms 0.87 over 16 rows (shifted rows of the same
  configurations: 0.17).  At omega = 1.5 they stall at chi g = 8–1100 (fp16 N = 32: beta = -0.94 at
  chi g = 140; shifted: +0.01).
* At omega = 1.5 the unshifted beta follows the single-field variable of a stored background,
  chi_bg = 3 U chi_h (decrement per step in ulp of w_i): fp16 0.52 / 0.13 / 0.033 give
  -0.25 / -0.94 / -0.90, bf16 0.065 gives -0.97.  The large deviation-ulp noise does not dither
  the background rounding.
* At omega >= 1.9 the unshifted runs are noise-dominated: replica s.d. 0.3–1.3, mass drift
  0.1–0.2 eps per step (fp16), few finite replicas (bf16 omega = 1.99: none).  The replica row of
  `replicas.md` (fp16 N = 32, omega = 1.9: +0.057, s.d. 0.24) is reproduced (+0.049, s.d. 0.29).

Verdict I: the chi g criterion covers shifted storage only.  Unshifted runs at moderate omega
follow the stored-background criterion; at omega -> 2 they are dominated by noise and mass
drift.  The Letter should either leave unshifted runs out or say that the criterion applies to
shifted storage.

## Surprises

1. Per-node AR(1) is wrong for the free parts (streaming rotates them); the AR(1) holds per
   Fourier eigenmode of the exact linear collide-stream map.
2. Round-off kicks are self-damping: g is 0.55 of what white kicks of the same size give.
3. No decay persists: all runs lock after 3–8 e-folds at an absolute amplitude ~2.5e-5.
4. The raw g of `theory_lab.decay` carries a deterministic initial transient for small N.

## Remaining work

* J1c: identify the late lock (linear-equilibrium switch at late times, or the u^2 term
  magnitude at fixed amplitude by starting at a lower U with a longer run); ~0.1 core-h.
  Done in `notes/lock-cause.md`: scale-free round-off map below (4/9) eps_u (and above 2^-14 in
  fp16), then capture in an exact cycle; the "2.5e-5" is 0.5 * 2^-14 in fp16.
* D-model: with exact kicks available, the open-loop replay (record e, replay into the exact
  linear map with the same rounding) would quantify the feedback directly.
* The prefactor 0.54 in gP = 0.54 sP/sqrt(2 sigma) is not derived.
