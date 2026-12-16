# Preregistration: are there upward steps of beta at sigma = k/4?

Registered before any run on these lines.  The push time of the commit that adds this file is the registration.
The code that produces every position and job is in this commit: `scripts/kinetic_collapse.py`, functions
`prereg_positions`, `plateau` and `prereg_jobs`.  Nothing below may change after a run has started; any deviation
will be reported as one.

## (a) Lines and protocol

* Lines: chi0 = 0.85, 1.2, 1.7 and 2.8, in fp16 and in bf16 (8 lines).  None of them was used before.
* Protocol: as `results/kinetic_points.jsonl` and `results/kinetic_adaptive.jsonl`.
  * BGK column shear wave, full equilibrium, U = 1e-2, shifted storage, RNE.
  * 16 replicas; beta over lambda t in [0.2, 1] against fp64 (`beta_one`).
  * N = round(2 pi (nu / (chi0 eps))^1/2).
* New seeds: tag "P" in the job key, so every initial state differs from all earlier runs.

## (b) Hypothesis

* H1: beta jumps upward as omega increases through sigma = 2 - omega = k/4.  That is sigma = 0.25, 0.5, 0.75,
  1.0, 1.25, 1.5, i.e. omega = 1.75, 1.5, 1.25, 1.0, 0.75, 0.5.
* H0: at control positions there is no such jump.  The controls are:
  * odd k/16 values with 4-5 significant bits (9/16 ... 27/16);
  * random omega.

## (c) Sampling and test statistic

* Positions per line:
  * 6 teeth (H1);
  * 6 odd-k/16 controls and 6 random-omega controls.  Both are drawn by `prereg_positions` with numpy seed
    [20261111, line index].  Random omega is uniform in [0.35, 1.95] and rejected within 0.01 in sigma of any
    value with <= 3 significant bits;
  * 6 extra positions for the secondary analysis: sigma = 3/16, 3/8 (2 bits) and 5/16, 7/16, 5/8, 7/8 (3 bits).
* Stencil around each position:
  * The stored sigma equals its value at the position over an omega plateau [a, b].  This is about 1e-3 wide
    in fp16 and up to 8e-3 in bf16; it is computed from the format rounding of 12 nu / (6 nu + 1).
  * Points at a - 5e-3, a - 2e-3, a - 1e-3, at the position itself, and at b + 1e-3, b + 2e-3, b + 5e-3.
  * That is 7 runs per position, 24 positions per line, 1344 runs.
* Primary statistic: jump = beta(b + 1e-3) - beta(a - 1e-3), i.e. across the whole plateau, 1e-3 outside each
  edge.  s.e. = the two replica standard errors in quadrature.
* A position is **positive** when jump > +0.05 and jump > 3 s.e.
* A position is **saturated**, and left out, when beta <= -0.95 on both sides (a fully stalled stretch hides any
  step) or beta >= -0.02 on both sides (no room for an upward step).
* Recorded for every stencil point: N, and the stored sigma against the nominal 2 - omega.  For every position:
  whether N changes between the two points of the statistic.
* Separate run: blind adaptive refinement for the overall shape.  Same algorithm and settings as before
  (24 start points, batches of 32, smallest interval 1e-3), 150 runs per line.  It is not used in the primary
  test.

## (d) Decision rule (per format; teeth vs the two control kinds pooled)

Let F_T be the fraction of non-saturated teeth that are positive and F_C the same fraction for the controls.
p is the one-sided Fisher exact test of F_T > F_C.

* **Confirmed** in a format: F_T >= 0.75, F_T - F_C >= 0.5 and p < 0.01.
* **Partly confirmed** in a format: not confirmed, but F_T - F_C >= 0.25 and p < 0.05.  The same label applies
  when the rule holds for the 1- and 2-bit teeth (0.25, 0.5, 0.75, 1.0, 1.5) but not for all six; this is
  reported, not used to upgrade.
* **Refuted** in a format: F_T - F_C < 0.25 or p >= 0.05.
* Overall:
  * confirmed if confirmed in both formats;
  * partly confirmed if confirmed or partly confirmed in at least one;
  * refuted otherwise.
* Known in advance: in the exploratory map bf16 showed no step at sigma = 1/4.  The bf16 verdict is reported with
  and without that tooth; the rule above uses all six.
* Robustness, reported but not used for the verdict: the same rule with the 2e-3 points instead of 1e-3.

## (e) Secondary analyses (fixed now)

1. **Jump vs significant bits of sigma.**  Median jump and fraction positive per bit count over all
   non-saturated non-random positions:
   * 1 bit: 0.25, 0.5, 1.0;
   * 2 bits: 0.75, 1.5, 3/8, 3/16;
   * 3 bits: 1.25, 5/16, 7/16, 5/8, 7/8;
   * 4-5 bits: the k/16 controls.

   Expectation from the exploratory map: the jump shrinks with the bit count.  Test: Spearman correlation of
   jump with bits, one-sided, p < 0.05.
2. **Sign of the drift between teeth.**  This uses the adaptive runs: for each line and each segment between
   consecutive teeth, with points closer than 0.01 to a tooth and segments with median beta <= -0.9 left out.
   * Statistic: the OLS slope of beta against omega.
   * Expectation: negative (beta falls as omega increases between teeth, the sawtooth).
   * Test: fraction of segments with a negative slope, binomial against 1/2, p < 0.05.
