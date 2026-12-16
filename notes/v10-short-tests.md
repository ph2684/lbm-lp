# v10 short tests: between-design variation of q (G3) and the finite-difference control on a fine chi grid (G4)

Scripts `scripts/amp_order.py` (sub-commands `run --set T1`, `compact --set T1`, `t1`, `t1fig`) and
`scripts/ftcs_fine.py`; tables `results/short_tests_t{1,2}.{md,json}`; runs `results/short_tests_t{1,2}_runs.jsonl.gz`;
figures `results/fig_short_tests_t{1,2}.{pdf,png}`.  Base: main 9c268f6.  Runs and analysis on host B (tsp 31-40).
Notation as `notes/amplitude-order.md`: Kn = Kn_Delta = 1/omega - 1/2, r = U / eps_u, chi* = X0 Kn^q
(beta = -1/2), X0 quoted at q = 1/2 in Kn units.

## 1. Setup

* **Budget.** 7.7 core-h in all: test 1 runs 0.8 (1840 runs), test 2 runs 0.1 (3502 runs), test 1 analysis 5.8 (plus
  0.8 for a first analysis that crashed on a key clash and was rerun), test 2 analysis 0.2.  Nothing was cut.
* **Test 1 designs.** Six new designs of the WP2 kind per group, at fp16 r = 20.5 (the Table I amplitude), bf16
  r = 20.5 and fp16 r = 5.12:
  * chi lines 0.28, 0.4, 0.56, 0.8, 1.1, 1.6, 2.3, 3.2 (the WP2 lines of the 0.28-3.2 window), N with
    1.05 <= omega <= 1.99, horner (the manuscript scheme), 16 replicas, beta over [0.2, 1];
  * N grid: the WP2 quarter-octave grid 8 * 2^(k/4) shifted by off/24 octave, off = 0-5 (designs SD0-SD5), N
    rounded, 8 <= N <= 512.  SD0 is the WP2 grid itself with new seeds, so SD0 against WP2 isolates the seeds.
    Small N collide between the grids: in fp16, SD1-SD5 share 25, 9, 5, 16 and 24 of 113-119 configurations with
    WP2;
  * new seed blocks SD0-SD5 (the `theory_lab.Col` tag), runs to 2 decay times.  The truncated runner reproduces a
    committed WP2 row bit for bit in the [0.2, 1] window (bf16 N 16, chi 0.4), and `amp_order.py selftest` passes.
* **Test 1 fits.** Exactly as WP2 (`group_fit`): crossover fit with q profiled, design and line bootstrap (1000);
  line crossings with replica bootstrap.
  * Table I is an eighth comparison design (fp16 r = 20.5 only).  Its rows are not on fixed-chi lines, so it has no
    crossings.
  * Between-design s.d. is taken over the seven designs of the WP2 kind (WP2, SD0-SD5), with a 95 % interval from
    chi-square.
  * Pooled fits use all rows of the seven designs; design points of different designs count as distinct (300
    resamples).
* **Test 2 design** (`ftcs_fine.py`).  Kernel, rounding, nu rounding, replicas, window and fp64 reference are those
  of `ftcs_control.py`; variant d (the Croci-Giles first-difference form); new seeds.
  * chi = nu k_h^2 / eps_u (k_h^2 = 4 sin^2(pi/N)), Kn = 3 nu.  chi on 24 values 0.40-3.50 (ratio 1.099).
  * **Block G.** At each target Kn in {0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 1.0, 1.35} and each chi, the four integer
    N nearest the exact N* (families j = 0-3: N = floor(N*) - 1 + j), with nu from (N, chi).
    * chi is exact; Kn deviates from the target by the factor (N / N*)^2.  The deviation is up to -34 % ... +70 %
      at N ~ 8 and within +-13 % for N >= 30.
    * Each family is one sampling of N along the chi grid.
  * **Block K.** Kn = 1/2 exactly (nu = 1/6), every integer N with 0.38 <= chi <= 3.7: fp16 N 61-188, bf16 22-66.
    This contains every N of the LBM omega = 1 band (`results/intmap_band.jsonl.gz`: fp16 83-122, bf16 25-47).
  * **Specs.** U = 1e-2 in both formats (r = 20.5 fp16, 2.56 bf16); bf16 at r = 20.5 (U = 0.08).  At Kn = 1/2
    also variant a, and U = 1e-2 x 2^(m/4), m = 1, 2, 3 (the latter also at Kn = 0.03).
* **Test 2 estimators.**
  * Stall step: per family, the chi above which every row has beta > -1/2 (interpolated in beta against ln chi).
    Spread over N = the range over families; over replicas = a replica bootstrap, pooled over the families.
  * chi50: logistic fit of beta against ln chi over all rows of one (format, Kn), 95 % over runs (500).  This is the
    estimator of `results/intmap_band` (`intmap.logistic_fit`), and it is applied identically to the LBM band rows.
  * Accuracy step: per family, the chi above which every row has |beta| <= a; 'all' = the largest over the
    families.
  * LBM comparisons:
    * the omega = 1 band (same estimator);
    * the measured LBM line crossings (WP2 and test 1 for omega > 1; `results/kinetic_collapse.json` for omega < 1);
    * the rule X0 Kn^(1/2) (test 1 pooled, or WP2 for bf16 r = 2.56);
    * the accuracy contours of `results/amp_order_wp4.json`.

## 2. Test 1: between-design variation of q (G3)

Table `results/short_tests_t1.md`; figure `results/fig_short_tests_t1.{pdf,png}` (q and X0 per design, pooled band).

* **fp16, r = 20.5 (the Table I amplitude).**

  | design | q (design 95 %) | q line 95 % | X0 (design 95 %) | q crossings (replica 95 %) |
  |---|---|---|---|---|
  | Table I (58 rows) | 0.50 (0.40-0.70) | 0.40-0.75 | 2.09 (1.85-2.33) | - |
  | WP2 | 0.80 (0.60-1.00) | 0.50-1.10 | 1.77 (1.52-2.02) | 0.99 (0.42-1.05) |
  | SD0 (WP2 grid, new seeds) | 0.70 (0.50-1.00) | 0.50-0.95 | 1.83 (1.55-2.08) | 0.42 (0.33-0.44) |
  | SD1 (+1/24 oct) | 0.70 (0.60-0.85) | 0.50-0.95 | 1.81 (1.59-2.04) | 0.73 (0.28-1.23) |
  | SD2 (+2/24) | 0.70 (0.50-0.85) | 0.45-0.85 | 1.81 (1.56-2.05) | 0.59 (0.30-0.63) |
  | SD3 (+3/24) | 0.60 (0.50-0.75) | 0.45-0.75 | 1.87 (1.68-2.07) | 0.83 (0.57-0.88) |
  | SD4 (+4/24) | 0.65 (0.50-0.80) | 0.45-0.80 | 1.81 (1.61-2.04) | 0.38 (0.35-0.73) |
  | SD5 (+5/24) | 1.00 (0.60-1.30) | 0.50-1.35 | 1.56 (1.19-1.92) | 0.80 (0.33-0.88) |
  | pooled, 7 designs of the WP2 kind (800 rows) | 0.70 (0.65-0.80) | 0.60-0.85 | 1.78 (1.67-1.88) | 0.52 (35 lines) |
  | pooled + Table I (858 rows) | 0.70 (0.65-0.80) | 0.60-0.80 | 1.79 (1.70-1.89) | 0.52 |

  * **Between designs** (WP2 + SD0-SD5):
    * q fit: mean 0.74, s.d. 0.13 (95 % 0.09-0.29), range 0.60-1.00.  The median within-design bootstrap s.e. is
      0.09.  With Table I as an eighth design the s.d. is 0.15 (0.10-0.30).
    * ln X0: s.d. 0.06 (0.04-0.13), against a within-design s.e. of 0.07; X0 = 1.56-1.87.
  * **Crossings scatter more:** q 0.38-0.99, s.d. 0.23 (0.15-0.51), against a within-design (replica) s.e. of 0.10.
    Each design brackets only 5 lines, so one line moves the slope.
  * **Mean of the designs with a t interval** (mean ± t_{k-1} s.d. / sqrt k):
    * 0.74 (0.61-0.86) over the seven designs of the WP2 kind;
    * 0.71 (0.58-0.83) with Table I;
    * X0 = 1.77 (1.68-1.88).
  * **Table I is the lowest of the eight designs.**
    * 1/2 is outside the pooled interval (0.65-0.80) and outside the t interval of the designs.
    * Six of the seven fresh designs give 0.60-0.80.
    * The cause of Table I's lower value was not tested.  Its rows are a different selection: omega >= 1,
      half-octave N, and chi 0.3-3 not on these lines.
* **bf16, r = 20.5.**
  * Per design q = 0.40-0.55 (s.d. 0.06, 0.04-0.14; within-design s.e. 0.04).
  * Pooled 0.50 (design 0.45-0.50, line 0.45-0.50), X0 2.68 (2.60-2.77); t interval 0.49 (0.44-0.55).
  * Crossings 0.40-0.45 (s.d. 0.015), pooled 0.43.
* **fp16, r = 5.12.**
  * Per design q = 0.55-0.60 (s.d. 0.024, 0.016-0.054; within-design s.e. 0.038, so the designs agree within their
    bootstrap).
  * Pooled 0.55 (0.55-0.60), X0 2.07 (1.99-2.12); t interval 0.59 (0.56-0.61).
  * Crossings 0.62-0.72, pooled 0.66: at this amplitude the crossings sit 0.1 above the fit in every design.
* **Seeds against the N grid.**
  * SD0 repeats the WP2 configurations with new seeds.  At fp16 r = 20.5 it moves q from 0.80 to 0.70 and the
    crossing slope from 0.99 to 0.42.  Per configuration d beta has s.d. 0.055, max 0.31, 8 of 113 beyond 0.1.
  * At fp16 r = 5.12 the same comparison gives d beta s.d. 0.010 (max 0.048) and identical q (0.60; crossings
    0.67).  In bf16 r = 20.5: s.d. 0.081, q unchanged (0.55).
  * So the large between-design scatter at fp16 r = 20.5 is already present with the N grid held fixed.  It is a
    realisation effect (seeds) on sharp stall edges, not a property of the grid offset.
* **N parity and grid offset.**
  * fp16 r = 20.5: even N 0.80 (0.70-0.90), odd N 0.65 (0.55-0.70), X0 1.70 against 1.89.  The intervals touch at
    0.70.
  * No parity effect in the other groups: bf16 0.50 / 0.50, fp16 r = 5.12 0.60 / 0.55.
  * Offset: q = 0.70, 0.70, 0.70, 0.60, 0.65, 1.00 for off = 0-5.  No trend; SD5 is the single high design.
  * Neither is a robust pattern; the parity split at fp16 r = 20.5 is suggestive only.

## 3. Test 2: the finite-difference control on a fine chi grid (G4)

Table `results/short_tests_t2.md`; figure `results/fig_short_tests_t2.{pdf,png}`: (a) beta against chi at Kn = 1/2,
FTCS block K and the LBM omega = 1 band at U = 1e-2; (b, c) thresholds against Kn per format.

* **FTCS stall threshold** (variant d, U = 1e-2; chi50 with run 95 %; stall step range over the N families):

  | Kn | fp16 chi50 | fp16 step, families | bf16 chi50 | bf16 step, families |
  |---|---|---|---|---|
  | 0.01 | 0.86 (0.83-0.88) | 0.82-0.88 | > 0.85 (N >= 8 caps chi at 0.85; every row stalls) | - |
  | 0.03 | 0.81 (0.76-0.81) | 0.80-0.81 | 0.89 (0.87-0.95) | 0.88-0.97 |
  | 0.1 | 0.81 (0.80-0.81) | 0.80-0.81 | 0.82 (0.80-0.84) | 0.81-0.88 |
  | 0.25 | 0.78 (0.71-0.80) | 0.69-0.81 | 0.77 (0.73-0.80) | 0.73-0.81 |
  | 0.5 | 0.71 (0.67-0.79) | 0.66-0.81 | 0.63 (0.56-0.74) | 0.56-0.81 |
  | 0.75 | 0.79 (0.67-0.81) | 0.52-0.81 | 0.54 (0.41-0.62) | 0.42-0.82 |
  | 1.0 | 0.54 (0.52-0.56) | 0.51-0.56 | 0.54 (0.53-0.56) | 0.51-0.56 |
  | 1.35 | 0.88 (0.76-0.94) | 0.75 | 0.81 (0.71-0.87) | 0.68-0.75 |

  * **The step is sharp and the replicas add nothing.**
    * beta jumps from -1 to about +0.1 between neighbouring chi.
    * The replica bootstrap leaves every step unchanged: the replicas are nearly identical, as in
      `results/ftcs_control.md`.
    * The spread is between N samplings: within +-0.04 at Kn <= 0.1, widening to 0.42-0.82 at Kn = 0.5-0.75.
  * **Not 0.50.**
    * The coarse grid of `results/ftcs_control` put the step at 0.50 by interpolation between grid points.
    * On the fine grid it is 0.80-0.89 at Kn <= 0.1, the 0.82-0.93 of `results/ftcs_gap` at small nu.
    * It falls to 0.54-0.71 at Kn = 0.5-1 and rises again to 0.8-0.9 at Kn = 1.35.
  * **Nearly chi alone for Kn <= 1/2.**
    * From Kn = 0.01 to 1/2 the FTCS threshold falls by 17 % (fp16, 0.86 -> 0.71) and 30 % (bf16, 0.89 -> 0.63).
      The LBM rule rises by a factor sqrt 50 = 7 over the same range.
    * Above 1/2 it is not a function of chi alone: it depends on the N sampling (families 0.42-0.82) and is
      non-monotone in Kn.
* **Kn = 1/2: the factor at omega = 1.**  Same logistic estimator on both schemes:

  | format, LBM rows | LBM omega = 1 band chi50 | FTCS Kn = 1/2 chi50 (block K) | ratio (95 %) | ratio over the FTCS N families |
  |---|---|---|---|---|
  | fp16, LBM at U = 1e-2 (40 runs, N 83-122) | 1.455 (1.419-1.492) | 0.714 (0.705-0.732) | 2.04 (1.96-2.09) | 1.79-2.22 |
  | fp16, LBM U pooled (200 runs) | 1.333 (1.317-1.367) | 0.714 | 1.87 (1.80-1.92) | 1.64-2.03 |
  | bf16, LBM at U = 1e-2 (23 runs, N 25-47) | 1.437 (1.384-1.549) | 0.723 (0.705-0.750) | 1.99 (1.90-2.14) | 1.77-2.59 |
  | bf16, LBM U pooled (115 runs) | 1.437 (1.384-1.473) | 0.723 | 1.99 (1.87-2.06) | 1.77-2.59 |

  * Block K (exact Kn = 1/2, every N, including every N of the LBM band) is the like-for-like comparison.
  * Block G at Kn = 0.48-0.53 (fp16) and 0.42-0.58 (bf16) gives 0.714 (0.670-0.789) and 0.630 (0.556-0.741).  The
    ratios are 2.04 (1.82-2.17) and 2.28 (1.93-2.59).
  * The manuscript's FTCS value 0.66 (from `ftcs_gap`, N = 96-128) is 8 % low.  The measured value at Kn = 1/2 is
    0.71 (fp16) and 0.72 (bf16).
  * The manuscript's 1.33 is the U-pooled LBM value.  At the FTCS amplitude U = 1e-2 the LBM value is 1.46.
* **Amplitude and binade.**
  * FTCS is exactly invariant under U -> 2^k U: every operation is a rounded linear operation, and there are no
    subnormals or overflow here.  Measured: bf16 at U = 0.08 and 0.01 give the same steps; per configuration
    |d beta| <= 0.009, from the different seeds only.
  * Position in the binade, U = 1e-2 x 2^(m/4), m = 0-3 (chi50):
    * fp16, Kn = 1/2: 0.714, 0.705, 0.696, 0.687 (-4 %; the intervals overlap);
    * bf16, Kn = 1/2: 0.630, 0.630, 0.622, 0.630;
    * Kn = 0.03: fp16 0.81, 0.81, 0.81, 0.80; bf16 0.89, 0.89, 0.88, 0.87.
  * So the FTCS threshold does not depend on the amplitude.  The LBM omega = 1 chi* does, non-monotonically over
    U = 0.0025-0.04: 1.19-1.45 in fp16 and 1.24-1.69 in bf16 (`notes/integer-recursion.md` Sec. 3).
* **Variant a at Kn = 1/2:** 0.723 (0.679-0.741) in fp16 and 0.732 (0.679-0.789) in bf16, within the N spread of
  variant d.
* **LBM / FTCS at the same Kn, where both are measured** (LBM line crossings; FTCS chi50 interpolated log-log in
  Kn at the same amplitude; median (range; lines)):

  | format, r | Kn 0.01-0.03 | 0.03-0.1 | 0.1-0.3 | 0.3-0.5 | 1/2 (band) | omega < 1 (Kn 0.53-1.2) |
  |---|---|---|---|---|---|---|
  | fp16, 20.5 | 0.34 (1) | 0.49 (0.35-0.49; 11) | 1.01 (0.70-1.40; 21) | - | 2.04 | 1.08-1.30 (4) |
  | bf16, 2.56 | - | 0.81 (0.64-0.97; 2) | 1.37 (1) | - | 1.99 | 1.00-2.31 (4) |
  | bf16, 20.5 | - | 0.65 (0.64-0.96; 11) | 1.38 (0.98-2.13; 11) | 2.29 (2.22-2.36; 6) | - | - |

  * The LBM rule X0 Kn^(1/2) equals the FTCS threshold at Kn = 0.20 in fp16 (0.18-0.22 over the X0 interval;
    0.17 with q free) and at 0.09 (0.08-0.10) in bf16.
  * Below that Kn the LBM stalls at a smaller chi than FTCS (ratio 0.2-0.5 at Kn = 0.01-0.03 in fp16).  Above it
    the LBM stalls at a larger chi (about 2 at Kn = 1/2).
  * Below omega = 1 the four crossings per format of `kinetic_collapse` give 1.1-1.3 (fp16) and 1.0-2.3 (bf16).
    The crossings at Kn = 1.48-1.50 lie outside the FTCS grid.
* **Equal accuracy** (LBM contours of `results/amp_order_wp4.json` at U = 1e-2; FTCS: the chi above which every N
  family has |beta| <= a, with the median over families in brackets):

  | format | a | FTCS chi_a, Kn 0.01-0.5 | LBM chi_a at Kn 0.01 / 0.03 / 0.1 | LBM / FTCS at 0.01 / 0.03 / 0.1 | equal at Kn |
  |---|---|---|---|---|---|
  | fp16 (r 20.5) | 0.1 | 2.3-2.6 (2.2-2.5) | 0.54 / 0.91 / 1.59 | 0.20 / 0.36 / 0.67 | 0.22 (0.22 against the median) |
  | bf16 (r 2.56) | 0.1 | 2.4 at Kn >= 0.1, > 3.5 at 0.01-0.03 (1.3-2.4) | 0.56 / 1.01 / 1.94 | < 0.16 / < 0.29 / 0.80 | 0.15 (0.15) |
  | fp16 | 0.05 | > 3.5 for some N at every Kn (2.5-3.2) | 0.73 / 1.22 / 2.13 | < 0.21 / < 0.35 / < 0.61 | 0.24 against the median |
  | bf16 | 0.05 | > 3.5 for some N (2.6-2.7) | 0.66 / 1.25 / 2.52 | < 0.19 / < 0.36 / < 0.72 | 0.11 against the median |

  * FTCS accuracy is limited by the overshoot just above the step (beta up to +0.13) and by a systematic -0.045 at
    large chi (fp16, Kn = 1/2).  |beta| <= 0.05 is not reached by every N family below chi = 3.5.
  * For |beta| <= 0.1 the LBM needs 3-5 times less chi than FTCS at Kn = 0.01, 1.5 times less at 0.1, and the same
    at Kn ≈ 0.15-0.22.  Beyond that the LBM contour (extrapolated above Kn 0.17) needs more.

## 4. Numbers for the manuscript

* **Exponent at the Table I amplitude (G3).**  At FP16, U/eps_u = 20.5, the exponent is 0.70 on the pooled rows of
  seven independent designs (design 95 % 0.65-0.80, line 0.60-0.85), with X0 = 1.78 (1.67-1.88).  Single designs
  give 0.60-1.00, with a between-design s.d. of 0.13 (0.09-0.29); the design mean is 0.74 (t interval 0.61-0.86).
  * Sentence for the manuscript: "At U/eps_u = 20.5 in FP16 the exponent is 0.7 (0.6-0.85 over seven independent
    designs; Table I's 0.50 (0.40-0.70) is the lowest of eight)."
  * At BF16 r = 20.5 and FP16 r = 5.12 the designs agree within their bootstrap.  There q = 0.50 (0.45-0.50) and
    0.55 (0.55-0.60), between-design s.d. 0.06 and 0.02.
  * v10 outline B2 ("between-design variation about ±0.2"): supported as a range (0.60-1.00 around 0.74).  As an
    s.d. it is 0.13-0.15, about 1.5 times the bootstrap s.e. of one design, and only at this group; at the other two
    groups the between-design s.d. is no larger than the bootstrap.
  * v10 "exponent about 1/2" (claim 1, B5, abstract): contradicted at the main FP16 amplitude, where 1/2 lies outside
    both the pooled interval and the design t interval.  It holds at BF16 r = 20.5 and roughly at FP16 r = 5.12.
    Table I's FP16 row should not be presented as representative of U/eps_u = 20.5.
  * The variation at FP16 r = 20.5 is a seed (realisation) effect: new seeds on the same configurations move q by
    0.1 and the crossing slope by 0.57.  It is not a grid-offset or parity effect (no robust pattern).
* **FTCS threshold (G4).**  On the fine grid the FTCS stall threshold is 0.80-0.89 for Kn <= 0.1 (both formats) and
  0.54-0.79 for Kn = 0.25-1.
  * At Kn <= 0.1 it is within +-0.04 over N samplings; at Kn = 0.5-0.75 the N samplings spread it over 0.42-0.82.
  * v10 C1 and R10 ("threshold 0.50 independent of nu", "a step in chi alone, exponent about 0"): the 0.50 is
    contradicted, as an artefact of the coarse grid.  "In chi alone" holds as "within 17 % (FP16) / 30 % (BF16) over
    0.01 <= Kn <= 1/2, against a factor 7 for the LBM rule".  It does not hold above Kn = 1/2.
* **Factor at omega = 1 (Kn = 1/2).**  LBM / FTCS = 2.04 (1.96-2.09) in FP16 and 1.99 (1.90-2.14) in BF16, at the
  same U = 1e-2, with the same estimator, and with FTCS at exactly Kn = 1/2 on every N.
  * With the U-pooled LBM value (1.33) the FP16 ratio is 1.87 (1.80-1.92).
  * Over N samplings of the FTCS at Kn ≈ 1/2: 1.6-2.2 (FP16) and 1.8-2.6 (BF16).
  * Honest summary: "about twice (1.9-2.0; 1.6-2.6 over N samplings and LBM amplitudes)".
  * v10 C2 ("1.33 and 1.44 against 0.66: about twice"): the factor is supported, but the FD value should read 0.71
    (FP16) / 0.72 (BF16).  The LBM value should be the one at the FD amplitude (1.46 FP16, 1.44 BF16), or the
    pooled value should be marked as pooled over U.
* **Amplitude.**  The FTCS threshold is exactly invariant under U -> 2^k U and moves by at most 4 % with the position
  of U in its binade (fp16 Kn = 1/2: 0.714 -> 0.687 over U x 1-1.68).  The LBM omega = 1 threshold moves by 20-35 %,
  non-monotonically, over U x 2^m.  This supports the v10 line that the LBM threshold, unlike the FD one, is not
  set by chi alone.
* **Where the LBM stalls earlier or later than FD.**  The LBM rule equals the FD threshold at Kn = 0.20 (0.18-0.22)
  in FP16 and 0.09 (0.08-0.10) in BF16.
  * Measured LBM crossings / FD: 0.34-0.49 at Kn = 0.01-0.1 (FP16), about 1 at 0.1-0.3, 2 at 1/2, 1.1-1.3 below
    omega = 1 (FP16).  In BF16: 0.65-0.81, 1.4, 2.0-2.3, 1.0-2.3.
  * v10 R10 ("1.2-2 times the FD value" below omega = 1): supported for BF16 (1.0-2.3); FP16 is lower (1.1-1.3).
* **Equal accuracy.**  For |beta| <= 0.1 the LBM needs 0.20 / 0.36 / 0.67 times the chi of FD at Kn = 0.01 / 0.03 /
  0.1 (FP16), and the two are equal at Kn ≈ 0.22 (FP16) and 0.15 (BF16).
  * The FD needs chi >= 2.3-2.6 for |beta| <= 0.1 at every Kn, for every N sampling.  For |beta| <= 0.05 not every N
    sampling reaches it below chi = 3.5.
  * v10 R9 and App. E ("better near Kn ≈ 0.01, comparable near 0.1"): supported and placed.  The crossover is at
    Kn ≈ 0.15-0.22, and at 0.1 the LBM is still 1.2-1.5 times better.

## 5. What failed and what is left

* **Failed.** The first test 1 analysis (tsp 33) crashed on a dictionary key clash (design label against bootstrap
  result); it was fixed and rerun (tsp 35).  No run failed.
* **Left.**
  * Why Table I's FP16 rows give 0.50 while seven designs of the WP2 kind give 0.60-1.00: row selection (omega
    range, chi lines, half-octave N) was not separated.
  * FD below Kn = 0.01 (where LBM lines cross at Kn = 0.003-0.01) was not run; BF16 at Kn = 0.01 needs N < 8.
  * The FD N-sampling spread at Kn = 0.5-0.75 (0.42-0.82) was not explained; a denser N scan at fixed Kn (as block K)
    at Kn = 0.75 would show whether it is single-node sensitivity like the LBM's.
