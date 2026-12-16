# v16: registration of the runs on 1 × N nodes (blocks L, M, R, W)

Purpose: the runs that the 1 × N outline (`notes/v16-stage1.md` §4) needs and the records lack (§3 there). Every
prediction comes from `notes/v16-theory-study.md` as corrected in `notes/v16-stage1.md` §2. Code: `scripts/v16_runs.py`
(design, runner), `scripts/v16_analysis.py` (every criterion below, committed before any production record exists).
This file is pushed before the production runs; their job numbers and times are added below when they start.

## Common to all blocks

- Flow: shear wave u_x = U sin ky, k = 2π/N, on 1 × N nodes (N_x = 1), U = 0.08, 2 − ω = 0.0501 unless stated
  (0.0203 where stated; the two rates of v15.1), one decay time. SR arms start from SR of the exact initial state;
  RtN arms from the exact state rounded by RtN, replica r shifted by r/reps of a spacing (as v15.1 C1).
- Scheme: fully 16-bit, increment-form MRT with every rate ω (`irb`); the mixed-precision scheme (records: "control",
  `arith` = "fp32") with the same collision and an SR store. "Corrected": both totals restored every step, added by SR
  (`qcorr` = 1, `qmass` = 1, `qround` = "sr"), totals in double precision as in the v15.1 runs. Salt "v16s2".
- Records: those of `scripts/v15_1_runs.py` (`one`): per replica phase and relative modulus error of the wave against
  the double-precision companion, mass and momentum differences, 20 marks per decay time (100 where `marks` = 100).
- Machine: B, CPU only, private tsp socket, `nice -n 19`, at most 6 workers (4 above load 14), under 1 GiB per job.
- κ_floor below is the exact-ulp store floor of `scripts/v16_stage1.py` (`floor()`) at the amplitude U e^(−λt),
  averaged over λt ∈ [0, 1]; d_y likewise at each time. No sampled or fitted constant enters a prediction.
- e_m, θ_rms, sd(a) after one decay time as in v15.2 (averages over replicas, mean not subtracted for e_m).

## Block L: the corrected scheme on 1 × N (the residual and the comparison)

Arms (64 replicas, at rest): fully 16-bit corrected and mixed-precision corrected, BF16 and FP16, N = 16, 24, 48, 96,
192; fully 16-bit uncorrected, N = 16, 24, 48, 96 (`marks` = 100); BF16 at 2 − ω = 0.0203, N = 16, 24, 48, 96, the
two corrected arms.

| # | prediction | pass |
|---|---|---|
| L1 | amplitude sd of the corrected fully 16-bit arm = ε [κ_floor N/(4π²ν)]^½ | ratio in 0.7–1.4 at ≥ 80 % of the 14 conditions |
| L2 | e_m ∝ N^p, p = ½ (d = 1), against p ≈ 0 on N × N | fitted p (2 − ω = 0.0501, N = 16–192) in 0.35–0.65 in each format; p < 0.25 refutes |
| L3 | θ_rms / sd(a) = (1/3)^½ = 0.58 (κ_⊥ = κ/3) | in 0.4–1.0 at ≥ 80 % of the 14 conditions |
| L4 | N* where e_m = e_tr = k²/12: 15 (BF16), 34 (FP16); ratio 8^(2/5) = 2.30 | N* of the power law fitted in L2 within ×1.3 of each; in BF16 also e_m > e_tr at every N ≥ 24 |
| L5 | fully 16-bit over mixed-precision e_m, corrected, 2 − ω = 0.0501 | geometric mean of the ten ratios in 0.9–1.25 |
| L6 | uncorrected θ_rms = Eq. (walk) with N_x = 1 and D(s) = d_y N A(s)² | within ×1.5 at ≥ 80 % of the 8 conditions; and the correction lowers θ_rms at least 5-fold at N = 48 and 96 |
| L7 | amplitude sd at 2 − ω = 0.0203 over that at 0.0501, same N, BF16 corrected | (ν_0.0501/ν_0.0203)^½ = 1.58 within ×1.25 at ≥ 3 of 4 lattices |

## Block M: the mass lag with a flow along y

Arms (64 replicas, `marks` = 100): fully 16-bit, BF16, U_0y = 0.08 and 0.02, N = 38 and 96, momentum restored alone
and both totals restored; FP16, U_0y = 0.08, N = 96, the same two arms.

| # | prediction | pass |
|---|---|---|
| M1 | momentum alone: per replica θ = −k U_0y Σ_s [M(s) − M(0)]/(36 N), the recorded M at the marks (trapezoid) | pooled over the three arms at U_0y = 0.08: slope 0.9–1.1 and correlation ≥ 0.9 |
| M2 | both totals: θ_rms ≤ 0.3 of that with the momentum alone, U_0y = 0.08 | at all three lattices |

## Block R: RtN on 1 × N, at rest

Arms: fully 16-bit, increment collision, no correction, BF16 and FP16, N = 24, 48, 96, 192, 16 shifted starts.

| # | prediction | pass |
|---|---|---|
| R1 | the mean amplitude error grows as N² (a per-node bias does not average) | fitted exponent of its modulus, BF16, in 1.5–2.5 |
| R2 | no stagnation | decay rate over the second half ≥ 0.5 of the companion's at every condition |
| R3 | the same size as on N × N at the same N (no averaging over x) | BF16 ratio to the N × N value within ×2 at N = 24 (v15.1 C4) and 96 (v15.2 R), and at 48 to the power law through 24 and 66 (v15.1 C4) |
| R4 | FP16 over BF16 of order the square of the ratio of the unit roundoffs | modulus ratio ≤ 1/20 at N = 48, 96, 192 |

## Block W: one SR step against ω at U = 0.08

1 × 96, BF16 and FP16, ω = 0.6, 1.0, 1.5, 1.7, 1.9, 1.95, 1.98; BGK, TRT (odd rate stored as fl(2 − ω)), increment
MRT, projected, mixed-precision BGK; states of the double-precision trajectory at λt = 0 and 0.6 rounded once by SR,
8 states × 64 draws. Quantities: variances of the total J_y, J_x and mass kicks, κ, and the exact store floors of the
same states. (The moment-space collision exists only in `_colx`; it stays in the v12/v13 records at U = 0.01.)

| # | prediction | pass |
|---|---|---|
| W1 | increment collisions (MRT, projected): D_y, D_x, D_M, κ over the exact floor | in 0.9–1.1 at ≥ 80 % |
| W2 | BGK: slope of log(Q − Q_floor) on log ω | 2.0 ± 0.2 for Q = D_y, D_x, κ in both formats at λt = 0 |
| W3 | mixed-precision BGK over the exact floor | in 0.9–1.25 at ≥ 80 % |

## Cost

At 2.5 µs per node, step and replica (`v15_1_runs.RATE`; v15.2 ran at about 1.7): L 10.4, M 1.5, R 1.1, W 0.6 core-h,
**13.5 core-h**, largest run 1.9 core-h. Budget 15 core-h. Memory: v15.2 jobs of six workers peaked at 0.35–0.52 GiB.

## Changes from the stage-1 draft (before any production run)

- Uncorrected arms at N = 192 left out (3.7 core-h; L6 needs N ≤ 96).
- M3 (the cross-flow viscosity defect 1 − 3U_0y²) removed: it is an exact-arithmetic property, already decided from
  the double-precision records `v14M_trunc` (1.92 % against 1.9 %, `notes/v16-stage1.md` §2); no 16-bit run informs it.
- R2: "0.9–1.5 of the companion's rate" → "≥ 0.5". The criterion tests stagnation; over-damping is what R1 predicts at
  small χ (v15.2 R6 measured 1.13 at χ = 0.0047; here χ reaches 0.0012).
- R3: the N × N references named (v15.1 C4 at 24 and 66, v15.2 R at 96).
- L4: N* from the fitted power law, since the BF16 crossing may lie below the smallest lattice; L5: "pooled" = geometric
  mean; L7: "at ≥ 3 of 4 lattices"; M1: pooled over the three arms; W2: Q_floor is the exact floor, six slopes at λt = 0.
- Block M records 100 marks per decay time (the trapezoid of M1).

## What would change the paper

- L2 refuted (p < 0.25): the dimension dependence is not the mode sum of Croci and Giles; Sec. III E and Fig. 3 change.
- L5 above 1.25: the 1 × N ratio is stated separately from the N × N one.
- R1 or R3 fails: the RtN bias averages over x; the N² wording stays for N × N only.
- M1 fails: the mass lag is stated on N × N only, as in v15.2.

## Record of the runs

Pre-push checks, tsp job 158 (2026-11-19 16:51:47–16:52:39 JST), code of this commit: `verify` reproduces the two
v15.1 C1 records (BF16 1 × 24 at 0.0203, 1 × 38 at 0.0501) bit for bit; `smoke` ran all 74 arms of the design
(4 replicas, 1/20 decay time; block W at ω = 0.6 and 1.98), none with a non-finite replica, peak PSS 0.20 GiB over the
parent and six workers; `scripts/v16_analysis.py` ran end to end on the smoke records (their values are not read).

Production with the code of 8ef462c (pushed 2026-11-19 16:54:27 JST): tsp job 159 (blocks W, R, M; 88 runs, 3.1
core-h estimated) started 16:54:49 JST; job 160 (block L; 36 runs) queued behind it. Load 5.6 at the start (six workers). Finished: job 159 at 17:15:11 JST, job 160 at 18:36:47 JST; 124 runs,
9.4 core-hours, no non-finite replica, peak PSS 0.28 GiB. Verdicts: `results/v16.md`, `notes/registrations.md` (v16).
