# v22 registration: does the store floor break at 1.95 without a uniform flow?

**Frame.** This is a test of whether the theory breaks, not material for the paper. The thresholds are fixed here,
before any v22 run and before any v22 record is read. v22 is judged alone, not pooled with v21b. By default a pass
changes nothing in the paper, and the runs are not printed (§6).

Driver `scripts/v22_runs.py`, analysis `scripts/v22_analysis.py`, committed with this file.

## 1. The theory under test

Consider each scheme without a uniform flow, with the correction and an SR store, on N x N nodes, after one decay time.

- **T-amp:** rms dA = E13 = eps [kappa / (4 pi^2 nu)]^{1/2}, with kappa the store-floor kappa of the stored values
  (`v16_stage1.floor`), averaged over A = 0.08 e^{-t}, t = 0, 0.2, ..., 1.
- **T-phase:** rms theta = E13 / sqrt 3.
- Hence e_mode = (4/3)^{1/2} E13. It does not depend on N, and it is the same for the fully 16-bit and the mixed
  arm.

v21b G1 in FP16 departs from this (this estimator, §3):
- fully 16-bit, from 1.16 to 0.64 x floor over N = 24 → 96 (slope -0.382 ± 0.114);
- mixed, from 0.80 to 1.16 (slope +0.259 ± 0.110).

BF16 does not depart: slopes -0.12 ± 0.12 and +0.15 ± 0.12.

## 2. Hypotheses and decision rule

For each arm a (format; fully 16-bit or mixed) and lattice N, all replicas of all chunks are pooled. The quantities
are:

- y = ln(e_mode / ((4/3)^{1/2} E13));
- the components y_A = ln(rms dA / E13) and y_th = ln(sqrt 3 rms theta / E13).

sigma = max(1, f) x the bootstrap s.e., with f from the error check E (§3). Slopes p are weighted least-squares
fits of y against ln N with weights 1/sigma^2, and sigma_p is their s.e. Band: [ln 0.8, ln 1.25].

| verdict (per format) | condition |
|---|---|
| **H-break** | for some arm, any of: (i) \|p\| > 3 sigma_p and \|p\| > ln 1.25 / ln 4 = 0.161; (ii) y outside the band by more than 3 sigma at some N; (iii) (i) or (ii) for y_A or y_th |
| **H-hold** | not H-break, and for both arms: every y within the band within 2 sigma; \|p\| < 2 sigma_p. In FP16 also: \|p − p_v21b\| > 3 sigma_p, with p_v21b = −0.382 (fully 16-bit) and +0.259 (mixed) |
| **H-bars** | f > 1.25 and the lower end of its 95 % interval > 1 (independent of the other two) |
| inconclusive | anything else; reported as such, with no claim |

The verdicts are given separately for FP16 and for BF16, and H-bars once for all cells.

## 3. Design and analysis

The runs are v21b G1 pairs (`v21b_runs._add`, run by `v15_2_runs.one` unchanged):

- FP16 and BF16, projected collision, delta form, SR, the correction of the total mass and momentum;
- no uniform flow, U = 0.08, omega = 1.95 (2 − omega = 0.0501), one decay time;
- the fully 16-bit arm and the mixed arm (FP32 arithmetic) from the same start.

| format | N = 24 | 38 | 66 | 96 |
|---|---|---|---|---|
| FP16, replicas per arm (chunks of 8) | 128 (16) | 128 (16) | 64 (8) | 32 (4) |
| BF16, the control | 128 (16) | 128 (16) | – | – |

There are 152 runs. Each chunk has its own salt "v22c<chunk>". The two arms of a chunk share a start; no two chunks
share one, and no chunk shares one with v21b (`v22_runs.py check`). Before the runs, `check` reproduces the v21b G1
FP16 24 x 24 pair at 1.95 at rest bit for bit through the v22 spec builder and runner.

**Estimates.** Per cell, the pooled y, y_A and y_th, with bootstrap s.e. over the pooled replicas (2000 resamples, one
generator per cell, seeded by the cell). A non-finite replica is dropped and reported as a deviation.

**Error check E: the registered estimate of f.** In each cell, the K chunk values e_c^2 = mean theta^2 + mean dA^2
give a batch-means s.e. of ln e_mode:

    s_K = sd(e_c^2) / (2 K^{1/2} mean(e_c^2))

Then f^2 = sum (K − 1) (s_K / s_boot)^2 / sum (K − 1), over all 12 cells (140 degrees of freedom). Its 95 % interval
is from chi^2 on 140 dof. Per-format values (80 and 60 dof) are reported as secondary.

- This batch-means form calibrates the pooled s.e. that the criteria use.
- The n = 8 bootstrap of the exploratory check R0 (d) is biased low at n = 8, and it does not enter.

**Outputs.** `results/v22.json` and `results/v22.md`, by `v22_analysis.py`. Applied to the v21b G1 records cut into
chunks of 8 by replica index, the script gives the v21b slopes quoted in §1 and f = 0.92 (0.73–1.25, 28 dof). That
value is exploratory; it is not part of the test.

## 4. Power (from the v21b bootstrap s.e. at 1.95, scaled by replica count; not simulated)

Expected s.e. of y per cell:

| cell | N = 24 | 38 | 66 | 96 |
|---|---|---|---|---|
| FP16 fully 16-bit | 0.054 | 0.040 | 0.053 | 0.080 |
| FP16 mixed | 0.039 | 0.034 | 0.051 | 0.096 |
| BF16 fully 16-bit | 0.041 | 0.035 | – | – |
| BF16 mixed | 0.034 | 0.052 | – | – |

| | f = 1 | f = 1.3 |
|---|---|---|
| sigma_p, FP16 fully 16-bit | 0.059 | 0.076 |
| sigma_p, FP16 mixed | 0.053 | 0.069 |
| v21b fully 16-bit slope (−0.382), from a flat result | 6.5 sigma_p | 5.0 sigma_p |
| v21b mixed slope (+0.259), from a flat result | 4.9 sigma_p | 3.7 sigma_p |
| P(v21b mixed slope excluded at 3 sigma \| true slope 0) | 0.97 | 0.77 |
| sigma_p, BF16 (two lattices) | 0.12–0.13 | 0.15–0.17 |

What the design can and cannot decide:

- **The FP16 fully 16-bit slope** is excluded at 3 sigma if the truth is flat, at any plausible f.
- **The FP16 mixed slope** is excluded at 3 sigma only if the new slope is below +0.10 (f = 1) or +0.05 (f = 1.3).
  - If f ≈ 1.3, about one run in four of a flat truth fails this clause, and the verdict is then inconclusive, not
    H-break.
  - The smallest slope that H-break (i) can detect is 3 sigma_p = 0.16–0.23, at the threshold of 0.161.
- **The band** (3 sigma at f = 1) is 0.10–0.16 at N = 24–66 and 0.24–0.29 at N = 96. So H-break (ii) detects a
  departure to about 0.7 x or 1.45 x floor at N ≤ 66, and to about 0.6 x or 1.7 x at N = 96.
  - The v21b mixed values at N = 24 and 38 (0.80, 0.82) would lie inside the band.
- **BF16 is a control of the level at N = 24 and 38 and of f.** Its slope cannot test an N dependence: a slope must
  exceed 0.36–0.52 to reach 3 sigma_p.
- **H-bars.** With 140 dof the interval of f is about f x (0.89–1.13). A true f of 1.3 gives H-bars with
  probability of about 0.7; a true f of 1.36, about 0.9.

## 5. Runs

On the usual run host, CPU only, never GPUs:

- nice 19, at most 6 workers (4 if the load is above 14), on the CPU task-spooler socket;
- longest first, in one job that is not moved to the head of the queue;
- a smoke job first: `check`, then one 8-replica FP16 24 x 24 chunk with the salt "v22smoke", analysed with
  `v22_analysis.py --smoke` (which prints counts only).

Cost: 46.3 core-h at the registered rates. At the slowest v21b rate (4.06 µs per node, step and replica) it is 60.7
core-h (56.6 FP16, 4.1 BF16), or 121.3 with the x 2 margin. The longest run is 4.5 h, and the wall time is about 10 h
with 6 workers at the pessimistic rate.

## 6. Consequences (secondary)

- **H-hold** (with or without H-bars inside the band): nothing in the paper changes. The record is
  `results/v22.md` and this file.
- **H-break in FP16:** the sentences that state the floor as independent of N on N x N nodes are affected (Sec. III,
  the opening of Sec. IV, Fig. 4(a), the FP16 sentence of the Conclusion, the omega = 1.95 FP16 cell of Table I). The
  text would state the break and where it is, not a mechanism.
- **H-bars:** every bootstrap interval of the text is recomputed with the scatter found, not scaled.
- Every change to the text is the first author's decision.

## 7. Background: the cheap checks (exploratory, not part of the test)

These are re-analyses of existing records and a bit-level kernel check, made after v21b was read.

- **R0, v21b G1 at 1.95 without a flow.** The FP16 pattern is in the amplitude component; the phase follows
  E13 / sqrt 3. There are no heavy tails, and no single replica makes the N = 96 cell.
- **R1, per-step kicks (G13k).** kappa and D per step are within 0.88–1.10 of the floor, flat in N, for both schemes
  and both formats. A real break would therefore be in the accumulation.
- **R2, independent records of the same arms (v15.1, G14).** None shows the v21b FP16 pattern. The amplitude level
  is on the floor on average, with a scatter between sets of about 1.3 x the bootstrap s.e.
- **K1, bit level.** The mixed delta form and the mixed irb arm are not bit-identical in either format.

## 8. Not covered

- omega other than 1.95, a uniform flow, N > 96, times beyond one decay time;
- BF16 at N = 66 and 96;
- the mixed irb arm (K2);
- any mechanism of a break.
