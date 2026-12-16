# v22b registration: is there a run-level component in 32-replica runs? (2026-12-08)

**Frame.** This tests the one candidate left for the v21b–v22 gap that is not luck. v21b ran 32 replicas per run with
one run per cell, so its records cannot show a component shared by the replicas of a run. v22 ran chunks of 8, and
its batch-means check allows f up to about 1.6 at 32 replicas per run.

The thresholds are fixed here, before any v22b run and before any v22b record exists. v22b is judged alone, not
pooled into the test. By default nothing in the text follows from it. What happens to the paper's 1.95 numbers is
the first author's decision after this.

Driver `scripts/v22b_runs.py`, analysis `scripts/v22b_analysis.py`, committed with this file. Background:
`notes/v22-prereg.md`, `results/v22.md`, and the follow-up in `notes/registrations.md` (v22).

## 1. Design

Each run is the v21b G1 pair at 1.95 without a flow:
- projected collision, delta form, SR, the correction of the total mass and momentum, U = 0.08, one decay time;
- the fully 16-bit arm and the mixed arm from the same start;
- **R = 32 replicas per run, as in v21b**, so the seed rule and the layout of the draws are those of v21b.

It is built by the v21b spec builder through `v22_runs._one_spec`, with the block "V22B" and the salt "v22bk<k>" of
run k.

| cell | runs (pairs of 32) | replicas per arm |
|---|---|---|
| FP16 24 x 24 | 64 | 2048 |
| FP16 38 x 38 | 48 | 1536 |
| BF16 24 x 24 (control) | 64 | 2048 |

That is 352 runs: 46.4 core-h at the registered rates, 60.8 pessimistic (4.06 µs per node, step and replica), 121.6
with the x 2 margin. The longest run is 0.44 h. With 6 workers that is about 10 h pessimistic, or 20 h with the x 2
margin. It is queued by about 11:00 JST on 2026-12-08, so it ends before the 09:00 JST deadline of 2026-12-09 even at
x 2.

**Why these cells.**
- The v21b cells with R = 32 are N = 24 and 38, and that is where the gap in the mixed arm sits (0.80 and 0.82 x
  floor). v21b ran N = 66 with R = 16 and N = 96 with R = 8, so a run-level component specific to R = 32 cannot
  explain those cells. N = 66 at R = 32 would cost 8 h per pair and add nothing to this question.
- The remaining budget goes into more runs at 24 and 38: the number of runs sets the error of f.
- BF16 at 24 x 24 is the control. In BF16 v21b agrees with every other set, so a component found in BF16 too would be
  a property of the runs, not of FP16.

Before the runs, `check` reproduces the v21b G1 FP16 24 x 24 pair bit for bit through this code. It also confirms that
every start is distinct and shared with no v21b or v22 run.

## 2. Registered questions and thresholds

All estimators are those of `scripts/v22_analysis.py`: y = ln(e_mode / floor), its components, the pooled bootstrap
s.e., and the batch-means s_K. **Each run of 32 replicas is one batch.**

**Q1. Run-level component at R = 32.**
- f per cell and pooled per format, from the K runs against the pooled bootstrap s.e. The 95 % interval comes from
  chi^2 on sum (K − 1) dof: 220 for FP16, 126 for BF16, 63 or 47 per cell.
- **present**: f > 1.25 and the lower end of the interval > 1 (as H-bars).
- **absent**: the upper end < 1.25.
- **inconclusive**: anything else.
- The verdict is per format. The per-cell values are reported, not judged.
- A component that explained the v21b–v22 gap at N = 24 and 38 would need f of about 2 at R = 32. Most of the
  variance of each v21b–v22 difference is v21b's: chi^2 = 14.8 on these 4 cells means E[z^2] = 0.73 f^2 + 0.27 = 3.7.

**Q2. Level.** Each cell's pooled y against the band [ln 0.8, ln 1.25], with sigma = max(1, f_format) x the bootstrap
s.e.:
- **off the floor**: y, y_A or y_th outside the band by more than 3 sigma;
- **on the floor**: y within the band within 2 sigma, and not off the floor;
- **inconclusive**: otherwise.

**Q3. Descriptive (registered as such, no verdict).**
- Per arm and cell: the run values y_k (32 replicas each, the same estimator); the fraction of runs at or below and at
  or above the v21b value; and the two-sided fraction, 2 x the smaller of the two, capped at 1.
- Joint statistic for FP16: D = sum over the 4 FP16 cells (arm x N = 24, 38) of ((y − ybar) / s)^2.
  - ybar is the v22b pooled y of the cell, and s is the run's own bootstrap s.e. (1000 resamples).
  - D_k pairs the runs of N = 24 and 38 by index k (k < 48); the runs are independent.
  - D for v21b is computed the same way from the v21b values. On the v22 records as a stand-in it is 20.8, which
    would have P(chi^2_4 >= 20.8) = 0.0003 under independence.
  - Reported: the fraction of the D_k at or above v21b's D.

## 3. Readings (fixed now)

**"Bad draw" requires:** Q1 absent in FP16 (and in BF16), and Q2 on the floor in every cell.
- Then v21b's D is expected to exceed all or nearly all of the 48 D_k, since a 1-in-1000 to 1-in-3000 draw cannot be
  sampled by 48 runs.
- That pattern is what luck looks like. It cannot prove luck, but it removes the remaining non-luck candidate that
  the records allow.

**These would contradict it:**
- Q1 present in FP16 with f of 1.8 or more: a component shared by the replicas of a 32-replica run exists. The v21b
  bootstrap intervals would then be too narrow by that factor, and v21b's D would fall inside the bulk of the D_k.
- Q1 present in BF16 as well: a property of the runs, not of the format.
- Q2 off the floor at R = 32: 32-replica runs would be biased, which was not seen with 8-replica chunks.

Q1 present with f between 1.25 and 1.8 would be a real but too small component: it explains part of the gap at most.
Anything else is reported as found, without a claim.

## 4. Power (scaled, not simulated)

- At f = 1, the expected upper end is 1.10 (FP16, 220 dof) and 1.14 (BF16, 126 dof). So the design can exclude f of
  about 1.10–1.15 and above, including the f ≈ 2 that the gap needs and the 1.6 that v22 still allowed.
- P(present) is 0.49 at a true f of 1.25, 0.78 at 1.3, and about 1 at 1.5 or more.
- Per cell (63 or 47 dof), the upper end at f = 1 is 1.21 or 1.25.

## 5. Runs

On the usual run host, CPU only, never GPUs: the CPU task-spooler socket, nice 19, 6 workers (4 if the load is above
14), longest first.
- The job is not moved to the head of the queue; nothing else of ours is queued.
- Smoke first: `check`, then one FP16 24 x 24 pair of 32 replicas with the salt "v22bsmoke" (not a v22b record),
  analysed with `v22b_analysis.py --smoke`, which prints counts only.

## 6. Consequences (secondary)

None for the text by default.
- If Q1 is present, the bootstrap intervals of every 32-replica cell of v21b are too narrow by about f. Their
  recomputation would be registered separately.
- Keeping v21b or pooling all independent replicas at 1.95 (dropping nothing) is the first author's choice either way.
