# v22 pool: the paper's omega = 1.95 no-flow numbers from every independent replica (2026-12-08)

**Status: a post-hoc departure from a registered consequence.** `notes/v22-prereg.md` §6 registered that under
H-hold nothing in the paper changes, so v21b stays the source of the 1.95 numbers. `notes/v22b-prereg.md` §6 left
"keeping v21b or pooling all independent replicas at 1.95 (dropping nothing)" to the first author.

After the v22 and v22b results, the first author decided to pool. The reason: with three independent sets of
the same cells on record, citing one of them alone would hide data. Nothing is dropped, the v21b set included.

This file fixes the pool, the weighting, the estimators and the list of what changes source. It is committed before
any pooled number that includes v22b is computed.

**Already seen.**
- The pool of v21b and v22 alone, for the pair ratios, Fig. 4(a), the field ratio and the amplitude scatter: the
  exploratory option (b) of the gap follow-up. Printed there: overall ratio 1.08 (1.03–1.14), BF16 1.15, FP16 1.04,
  range 0.84–1.65, `\vwSdTol` 0.85–1.23 (8 of 8 in the band of R1).
- The v22b levels per cell, alone (`results/v22b.md`, Q2).

Neither the registered verdicts of v22 nor those of v22b change. They were judged alone, as registered.

## 1. The pool

**Cells.** G1 at omega = 1.9498533 (2 − omega = 0.0501), N x N with N = 24, 38, 66, 96, without a mean flow:
- projected collision, BGK rates, stochastic rounding, U = 0.08;
- with the correction (`qcorr = 1`, `qmass = 1`);
- both arms: fully 16-bit and mixed precision (`arith = fp32`);
- both formats where records exist.

**Sets.** The v22 and v22b specs equal the v21b G1 spec except for the block label, the salt, the replica count per
record and the chunk index. Same code, same kernels. The v22 check reproduces the v21b FP16 24 x 24 pair at rest bit
for bit, and no start is shared between the sets (v22 and v22b checks).

Replicas per arm (fully 16-bit and mixed each):

| format | N | v21b | v22 | v22b | pooled |
|---|---|---|---|---|---|
| FP16 | 24 | 32 | 128 | 2048 | 2208 |
| FP16 | 38 | 32 | 128 | 1536 | 1696 |
| FP16 | 66 | 32 | 64 | – | 96 |
| FP16 | 96 | 32 | 32 | – | 64 |
| BF16 | 24 | 32 | 128 | 2048 | 2208 |
| BF16 | 38 | 32 | 128 | – | 160 |
| BF16 | 66 | 32 | – | – | 32 (v21b only) |
| BF16 | 96 | 32 | – | – | 32 (v21b only) |

**Weighting: every replica counts once.** The replicas of a cell are concatenated into one record, in the order
v21b, v22 by chunk, v22b by run. Why:
- the replicas are independent draws of one distribution, run under one spec and one code;
- the run-level component that would make run size matter is absent at the registered thresholds: v22 f = 1.03
  (0.92–1.17) over chunks of 8, v22b FP16 f = 1.05 (0.96–1.16) and BF16 0.97 (0.87–1.11) over runs of 32;
- the estimators are defined over replicas (an rms over replicas, a bootstrap over replicas). With exchangeable
  replicas, pooling them is the minimum-variance choice and keeps the estimator unchanged.

Weighting each set equally would give the 32 replicas of v21b a third of the weight. No measured heterogeneity
between runs supports that. The consistency check of §4 reports what the sets look like against each other.

## 2. Estimators

Unchanged. Each pooled record goes through the code that produced the printed value:
- `paper/scripts/v21_numbers.py`: the text macros and the verdicts of the registered tests on printed values;
- `scripts/v21b_s1_analysis.py`: the stage-1 verdicts D1–D4 and the headline rows;
- `paper/scripts/v21_figures.py` `fig_square`: Fig. 4(a).

Underneath: `v15_1_analysis.Arm` (e_mode, e_field, amplitude sd, bootstrap s.e. over replicas), `A.ratio`, and
`v15_2_analysis.re_pool`.

**Bootstrap generator.** The bootstrap of `Arm` draws from one module-level generator, so the s.e. of an arm depends
on how many draws came before it. To leave every other value unchanged, a pooled arm is built in two steps:
1. The v21b arm of the same cell is built first, as before, and discarded. The module generator advances exactly as
   in the v21b run.
2. The pooled arm is then built with its own generator, seeded by the crc32 of the record key.

**Baseline check.** The same code, run without pooling, must reproduce:
- every value of `paper/v21_numbers.tex`;
- the verdicts of `results/v21b_s1.json`;
- the Fig. 4(a) values of `paper/data/v21_figures.json`.

If it does not, nothing pooled is reported.

## 3. What changes source, and what does not

**Changes:** every quantity that reads one of the 16 records of §1. The script finds them mechanically, as the macros
and verdicts whose value differs between the baseline run and the pooled run. Expected, from the code:
- **Pair ratios at 1.95:** `\vvPoolM*`, the range `\vvPoolMlo`–`\vvPoolMhi`.
- **Field ratio:** `\vqF*`, `\vqFreI`, `\vqFlo`–`\vqFhi`.
- **Amplitude scatter and level of A5:** `\vwSdTol`, `\vtSdBad*`, `\vwCfTol`.
- **Exponents and crossovers at rest:** `\vwPmB`, `\vwPmH`, `\vwNsB`, `\vwNsH`, `\vwRc*`.
- **Table rows at 1.95:** `\vtFpRmRestA`, `\vtRatBRestA`.
- **BF16 at rest:** the field over e_tr (`\vqRfRest*`), the along-x ratios over rest (`\vtAlong*`), the loss z
  (`\vpRestZ`).
- **Fig. 4(a):** the filled and open triangles at rest of FP16 (N = 24–96) and of BF16 (N = 24, 38).
- **Stage-1 verdicts:** D1, D2, D3 and the headline rows.
- **Text verdicts:** R1 and R4 at omega_A.

Macro names stay the same. The pooled values go to a candidate file, `results/v22_pool_numbers.tex`, in the format
of `paper/v21_numbers.tex`. That file is not edited here.

**Stays on v21b**, because no new record exists:
- every cell with a mean flow (across, along) at 1.95;
- omega = 1.97, 1.98, 1.986, 1.99;
- BF16 66 x 66 and 96 x 96 at rest;
- the runs without the correction (G2: the crosses of Fig. 4(a));
- RtN (G5), 1 x N (G3), the Taylor-Green vortex (G9), stage 3 (walk, single steps);
- Fig. 4(b), whose cells have the flow across.

**Registered verdicts are not re-judged.** Each verdict of a registered test (D1–D4, the headline rows, R1, R4)
keeps its registered value, from v21b alone. The pooled value is reported next to it as descriptive. If a verdict
would read differently on the pool, both are reported. What the text says is the first author's decision.

## 4. Consistency of the three sets (descriptive)

For each cell and arm, the set values are compared: y = ln e_mode, the amplitude sd over Eq. (sd), and the pair
ratio ln r_m. Each set's s.e. comes from a seeded bootstrap over its replicas (1000 resamples).
- chi^2 = sum over sets of ((y_s − ybar) / s_s)^2, with ybar the inverse-variance mean, on (sets − 1) dof, and its
  p-value.
- Joint chi^2 per format and over all cells, with the look-elsewhere count stated.

No threshold is registered. The known v21b FP16 no-flow row (gap follow-up, Q1–Q4) is expected to stand out, and
the check shows whether anything else does.

## 5. Outputs

`scripts/v22_pool.py`, committed after this file, writes:
- `results/v22_pool.md` and `results/v22_pool.json`: baseline check, old and new values, verdicts, consistency;
- `results/v22_pool_numbers.tex`: the candidate macro file;
- `results/fig_v22_pool_square.pdf`: Fig. 4 as `fig_square` draws it, from the pool.

It does not write to `paper/`. The text and the generator's own outputs change only on the text branch after this
PR merges.
